"""Interactive Web-based Strike Zone Editor.

Allows users to:
1. Move the Strike Zone anywhere on the video frame using their mouse cursor (drag & drop).
2. Resize the Strike Zone using 8 interactive handles.
3. Manually type exact coordinates (X1, Y1, X2, Y2, Width, Height) with real-time two-way sync.
4. View live dynamic STRIKE (Zone 1-9) vs BALL (High/Low/Inside/Outside) decision.
5. Save coordinates to configs/strike_zones.json and trigger video re-rendering with one click.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import threading
import cv2
from flask import Flask, jsonify, render_template_string, request, send_file
import numpy as np

from scripts.render_strikezone_overlays import (
    CONFIG_PATH,
    classify_pitch,
    load_strike_zone_configs,
    render_video_with_strike_zone,
    save_strike_zone_configs,
)

app = Flask(__name__)

# Video metadata & paths
VIDEO_METADATA = {
    "b1": {
        "title": "b1 - Behind Batter (1080x1920)",
        "video_path": "outputs/predict/b1_overlay.mp4",
        "raw_path": "dataset/raw/match_behind_batter/video/b1.mp4",
        "output_path": "outputs/predict/b1_overlay_speed.mp4",
        "default_box": [295, 1020, 425, 1240],
        "crossing_pt": [353, 1093],
        "plate_frame": 86,
        "speed_kmh": 79.5,
        "flight_time_ms": 333.0,
        "view_name": "Behind Batter",
        "perspective": "behind_batter",
    },
    "b7": {
        "title": "b7 - Behind Pitcher Yellow Ball (1920x1080)",
        "video_path": "outputs/predict/b7_overlay.mp4",
        "raw_path": "dataset/raw/match_behind_pitcher/video/b7.mp4",
        "output_path": "outputs/predict/b7_overlay_speed.mp4",
        "default_box": [925, 485, 985, 555],
        "crossing_pt": [946, 514],
        "plate_frame": 42,
        "speed_kmh": 33.5,
        "flight_time_ms": 267.0,
        "view_name": "Behind Pitcher",
        "perspective": "behind_pitcher",
    },
    "p": {
        "title": "p - Behind Pitcher 4K (3840x2160)",
        "video_path": "outputs/predict/p_overlay.mp4",
        "raw_path": "dataset/raw/inference/p.mp4",
        "output_path": "outputs/predict/p_overlay_speed.mp4",
        "default_box": [2380, 1040, 2600, 1370],
        "crossing_pt": [2490, 998],
        "plate_frame": 33,
        "speed_kmh": 86.5,
        "flight_time_ms": 484.0,
        "view_name": "Behind Pitcher",
        "perspective": "behind_pitcher",
    },
    "a1": {
        "title": "a1 - Behind Pitcher Slider 82.6 KM/H (2160x3840)",
        "video_path": "outputs/predict/a1_overlay.mp4",
        "raw_path": "dataset/raw/match_behind_pitcher/video/a1.MP4",
        "output_path": "outputs/predict/a1_overlay_speed.mp4",
        "default_box": [1037, 1858, 1123, 1984],
        "crossing_pt": [1090, 1875],
        "plate_frame": 63,
        "speed_kmh": 82.6,
        "flight_time_ms": 317.0,
        "view_name": "Behind Pitcher",
        "perspective": "behind_pitcher",
    },
    "a2": {
        "title": "a2 - Behind Pitcher Cutter 75.3 KM/H (2160x3840)",
        "video_path": "outputs/predict/a2_overlay.mp4",
        "raw_path": "dataset/raw/match_behind_pitcher/video/a2.MP4",
        "output_path": "outputs/predict/a2_overlay_speed.mp4",
        "default_box": [1037, 1858, 1123, 1984],
        "crossing_pt": [1010, 1780],
        "plate_frame": 65,
        "speed_kmh": 75.3,
        "flight_time_ms": 367.0,
        "view_name": "Behind Pitcher",
        "perspective": "behind_pitcher",
    },
    "a3": {
        "title": "a3 - Behind Pitcher Cutter 73.1 KM/H (2160x3840)",
        "video_path": "outputs/predict/a3_overlay.mp4",
        "raw_path": "dataset/raw/match_behind_pitcher/video/a3.MP4",
        "output_path": "outputs/predict/a3_overlay_speed.mp4",
        "default_box": [1037, 1858, 1123, 1984],
        "crossing_pt": [1080, 1920],
        "plate_frame": 73,
        "speed_kmh": 73.1,
        "flight_time_ms": 450.0,
        "view_name": "Behind Pitcher",
        "perspective": "behind_pitcher",
    },
}

# Rendering status tracker
RENDER_STATUS = {}


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/config", methods=["GET"])
def get_config():
    """Return all current strike zone configs and video metadata."""
    saved_cfgs = load_strike_zone_configs()
    response = {}
    for key, meta in VIDEO_METADATA.items():
        saved = saved_cfgs.get(key, {})
        box = saved.get("box", meta["default_box"])
        crossing = saved.get("crossing_pt", meta["crossing_pt"])
        perspective = saved.get("perspective", meta["perspective"])
        call, desc, is_strike = classify_pitch(box, crossing, perspective)
        response[key] = {
            "key": key,
            "title": meta["title"],
            "box": box,
            "crossing_pt": crossing,
            "plate_frame": meta["plate_frame"],
            "speed_kmh": meta["speed_kmh"],
            "flight_time_ms": meta["flight_time_ms"],
            "view_name": meta["view_name"],
            "call": call,
            "zone_desc": desc,
            "is_strike": is_strike,
            "output_exists": Path(meta["output_path"]).exists(),
        }
    return jsonify(response)


@app.route("/api/frame/<video_key>")
def get_frame(video_key: str):
    """Serve the arrival frame image for the specified video."""
    if video_key not in VIDEO_METADATA:
        return "Unknown video key", 404

    meta = VIDEO_METADATA[video_key]
    vpath = Path(meta["video_path"])
    if not vpath.exists():
        vpath = Path(meta["raw_path"])

    cap = cv2.VideoCapture(str(vpath))
    cap.set(cv2.CAP_PROP_POS_FRAMES, meta["plate_frame"])
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return "Could not read frame", 500

    # Encode as JPEG
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return send_file(io.BytesIO(buf), mimetype="image/jpeg")


@app.route("/api/classify", methods=["POST"])
def api_classify():
    """Dynamically classify strike/ball based on client coordinates."""
    data = request.json or {}
    box = data.get("box")
    crossing_pt = data.get("crossing_pt")
    perspective = data.get("perspective", "behind_pitcher")
    if not box or not crossing_pt:
        return jsonify({"error": "Missing box or crossing_pt"}), 400

    call, desc, is_strike = classify_pitch(box, crossing_pt, perspective)
    return jsonify({
        "call": call,
        "zone_desc": desc,
        "is_strike": is_strike,
    })


@app.route("/api/save", methods=["POST"])
def api_save():
    """Save updated coordinates to configs/strike_zones.json."""
    data = request.json or {}
    video_key = data.get("video")
    box = data.get("box")
    if not video_key or not box or len(box) != 4:
        return jsonify({"error": "Invalid payload"}), 400

    all_cfgs = load_strike_zone_configs()
    if video_key in all_cfgs:
        all_cfgs[video_key]["box"] = [int(v) for v in box]
    else:
        all_cfgs[video_key] = {"box": [int(v) for v in box]}
    save_strike_zone_configs(all_cfgs)

    return jsonify({"status": "saved", "video": video_key, "box": box})


@app.route("/api/render", methods=["POST"])
def api_render():
    """Trigger video re-rendering in a background thread."""
    data = request.json or {}
    video_key = data.get("video")
    custom_box = data.get("box")
    if not video_key:
        return jsonify({"error": "Missing video key"}), 400

    all_cfgs = load_strike_zone_configs()
    cfg = all_cfgs.get(video_key, VIDEO_METADATA.get(video_key, {}))
    cfg["key"] = video_key
    if custom_box:
        cfg["box"] = [int(v) for v in custom_box]
        all_cfgs[video_key] = cfg
        save_strike_zone_configs(all_cfgs)

    def run_render():
        RENDER_STATUS[video_key] = "rendering"
        try:
            render_video_with_strike_zone(cfg, custom_box=cfg["box"])
            RENDER_STATUS[video_key] = "completed"
        except Exception as err:
            print(f"Error rendering {video_key}: {err}")
            RENDER_STATUS[video_key] = f"error: {err}"

    thread = threading.Thread(target=run_render, daemon=True)
    thread.start()

    return jsonify({"status": "started", "video": video_key})


@app.route("/api/status/<video_key>", methods=["GET"])
def api_status(video_key: str):
    """Check status of background render."""
    return jsonify({"status": RENDER_STATUS.get(video_key, "idle")})


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MLB Statcast | Interactive Strike Zone Editor</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-dark: #0a0d14;
      --panel-bg: rgba(18, 24, 38, 0.85);
      --panel-border: rgba(65, 80, 110, 0.4);
      --accent-cyan: #00e5ff;
      --accent-green: #32e078;
      --accent-red: #ff3366;
      --accent-orange: #ff9900;
      --text-main: #f0f4fc;
      --text-muted: #8e9bb2;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      user-select: none;
    }

    body {
      background-color: var(--bg-dark);
      color: var(--text-main);
      font-family: 'Inter', sans-serif;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      overflow-x: hidden;
    }

    /* Top Navbar */
    header {
      background: rgba(12, 16, 26, 0.95);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--panel-border);
      padding: 14px 28px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      position: sticky;
      top: 0;
      z-index: 100;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .brand-badge {
      background: linear-gradient(135deg, #00e5ff, #0077ff);
      color: #000;
      font-family: 'Outfit', sans-serif;
      font-weight: 800;
      font-size: 13px;
      padding: 4px 8px;
      border-radius: 4px;
      letter-spacing: 1px;
    }

    .brand-title {
      font-family: 'Outfit', sans-serif;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: 0.5px;
    }

    /* Tabs */
    .tabs {
      display: flex;
      gap: 8px;
      background: rgba(24, 32, 50, 0.7);
      padding: 4px;
      border-radius: 8px;
      border: 1px solid var(--panel-border);
    }

    .tab-btn {
      background: transparent;
      border: none;
      color: var(--text-muted);
      padding: 8px 16px;
      border-radius: 6px;
      font-family: 'Outfit', sans-serif;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      transition: all 0.2s ease;
    }

    .tab-btn.active {
      background: var(--accent-cyan);
      color: #0a0d14;
      box-shadow: 0 0 14px rgba(0, 229, 255, 0.4);
    }

    /* Main Workspace */
    main {
      display: grid;
      grid-template-columns: 1fr 380px;
      flex: 1;
      height: calc(100vh - 65px);
    }

    /* Canvas Stage */
    .stage-container {
      position: relative;
      background: #000;
      display: flex;
      justify-content: center;
      align-items: center;
      overflow: hidden;
      padding: 20px;
    }

    .canvas-wrapper {
      position: relative;
      box-shadow: 0 12px 40px rgba(0,0,0,0.8);
      border-radius: 8px;
      overflow: hidden;
      border: 1px solid rgba(255,255,255,0.1);
      cursor: default;
    }

    #bgCanvas {
      display: block;
      max-height: 84vh;
      max-width: 100%;
      object-fit: contain;
    }

    #overlayCanvas {
      position: absolute;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      pointer-events: all;
    }

    /* Floating Statcast Badge on Canvas */
    .live-hud-pill {
      position: absolute;
      top: 20px;
      right: 20px;
      background: rgba(14, 20, 32, 0.88);
      backdrop-filter: blur(10px);
      border: 1px solid var(--panel-border);
      border-left: 5px solid var(--accent-green);
      border-radius: 8px;
      padding: 12px 18px;
      min-width: 220px;
      box-shadow: 0 8px 24px rgba(0,0,0,0.5);
      pointer-events: none;
      transition: border-left-color 0.2s ease;
    }

    .live-hud-pill.ball {
      border-left-color: var(--accent-cyan);
    }

    .hud-title {
      font-size: 11px;
      color: var(--text-muted);
      letter-spacing: 1px;
      text-transform: uppercase;
      font-weight: 600;
      margin-bottom: 4px;
    }

    .hud-decision {
      font-family: 'Outfit', sans-serif;
      font-size: 22px;
      font-weight: 800;
      color: var(--accent-green);
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .live-hud-pill.ball .hud-decision {
      color: var(--accent-cyan);
    }

    .hud-sub {
      font-size: 13px;
      color: #cbd5e1;
      font-weight: 500;
      margin-top: 2px;
    }

    /* Right Sidebar Controls */
    .sidebar {
      background: var(--panel-bg);
      backdrop-filter: blur(14px);
      border-left: 1px solid var(--panel-border);
      display: flex;
      flex-direction: column;
      overflow-y: auto;
      padding: 24px;
      gap: 20px;
    }

    .card {
      background: rgba(24, 32, 50, 0.6);
      border: 1px solid rgba(80, 100, 140, 0.3);
      border-radius: 10px;
      padding: 18px;
    }

    .card-title {
      font-family: 'Outfit', sans-serif;
      font-size: 15px;
      font-weight: 700;
      letter-spacing: 0.5px;
      color: var(--text-main);
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 14px;
      text-transform: uppercase;
    }

    .card-title svg {
      width: 18px;
      height: 18px;
      color: var(--accent-cyan);
    }

    /* Coordinates Grid */
    .coord-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }

    .coord-group {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .coord-group label {
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }

    .coord-input {
      background: rgba(10, 15, 25, 0.8);
      border: 1px solid rgba(70, 90, 125, 0.5);
      border-radius: 6px;
      color: #fff;
      font-family: 'Outfit', monospace;
      font-size: 16px;
      font-weight: 600;
      padding: 8px 12px;
      outline: none;
      transition: all 0.2s ease;
      width: 100%;
    }

    .coord-input:focus {
      border-color: var(--accent-cyan);
      box-shadow: 0 0 10px rgba(0, 229, 255, 0.3);
    }

    /* Nudge Pad */
    .nudge-container {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 6px;
      margin-top: 14px;
    }

    .nudge-row {
      display: flex;
      gap: 6px;
    }

    .nudge-btn {
      background: rgba(35, 45, 68, 0.8);
      border: 1px solid rgba(80, 100, 140, 0.4);
      color: #fff;
      width: 38px;
      height: 38px;
      border-radius: 6px;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 16px;
      transition: all 0.15s;
    }

    .nudge-btn:hover {
      background: var(--accent-cyan);
      color: #000;
      border-color: var(--accent-cyan);
    }

    /* Action Buttons */
    .btn-group {
      display: flex;
      flex-direction: column;
      gap: 10px;
      margin-top: auto;
    }

    .btn {
      padding: 13px 20px;
      border-radius: 8px;
      font-family: 'Outfit', sans-serif;
      font-weight: 700;
      font-size: 15px;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 10px;
      border: none;
      transition: all 0.2s ease;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }

    .btn-primary {
      background: linear-gradient(135deg, #00e5ff, #0077ff);
      color: #050b14;
      box-shadow: 0 4px 18px rgba(0, 150, 255, 0.35);
    }

    .btn-primary:hover {
      transform: translateY(-2px);
      box-shadow: 0 6px 24px rgba(0, 229, 255, 0.5);
    }

    .btn-secondary {
      background: rgba(35, 45, 70, 0.8);
      border: 1px solid rgba(80, 100, 140, 0.5);
      color: #f0f4fc;
    }

    .btn-secondary:hover {
      background: rgba(50, 65, 95, 0.9);
      border-color: rgba(120, 145, 190, 0.6);
    }

    .tip-box {
      font-size: 12px;
      color: var(--text-muted);
      line-height: 1.5;
      background: rgba(0,0,0,0.3);
      padding: 12px;
      border-radius: 6px;
      border-left: 3px solid var(--accent-cyan);
    }

    /* Status toast */
    .toast {
      position: fixed;
      bottom: 24px;
      left: 50%;
      transform: translateX(-50%) translateY(100px);
      background: rgba(14, 20, 32, 0.95);
      border: 1px solid var(--accent-cyan);
      color: #fff;
      padding: 12px 24px;
      border-radius: 30px;
      font-weight: 600;
      font-size: 14px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.8);
      transition: transform 0.3s ease;
      z-index: 1000;
      pointer-events: none;
    }

    .toast.show {
      transform: translateX(-50%) translateY(0);
    }
  </style>
</head>
<body>

  <header>
    <div class="brand">
      <div class="brand-badge">K-ZONE</div>
      <div class="brand-title">Interactive Strike Zone Studio</div>
    </div>

    <div class="tabs">
      <button class="tab-btn active" data-video="b1" onclick="switchVideo('b1')">b1 (Behind Batter)</button>
      <button class="tab-btn" data-video="b7" onclick="switchVideo('b7')">b7 (Yellow Ball)</button>
      <button class="tab-btn" data-video="p" onclick="switchVideo('p')">p (4K Behind Pitcher)</button>
    </div>
  </header>

  <main>
    <!-- Stage / Canvas Area -->
    <div class="stage-container">
      <div class="canvas-wrapper" id="canvasWrapper">
        <canvas id="bgCanvas"></canvas>
        <canvas id="overlayCanvas"></canvas>

        <!-- Floating Live Statcast Decision Badge -->
        <div class="live-hud-pill" id="liveHudPill">
          <div class="hud-title" id="hudViewTitle">STATCAST | BEHIND BATTER</div>
          <div class="hud-decision" id="hudDecision">STRIKE</div>
          <div class="hud-sub" id="hudSub">Zone 5 (Heart/Center) &bull; 79.5 KM/H</div>
        </div>
      </div>
    </div>

    <!-- Controls Sidebar -->
    <div class="sidebar">

      <div class="card">
        <div class="card-title">
          <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 15l-2 5L9 9l11 4-5 2zm0 0l5 5M7.188 2.239l.777 2.897M5.136 7.965l-2.898-.777M13.95 4.05l-2.122 2.122m-5.657 5.656l-2.12 2.122"/></svg>
          Cursor & Move Controls
        </div>
        <div class="tip-box">
          &bull; <strong>Click & Drag</strong> inside the Strike Zone with your mouse cursor to move it freely.<br>
          &bull; <strong>Drag Handles</strong> (corners & edges) to resize width and height.<br>
          &bull; <strong>Or Type</strong> exact pixel coordinates below.
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z"/></svg>
          Coordinates (Pixels)
        </div>

        <div class="coord-grid">
          <div class="coord-group">
            <label>X1 (Left)</label>
            <input type="number" id="inpX1" class="coord-input" onchange="onManualInputChange()" />
          </div>
          <div class="coord-group">
            <label>Y1 (Top)</label>
            <input type="number" id="inpY1" class="coord-input" onchange="onManualInputChange()" />
          </div>
          <div class="coord-group">
            <label>X2 (Right)</label>
            <input type="number" id="inpX2" class="coord-input" onchange="onManualInputChange()" />
          </div>
          <div class="coord-group">
            <label>Y2 (Bottom)</label>
            <input type="number" id="inpY2" class="coord-input" onchange="onManualInputChange()" />
          </div>
          <div class="coord-group">
            <label>Width</label>
            <input type="number" id="inpW" class="coord-input" onchange="onSizeChange()" />
          </div>
          <div class="coord-group">
            <label>Height</label>
            <input type="number" id="inpH" class="coord-input" onchange="onSizeChange()" />
          </div>
        </div>

        <!-- Nudge Arrows -->
        <div class="nudge-container">
          <button class="nudge-btn" onclick="nudge(0, -5)" title="Nudge Up">&uarr;</button>
          <div class="nudge-row">
            <button class="nudge-btn" onclick="nudge(-5, 0)" title="Nudge Left">&larr;</button>
            <button class="nudge-btn" onclick="nudge(0, 5)" title="Nudge Down">&darr;</button>
            <button class="nudge-btn" onclick="nudge(5, 0)" title="Nudge Right">&rarr;</button>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"/></svg>
          Pitch Telemetry
        </div>
        <div style="display:flex; justify-content:space-between; font-size:13px; margin-bottom:6px;">
          <span style="color:var(--text-muted);">Crossing Point:</span>
          <strong id="dispCrossing">(---, ---)</strong>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:13px; margin-bottom:6px;">
          <span style="color:var(--text-muted);">Calibrated Speed:</span>
          <strong id="dispSpeed" style="color:var(--accent-cyan);">-- KM/H</strong>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:13px;">
          <span style="color:var(--text-muted);">Flight Duration:</span>
          <strong id="dispFlight">-- ms</strong>
        </div>
      </div>

      <div class="btn-group">
        <button class="btn btn-secondary" onclick="resetToDefault()">Reset Defaults</button>
        <button class="btn btn-primary" id="btnRender" onclick="saveAndRenderVideo()">
          <svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z"/><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
          Save & Render Video
        </button>
      </div>

    </div>
  </main>

  <div class="toast" id="toastMsg">Coordinates saved successfully!</div>

  <script>
    let currentVideo = "b1";
    let allConfigs = {};
    let activeBox = [0, 0, 0, 0]; // [x1, y1, x2, y2] in native video pixels
    let crossingPt = [0, 0];
    let nativeWidth = 1920;
    let nativeHeight = 1080;
    let displayScale = 1.0;

    // Interaction State
    let isDraggingBox = false;
    let isResizing = false;
    let resizeHandle = null; // 'nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'
    let dragStartMouse = { x: 0, y: 0 };
    let dragStartBox = [0, 0, 0, 0];

    const bgCanvas = document.getElementById("bgCanvas");
    const overlayCanvas = document.getElementById("overlayCanvas");
    const ctxBg = bgCanvas.getContext("2d");
    const ctx = overlayCanvas.getContext("2d");

    // Load initial configs
    async function init() {
      const res = await fetch("/api/config");
      allConfigs = await res.json();
      switchVideo(currentVideo);
      setupCanvasEvents();
    }

    function switchVideo(key) {
      currentVideo = key;
      document.querySelectorAll(".tab-btn").forEach(btn => {
        btn.classList.toggle("active", btn.dataset.video === key);
      });

      const cfg = allConfigs[key];
      activeBox = [...cfg.box];
      crossingPt = [...cfg.crossing_pt];

      document.getElementById("hudViewTitle").innerText = `STATCAST | ${cfg.view_name.toUpperCase()}`;
      document.getElementById("dispCrossing").innerText = `(${crossingPt[0]}, ${crossingPt[1]})`;
      document.getElementById("dispSpeed").innerText = `${cfg.speed_kmh.toFixed(1)} KM/H`;
      document.getElementById("dispFlight").innerText = `${cfg.flight_time_ms.toFixed(0)} ms`;

      updateInputFields();

      // Load image frame
      const img = new Image();
      img.onload = () => {
        nativeWidth = img.naturalWidth;
        nativeHeight = img.naturalHeight;

        bgCanvas.width = nativeWidth;
        bgCanvas.height = nativeHeight;
        overlayCanvas.width = nativeWidth;
        overlayCanvas.height = nativeHeight;

        ctxBg.drawImage(img, 0, 0);
        redrawOverlay();
        evaluateCall();
      };
      img.src = `/api/frame/${key}?t=${Date.now()}`;
    }

    function updateInputFields() {
      document.getElementById("inpX1").value = Math.round(activeBox[0]);
      document.getElementById("inpY1").value = Math.round(activeBox[1]);
      document.getElementById("inpX2").value = Math.round(activeBox[2]);
      document.getElementById("inpY2").value = Math.round(activeBox[3]);
      document.getElementById("inpW").value = Math.round(activeBox[2] - activeBox[0]);
      document.getElementById("inpH").value = Math.round(activeBox[3] - activeBox[1]);
    }

    function onManualInputChange() {
      activeBox[0] = parseInt(document.getElementById("inpX1").value) || 0;
      activeBox[1] = parseInt(document.getElementById("inpY1").value) || 0;
      activeBox[2] = parseInt(document.getElementById("inpX2").value) || 0;
      activeBox[3] = parseInt(document.getElementById("inpY2").value) || 0;
      if (activeBox[2] <= activeBox[0]) activeBox[2] = activeBox[0] + 50;
      if (activeBox[3] <= activeBox[1]) activeBox[3] = activeBox[1] + 50;
      updateInputFields();
      redrawOverlay();
      evaluateCall();
    }

    function onSizeChange() {
      const w = parseInt(document.getElementById("inpW").value) || 50;
      const h = parseInt(document.getElementById("inpH").value) || 50;
      activeBox[2] = activeBox[0] + w;
      activeBox[3] = activeBox[1] + h;
      updateInputFields();
      redrawOverlay();
      evaluateCall();
    }

    function nudge(dx, dy) {
      activeBox[0] += dx;
      activeBox[1] += dy;
      activeBox[2] += dx;
      activeBox[3] += dy;
      updateInputFields();
      redrawOverlay();
      evaluateCall();
    }

    function resetToDefault() {
      if (currentVideo === "b1") activeBox = [295, 1020, 425, 1240];
      else if (currentVideo === "b7") activeBox = [925, 485, 985, 555];
      else if (currentVideo === "p") activeBox = [2380, 1040, 2600, 1370];
      updateInputFields();
      redrawOverlay();
      evaluateCall();
      showToast("Reset to default coordinates");
    }

    // Canvas drawing & rendering
    function redrawOverlay() {
      ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

      const [x1, y1, x2, y2] = activeBox;
      const bw = x2 - x1;
      const bh = y2 - y1;
      const scale = overlayCanvas.width / 1920.0;

      // 1. Semi-transparent glass fill
      ctx.fillStyle = "rgba(18, 28, 45, 0.25)";
      ctx.fillRect(x1, y1, bw, bh);

      // 3. 3x3 Grid inner dividing lines
      ctx.strokeStyle = "rgba(185, 200, 220, 0.75)";
      ctx.lineWidth = Math.max(1, 1.0 * scale);
      const dx = bw / 3.0;
      const dy = bh / 3.0;

      ctx.beginPath();
      // Verticals
      ctx.moveTo(x1 + dx, y1); ctx.lineTo(x1 + dx, y2);
      ctx.moveTo(x1 + 2 * dx, y1); ctx.lineTo(x1 + 2 * dx, y2);
      // Horizontals
      ctx.moveTo(x1, y1 + dy); ctx.lineTo(x2, y1 + dy);
      ctx.moveTo(x1, y1 + 2 * dy); ctx.lineTo(x2, y1 + 2 * dy);
      ctx.stroke();

      // 4. White outer boundary
      ctx.strokeStyle = "rgba(250, 252, 255, 0.95)";
      ctx.lineWidth = Math.max(1.5, 2.2 * scale);
      ctx.strokeRect(x1, y1, bw, bh);

      // 5. Electric Cyan Corner Brackets
      ctx.strokeStyle = "#00e5ff";
      ctx.lineWidth = Math.max(2, 3.2 * scale);
      const bLen = Math.min(bw, bh) * 0.16;

      ctx.beginPath();
      // Top-Left
      ctx.moveTo(x1, y1 + bLen); ctx.lineTo(x1, y1); ctx.lineTo(x1 + bLen, y1);
      // Top-Right
      ctx.moveTo(x2 - bLen, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + bLen);
      // Bottom-Left
      ctx.moveTo(x1, y2 - bLen); ctx.lineTo(x1, y2); ctx.lineTo(x1 + bLen, y2);
      // Bottom-Right
      ctx.moveTo(x2 - bLen, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - bLen);
      ctx.stroke();

      // 6. Draw 8 Resize Handles
      drawHandle(x1, y1); // nw
      drawHandle(x1 + bw / 2, y1); // n
      drawHandle(x2, y1); // ne
      drawHandle(x2, y1 + bh / 2); // e
      drawHandle(x2, y2); // se
      drawHandle(x1 + bw / 2, y2); // s
      drawHandle(x1, y2); // sw
      drawHandle(x1, y1 + bh / 2); // w

      // 7. Ball crossing point dot with glow
      const [px, py] = crossingPt;
      const radius = Math.max(6, 13 * scale);

      // Evaluate strike
      const isInside = (x1 <= px && px <= x2 && y1 <= py && py <= y2);
      const glowColor = isInside ? "rgba(50, 240, 120, 0.45)" : "rgba(0, 229, 255, 0.45)";
      const mainColor = isInside ? "#32e078" : "#00e5ff";

      // Outer glow
      ctx.fillStyle = glowColor;
      ctx.beginPath();
      ctx.arc(px, py, radius * 1.9, 0, Math.PI * 2);
      ctx.fill();

      // Core
      ctx.fillStyle = mainColor;
      ctx.beginPath();
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = Math.max(1, 1.8 * scale);
      ctx.stroke();

      // Center white dot
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(px, py, radius * 0.35, 0, Math.PI * 2);
      ctx.fill();
    }

    function drawHandle(hx, hy) {
      const scale = overlayCanvas.width / 1920.0;
      const size = Math.max(6, 9 * scale);
      ctx.fillStyle = "#00e5ff";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = Math.max(1, 1.5 * scale);
      ctx.fillRect(hx - size / 2, hy - size / 2, size, size);
      ctx.strokeRect(hx - size / 2, hy - size / 2, size, size);
    }

    // Dynamic Strike / Ball Evaluation
    function evaluateCall() {
      const [x1, y1, x2, y2] = activeBox;
      const [cx, cy] = crossingPt;
      const bw = x2 - x1;
      const bh = y2 - y1;

      const pill = document.getElementById("liveHudPill");
      const decElem = document.getElementById("hudDecision");
      const subElem = document.getElementById("hudSub");
      const cfg = allConfigs[currentVideo];

      if (x1 <= cx && cx <= x2 && y1 <= cy && cy <= y2) {
        // Strike
        const col = Math.min(2, Math.max(0, Math.floor((cx - x1) / (bw / 3.0))));
        const row = Math.min(2, Math.max(0, Math.floor((cy - y1) / (bh / 3.0))));
        const zoneNum = row * 3 + col + 1;

        pill.classList.remove("ball");
        decElem.innerText = "STRIKE";
        subElem.innerText = `Zone ${zoneNum} \u2022 ${cfg.speed_kmh.toFixed(1)} KM/H`;
      } else {
        // Ball
        let desc = [];
        if (cy < y1) desc.push("High");
        else if (cy > y2) desc.push("Low");

        if (cx < x1) desc.push(cfg.perspective === "behind_pitcher" ? "Outside" : "Inside");
        else if (cx > x2) desc.push(cfg.perspective === "behind_pitcher" ? "Inside" : "Outside");

        const callDesc = desc.join(" ") || "Outside";
        pill.classList.add("ball");
        decElem.innerText = "BALL";
        subElem.innerText = `${callDesc} \u2022 ${cfg.speed_kmh.toFixed(1)} KM/H`;
      }
    }

    // Mouse & Cursor Interaction
    function setupCanvasEvents() {
      function getCanvasPos(e) {
        const rect = overlayCanvas.getBoundingClientRect();
        const clientX = e.clientX || (e.touches && e.touches[0].clientX);
        const clientY = e.clientY || (e.touches && e.touches[0].clientY);
        const scaleX = overlayCanvas.width / rect.width;
        const scaleY = overlayCanvas.height / rect.height;
        return {
          x: (clientX - rect.left) * scaleX,
          y: (clientY - rect.top) * scaleY
        };
      }

      function detectHit(pos) {
        const [x1, y1, x2, y2] = activeBox;
        const bw = x2 - x1;
        const bh = y2 - y1;
        const scale = overlayCanvas.width / 1920.0;
        const threshold = Math.max(14, 20 * scale);

        // Check 8 handles
        const handles = [
          { name: 'nw', x: x1, y: y1, cursor: 'nwse-resize' },
          { name: 'n',  x: x1 + bw/2, y: y1, cursor: 'ns-resize' },
          { name: 'ne', x: x2, y: y1, cursor: 'nesw-resize' },
          { name: 'e',  x: x2, y: y1 + bh/2, cursor: 'ew-resize' },
          { name: 'se', x: x2, y: y2, cursor: 'nwse-resize' },
          { name: 's',  x: x1 + bw/2, y: y2, cursor: 'ns-resize' },
          { name: 'sw', x: x1, y: y2, cursor: 'nesw-resize' },
          { name: 'w',  x: x1, y: y1 + bh/2, cursor: 'ew-resize' },
        ];

        for (const h of handles) {
          if (Math.hypot(pos.x - h.x, pos.y - h.y) <= threshold) {
            return { type: 'handle', handle: h.name, cursor: h.cursor };
          }
        }

        // Inside box body -> move cursor
        if (pos.x >= x1 && pos.x <= x2 && pos.y >= y1 && pos.y <= y2) {
          return { type: 'body', cursor: 'move' };
        }

        return { type: 'none', cursor: 'default' };
      }

      overlayCanvas.addEventListener("mousemove", (e) => {
        const pos = getCanvasPos(e);

        if (isDraggingBox) {
          const dx = pos.x - dragStartMouse.x;
          const dy = pos.y - dragStartMouse.y;
          activeBox[0] = Math.round(dragStartBox[0] + dx);
          activeBox[1] = Math.round(dragStartBox[1] + dy);
          activeBox[2] = Math.round(dragStartBox[2] + dx);
          activeBox[3] = Math.round(dragStartBox[3] + dy);
          updateInputFields();
          redrawOverlay();
          evaluateCall();
          return;
        }

        if (isResizing) {
          const dx = pos.x - dragStartMouse.x;
          const dy = pos.y - dragStartMouse.y;
          let [x1, y1, x2, y2] = [...dragStartBox];

          if (resizeHandle.includes('w')) x1 += dx;
          if (resizeHandle.includes('e')) x2 += dx;
          if (resizeHandle.includes('n')) y1 += dy;
          if (resizeHandle.includes('s')) y2 += dy;

          if (x2 - x1 >= 40) { activeBox[0] = Math.round(x1); activeBox[2] = Math.round(x2); }
          if (y2 - y1 >= 40) { activeBox[1] = Math.round(y1); activeBox[3] = Math.round(y2); }

          updateInputFields();
          redrawOverlay();
          evaluateCall();
          return;
        }

        // Hover cursor styling
        const hit = detectHit(pos);
        overlayCanvas.style.cursor = hit.cursor;
      });

      overlayCanvas.addEventListener("mousedown", (e) => {
        const pos = getCanvasPos(e);
        const hit = detectHit(pos);

        if (hit.type === 'handle') {
          isResizing = true;
          resizeHandle = hit.handle;
          dragStartMouse = pos;
          dragStartBox = [...activeBox];
        } else if (hit.type === 'body') {
          isDraggingBox = true;
          dragStartMouse = pos;
          dragStartBox = [...activeBox];
          overlayCanvas.style.cursor = 'grabbing';
        }
      });

      window.addEventListener("mouseup", () => {
        isDraggingBox = false;
        isResizing = false;
        resizeHandle = null;
      });
    }

    async function saveAndRenderVideo() {
      const btn = document.getElementById("btnRender");
      btn.innerText = "Rendering Video...";
      btn.disabled = true;

      // 1. Save coords
      await fetch("/api/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ video: currentVideo, box: activeBox })
      });

      // 2. Trigger render
      await fetch("/api/render", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ video: currentVideo, box: activeBox })
      });

      showToast(`Rendering ${currentVideo}_overlay_speed.mp4 with new coordinates...`);

      // Poll status
      const poll = setInterval(async () => {
        const res = await fetch(`/api/status/${currentVideo}`);
        const data = await res.json();
        if (data.status === "completed") {
          clearInterval(poll);
          btn.innerHTML = `<svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"/></svg> Render Complete!`;
          showToast(`Successfully re-rendered ${currentVideo}_overlay_speed.mp4!`);
          setTimeout(() => {
            btn.innerHTML = `<svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z"/><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg> Save & Render Video`;
            btn.disabled = false;
          }, 3000);
        } else if (data.status.startsWith("error")) {
          clearInterval(poll);
          alert(`Rendering failed: ${data.status}`);
          btn.disabled = false;
        }
      }, 1500);
    }

    function showToast(msg) {
      const t = document.getElementById("toastMsg");
      t.innerText = msg;
      t.classList.add("show");
      setTimeout(() => t.classList.remove("show"), 3200);
    }

    window.onload = init;
  </script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Interactive Strike Zone Studio")
    parser.add_argument("--port", type=int, default=8050, help="Port to run web app (default: 8050)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address (default: 0.0.0.0)")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("      MLB STATCAST INTERACTIVE STRIKE ZONE STUDIO")
    print("=" * 60)
    print(f" -> Local Web App URL: http://localhost:{args.port}")
    print(" -> Features:")
    print("    1. Drag and drop Strike Zone anywhere with your mouse cursor")
    print("    2. Resize using 8 draggable handles")
    print("    3. Type manual coordinates into X1, Y1, X2, Y2 input boxes")
    print("    4. Real-time dynamic STRIKE vs BALL recalculation")
    print("    5. One-click video re-rendering directly to outputs/predict/")
    print("=" * 60 + "\n")

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
