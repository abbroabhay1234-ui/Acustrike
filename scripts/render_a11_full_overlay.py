"""Process a11.MOV: render full ball trajectory, ball speed, 3x3 strike zone, and pitch decision."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pandas as pd
import scipy.interpolate as interp

from scripts.render_strikezone_overlays import (
    draw_strike_zone,
    add_statcast_hud_with_call,
    classify_pitch,
)

A11_SPEC = {
    "key": "a11",
    "title": "a11 - Behind Pitcher Fastball",
    "video_path": Path("dataset/raw/match_behind_pitcher/video/a11.MOV"),
    "csv_path": Path("dataset/raw/match_behind_pitcher/csv/a11_ball.csv"),
    "output_overlay": Path("outputs/predict/a11_overlay.mp4"),
    "output_speed": Path("outputs/predict/a11_overlay_speed.mp4"),
    "release_frame": 239,
    "plate_frame": 354,
    "box": [375, 930, 445, 1025],
    "crossing_pt": [411, 987],
    "speed_kmh": 69.2,
    "flight_time_ms": 959.0,
    "view_name": "Behind Pitcher",
    "pitch_type": "Fastball",
}


def load_trajectory(csv_path: Path, rel_f: int, plate_f: int) -> dict[int, tuple[int, int]]:
    df = pd.read_csv(csv_path)
    vis = df[(df["Visibility"] == 1) & (df["Frame"].between(rel_f, plate_f))].copy()
    coords = {}
    for _, r in vis.iterrows():
        coords[int(r["Frame"])] = (int(r["X"]), int(r["Y"]))
    return coords


def render_a11(include_zone_and_hud: bool = True) -> Path:
    spec = A11_SPEC
    vpath = spec["video_path"]
    csv_path = spec["csv_path"]
    out_path = spec["output_speed"] if include_zone_and_hud else spec["output_overlay"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    coords = load_trajectory(csv_path, spec["release_frame"], spec["plate_frame"])

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {vpath}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 119.95
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    rel_f = spec["release_frame"]
    plate_f = spec["plate_frame"]
    box = spec["box"]
    crossing_pt = spec["crossing_pt"]

    pitch_call, zone_desc, is_strike = classify_pitch(box, crossing_pt, "behind_pitcher")

    print(f"\nRendering {out_path.name}...")
    print(f"  Dimensions: {w}x{h} @ {fps:.2f} FPS ({total_frames} frames)")
    print(f"  Flight: Frame {rel_f} -> {plate_f} ({plate_f - rel_f} frames, {spec['flight_time_ms']:.1f} ms)")
    print(f"  Speed: {spec['speed_kmh']:.1f} KM/H")
    if include_zone_and_hud:
        print(f"  Strike Zone: {box} | Impact: {crossing_pt} -> {pitch_call} ({zone_desc})")

    scale = (w / 1920.0) * (1.65 if h > w else 1.0)

    f_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Draw trajectory ribbon and glowing ball
        if f_idx >= rel_f:
            max_f = min(f_idx, plate_f)
            visible_pts = [coords[f] for f in range(rel_f, max_f + 1) if f in coords]

            if len(visible_pts) >= 2:
                pts_arr = np.array(visible_pts, dtype=np.int32)
                # Outer glow ribbon
                cv2.polylines(frame, [pts_arr], False, (0, 180, 255), max(3, int(8 * scale)), cv2.LINE_AA)
                # Inner sharp core
                cv2.polylines(frame, [pts_arr], False, (0, 240, 255), max(1, int(3 * scale)), cv2.LINE_AA)

            # Draw current/final ball marker
            current_ball_pt = coords.get(max_f)
            if current_ball_pt is not None:
                bx, by = current_ball_pt
                overlay_glow = frame.copy()
                cv2.circle(overlay_glow, (bx, by), int(14 * scale), (0, 200, 255), -1, cv2.LINE_AA)
                cv2.addWeighted(overlay_glow, 0.45, frame, 0.55, 0, frame)
                cv2.circle(frame, (bx, by), max(3, int(6 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), max(3, int(6 * scale)), (0, 220, 255), max(1, int(1.5 * scale)), cv2.LINE_AA)

        # 2. Draw Strike Zone + HUD if requested
        if include_zone_and_hud:
            show_impact = f_idx >= plate_f
            frame = draw_strike_zone(
                frame=frame,
                box=box,
                crossing_pt=crossing_pt,
                is_strike=is_strike,
                show_impact=show_impact,
            )
            frame = add_statcast_hud_with_call(
                frame=frame,
                frame_idx=f_idx,
                release_frame=rel_f,
                plate_frame=plate_f,
                speed_kmh=spec["speed_kmh"],
                flight_time_ms=spec["flight_time_ms"],
                view_name=spec["view_name"],
                pitch_call=pitch_call,
                zone_desc=zone_desc,
            )

        writer.write(frame)
        f_idx += 1

    cap.release()
    writer.release()
    print(f"  Finished -> {out_path} ({f_idx} frames written)")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Render a11 video with trajectory, speed, and strike zone")
    parser.add_argument("--mode", choices=["all", "speed", "overlay"], default="all")
    args = parser.parse_args()

    if args.mode in ("all", "overlay"):
        render_a11(include_zone_and_hud=False)
    if args.mode in ("all", "speed"):
        render_a11(include_zone_and_hud=True)


if __name__ == "__main__":
    main()
