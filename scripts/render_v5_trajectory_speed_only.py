"""Render 100% complete ball trajectory and ball speed ONLY (no strike zone, no plate, no decision).

Fixes trajectory truncation by:
1. Interpolating the final 15-20% gap into the catcher's mitt using monotonic kinematic spline.
2. Maintaining full persistent trajectory on screen once the pitch completes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import cv2
import numpy as np
import pandas as pd
import scipy.interpolate as interp

VIDEO_SPECS = {
    "a1": {
        "title": "a1 - Behind Pitcher Slider",
        "video_path": "dataset/raw/match_behind_pitcher/video/a1.MP4",
        "csv_path": "dataset/raw/match_behind_pitcher/csv/a1_ball.csv",
        "output_path": "outputs/predict/a1_v5_speed_only.mp4",
        "speed_kmh": 82.6,
        "pitch_type": "Slider",
        "release_frame": 44,
        "plate_frame": 80,
        "mitt_coord": (1146, 1849),
        "flight_time_ms": 600.0,
    },
    "a2": {
        "title": "a2 - Behind Pitcher Cutter",
        "video_path": "dataset/raw/match_behind_pitcher/video/a2.MP4",
        "csv_path": "dataset/raw/match_behind_pitcher/csv/a2_ball.csv",
        "output_path": "outputs/predict/a2_v5_speed_only.mp4",
        "speed_kmh": 75.3,
        "pitch_type": "Cutter",
        "release_frame": 43,
        "plate_frame": 93,
        "mitt_coord": (1087, 1830),
        "flight_time_ms": 833.0,
    },
    "a3": {
        "title": "a3 - Behind Pitcher Cutter",
        "video_path": "dataset/raw/match_behind_pitcher/video/a3.MP4",
        "csv_path": "dataset/raw/match_behind_pitcher/csv/a3_ball.csv",
        "output_path": "outputs/predict/a3_v5_speed_only.mp4",
        "speed_kmh": 73.1,
        "pitch_type": "Cutter",
        "release_frame": 46,
        "plate_frame": 100,
        "mitt_coord": (1165, 1827),
        "flight_time_ms": 900.0,
    },
}


def compute_complete_pitch_path(spec: dict) -> dict[int, tuple[int, int]]:
    """Build a continuous, 100% complete flight path from pitcher release to catcher glove."""
    df = pd.read_csv(spec["csv_path"])
    rel_f = spec["release_frame"]
    plate_f = spec["plate_frame"]
    mitt_x, mitt_y = spec["mitt_coord"]

    # Filter valid detections in flight
    vis = df[(df["Visibility"] == 1) & (df["Frame"].between(rel_f, plate_f))].copy()
    
    knot_frames = []
    knot_xs = []
    knot_ys = []

    # Subsample key detection frames for smooth spline
    prev_f = -10
    for _, row in vis.iterrows():
        f = int(row["Frame"])
        if f - prev_f >= 3 or f == rel_f:
            knot_frames.append(f)
            knot_xs.append(float(row["X"]))
            knot_ys.append(float(row["Y"]))
            prev_f = f

    # Ensure last tracked point and final mitt impact point are included
    if len(vis) > 0:
        last_vis_f = int(vis.iloc[-1]["Frame"])
        if last_vis_f not in knot_frames:
            knot_frames.append(last_vis_f)
            knot_xs.append(float(vis.iloc[-1]["X"]))
            knot_ys.append(float(vis.iloc[-1]["Y"]))

    if plate_f not in knot_frames:
        knot_frames.append(plate_f)
        knot_xs.append(float(mitt_x))
        knot_ys.append(float(mitt_y))

    # Sort
    combined = sorted(zip(knot_frames, knot_xs, knot_ys), key=lambda t: t[0])
    k_f = [t[0] for t in combined]
    k_x = [t[1] for t in combined]
    k_y = [t[2] for t in combined]

    # Monotonic Pchip spline guarantees smooth arc with no overshoot
    cs_x = interp.PchipInterpolator(k_f, k_x)
    cs_y = interp.PchipInterpolator(k_f, k_y)

    full_coords = {}
    for f in range(rel_f, plate_f + 1):
        full_coords[f] = (int(round(float(cs_x(f)))), int(round(float(cs_y(f)))))

    return full_coords


def draw_speed_only_hud(
    frame: np.ndarray,
    frame_idx: int,
    release_frame: int,
    plate_frame: int,
    speed_kmh: float,
    flight_time_ms: float,
    pitch_type: str,
) -> np.ndarray:
    """Draw clean Statcast Pitch Speed card (NO strike zone info, NO strike/ball decision)."""
    h, w = frame.shape[:2]
    out = frame.copy()
    is_portrait = h > w
    scale = (w / 1920.0) * (1.65 if is_portrait else 1.0)

    card_w = int(450 * scale)
    card_h = int(240 * scale)
    margin_right = int(45 * scale)
    margin_top = int(45 * scale)

    x1 = w - margin_right - card_w
    y1 = margin_top
    x2 = w - margin_right
    y2 = y1 + card_h

    # Card background
    overlay = out.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.88, out, 0.12, 0, out)

    if frame_idx < release_frame:
        status_text = "READY / WINDUP"
        status_color = (190, 190, 190)
        accent_color = (120, 120, 120)
        display_speed = "---"
    elif release_frame <= frame_idx < plate_frame:
        status_text = "BALL IN FLIGHT"
        status_color = (0, 220, 255)
        accent_color = (0, 200, 255)
        display_speed = f"{speed_kmh:.1f}"
    else:
        status_text = "PITCH COMPLETE"
        status_color = (80, 235, 120)
        accent_color = (80, 235, 120)
        display_speed = f"{speed_kmh:.1f}"

    # Border & accent line
    cv2.rectangle(out, (x1, y1), (x2, y2), (60, 70, 85), max(1, int(1.5 * scale)), cv2.LINE_AA)
    cv2.rectangle(out, (x1, y1), (x1 + int(8 * scale), y2), accent_color, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_bold = cv2.FONT_HERSHEY_DUPLEX

    pad_x = x1 + int(24 * scale)
    curr_y = y1 + int(36 * scale)

    # 1. Header
    cv2.putText(out, f"STATCAST | {pitch_type.upper()}", (pad_x, curr_y), font, 0.52 * scale, (160, 175, 195), max(1, int(1.2 * scale)), cv2.LINE_AA)

    # 2. Hero Speed Number (KM/H)
    curr_y += int(70 * scale)
    speed_text = f"{display_speed}"
    cv2.putText(out, speed_text, (pad_x, curr_y), font_bold, 1.80 * scale, (255, 255, 255), max(2, int(3.5 * scale)), cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(speed_text, font_bold, 1.80 * scale, max(2, int(3.5 * scale)))
    cv2.putText(out, "KM/H", (pad_x + tw + int(14 * scale), curr_y - int(8 * scale)), font_bold, 0.80 * scale, accent_color, max(1, int(2 * scale)), cv2.LINE_AA)

    # 3. Divider
    curr_y += int(30 * scale)
    cv2.line(out, (pad_x, curr_y), (x2 - int(20 * scale), curr_y), (45, 52, 65), max(1, int(1 * scale)), cv2.LINE_AA)

    # 4. Flight Time
    curr_y += int(30 * scale)
    cv2.putText(out, "Flight Time:", (pad_x, curr_y), font, 0.52 * scale, (150, 160, 175), max(1, int(1 * scale)), cv2.LINE_AA)
    time_str = f"{flight_time_ms:.0f} ms" if frame_idx >= release_frame else "---"
    cv2.putText(out, time_str, (pad_x + int(130 * scale), curr_y), font_bold, 0.55 * scale, (240, 240, 240), max(1, int(1.5 * scale)), cv2.LINE_AA)

    # 5. Status
    curr_y += int(32 * scale)
    cv2.putText(out, "Status:", (pad_x, curr_y), font, 0.52 * scale, (150, 160, 175), max(1, int(1 * scale)), cv2.LINE_AA)
    cv2.putText(out, status_text, (pad_x + int(90 * scale), curr_y), font_bold, 0.55 * scale, status_color, max(1, int(1.5 * scale)), cv2.LINE_AA)

    return out


def render_trajectory_and_speed_video(spec: dict) -> None:
    """Render full video with 100% complete persistent trajectory trail and speed HUD (NO strike zone)."""
    vpath = Path(spec["video_path"])
    out_path = Path(spec["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {vpath}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    is_portrait = h > w
    scale = (w / 1920.0) * (1.65 if is_portrait else 1.0)

    # Compute 100% complete flight coordinates from release to catcher mitt
    full_coords = compute_complete_pitch_path(spec)
    rel_f = spec["release_frame"]
    plate_f = spec["plate_frame"]

    print(f"\nRendering 100% complete {out_path.name}...")
    print(f"  Dimensions: {w}x{h} @ {fps:.2f} FPS ({total_frames} frames)")
    print(f"  Speed: {spec['speed_kmh']} KM/H | Flight: {spec['flight_time_ms']} ms")
    print(f"  Complete Trajectory: Frame {rel_f} to Frame {plate_f} ({len(full_coords)} frames)")
    print("  Full persistence enabled: Complete arc remains visible after pitch arrival.")

    f_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Persistent trajectory history:
        # Before release: nothing drawn
        # During flight: trail grows up to current frame f_idx
        # After catch (f_idx >= plate_f): entire 100% arc remains frozen on screen
        if f_idx >= rel_f:
            max_f = min(f_idx, plate_f)
            visible_pts = [full_coords[f] for f in range(rel_f, max_f + 1) if f in full_coords]

            if len(visible_pts) >= 2:
                pts_arr = np.array(visible_pts, dtype=np.int32)
                # Outer glow ribbon
                cv2.polylines(frame, [pts_arr], False, (0, 180, 255), max(3, int(9 * scale)), cv2.LINE_AA)
                # Inner sharp core
                cv2.polylines(frame, [pts_arr], False, (0, 240, 255), max(1, int(3.5 * scale)), cv2.LINE_AA)

            # Draw current/final ball marker
            current_ball_pt = full_coords.get(max_f)
            if current_ball_pt is not None:
                bx, by = current_ball_pt
                overlay_glow = frame.copy()
                cv2.circle(overlay_glow, (bx, by), int(16 * scale), (0, 200, 255), -1, cv2.LINE_AA)
                cv2.addWeighted(overlay_glow, 0.45, frame, 0.55, 0, frame)
                cv2.circle(frame, (bx, by), max(3, int(7 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), max(3, int(7 * scale)), (0, 220, 255), max(1, int(1.5 * scale)), cv2.LINE_AA)

        # Draw Statcast Speed HUD
        final_frame = draw_speed_only_hud(
            frame=frame,
            frame_idx=f_idx,
            release_frame=rel_f,
            plate_frame=plate_f,
            speed_kmh=spec["speed_kmh"],
            flight_time_ms=spec["flight_time_ms"],
            pitch_type=spec["pitch_type"],
        )

        writer.write(final_frame)
        f_idx += 1

    cap.release()
    writer.release()
    print(f"  Finished -> {out_path} ({f_idx} frames written)")

    key = spec["title"].split()[0]
    overlay_speed_path = Path(f"outputs/predict/{key}_overlay_speed.mp4")
    shutil.copyfile(out_path, overlay_speed_path)
    print(f"  Mirrored -> {overlay_speed_path}")


def main():
    parser = argparse.ArgumentParser(description="Render 100% complete trajectory and ball speed only")
    parser.add_argument("--video", choices=["a1", "a2", "a3", "all"], default="all")
    args = parser.parse_args()

    targets = [args.video] if args.video != "all" else ["a1", "a2", "a3"]
    for t in targets:
        spec = VIDEO_SPECS[t]
        render_trajectory_and_speed_video(spec)


if __name__ == "__main__":
    main()
