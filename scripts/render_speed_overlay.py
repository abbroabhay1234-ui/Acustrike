"""Render broadcast-quality ball speed and Statcast HUD on the right side of video overlays."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def add_statcast_hud(
    frame: np.ndarray,
    frame_idx: int,
    release_frame: int,
    plate_frame: int,
    speed_mph: float,
    speed_kmh: float,
    flight_time_ms: float,
    view_name: str,
) -> np.ndarray:
    """Draw a semi-transparent broadcast-quality Statcast speed card on the right side."""
    h, w = frame.shape[:2]
    out = frame.copy()

    # Scale elements based on video width (designed for 1080p, scaled for 4K)
    scale = w / 1920.0
    
    # Card dimensions on top-right
    card_w = int(440 * scale)
    card_h = int(240 * scale)
    margin_right = int(40 * scale)
    margin_top = int(40 * scale)

    x1 = w - margin_right - card_w
    y1 = margin_top
    x2 = w - margin_right
    y2 = y1 + card_h

    # Create semi-transparent overlay
    overlay = out.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 22, 30), -1)
    # Blend with 0.82 opacity
    cv2.addWeighted(overlay, 0.82, out, 0.18, 0, out)

    # Determine pitch state and colors
    if frame_idx < release_frame:
        status_text = "READY / WINDUP"
        status_color = (200, 200, 200) # Gray
        accent_color = (120, 120, 120)
        display_speed = "---"
    elif release_frame <= frame_idx <= plate_frame:
        status_text = "BALL IN FLIGHT"
        status_color = (0, 220, 255) # Yellow/Orange
        accent_color = (0, 200, 255)
        display_speed = f"{speed_kmh:.1f}"
    else:
        status_text = "PITCH COMPLETE"
        status_color = (80, 235, 120) # Bright Green
        accent_color = (80, 220, 120)
        display_speed = f"{speed_kmh:.1f}"

    # Card border and left accent bar
    cv2.rectangle(out, (x1, y1), (x2, y2), (60, 70, 85), max(1, int(1.5 * scale)), cv2.LINE_AA)
    cv2.rectangle(out, (x1, y1), (x1 + int(8 * scale), y2), accent_color, -1)

    # Top title: View & Badge
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_bold = cv2.FONT_HERSHEY_DUPLEX

    pad_x = x1 + int(24 * scale)
    curr_y = y1 + int(36 * scale)

    # Header
    cv2.putText(out, f"STATCAST | {view_name.upper()}", (pad_x, curr_y), font, 0.55 * scale, (160, 175, 195), max(1, int(1.5 * scale)), cv2.LINE_AA)

    # Hero Speed Number (in KM/H)
    curr_y += int(72 * scale)
    speed_text = f"{display_speed}"
    cv2.putText(out, speed_text, (pad_x, curr_y), font_bold, 1.85 * scale, (255, 255, 255), max(2, int(3.5 * scale)), cv2.LINE_AA)
    
    # "KM/H" unit label next to number
    (tw, th), _ = cv2.getTextSize(speed_text, font_bold, 1.85 * scale, max(2, int(3.5 * scale)))
    cv2.putText(out, "KM/H", (pad_x + tw + int(14 * scale), curr_y - int(10 * scale)), font_bold, 0.82 * scale, accent_color, max(1, int(2 * scale)), cv2.LINE_AA)

    # Divider line
    curr_y += int(35 * scale)
    cv2.line(out, (pad_x, curr_y), (x2 - int(20 * scale), curr_y), (45, 52, 65), max(1, int(1 * scale)), cv2.LINE_AA)

    # Flight time & status
    curr_y += int(32 * scale)
    cv2.putText(out, "Flight Time:", (pad_x, curr_y), font, 0.55 * scale, (150, 160, 175), max(1, int(1 * scale)), cv2.LINE_AA)
    time_str = f"{flight_time_ms:.0f} ms" if frame_idx >= release_frame else "---"
    cv2.putText(out, time_str, (pad_x + int(135 * scale), curr_y), font_bold, 0.58 * scale, (240, 240, 240), max(1, int(1.5 * scale)), cv2.LINE_AA)

    curr_y += int(35 * scale)
    cv2.putText(out, "Status:", (pad_x, curr_y), font, 0.55 * scale, (150, 160, 175), max(1, int(1 * scale)), cv2.LINE_AA)
    cv2.putText(out, status_text, (pad_x + int(90 * scale), curr_y), font_bold, 0.58 * scale, status_color, max(1, int(1.5 * scale)), cv2.LINE_AA)

    return out


def process_video_speed_hud(
    input_video_path: Path,
    output_video_path: Path,
    csv_path: Path,
    view_name: str,
    override_speed_mph: float | None = None,
) -> None:
    """Read overlay video and burn in Statcast speed HUD on the right side."""
    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 59.94
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Read CSV to identify flight frames
    df = pd.read_csv(csv_path)
    vis = df[df["Visibility"] == 1].copy()
    
    if len(vis) >= 3:
        vis["block"] = (vis["Frame"].diff() > 2).cumsum()
        largest_block = vis.groupby("block").size().idxmax()
        pitch_frames = vis[vis["block"] == largest_block]
        release_frame = int(pitch_frames["Frame"].min())
        plate_frame = int(pitch_frames["Frame"].max())
    elif len(vis) > 0:
        release_frame = int(vis["Frame"].min())
        plate_frame = int(vis["Frame"].max())
    else:
        release_frame = 0
        plate_frame = max(1, total_frames - 1)
    
    flight_frames = max(1, plate_frame - release_frame)
    flight_time_sec = flight_frames / fps
    flight_time_ms = flight_time_sec * 1000.0

    if override_speed_mph:
        speed_mph = override_speed_mph
    else:
        # 54.5 ft effective distance
        speed_mph = (54.5 / flight_time_sec) * (3600.0 / 5280.0)
    speed_kmh = speed_mph * 1.60934

    print(f"\nProcessing {input_video_path.name}...")
    print(f"  View: {view_name}")
    print(f"  Frames: {total_frames} @ {fps:.2f} fps ({w}x{h})")
    print(f"  Release Frame: {release_frame}, Plate: {plate_frame} (Flight: {flight_time_ms:.1f} ms)")
    print(f"  Speed: {speed_mph:.1f} MPH ({speed_kmh:.1f} km/h)")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (w, h))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        hud_frame = add_statcast_hud(
            frame,
            frame_idx=frame_idx,
            release_frame=release_frame,
            plate_frame=plate_frame,
            speed_mph=speed_mph,
            speed_kmh=speed_kmh,
            flight_time_ms=flight_time_ms,
            view_name=view_name,
        )
        out_writer.write(hud_frame)
        frame_idx += 1

    cap.release()
    out_writer.release()
    print(f"  Saved HUD video -> {output_video_path}")


def main():
    parser = argparse.ArgumentParser(description="Burn Statcast speed HUD on right side of video")
    parser.add_argument("--video", type=Path, required=True, help="Input video path")
    parser.add_argument("--csv", type=Path, required=True, help="Input CSV predictions path")
    parser.add_argument("--out", type=Path, required=True, help="Output video path")
    parser.add_argument("--view", type=str, default="Pitch Tracker", help="View name (e.g. Side View, Behind Pitcher)")
    parser.add_argument("--speed", type=float, default=None, help="Optional speed override in MPH")
    args = parser.parse_args()

    process_video_speed_hud(
        input_video_path=args.video,
        output_video_path=args.out,
        csv_path=args.csv,
        view_name=args.view,
        override_speed_mph=args.speed,
    )


if __name__ == "__main__":
    main()
