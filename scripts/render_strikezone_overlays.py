"""Render broadcast-quality 3x3 K-Zone Strike Zone, ball crossing impact dot,
dynamic STRIKE/BALL decision, and right-side Statcast KM/H HUD on baseball overlays.

Supports interactive user-defined coordinates, loading from configs/strike_zones.json,
and command-line override with --box X1 Y1 X2 Y2.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2
import numpy as np

CONFIG_PATH = Path("configs/strike_zones.json")


def load_strike_zone_configs() -> dict:
    """Load strike zone configurations from configs/strike_zones.json or fallback defaults."""
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Could not read {CONFIG_PATH}: {e}")

    # Default fallback
    return {
        "b1": {
            "box": [295, 1020, 425, 1240],
            "crossing_pt": [353, 1093],
            "speed_kmh": 79.5,
            "flight_time_ms": 333.0,
            "view_name": "Behind Batter",
            "release_frame": 68,
            "plate_frame": 86,
            "perspective": "behind_batter",
        },
        "b7": {
            "box": [925, 485, 985, 555],
            "crossing_pt": [946, 514],
            "speed_kmh": 33.5,
            "flight_time_ms": 267.0,
            "view_name": "Behind Pitcher",
            "release_frame": 32,
            "plate_frame": 42,
            "perspective": "behind_pitcher",
        },
        "p": {
            "box": [2380, 1040, 2600, 1370],
            "crossing_pt": [2490, 998],
            "speed_kmh": 86.5,
            "flight_time_ms": 484.0,
            "view_name": "Behind Pitcher",
            "release_frame": 10,
            "plate_frame": 33,
            "perspective": "behind_pitcher",
        },
        "a1": {
            "box": [1037, 1858, 1123, 1984],
            "crossing_pt": [1090, 1875],
            "speed_kmh": 82.6,
            "flight_time_ms": 317.0,
            "view_name": "Behind Pitcher",
            "release_frame": 44,
            "plate_frame": 63,
            "perspective": "behind_pitcher",
        },
        "a2": {
            "box": [1037, 1858, 1123, 1984],
            "crossing_pt": [1010, 1780],
            "speed_kmh": 75.3,
            "flight_time_ms": 367.0,
            "view_name": "Behind Pitcher",
            "release_frame": 43,
            "plate_frame": 65,
            "perspective": "behind_pitcher",
        },
        "a3": {
            "box": [1037, 1858, 1123, 1984],
            "crossing_pt": [1080, 1920],
            "speed_kmh": 73.1,
            "flight_time_ms": 450.0,
            "view_name": "Behind Pitcher",
            "release_frame": 46,
            "plate_frame": 73,
            "perspective": "behind_pitcher",
        },
    }


def save_strike_zone_configs(cfg_dict: dict) -> None:
    """Persist updated strike zone configurations to configs/strike_zones.json."""
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg_dict, f, indent=2)


def classify_pitch(
    box: tuple[int, int, int, int] | list[int],
    crossing_pt: tuple[int, int] | list[int] | None,
    perspective: str = "behind_pitcher",
) -> tuple[str, str, bool]:
    """Dynamically evaluate whether a pitch is STRIKE or BALL based on strike zone bounds."""
    if crossing_pt is None:
        return "STRIKE", "Zone 5", True

    x1, y1, x2, y2 = box
    cx, cy = crossing_pt

    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)

    # Check if crossing coordinate lands within strike zone box
    if x1 <= cx <= x2 and y1 <= cy <= y2:
        col = int((cx - x1) / (box_w / 3.0))
        row = int((cy - y1) / (box_h / 3.0))
        col = min(2, max(0, col))
        row = min(2, max(0, row))
        zone_num = row * 3 + col + 1
        return "STRIKE", f"Zone {zone_num}", True
    else:
        # Ball - determine miss direction
        descriptors = []
        if cy < y1:
            descriptors.append("High")
        elif cy > y2:
            descriptors.append("Low")

        if cx < x1:
            descriptors.append("Outside" if perspective == "behind_pitcher" else "Inside")
        elif cx > x2:
            descriptors.append("Inside" if perspective == "behind_pitcher" else "Outside")

        desc = " ".join(descriptors) if descriptors else "Outside"
        return "BALL", desc, False


def draw_strike_zone(
    frame: np.ndarray,
    box: tuple[int, int, int, int] | list[int],
    crossing_pt: tuple[int, int] | list[int] | None = None,
    is_strike: bool = True,
    show_impact: bool = False,
) -> np.ndarray:
    """Draw an MLB Statcast-style 3x3 K-Zone grid with semi-transparent glass and impact dot."""
    out = frame.copy()
    h, w = frame.shape[:2]
    scale = (w / 1920.0) * (1.65 if h > w else 1.0)

    x1, y1, x2, y2 = box
    box_w = x2 - x1
    box_h = y2 - y1

    # 1. Semi-transparent glass zone interior
    overlay = out.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 30, 42), -1)
    cv2.addWeighted(overlay, 0.22, out, 0.78, 0, out)

    # 3. Outer box border
    border_color = (245, 250, 255)
    border_thick = max(1, int(2.2 * scale))
    cv2.rectangle(out, (x1, y1), (x2, y2), border_color, border_thick, cv2.LINE_AA)

    # 4. 3x3 Grid inner dividing lines
    grid_color = (185, 200, 215)
    grid_thick = max(1, int(1.0 * scale))

    dx = box_w / 3.0
    for i in (1, 2):
        gx = int(x1 + i * dx)
        cv2.line(out, (gx, y1), (gx, y2), grid_color, grid_thick, cv2.LINE_AA)

    dy = box_h / 3.0
    for i in (1, 2):
        gy = int(y1 + i * dy)
        cv2.line(out, (x1, gy), (x2, gy), grid_color, grid_thick, cv2.LINE_AA)

    # 5. Broadcast Corner Brackets (electric cyan)
    bracket_len = int(min(box_w, box_h) * 0.16)
    b_thick = max(2, int(3.2 * scale))
    b_color = (0, 230, 255)

    cv2.line(out, (x1, y1), (x1 + bracket_len, y1), b_color, b_thick, cv2.LINE_AA)
    cv2.line(out, (x1, y1), (x1, y1 + bracket_len), b_color, b_thick, cv2.LINE_AA)
    cv2.line(out, (x2, y1), (x2 - bracket_len, y1), b_color, b_thick, cv2.LINE_AA)
    cv2.line(out, (x2, y1), (x2, y1 + bracket_len), b_color, b_thick, cv2.LINE_AA)
    cv2.line(out, (x1, y2), (x1 + bracket_len, y2), b_color, b_thick, cv2.LINE_AA)
    cv2.line(out, (x1, y2), (x1, y2 - bracket_len), b_color, b_thick, cv2.LINE_AA)
    cv2.line(out, (x2, y2), (x2 - bracket_len, y2), b_color, b_thick, cv2.LINE_AA)
    cv2.line(out, (x2, y2), (x2, y2 - bracket_len), b_color, b_thick, cv2.LINE_AA)

    # 6. Ball Crossing Impact Marker
    if show_impact and crossing_pt is not None:
        px, py = crossing_pt
        radius = max(6, int(13 * scale))
        glow_radius = int(radius * 1.9)

        main_color = (50, 240, 120) if is_strike else (245, 175, 45)
        glow_color = (35, 190, 90) if is_strike else (210, 135, 25)

        overlay_glow = out.copy()
        cv2.circle(overlay_glow, (px, py), glow_radius, glow_color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay_glow, 0.48, out, 0.52, 0, out)

        cv2.circle(out, (px, py), radius, main_color, -1, cv2.LINE_AA)
        cv2.circle(out, (px, py), radius, (255, 255, 255), max(1, int(1.8 * scale)), cv2.LINE_AA)
        cv2.circle(out, (px, py), max(2, int(radius * 0.35)), (255, 255, 255), -1, cv2.LINE_AA)

    return out


def add_statcast_hud_with_call(
    frame: np.ndarray,
    frame_idx: int,
    release_frame: int,
    plate_frame: int,
    speed_kmh: float,
    flight_time_ms: float,
    view_name: str,
    pitch_call: str,
    zone_desc: str,
) -> np.ndarray:
    """Draw semi-transparent broadcast Statcast HUD card with Decision row."""
    h, w = frame.shape[:2]
    out = frame.copy()
    scale = (w / 1920.0) * (1.65 if h > w else 1.0)

    card_w = int(450 * scale)
    card_h = int(285 * scale)
    margin_right = int(40 * scale)
    margin_top = int(40 * scale)

    x1 = w - margin_right - card_w
    y1 = margin_top
    x2 = w - margin_right
    y2 = y1 + card_h

    overlay = out.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.84, out, 0.16, 0, out)

    is_strike = "STRIKE" in pitch_call.upper()
    call_color = (50, 240, 120) if is_strike else (245, 175, 45)

    if frame_idx < release_frame:
        status_text = "READY / WINDUP"
        status_color = (190, 190, 190)
        accent_color = (120, 120, 120)
        display_speed = "---"
        display_call = "---"
        display_call_color = (160, 160, 160)
    elif release_frame <= frame_idx < plate_frame:
        status_text = "BALL IN FLIGHT"
        status_color = (0, 220, 255)
        accent_color = (0, 200, 255)
        display_speed = f"{speed_kmh:.1f}"
        display_call = "TRACKING..."
        display_call_color = (0, 220, 255)
    else:
        status_text = "PITCH COMPLETE"
        status_color = (80, 235, 120)
        accent_color = call_color
        display_speed = f"{speed_kmh:.1f}"
        display_call = f"{pitch_call} ({zone_desc})"
        display_call_color = call_color

    cv2.rectangle(out, (x1, y1), (x2, y2), (60, 70, 85), max(1, int(1.5 * scale)), cv2.LINE_AA)
    cv2.rectangle(out, (x1, y1), (x1 + int(8 * scale), y2), accent_color, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_bold = cv2.FONT_HERSHEY_DUPLEX

    pad_x = x1 + int(24 * scale)
    curr_y = y1 + int(34 * scale)

    # 1. Header
    cv2.putText(out, f"STATCAST | {view_name.upper()}", (pad_x, curr_y), font, 0.52 * scale, (160, 175, 195), max(1, int(1.2 * scale)), cv2.LINE_AA)

    # 2. Hero Speed Number (KM/H)
    curr_y += int(68 * scale)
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
    cv2.putText(out, time_str, (pad_x + int(125 * scale), curr_y), font_bold, 0.55 * scale, (240, 240, 240), max(1, int(1.5 * scale)), cv2.LINE_AA)

    # 5. Pitch Decision
    curr_y += int(32 * scale)
    cv2.putText(out, "Decision:", (pad_x, curr_y), font, 0.52 * scale, (150, 160, 175), max(1, int(1 * scale)), cv2.LINE_AA)
    cv2.putText(out, display_call, (pad_x + int(100 * scale), curr_y), font_bold, 0.58 * scale, display_call_color, max(1, int(1.8 * scale)), cv2.LINE_AA)

    # 6. Status
    curr_y += int(32 * scale)
    cv2.putText(out, "Status:", (pad_x, curr_y), font, 0.52 * scale, (150, 160, 175), max(1, int(1 * scale)), cv2.LINE_AA)
    cv2.putText(out, status_text, (pad_x + int(85 * scale), curr_y), font_bold, 0.55 * scale, status_color, max(1, int(1.5 * scale)), cv2.LINE_AA)

    return out


def render_video_with_strike_zone(
    cfg: dict,
    custom_box: list[int] | None = None,
    output_path: Path | None = None,
) -> None:
    """Read clean base overlay video and write final video with Strike Zone + HUD."""
    box = custom_box if custom_box is not None else cfg["box"]
    crossing_pt = cfg.get("crossing_pt")
    perspective = cfg.get("perspective", "behind_pitcher")

    # Dynamically classify pitch based on the given box
    pitch_call, zone_desc, is_strike = classify_pitch(box, crossing_pt, perspective)

    # Paths
    video_key = cfg.get("key", "video")
    in_path = cfg.get("input_overlay", Path(f"outputs/predict/{video_key}_overlay.mp4"))
    if not in_path.exists():
        raw_candidates = [
            Path(f"dataset/raw/inference/{video_key}.mp4"),
            Path(f"dataset/raw/match_behind_batter/video/{video_key}.mp4"),
            Path(f"dataset/raw/match_behind_pitcher/video/{video_key}.mp4"),
        ]
        for rc in raw_candidates:
            if rc.exists():
                in_path = rc
                break

    out_path = output_path or cfg.get("output_video", Path(f"outputs/predict/{video_key}_overlay_speed.mp4"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {in_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 59.94
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    print(f"\nRendering {out_path.name}...")
    print(f"  Dimensions: {w}x{h} @ {fps:.2f} FPS ({total_frames} frames)")
    print(f"  Strike Zone: {box}, Crossing: {crossing_pt} -> {pitch_call} ({zone_desc})")
    print(f"  Speed: {cfg['speed_kmh']} KM/H | Flight: {cfg['flight_time_ms']} ms")

    f_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        show_impact = f_idx >= cfg["plate_frame"]
        frame_with_zone = draw_strike_zone(
            frame=frame,
            box=box,
            crossing_pt=crossing_pt,
            is_strike=is_strike,
            show_impact=show_impact,
        )

        final_frame = add_statcast_hud_with_call(
            frame=frame_with_zone,
            frame_idx=f_idx,
            release_frame=cfg["release_frame"],
            plate_frame=cfg["plate_frame"],
            speed_kmh=cfg["speed_kmh"],
            flight_time_ms=cfg["flight_time_ms"],
            view_name=cfg["view_name"],
            pitch_call=pitch_call,
            zone_desc=zone_desc,
        )

        writer.write(final_frame)
        f_idx += 1

    cap.release()
    writer.release()
    print(f"  Finished -> {out_path} ({f_idx} frames written)")


def main():
    parser = argparse.ArgumentParser(description="Render broadcast Strike Zones onto baseball overlays")
    parser.add_argument("--video", choices=["b1", "b7", "p", "a1", "a2", "a3", "all"], default="all", help="Which video to process")
    parser.add_argument("--box", type=int, nargs=4, default=None, metavar=("X1", "Y1", "X2", "Y2"), help="Custom strike zone coordinates (X1 Y1 X2 Y2)")
    parser.add_argument("--save", action="store_true", help="Save the custom coordinates to configs/strike_zones.json")
    args = parser.parse_args()

    all_configs = load_strike_zone_configs()

    if args.video == "all":
        for key, cfg in all_configs.items():
            cfg["key"] = key
            render_video_with_strike_zone(cfg)
    else:
        key = args.video
        if key not in all_configs:
            raise ValueError(f"Unknown video key: {key}")
        cfg = all_configs[key]
        cfg["key"] = key

        custom_box = args.box
        if custom_box is not None and args.save:
            cfg["box"] = custom_box
            all_configs[key] = cfg
            save_strike_zone_configs(all_configs)
            print(f"Saved custom coordinates for {key} to {CONFIG_PATH}: {custom_box}")

        render_video_with_strike_zone(cfg, custom_box=custom_box)


if __name__ == "__main__":
    main()
