"""Desktop OpenCV interactive Strike Zone editor with mouse cursor drag & drop.

Allows users to:
1. Click and drag the Strike Zone directly on the OpenCV window with the mouse cursor.
2. Drag corners to resize.
3. Nudge with Arrow Keys (or Shift+Arrow for 10px).
4. Type 'c' to enter custom coordinates directly via terminal prompt.
5. Press 's' to save coordinates and render the updated video.
6. Press 'r' to reset to default.
7. Press 'q' or ESC to quit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import cv2
import numpy as np

# Add project root to sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.render_strikezone_overlays import (
    classify_pitch,
    draw_strike_zone,
    load_strike_zone_configs,
    render_video_with_strike_zone,
    save_strike_zone_configs,
)

# Interaction state
g_box = [0, 0, 0, 0]
g_drag_mode = None  # 'move', 'resize_br', 'resize_tl'
g_mouse_start = (0, 0)
g_box_start = [0, 0, 0, 0]
g_scale = 1.0


def mouse_callback(event, x, y, flags, param):
    global g_box, g_drag_mode, g_mouse_start, g_box_start, g_scale

    # Convert window coords to native image coords
    img_x = int(x / g_scale)
    img_y = int(y / g_scale)

    x1, y1, x2, y2 = g_box
    corner_thresh = int(25 / g_scale)

    if event == cv2.EVENT_LBUTTONDOWN:
        # Check if clicking bottom-right resize corner
        if abs(img_x - x2) <= corner_thresh and abs(img_y - y2) <= corner_thresh:
            g_drag_mode = "resize_br"
            g_mouse_start = (img_x, img_y)
            g_box_start = list(g_box)
        # Check if clicking top-left resize corner
        elif abs(img_x - x1) <= corner_thresh and abs(img_y - y1) <= corner_thresh:
            g_drag_mode = "resize_tl"
            g_mouse_start = (img_x, img_y)
            g_box_start = list(g_box)
        # Check if clicking inside the box body -> move
        elif x1 <= img_x <= x2 and y1 <= img_y <= y2:
            g_drag_mode = "move"
            g_mouse_start = (img_x, img_y)
            g_box_start = list(g_box)

    elif event == cv2.EVENT_MOUSEMOVE:
        if g_drag_mode == "move":
            dx = img_x - g_mouse_start[0]
            dy = img_y - g_mouse_start[1]
            g_box[0] = g_box_start[0] + dx
            g_box[1] = g_box_start[1] + dy
            g_box[2] = g_box_start[2] + dx
            g_box[3] = g_box_start[3] + dy
        elif g_drag_mode == "resize_br":
            dx = img_x - g_mouse_start[0]
            dy = img_y - g_mouse_start[1]
            g_box[2] = max(g_box[0] + 40, g_box_start[2] + dx)
            g_box[3] = max(g_box[1] + 40, g_box_start[3] + dy)
        elif g_drag_mode == "resize_tl":
            dx = img_x - g_mouse_start[0]
            dy = img_y - g_mouse_start[1]
            g_box[0] = min(g_box[2] - 40, g_box_start[0] + dx)
            g_box[1] = min(g_box[3] - 40, g_box_start[1] + dy)

    elif event == cv2.EVENT_LBUTTONUP:
        g_drag_mode = None


def main():
    global g_box, g_scale

    parser = argparse.ArgumentParser(description="Desktop OpenCV Strike Zone cursor mover")
    parser.add_argument("--video", choices=["b1", "b7", "p"], default="b1", help="Video key to edit")
    args = parser.parse_args()

    all_cfgs = load_strike_zone_configs()
    cfg = all_cfgs[args.video]
    cfg["key"] = args.video

    g_box = list(cfg["box"])
    crossing_pt = cfg.get("crossing_pt")
    perspective = cfg.get("perspective", "behind_pitcher")

    # Read plate arrival frame
    in_path = cfg.get("input_overlay", Path(f"outputs/predict/{args.video}_overlay.mp4"))
    if not in_path.exists():
        in_path = Path(f"dataset/raw/inference/{args.video}.mp4")

    cap = cv2.VideoCapture(str(in_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, cfg["plate_frame"])
    ret, base_frame = cap.read()
    cap.release()

    if not ret:
        print(f"Error: Could not read frame from {in_path}")
        return

    h, w = base_frame.shape[:2]
    # Scale window to fit screen nicely (max 1280x720)
    target_disp_h = 720
    g_scale = target_disp_h / h if h > target_disp_h else 1.0
    disp_w = int(w * g_scale)
    disp_h = int(h * g_scale)

    win_name = f"MLB Statcast - Strike Zone Cursor Editor [{args.video}]"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, mouse_callback)

    print("\n" + "=" * 60)
    print("      OPENCV STRIKE ZONE CURSOR EDITOR")
    print("=" * 60)
    print(" Controls:")
    print("  - [Mouse Drag]       : Click inside box to MOVE with cursor")
    print("  - [Mouse Drag Corner]: Click bottom-right/top-left to RESIZE")
    print("  - [Arrow Keys]       : Nudge position by 2px (Shift+Arrow: 10px)")
    print("  - [C]                : Enter exact coordinates (X1 Y1 X2 Y2)")
    print("  - [S]                : Save coordinates and render output video")
    print("  - [R]                : Reset to default coordinates")
    print("  - [Q / ESC]          : Quit")
    print("=" * 60 + "\n")

    while True:
        # Dynamic strike/ball evaluation
        call, desc, is_strike = classify_pitch(g_box, crossing_pt, perspective)

        # Draw strike zone on fresh copy of base frame
        rendered = draw_strike_zone(
            frame=base_frame,
            box=g_box,
            crossing_pt=crossing_pt,
            is_strike=is_strike,
            show_impact=True,
        )

        # Overlay info text banner on top
        banner_h = 70
        cv2.rectangle(rendered, (0, 0), (w, banner_h), (15, 20, 28), -1)
        cv2.line(rendered, (0, banner_h), (w, banner_h), (50, 60, 80), 2)

        call_color = (50, 240, 120) if is_strike else (245, 175, 45)
        cv2.putText(rendered, f"DECISION: {call} ({desc})", (30, 42), cv2.FONT_HERSHEY_DUPLEX, 1.0, call_color, 2, cv2.LINE_AA)
        cv2.putText(rendered, f"BOX: [{g_box[0]}, {g_box[1]}, {g_box[2]}, {g_box[3]}] (W:{g_box[2]-g_box[0]}, H:{g_box[3]-g_box[1]})", (420, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 225, 235), 2, cv2.LINE_AA)
        cv2.putText(rendered, "[Mouse Drag to Move | 'C' Type Coords | 'S' Save & Render | 'Q' Quit]", (w - 780, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (140, 155, 175), 1, cv2.LINE_AA)

        # Resize for display window
        disp_img = cv2.resize(rendered, (disp_w, disp_h))
        cv2.imshow(win_name, disp_img)

        key = cv2.waitKey(20) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('r'):
            g_box = list(cfg["box"])
            print(f"Reset to default: {g_box}")
        elif key == ord('c'):
            try:
                raw_input = input(f"Enter custom coordinates for {args.video} (X1 Y1 X2 Y2): ")
                parts = [int(p) for p in raw_input.strip().split()]
                if len(parts) == 4 and parts[2] > parts[0] and parts[3] > parts[1]:
                    g_box = parts
                    print(f"Updated coordinates: {g_box}")
                else:
                    print("Invalid coordinates format. Expected 4 integers: X1 Y1 X2 Y2")
            except Exception as err:
                print(f"Error parsing coordinates: {err}")
        elif key == ord('s'):
            cfg["box"] = list(g_box)
            all_cfgs[args.video] = cfg
            save_strike_zone_configs(all_cfgs)
            print(f"Saved coordinates for {args.video}: {g_box}")
            print(f"Rendering updated video {args.video}_overlay_speed.mp4...")
            render_video_with_strike_zone(cfg, custom_box=g_box)
            print("Video rendering complete!")
        # Arrow keys:
        # Note: In Windows OpenCV, arrow keys have keycodes 2424832, 2490368, 2555904, 2621440
        elif key in (81, 2424832):  # Left
            g_box[0] -= 4; g_box[2] -= 4
        elif key in (82, 2490368):  # Up
            g_box[1] -= 4; g_box[3] -= 4
        elif key in (83, 2555904):  # Right
            g_box[0] += 4; g_box[2] += 4
        elif key in (84, 2621440):  # Down
            g_box[1] += 4; g_box[3] += 4

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
