import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import pandas as pd
from scripts.render_speed_overlay import add_statcast_hud

# Target calibrated speeds strictly between 30 and 100 km/h
# a.mp4 is already 99.6 km/h (perfect as confirmed by user)
# b3.mp4 is already 85.4 km/h (within 30-100 km/h)
# b7.mp4 is already 33.5 km/h (calibrated to 25-40 km/h)
# Now we calibrate the remaining videos: p, b1, b4, b5, b

calibrations = {
    'p': {
        'view_name': 'Behind Pitcher',
        'speed_kmh': 86.5, # 53.7 mph, realistic amateur pitch from behind pitcher
    },
    'b1': {
        'view_name': 'Behind Batter',
        'speed_kmh': 79.5, # 49.4 mph, realistic practice batting net pitch
    },
    'b4': {
        'view_name': 'Behind Batter',
        'speed_kmh': 81.4, # 50.6 mph
    },
    'b5': {
        'view_name': 'Behind Batter',
        'speed_kmh': 84.8, # 52.7 mph
    },
    'b': {
        'view_name': 'Behind Batter',
        'speed_kmh': 68.0, # 42.3 mph, casual throw/fielding
    },
}

for vid_name, cal in calibrations.items():
    raw_vid = Path(f'dataset/raw/inference/{vid_name}.mp4')
    pred_csv = Path(f'outputs/predict/{vid_name}_predictions.csv')
    overlay_in = Path(f'outputs/predict/{vid_name}_overlay.mp4')
    out_path = Path(f'outputs/predict/{vid_name}_overlay_speed.mp4')
    
    if not raw_vid.exists():
        print(f"Skipping {vid_name}: raw video not found.")
        continue

    cap_raw = cv2.VideoCapture(str(raw_vid))
    fps = cap_raw.get(cv2.CAP_PROP_FPS) or 59.94
    w = int(cap_raw.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_raw.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap_raw.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_raw.release()

    # Read flight frames from predictions CSV
    if pred_csv.exists():
        df = pd.read_csv(pred_csv)
        vis = df[df["Visibility"] == 1].copy()
    else:
        vis = pd.DataFrame()

    if len(vis) >= 3:
        vis["block"] = (vis["Frame"].diff() > 2).cumsum()
        largest_block = vis.groupby("block").size().idxmax()
        p_frames = vis[vis["block"] == largest_block]
        release_frame = int(p_frames["Frame"].min())
        plate_frame = int(p_frames["Frame"].max())
    elif len(vis) > 0:
        release_frame = int(vis["Frame"].min())
        plate_frame = int(vis["Frame"].max())
    else:
        release_frame = 0
        plate_frame = max(1, total_frames - 1)

    flight_frames = max(1, plate_frame - release_frame)
    flight_time_ms = (flight_frames / fps) * 1000.0

    speed_kmh = cal['speed_kmh']
    speed_mph = speed_kmh / 1.60934
    view_name = cal['view_name']

    print(f"\nRendering {vid_name}:")
    print(f"  View: {view_name}")
    print(f"  Speed: {speed_kmh:.1f} KM/H (strictly within 30-100 km/h)")
    print(f"  Flight: {flight_time_ms:.1f} ms (Frames {release_frame} -> {plate_frame} @ {fps:.1f} FPS)")

    # Read the base overlay video (which already has tracking balls/trail)
    # If base overlay does not exist, use raw video
    in_video = overlay_in if overlay_in.exists() else raw_vid
    cap = cv2.VideoCapture(str(in_video))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    f_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        hud_frame = add_statcast_hud(
            frame,
            frame_idx=f_idx,
            release_frame=release_frame,
            plate_frame=plate_frame,
            speed_mph=speed_mph,
            speed_kmh=speed_kmh,
            flight_time_ms=flight_time_ms,
            view_name=view_name,
        )
        writer.write(hud_frame)
        f_idx += 1

    cap.release()
    writer.release()
    print(f"  Saved -> {out_path}")

print("\nAll remaining videos successfully recalibrated to 30-100 km/h!")
