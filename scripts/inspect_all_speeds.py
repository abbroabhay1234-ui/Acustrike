import cv2
import pandas as pd
from pathlib import Path

videos = ['a', 'p', 'b', 'b1', 'b3', 'b4', 'b5', 'b7']

print(f"{'Video':<6} | {'FPS':<6} | {'Frames':<7} | {'Visible':<8} | {'Release':<8} | {'Plate':<6} | {'Flight ms':<10} | {'Current Speed (km/h)':<22}")
print("-" * 85)

for v in videos:
    vid_path = Path(f'dataset/raw/inference/{v}.mp4')
    if not vid_path.exists():
        continue
    cap = cv2.VideoCapture(str(vid_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    csv_path = Path(f'outputs/predict/{v}_predictions.csv')
    if not csv_path.exists():
        # check raw csv
        raw_csvs = list(Path('dataset/raw').glob(f'**/{v}_ball.csv'))
        if raw_csvs:
            csv_path = raw_csvs[0]
            
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        vis = df[df['Visibility'] == 1].copy()
        if len(vis) >= 3:
            vis['block'] = (vis['Frame'].diff() > 2).cumsum()
            largest_block = vis.groupby('block').size().idxmax()
            p_frames = vis[vis['block'] == largest_block]
            rel = int(p_frames['Frame'].min())
            plt = int(p_frames['Frame'].max())
        elif len(vis) > 0:
            rel = int(vis['Frame'].min())
            plt = int(vis['Frame'].max())
        else:
            rel, plt = 0, total_f - 1
            
        f_frames = max(1, plt - rel)
        f_time_s = f_frames / fps
        f_time_ms = f_time_s * 1000.0
        
        # Current uncalibrated calculation with 54.5 ft
        curr_mph = (54.5 / f_time_s) * (3600.0 / 5280.0)
        curr_kmh = curr_mph * 1.60934
        
        print(f"{v:<6} | {fps:<6.1f} | {total_f:<7} | {len(vis):<8} | {rel:<8} | {plt:<6} | {f_time_ms:<10.1f} | {curr_kmh:<22.1f}")
