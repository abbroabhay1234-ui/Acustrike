"""Organize uploaded pitching videos into TrackNet match directories and generate initial labels."""

import shutil
from pathlib import Path
import pandas as pd
from tracknet.inference import VideoPredictionConfig, run_video_prediction

ROOT = Path(".")
RAW_DIR = ROOT / "dataset" / "raw"
INFERENCE_DIR = RAW_DIR / "inference"
CHECKPOINT = ROOT / "checkpoints" / "tracknet_v3_tracker.pt"

# Map videos to angles
CATEGORY_MAP = {
    "a.mp4": "match_side",
    "p.mp4": "match_behind_pitcher",
    "p1.mp4": "match_behind_pitcher",
    "b.mp4": "match_behind_batter",
    "b1.mp4": "match_behind_batter",
    "b3.mp4": "match_behind_batter",
    "b4.mp4": "match_behind_batter",
    "b5.mp4": "match_behind_batter",
    "b7.mp4": "match_behind_batter",
}

# Create match directories
for match_name in set(CATEGORY_MAP.values()):
    (RAW_DIR / match_name / "video").mkdir(parents=True, exist_ok=True)
    (RAW_DIR / match_name / "csv").mkdir(parents=True, exist_ok=True)

print("Starting video organization and annotation generation...")

for video_name, match_name in CATEGORY_MAP.items():
    src_video = INFERENCE_DIR / video_name
    if not src_video.exists():
        print(f"Skipping {video_name} (not found)")
        continue
    
    dest_video = RAW_DIR / match_name / "video" / video_name
    dest_csv = RAW_DIR / match_name / "csv" / f"{src_video.stem}_ball.csv"
    
    # Copy video if not already there
    if not dest_video.exists():
        shutil.copy2(src_video, dest_video)
        print(f"Copied {video_name} -> {dest_video}")
        
    # Check if we already have prediction
    existing_pred = ROOT / "outputs" / "predict" / f"{src_video.stem}_pred.csv"
    if existing_pred.exists():
        shutil.copy2(existing_pred, dest_csv)
        print(f"Using existing prediction for {dest_csv}")
        continue
        
    if dest_csv.exists():
        print(f"{dest_csv} already exists, skipping inference.")
        continue

    print(f"Running TrackNet V3 pseudo-labeling on {video_name}...")
    df = run_video_prediction(
        VideoPredictionConfig(
            video_path=dest_video,
            checkpoint_path=CHECKPOINT,
            output_csv=dest_csv,
            output_video=None,
            model={"version": "v3", "sequence_length": 8},
            target_width=512,
            target_height=288,
            sequence_length=8,
            threshold=0.35,
            batch_size=8,
            device="cpu",
            progress=False,
            verbose=False,
        )
    )
    visible_count = (df["Visibility"] == 1).sum()
    print(f"Generated {dest_csv}: {len(df)} frames ({visible_count} visible ball frames)")

print("\nDataset organization complete!")
