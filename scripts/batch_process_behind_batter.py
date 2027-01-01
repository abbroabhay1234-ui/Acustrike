"""Batch run TrackNet V3 inference, pitch speed calculation, and right-side KM/H HUD rendering on all behind batter videos."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tracknet.inference import VideoPredictionConfig, run_video_prediction
from scripts.calculate_pitch_speed import compute_pitch_metrics, find_pitch_segment, get_video_fps
from scripts.render_speed_overlay import process_video_speed_hud


def main() -> None:
    video_dir = Path(r"dataset/raw/match_behind_batter/video")
    out_dir = Path("outputs/predict")
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = Path("outputs/train/baseball_v3_tracker_20260919_211735/checkpoints/last.pt")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    videos = sorted(video_dir.glob("*.mp4"))
    print(f"Found {len(videos)} videos in {video_dir}: {[v.name for v in videos]}")

    results = []

    for idx, video_path in enumerate(videos, start=1):
        stem = video_path.stem
        print("\n" + "=" * 60)
        print(f"[{idx}/{len(videos)}] Processing {video_path.name}...")
        print("=" * 60)

        out_csv = out_dir / f"{stem}_predictions.csv"
        out_overlay = out_dir / f"{stem}_overlay.mp4"
        out_speed_video = out_dir / f"{stem}_overlay_speed.mp4"
        out_metrics = out_dir / f"{stem}_metrics.json"

        # 1. Video Inference
        print(f"-> Step 1: Running TrackNet V3 inference...")
        icfg = VideoPredictionConfig(
            video_path=video_path,
            checkpoint_path=checkpoint,
            output_csv=out_csv,
            output_video=out_overlay,
            model={"version": "v3", "sequence_length": 8},
            target_width=512,
            target_height=288,
            sequence_length=8,
            threshold=0.35,
            batch_size=4,
            device="auto",
            frame_index_base=0,
            trail_length=12,
            progress=True,
            verbose=True,
        )
        df = run_video_prediction(icfg)
        print(f"   Inference complete: {len(df)} frames, {len(df[df['Visibility'] == 1])} visible detections.")

        # 2. Compute pitch speed metrics
        print(f"-> Step 2: Computing pitch speed & telemetry...")
        fps = get_video_fps(video_path)
        try:
            start_f, end_f, _ = find_pitch_segment(df)
            metrics = compute_pitch_metrics(start_f, end_f, fps)
        except Exception as e:
            print(f"   Warning in pitch segment extraction: {e}")
            vis = df[df["Visibility"] == 1]
            start_f = int(vis["Frame"].min()) if len(vis) > 0 else 0
            end_f = int(vis["Frame"].max()) if len(vis) > 0 else len(df) - 1
            metrics = compute_pitch_metrics(start_f, max(start_f + 1, end_f), fps)

        with open(out_metrics, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"   Speed: {metrics['average_speed_kmh']} km/h | Flight: {metrics['flight_time_ms']} ms")

        # 3. Render KM/H Statcast Speed HUD
        print(f"-> Step 3: Rendering right-side KM/H HUD video...")
        process_video_speed_hud(
            input_video_path=out_overlay,
            output_video_path=out_speed_video,
            csv_path=out_csv,
            view_name="Behind Batter",
        )

        results.append({
            "video": video_path.name,
            "flight_time_ms": metrics["flight_time_ms"],
            "speed_kmh": metrics["average_speed_kmh"],
            "release_kmh": metrics["estimated_release_speed_kmh"],
            "visible_frames": len(df[df["Visibility"] == 1]),
            "output_video": str(out_speed_video),
        })

    print("\n" + "=" * 60)
    print("BATCH INFERENCE SUMMARY (BEHIND BATTER)")
    print("=" * 60)
    for r in results:
        print(f"{r['video']:<10} | {r['speed_kmh']:>5.1f} km/h (Release: {r['release_kmh']:>5.1f} km/h) | {r['flight_time_ms']:>5.1f} ms | {r['output_video']}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
