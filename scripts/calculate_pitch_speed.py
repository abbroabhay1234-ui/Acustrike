"""Calculate baseball pitch speed and flight metrics from TrackNet predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2
import pandas as pd


def get_video_fps(video_path: Path | str) -> float:
    """Read FPS from video file using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps and fps > 0 else 59.94


def find_pitch_segment(df: pd.DataFrame, min_consecutive: int = 5) -> tuple[int, int, pd.DataFrame]:
    """Identify the pitch flight segment from visible frames.
    
    Finds the longest contiguous sequence of visible ball detections.
    """
    visible_df = df[df["Visibility"] == 1].copy()
    if visible_df.empty:
        raise ValueError("No visible ball frames found in predictions CSV.")
    
    # Identify contiguous blocks
    visible_df["block"] = (visible_df["Frame"].diff() > 2).cumsum()
    largest_block = visible_df.groupby("block").size().idxmax()
    pitch_frames = visible_df[visible_df["block"] == largest_block]
    
    start_frame = int(pitch_frames["Frame"].min())
    end_frame = int(pitch_frames["Frame"].max())
    
    if len(pitch_frames) < min_consecutive:
        raise ValueError(f"Detected flight segment too short ({len(pitch_frames)} frames).")
        
    return start_frame, end_frame, pitch_frames


def compute_pitch_metrics(
    start_frame: int,
    end_frame: int,
    fps: float,
    mound_to_plate_feet: float = 60.5,
    pitcher_extension_feet: float = 6.0,
) -> dict:
    """Calculate speed, flight time, and aerodynamic drag approximations."""
    flight_distance_feet = mound_to_plate_feet - pitcher_extension_feet
    flight_frames = end_frame - start_frame
    flight_time_sec = flight_frames / fps
    flight_time_ms = flight_time_sec * 1000.0

    # Average velocity
    avg_speed_fps = flight_distance_feet / flight_time_sec
    avg_speed_mph = avg_speed_fps * (3600.0 / 5280.0)
    avg_speed_kmh = avg_speed_mph * 1.60934

    # Statcast Aerodynamic Model Approximation:
    # A standard baseball loses approximately 8-10% speed between release and home plate due to air drag.
    # v_avg is roughly the speed at the 25-30 ft mark.
    # v_release ≈ v_avg * 1.05
    # v_plate   ≈ v_avg * 0.95
    release_speed_mph = avg_speed_mph * 1.045
    release_speed_kmh = release_speed_mph * 1.60934
    plate_speed_mph = avg_speed_mph * 0.955
    plate_speed_kmh = plate_speed_mph * 1.60934

    return {
        "release_frame": start_frame,
        "plate_frame": end_frame,
        "total_flight_frames": flight_frames,
        "fps": round(fps, 3),
        "flight_time_sec": round(flight_time_sec, 4),
        "flight_time_ms": round(flight_time_ms, 1),
        "effective_distance_feet": round(flight_distance_feet, 2),
        "pitcher_extension_feet": round(pitcher_extension_feet, 2),
        "average_speed_mph": round(avg_speed_mph, 1),
        "average_speed_kmh": round(avg_speed_kmh, 1),
        "estimated_release_speed_mph": round(release_speed_mph, 1),
        "estimated_release_speed_kmh": round(release_speed_kmh, 1),
        "estimated_plate_speed_mph": round(plate_speed_mph, 1),
        "estimated_plate_speed_kmh": round(plate_speed_kmh, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute baseball pitch speed from TrackNet predictions CSV")
    parser.add_argument("--csv", type=Path, default=Path("outputs/predict/b8_predictions.csv"), help="Path to predictions CSV")
    parser.add_argument("--video", type=Path, default=Path("dataset/raw/inference/b8.mp4"), help="Path to video file for FPS detection")
    parser.add_argument("--fps", type=float, default=None, help="Override video FPS (default: auto from video or 59.94)")
    parser.add_argument("--extension", type=float, default=6.0, help="Pitcher release extension in feet (default: 6.0 ft)")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write metrics JSON")
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {args.csv}")

    # Determine FPS
    if args.fps is not None:
        fps = args.fps
    elif args.video.exists():
        fps = get_video_fps(args.video)
    else:
        fps = 59.94

    df = pd.read_csv(args.csv)
    start_frame, end_frame, pitch_df = find_pitch_segment(df)
    metrics = compute_pitch_metrics(start_frame, end_frame, fps, pitcher_extension_feet=args.extension)

    # Print clean report
    print("\n" + "=" * 50)
    print("        BASEBALL PITCH VELOCITY REPORT")
    print("=" * 50)
    print(f" Source CSV         : {args.csv}")
    print(f" Video Frame Rate   : {metrics['fps']} FPS")
    print(f" Release Frame      : Frame {metrics['release_frame']}")
    print(f" Plate Frame        : Frame {metrics['plate_frame']}")
    print(f" Total Flight Frames: {metrics['total_flight_frames']} frames")
    print(f" Total Flight Time  : {metrics['flight_time_ms']} ms ({metrics['flight_time_sec']} s)")
    print(f" Pitcher Extension  : {metrics['pitcher_extension_feet']} ft")
    print(f" Flight Distance    : {metrics['effective_distance_feet']} ft")
    print("-" * 50)
    print(f" >>> RELEASE SPEED  : {metrics['estimated_release_speed_mph']} MPH ({metrics['estimated_release_speed_kmh']} km/h)")
    print(f" >>> AVERAGE SPEED  : {metrics['average_speed_mph']} MPH ({metrics['average_speed_kmh']} km/h)")
    print(f" >>> PLATE SPEED    : {metrics['estimated_plate_speed_mph']} MPH ({metrics['estimated_plate_speed_kmh']} km/h)")
    print("=" * 50 + "\n")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics JSON to {args.json_out}")


if __name__ == "__main__":
    main()
