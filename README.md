# Acustrike: Baseball Trajectory & Pitch Analysis

Acustrike is a PyTorch and computer-vision pipeline for detecting baseballs in video, extracting frame-by-frame trajectories, estimating pitch speed, and rendering annotated MP4 overlays. It includes V1-V5 model implementations alongside baseball-focused preprocessing, inference, speed-analysis, and visualization utilities.

> **Scope of speed estimates:** Pitch speed is calculated from detected flight time and an assumed effective pitch distance. Release and plate speeds use a simple drag approximation; they are estimates, not radar or Statcast measurements.

## Contents

- [Highlights](#highlights)
- [Model support](#model-support)
- [Download checkpoints and videos](#download-checkpoints-and-videos)
- [Preview finalized outputs](#preview-finalized-outputs)
- [Install](#install)
- [Repository layout](#repository-layout)
- [Prepare data](#prepare-data)
- [Train](#train)
- [Run inference](#run-inference)
- [Calculate pitch metrics](#calculate-pitch-metrics)
- [Render overlays](#render-overlays)
- [Inspect checkpoints](#inspect-checkpoints)
- [Outputs and tests](#outputs-and-tests)

## Highlights

- Acustrike V3 and V5 configurations for baseball tracking, plus V1, V2, and V4 implementations.
- Frame-preserving predictions with visibility and ball-center coordinates.
- Pitch flight-time and average/release/plate speed estimates in MPH and km/h.
- OpenCV utilities for speed HUDs, strike-zone overlays, trajectory visualization, and candidate inspection.
- Training logs, evaluation summaries, scripts, and configuration-driven workflows.

## Model support

| Model | Repository implementation | Typical input |
| --- | --- | --- |
| Acustrike V3 tracker | `tracknet.models.tracknet_v3.TrackNetV3Tracker` | 8-frame temporal window |
| Acustrike V5 | `tracknet.models.tracknet_v5.TrackNetV5` | 3-frame temporal window |
| Acustrike V1, V2, V4 | `tracknet.models` | See model and evaluation configs |

The baseball V5 configuration is `configs/train_v5_baseball.yaml`; the V3 tracker configuration is `configs/train_v3_tracker.yaml`. Check the selected config before starting a run: it defines the data splits, output location, model settings, and training schedule.

## Download checkpoints and videos

Download the shared files from the Drive folders:

- **PyTorch checkpoints (`.pt`)** — [Open the checkpoints folder](https://drive.google.com/drive/folders/1tYhqd8fayZVxdyW0mC3uyiMP5QaVpkyY?usp=sharing). Download the checkpoint you intend to use and place it in the repository's `checkpoints/` directory.
- **MP4 videos and rendered outputs** — [Open the video outputs folder](https://drive.google.com/drive/folders/1WgbhP5SX_CiTp75rGvHOqpxshvckBKkW?usp=sharing). Download input clips or view the shared rendered MP4 files.

Keep downloaded data and model weights local; large media and `.pt` files are excluded from Git. Inference configs need the exact local video and checkpoint paths.

## Preview finalized outputs

Before installing dependencies or running the pipeline, you can review the [finalized MP4 outputs](https://drive.google.com/drive/folders/1WgbhP5SX_CiTp75rGvHOqpxshvckBKkW?usp=sharing). This folder contains the completed video outputs from project runs, so you can see the results the pipeline produces before setting up the environment.

## Install

The project targets Python 3.11. In the maintained conda environment:

```bash
conda activate tracknet
pip install -r requirements.txt
pip install -e .
```

Inspect available compute devices:

```bash
python -m tracknet.tools.hardware
```

## Repository layout

```text
configs/                         YAML configs for training, preprocessing, inference, and evaluation
dataset/raw/                     Local source videos and annotations (ignored by Git)
dataset/processed/               Generated frames, annotations, and splits (ignored by Git)
checkpoints/                     Downloaded .pt model checkpoints (ignored by Git)
outputs/train/                   Local training runs and checkpoints (ignored by Git)
outputs/predict/                 Prediction CSVs and rendered MP4s (ignored by Git)
scripts/                         Baseball speed, overlay, and data utilities
tracknet/                        Acustrike models, data pipeline, training, and inference
model_results/                   Tracked training summaries and evaluation reports
tests/                           Synthetic tests
```

## Prepare data

Raw video and annotation paths are organized by camera/view. For example:

```text
dataset/raw/
  match_behind_pitcher/
    video/
      a1.MP4
      b7.mp4
    csv/
      a1_ball.csv
      b7_ball.csv
  match_behind_batter/
    video/
    csv/
  match_side/
    video/
    csv/
```

Annotation CSVs use the columns `Frame,Visibility,X,Y`. `Visibility` is `1` when the ball is visible; invisible coordinates are conventionally `-1,-1`. If using the repository's existing processed dataset, it lives under `dataset/processed/tracknet_dataset_512x288/`.

Run configured preprocessing when you need to build or refresh the processed dataset:

```bash
python -m tracknet.tools.preprocess --config configs/preprocess.yaml
```

## Train

Run training with a repository config:

```bash
python -m tracknet.tools.train --config configs/train_v5_baseball.yaml
```

The V3 tracker config is also available:

```bash
python -m tracknet.tools.train --config configs/train_v3_tracker.yaml
```

Review `dataset` splits and `train` settings in the selected YAML before training. Runs are saved under `outputs/train/<experiment>_<timestamp>/`, including resolved configuration, metrics, logs, and checkpoints.

## Run inference

Edit `configs/predict_video.yaml` to point to a local video and compatible checkpoint. For V3, the config should identify the V3 model and its 8-frame sequence length; change both the checkpoint and input path as needed:

```yaml
inference:
  video_path: dataset/raw/match_behind_pitcher/video/b7.mp4
  checkpoint_path: checkpoints/tracknet_v3_tracker.pt
  model:
    version: v3
    sequence_length: 8
  output_csv: outputs/predict/b7_predictions.csv
  output_video: outputs/predict/b7_overlay.mp4
  sequence_length: 8
  device: auto
```

Run the configured prediction:

```bash
python -m tracknet.tools.predict_video --config configs/predict_video.yaml
```

The CSV contains one row per frame, with columns `Frame,Visibility,X,Y`; coordinates are in the source video's coordinate system. The optional output video is a tracking overlay. Check that the checkpoint architecture and config model version match.

## Calculate pitch metrics

Calculate pitch flight and speed metrics from a prediction CSV. Provide the matching video to read its frame rate, or pass `--fps` explicitly:

```bash
python -m scripts.calculate_pitch_speed \
  --csv outputs/predict/b7_predictions.csv \
  --video dataset/raw/match_behind_pitcher/video/b7.mp4 \
  --json-out outputs/predict/b7_metrics.json
```

The script reports release and plate frames, flight duration, average speed, and approximate release/plate speed. It assumes a 60.5 ft mound-to-plate distance and 6 ft pitcher extension by default; adjust with `--extension` if appropriate. The drag adjustment is a heuristic. Verify results against an independent speed measurement before treating them as ground truth.

## Render overlays

Add a speed HUD to a video using the predictions CSV:

```bash
python -m scripts.render_speed_overlay \
  --video outputs/predict/b7_overlay.mp4 \
  --csv outputs/predict/b7_predictions.csv \
  --out outputs/predict/b7_overlay_speed.mp4 \
  --view "Behind Pitcher"
```

Strike-zone and trajectory rendering utilities are in `scripts/render_strikezone_overlays.py` and `scripts/render_v5_trajectory_speed_only.py`. Video paths and pitch/zone settings are configured in the scripts and `configs/strike_zones.json`.

## Inspect checkpoints

Checkpoints produced by this project are dictionaries containing metadata and a `model_state_dict`; full training checkpoints may also contain optimizer and scheduler state. Prefer CPU loading and `weights_only=True` when inspecting a trusted checkpoint that contains tensors and basic metadata:

```python
from pathlib import Path
import torch

path = Path("checkpoints/Acustrike_best.pt")
checkpoint = torch.load(path, map_location="cpu", weights_only=True)

print("Checkpoint type:", type(checkpoint).__name__)
if isinstance(checkpoint, dict):
    print("Top-level keys:", list(checkpoint))
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    if isinstance(state, dict):
        print("Weight tensors:", len(state))
        for name, value in list(state.items())[:10]:
            shape = tuple(value.shape) if hasattr(value, "shape") else "-"
            print(f"{name}: {shape}")
```

Only load checkpoint files from sources you trust. Avoid `weights_only=False` for untrusted files: general Python pickle loading can execute code. If a checkpoint uses a custom serialized object, use only files you trust and inspect the project's `tracknet/training/checkpoint.py` loading utilities.

To inspect the contents of a ZIP-based `.pt` archive without loading its pickle:

```python
from zipfile import ZipFile, is_zipfile

path = "checkpoints/tracknet_v3_tracker.pt"
if is_zipfile(path):
    with ZipFile(path) as archive:
        print("\n".join(archive.namelist()[:30]))
else:
    print("This checkpoint is not a ZIP archive.")
```

## Outputs and tests

Typical inference artifacts are written to `outputs/predict/`:

```text
<clip>_predictions.csv
<clip>_metrics.json
<clip>_overlay.mp4
<clip>_overlay_speed.mp4
```

Run the synthetic test suite:

```bash
python -m pytest -q
```

Evaluation summaries and training reports are tracked under `model_results/`. Raw videos, generated processed data, downloaded checkpoints, and local outputs are intentionally not committed.
