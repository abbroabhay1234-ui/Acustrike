from pathlib import Path
import shutil
from tracknet.data.raw_reader import RawSequence
from tracknet.data.preprocessing import PreprocessConfig, process_raw_sequence
from tracknet.config import load_yaml

cfg_dict = load_yaml(Path("configs/preprocess.yaml"))["preprocess"]
pcfg = PreprocessConfig.from_mapping(cfg_dict)

seq = RawSequence(
    match_name="match_behind_pitcher",
    sequence_name="b7",
    video_path=Path("dataset/raw/match_behind_pitcher/video/b7.mp4"),
    annotation_path=Path("dataset/raw/match_behind_pitcher/csv/b7_ball.csv")
)

seq_root = pcfg.output_root / "sequences" / "match_behind_pitcher__b7"
if seq_root.exists():
    shutil.rmtree(seq_root)

meta = process_raw_sequence(seq, pcfg, seq_root)
print("Successfully preprocessed:", meta["sequence_id"], "with", meta["processed_frame_count"], "frames.")

# Clean up old match_behind_batter__b7 if exists
old_seq = pcfg.output_root / "sequences" / "match_behind_batter__b7"
if old_seq.exists():
    shutil.rmtree(old_seq)
    print("Removed old match_behind_batter__b7 sequence.")

# Update train.txt
train_file = pcfg.output_root / "splits" / "train.txt"
train_lines = [line.strip() for line in train_file.read_text().splitlines() if line.strip()]
if "match_behind_pitcher__b7" not in train_lines:
    train_lines.append("match_behind_pitcher__b7")
if "match_behind_batter__b7" in train_lines:
    train_lines.remove("match_behind_batter__b7")
train_file.write_text("\n".join(sorted(train_lines)) + "\n", encoding="utf-8")
print("Updated train.txt:", sorted(train_lines))

# Update val.txt
val_file = pcfg.output_root / "splits" / "val.txt"
val_lines = [line.strip() for line in val_file.read_text().splitlines() if line.strip()]
if "match_behind_batter__b7" in val_lines:
    val_lines.remove("match_behind_batter__b7")
val_file.write_text("\n".join(sorted(val_lines)) + "\n", encoding="utf-8")
print("Updated val.txt:", sorted(val_lines))
