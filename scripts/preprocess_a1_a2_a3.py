from pathlib import Path
import json
import shutil
from tracknet.data.raw_reader import RawSequence
from tracknet.data.preprocessing import PreprocessConfig, process_raw_sequence
from tracknet.config import load_yaml

cfg_dict = load_yaml(Path("configs/preprocess.yaml"))["preprocess"]
pcfg = PreprocessConfig.from_mapping(cfg_dict)

manifest_path = pcfg.output_root / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"sequences": []}
existing_ids = {s["sequence_id"]: idx for idx, s in enumerate(manifest.get("sequences", []))}

for seq_name in ["a1", "a2", "a3"]:
    ext = ".MP4"
    video_path = Path(f"dataset/raw/match_behind_pitcher/video/{seq_name}{ext}")
    csv_path = Path(f"dataset/raw/match_behind_pitcher/csv/{seq_name}_ball.csv")
    
    seq = RawSequence(
        match_name="match_behind_pitcher",
        sequence_name=seq_name,
        video_path=video_path,
        annotation_path=csv_path
    )
    
    sid = f"match_behind_pitcher__{seq_name}"
    seq_root = pcfg.output_root / "sequences" / sid
    if seq_root.exists():
        shutil.rmtree(seq_root)
        
    print(f"Preprocessing {sid}...")
    meta = process_raw_sequence(seq, pcfg, seq_root)
    print(f"Done {sid}: {meta['processed_frame_count']} frames processed.")
    
    if sid in existing_ids:
        manifest["sequences"][existing_ids[sid]] = meta
    else:
        manifest["sequences"].append(meta)

# Save manifest
manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Updated manifest.json")

# Update train.txt
train_file = pcfg.output_root / "splits" / "train.txt"
train_lines = [line.strip() for line in train_file.read_text().splitlines() if line.strip()]
for seq_name in ["a1", "a2", "a3"]:
    sid = f"match_behind_pitcher__{seq_name}"
    if sid not in train_lines:
        train_lines.append(sid)
train_file.write_text("\n".join(sorted(train_lines)) + "\n", encoding="utf-8")
print("Updated train.txt with a1, a2, a3:", sorted(train_lines))
