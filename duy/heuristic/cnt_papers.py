import os
import gzip
import json
from tqdm import tqdm

S2ORC_DIR = "/home/dtth/proj_paper/S2ORC_real"
SHARD_JSON_DIR = "/home/dtth/proj_paper/duy/heuristic/corpus_ids"
START = 0
END = 508  # inclusive
OUT_PATH = "/home/dtth/proj_paper/duy/heuristic/shard_counts_summary.json"

def count_lines_in_gz(path):
    """Count non-empty lines in a .gz file (paper records)."""
    cnt = 0
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for _ in f:
                cnt += 1
    except FileNotFoundError:
        return None
    return cnt

def count_items_in_json(path):
    """Count items in a JSON array file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            arr = json.load(f)
            return len(arr)
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        return None

summary = []

for i in tqdm(range(START, END + 1), desc="Shards"):
    shard_id = f"{i:04d}"
    gz_path = os.path.join(S2ORC_DIR, f"{shard_id}.gz")
    json_path = os.path.join(SHARD_JSON_DIR, f"{shard_id}_corpus_ids.json")

    gz_count = count_lines_in_gz(gz_path)
    json_count = count_items_in_json(json_path)

    entry = {
        "shard": shard_id,
        "gz_path": gz_path,
        "gz_count": gz_count,           # None if file missing/unreadable
        "json_path": json_path,
        "json_count": json_count,       # None if file missing/unreadable
        "difference": None
    }

    if isinstance(gz_count, int) and isinstance(json_count, int):
        entry["difference"] = gz_count - json_count

    summary.append(entry)

# save summary
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, "w", encoding="utf-8") as out:
    json.dump(summary, out, indent=2, ensure_ascii=False)

print(f"Saved summary for {len(summary)} shards to {OUT_PATH}")
