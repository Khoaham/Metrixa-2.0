import json
from pathlib import Path

SUMMARY_PATH = Path("/home/dtth/proj_paper/duy/heuristic/shard_counts_summary.json")

def check_difference(summary_path):
    with summary_path.open("r", encoding="utf-8") as f:
        data = json.load(f)   # data is a LIST

    bad = []
    for entry in data:
        shard = entry.get("shard")
        diff = entry.get("difference", 0)
        if diff != 0:
            bad.append((shard, diff))

    if not bad:
        print("✅ All shards OK — no difference != 0 found.")
    else:
        print(f"⚠️ {len(bad)} shard(s) have difference != 0:")
        for shard, diff in bad:
            print(f"  {shard}: difference = {diff}")

if __name__ == "__main__":
    check_difference(SUMMARY_PATH)
