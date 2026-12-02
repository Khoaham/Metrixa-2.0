import os
import json

BASE_DIR = "/home/dtth/proj_paper/duy/extracted_combined"
START = 0
END = 508

OUTPUT_LOG = "/home/dtth/proj_paper/duy/missing_externalids_report.txt"

def contains_key(obj, target_key):
    """Recursively search for a key in a JSON-like structure."""
    if isinstance(obj, dict):
        if target_key in obj:
            return True
        for v in obj.values():
            if contains_key(v, target_key):
                return True

    elif isinstance(obj, list):
        for item in obj:
            if contains_key(item, target_key):
                return True

    return False


missing_shards = set()  # avoid duplicates

for i in range(START, END + 1):
    shard = f"0{i:03d}"
    json_path = os.path.join(BASE_DIR, shard, "output_combined.json")

    if not os.path.exists(json_path):
        print(f"⚠️ File missing: {json_path}")
        continue

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ JSON error in {json_path}: {e}")
        continue

    # Check whether ANY tree in the shard lacks externalIds
    for paper_data in data.values():
        if not contains_key(paper_data, "externalids"):
            missing_shards.add(shard)
            break  # no need to check remaining papers in shard


# ============================
# Write to log file
# ============================

with open(OUTPUT_LOG, "w", encoding="utf-8") as log:
    log.write("Shards missing externalIds:\n")
    log.write("===================================\n\n")

    for shard in sorted(missing_shards):
        log.write(f"{shard}\n")

print(f"✅ Done! Missing shards saved to: {OUTPUT_LOG}")
print(f"Total missing shards: {len(missing_shards)}")
