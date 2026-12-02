import json
import os
from glob import glob
from tqdm.auto import tqdm

# ================= CONFIG =====================
INPUT_DIR = "/home/dtth/proj_paper/duy/extracted_combined"                 # parent folder containing folders xxxx/
OUTPUT_DIR = "/home/dtth/proj_paper/duy/extracted_combined_merged"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "merge.json")
# ===============================================


def merge_all_json(input_dir, output_file):
    # Do NOT create the directory (user said it already exists)

    # find all matching files recursively
    pattern = os.path.join(input_dir, "**", "non_empty_aff_*.json")
    json_files = glob(pattern, recursive=True)

    print(f"🔍 Found {len(json_files)} JSON files to merge.\n")

    merged = {}

    for path in tqdm(json_files, desc="Merging JSON files"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

                # each file is expected to be: { "corpusId": {...}, ... }
                for cid, content in data.items():
                    if cid not in merged:
                        merged[cid] = content
                    else:
                        # safe merge when cid already exists
                        for k, v in content.items():
                            if k not in merged[cid]:
                                merged[cid][k] = v

        except Exception as e:
            print(f"⚠️ Error reading {path}: {e}")

    # Save final merged output
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Merge complete! Saved {len(merged)} entries to {output_file}")


# ================= RUN =================
if __name__ == "__main__":
    merge_all_json(INPUT_DIR, OUTPUT_FILE)
