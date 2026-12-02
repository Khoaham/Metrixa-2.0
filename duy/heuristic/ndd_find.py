import json
import os
import glob
from tqdm.auto import tqdm

# ================ Configuration =================
INPUT_PAPERS_JSON = "/home/dtth/proj_paper/duy/heuristic/sematic_corpusID.json"
SHARD_IDS_DIR = "/home/dtth/proj_paper/duy/heuristic/corpus_ids"   # folder with xxxx_corpus_ids.json
OUTPUT_JSON = "/home/dtth/proj_paper/duy/heuristic/s2orc_mapping.json"
# =================================================

def load_all_shard_ids(shard_dir):
    """Load all corpus ids from shard json files into a set for O(1) lookups."""
    id_files = sorted(glob.glob(os.path.join(shard_dir, "*_corpus_ids.json")))
    all_ids = set()
    for p in tqdm(id_files, desc="Loading shard id files"):
        try:
            with open(p, "r", encoding="utf-8") as f:
                arr = json.load(f)
                # normalize to str for consistent comparison
                for x in arr:
                    all_ids.add(str(x))
        except Exception as e:
            print(f"⚠️ Failed to load {p}: {e}")
    return all_ids

def search_corpus_ids(papers_json_path, shard_ids_dir, output_path):
    # load target papers
    with open(papers_json_path, "r", encoding="utf-8") as f:
        papers = json.load(f)

    # build set of available ids from shard files
    available_ids = load_all_shard_ids(shard_ids_dir)
    print(f"ℹ️ Loaded {len(available_ids)} unique corpus ids from shards.")

    found_mapping = {}
    missing = []

    for p in papers:
        cid = str(p.get("corpusId"))
        if cid in available_ids:
            found_mapping[p["title"]] = cid
        else:
            missing.append({"title": p.get("title"), "corpusId": cid})

    # write mapping and optionally missing file next to output
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(found_mapping, f, indent=2, ensure_ascii=False)

    missing_path = os.path.join(os.path.dirname(output_path), "s2orc_missing.json")
    with open(missing_path, "w", encoding="utf-8") as f:
        json.dump(missing, f, indent=2, ensure_ascii=False)

    print(f"✅ Done! Found {len(found_mapping)} papers. Missing {len(missing)} papers.")
    print(f"Saved mapping -> {output_path}")
    print(f"Saved missing  -> {missing_path}")

if __name__ == "__main__":
    search_corpus_ids(INPUT_PAPERS_JSON, SHARD_IDS_DIR, OUTPUT_JSON)
