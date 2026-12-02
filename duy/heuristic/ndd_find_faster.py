import json
import gzip
import os
from tqdm.auto import tqdm

# ================= Configuration =================
INPUT_PAPERS_JSON = "/home/dtth/proj_paper/duy/heuristic/sematic_corpusID.json"
S2ORC_GZ_DIR = "/home/dtth/proj_paper/S2ORC_real"
OUTPUT_JSON = "/home/dtth/proj_paper/duy/heuristic/s2orc_mapping.json"
# ==================================================

def find_key_fast(obj, key):
    """Fast nonrecursive key search"""
    stack = [obj]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if key in item:
                return item[key]
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return None

def search_corpus_ids(papers_json_path, s2orc_dir, output_path):
    # ---- Load search list ----
    with open(papers_json_path, "r", encoding="utf-8") as f:
        papers = json.load(f)

    corpus_to_titles = {}
    search_ids = set()

    for p in papers:
        cid = str(p["corpusId"])
        search_ids.add(cid)
        corpus_to_titles.setdefault(cid, []).append(p["title"])

    # ---- Scan S2ORC files ----
    gz_files = [os.path.join(s2orc_dir, f) 
                for f in os.listdir(s2orc_dir) if f.endswith(".gz")]

    found_mapping = {}

    for filename in tqdm(gz_files, desc="Processing .gz files"):
        with gzip.open(filename, "rt", encoding="utf-8") as f:
            for line in f:
                if not search_ids:
                    break

                line = line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                cid_val = find_key_fast(record, "corpusId")
                if cid_val is None:
                    continue

                cid = str(cid_val)
                if cid in search_ids:
                    for title in corpus_to_titles[cid]:
                        found_mapping[title] = cid
                    search_ids.remove(cid)

        if not search_ids:
            break

    # ---- Save output ----
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(found_mapping, f, indent=2, ensure_ascii=False)

    print(f"✅ Done. Found {len(found_mapping)} papers.")
    if search_ids:
        print(f"⚠️ {len(search_ids)} corpusIds not found.")

if __name__ == "__main__":
    search_corpus_ids(INPUT_PAPERS_JSON, S2ORC_GZ_DIR, OUTPUT_JSON)
