import os
import gzip
import json
import re
from tqdm import tqdm

# ===== CONFIG =====
INPUT_DIR = "/home/dtth/proj_paper/S2ORC_real"
OUTPUT_DIR = "/home/dtth/proj_paper/duy/heuristic/corpus_ids"
START_SHARD = 0
END_SHARD = 508  # inclusive

os.makedirs(OUTPUT_DIR, exist_ok=True)
regex_corpus = re.compile(r'"corpus', re.IGNORECASE)


def extract_corpus_ids(obj):
    """Recursively extract all corpusId values from unknown nested JSON."""
    results = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() == "corpusid":
                results.append(v)
            else:
                results.extend(extract_corpus_ids(v))
    elif isinstance(obj, list):
        for item in obj:
            results.extend(extract_corpus_ids(item))
    return results


def process_shard(shard_path):
    shard_name = os.path.basename(shard_path).replace(".gz", "")
    output_path = os.path.join(OUTPUT_DIR, f"{shard_name}_corpus_ids.json")

    corpus_ids = []
    with gzip.open(shard_path, "rt", encoding="utf-8") as f:
        for line in f:
            if "corpus" not in line:
                continue
            if not regex_corpus.search(line):
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            corpus_ids.extend(extract_corpus_ids(obj))

    # Save corpusIds as JSON list
    with open(output_path, "w", encoding="utf-8") as out:
        json.dump(corpus_ids, out, ensure_ascii=False, indent=2)

    return shard_name, len(corpus_ids)


def main():
    for i in tqdm(range(START_SHARD, END_SHARD + 1), desc="Processing shards"):
        shard_filename = f"{i:04d}.gz"  # zero-padded
        shard_path = os.path.join(INPUT_DIR, shard_filename)

        if not os.path.exists(shard_path):
            print(f"[SKIP] {shard_filename} does not exist")
            continue

        shard_name, count = process_shard(shard_path)
        print(f"[DONE] {shard_name}: extracted {count} corpusIds")


if __name__ == "__main__":
    main()
