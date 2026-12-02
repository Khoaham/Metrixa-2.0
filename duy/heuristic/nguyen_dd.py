import json
import time
import requests

# ================= Configuration =================
API_KEY = "kUTNILOIk5BhPQNXrYif3vQqdxguwE46KM3tWYJ3"
INPUT_JSON = "/home/dtth/proj_paper/duy/heuristic/sematic_corpusID.json"
OUTPUT_JSON = "/home/dtth/proj_paper/duy/heuristic/papers_ndd.json"
MISSING_JSON = "missing_corpusid.json"

DELAY = 1.2
BATCH_SIZE = 50
MAX_RETRIES = 5
FIELDS = ["corpusId"]  # Add any Semantic Scholar fields you want
# =================================================

missing_dict = {}

def safe_post(url, headers, params, body, delay, retries=MAX_RETRIES):
    """Send POST request with retries and exponential backoff."""
    for attempt in range(retries):
        try:
            resp = requests.post(url, headers=headers, params=params, json=body)
            if resp.status_code == 429:  # rate limit
                wait = delay * (2 ** attempt)
                print(f"⚠️ Rate limit, retrying in {wait:.1f}s...")
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                print(f"⚠️ HTTP {resp.status_code}: {resp.text}")
                time.sleep(delay)
                continue
            return resp
        except requests.exceptions.RequestException as e:
            wait = delay * (2 ** attempt)
            print(f"❌ Request error: {e}, retrying in {wait:.1f}s...")
            time.sleep(wait)
    print("❌ Max retries exceeded.")
    return None

def enrich_corpus_with_api(input_json_path, output_json_path, api_key, fields):
    """Enrich a list of papers with api_corpusId and Semantic Scholar fields."""
    global missing_dict

    # Load papers (list of dicts)
    with open(input_json_path, "r", encoding="utf-8") as f:
        papers = json.load(f)

    corpus_ids = [str(p["corpusId"]) for p in papers]
    id_to_index = {str(p["corpusId"]): idx for idx, p in enumerate(papers)}

    headers = {"x-api-key": api_key}
    total = len(corpus_ids)
    print(f"🔍 Fetching data for {total} corpus IDs...")

    for i in range(0, total, BATCH_SIZE):
        batch = corpus_ids[i:i+BATCH_SIZE]
        body = {"ids": [f"CorpusId:{cid}" for cid in batch]}
        params = {"fields": ",".join(fields + ["corpusId"])}
        resp = safe_post("https://api.semanticscholar.org/graph/v1/paper/batch",
                         headers, params, body, DELAY)
        if not resp:
            continue

        for rec in resp.json():
            if not rec or not rec.get("corpusId"):
                continue
            cid = str(rec["corpusId"])
            if cid not in id_to_index:
                missing_dict[cid] = {}
                continue

            idx = id_to_index[cid]
            # Always add api_corpusId
            papers[idx]["api_corpusId"] = cid

            # Add other requested fields
            for field in fields:
                if rec.get(field):
                    papers[idx][f"api_{field}"] = rec.get(field)

        # Sleep once per batch
        time.sleep(DELAY)

    # Save enriched papers
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(papers, f, indent=2, ensure_ascii=False)

    # Save missing corpus IDs if any
    if missing_dict:
        with open(MISSING_JSON, "w", encoding="utf-8") as f:
            json.dump(missing_dict, f, indent=2, ensure_ascii=False)

    print(f"✅ Enrichment complete! Saved {len(papers)} papers to {output_json_path}")
    if missing_dict:
        print(f"⚠️ {len(missing_dict)} missing corpus IDs saved to {MISSING_JSON}")

# ================== Run the script ==================
if __name__ == "__main__":
    enrich_corpus_with_api(INPUT_JSON, OUTPUT_JSON, API_KEY, FIELDS)
