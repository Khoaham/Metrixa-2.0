#!/usr/bin/env python3
import os
import sys
import time
import json
import gzip
import copy
import random
import requests
import unicodedata
from tqdm import tqdm
from pathlib import Path
from collections import deque

# ==========================================================
# =============== PART 1: AHO-CORASICK EXTRACTION ==========
# ==========================================================

def string_proc(a):
    if not isinstance(a, str):
        a = str(a)
    nfkd_form = unicodedata.normalize('NFKD', a)
    return "".join(c for c in nfkd_form if c.isalpha() or c.isdigit()).lower()

def delete_if_exists(path: Path):
    if path.exists():
        path.unlink()

def append_json_line(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.write("\n")

def _extract_strings(obj):
    out = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(_extract_strings(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_extract_strings(v))
    elif isinstance(obj, str):
        out.append(obj)
    return out

class PureAho:
    def __init__(self):
        self.nodes = [{'next': {}, 'fail': 0, 'out': []}]
    def add_word(self, word, value=None):
        node = 0
        for ch in word:
            nxt = self.nodes[node]['next'].get(ch)
            if nxt is None:
                nxt = len(self.nodes)
                self.nodes.append({'next': {}, 'fail': 0, 'out': []})
                self.nodes[node]['next'][ch] = nxt
            node = nxt
        self.nodes[node]['out'].append(value if value is not None else word)
    def make_automaton(self):
        q = deque()
        for ch, node in self.nodes[0]['next'].items():
            self.nodes[node]['fail'] = 0
            q.append(node)
        while q:
            r = q.popleft()
            for ch, u in list(self.nodes[r]['next'].items()):
                q.append(u)
                f = self.nodes[r]['fail']
                while f and ch not in self.nodes[f]['next']:
                    f = self.nodes[f]['fail']
                self.nodes[u]['fail'] = self.nodes[f]['next'].get(ch, 0)
                self.nodes[u]['out'].extend(self.nodes[self.nodes[u]['fail']]['out'])
    def iter(self, text):
        node = 0
        for i, ch in enumerate(text):
            while node and ch not in self.nodes[node]['next']:
                node = self.nodes[node]['fail']
            node = self.nodes[node]['next'].get(ch, 0)
            if self.nodes[node]['out']:
                for val in self.nodes[node]['out']:
                    yield i, val

def build_automaton_from_filter(filter_path: Path):
    with open(filter_path, "r", encoding="utf-8") as f:
        filter_data = json.load(f)
    raw_names = _extract_strings(filter_data)
    seen, norm_names = set(), []
    for name in raw_names:
        n = string_proc(name)
        if n and n not in seen:
            seen.add(n)
            norm_names.append(n)
    try:
        import ahocorasick
        A = ahocorasick.Automaton()
        for nm in norm_names:
            A.add_word(nm, nm)
        A.make_automaton()
        class Wrapper:
            def __init__(self, autom): self._a = autom
            def iter(self, text):
                for end_index, value in self._a.iter(text):
                    yield end_index, value
        print(f"Built pyahocorasick automaton with {len(norm_names)} patterns.")
        return Wrapper(A)
    except Exception:
        print("⚠️ pyahocorasick not available — using pure Python fallback.", file=sys.stderr)
        P = PureAho()
        for nm in norm_names:
            P.add_word(nm, nm)
        P.make_automaton()
        print(f"Built pure-Python automaton with {len(norm_names)} patterns.")
        return P

def split_payloads_from_record(record: dict):
    corpusid = str(record.get("corpusid") or record.get("corpus_id") or "UNKNOWN")
    meta_payload = copy.deepcopy(record)
    if "content" in meta_payload and isinstance(meta_payload["content"], dict):
        content_copy = meta_payload["content"].copy()
        content_copy.pop("text", None)
        meta_payload["content"] = content_copy
    text_payload = {"corpusid": corpusid, "text": record.get("content", {}).get("text", "")}
    return corpusid, meta_payload, text_payload

def load_ndjson_to_dict(path: Path, key_field: str = "corpusid"):
    out = {}
    if not path.exists(): return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            try: obj = json.loads(line)
            except json.JSONDecodeError: continue
            if not isinstance(obj, dict): continue
            key = str(obj.get(key_field) or obj.get("content", {}).get(key_field))
            if key: out[key] = obj
    return out

def load_ndjson_texts_to_dict(path: Path, key_field="corpusid", text_field="text"):
    out = {}
    if not path.exists(): return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            try: obj = json.loads(line)
            except json.JSONDecodeError: continue
            cid = str(obj.get(key_field))
            out[cid] = {"text": obj.get(text_field, "")}
    return out

def parse_annotations(info_dict: dict, raw_text_dict: dict):
    parsed_info = {}
    for corpusid, meta in tqdm(info_dict.items(), desc="Parsing info entries"):
        entry = copy.deepcopy(meta)
        content = entry.get("content", {})
        ann_fields = content.get("annotations")
        text = raw_text_dict.get(corpusid, {}).get("text", "")
        if isinstance(ann_fields, dict):
            new_ann = {}
            for field, val in ann_fields.items():
                if isinstance(val, str):
                    try: spans = json.loads(val)
                    except: new_ann[field] = val; continue
                elif isinstance(val, list): spans = val
                else: new_ann[field] = val; continue
                if isinstance(spans, list) and all(isinstance(s, dict) for s in spans):
                    snippets = []
                    for s in spans:
                        st, ed = s.get("start"), s.get("end")
                        snippet = text[st:ed] if isinstance(st, int) and isinstance(ed, int) else s.get("text", "")
                        snippets.append(snippet)
                    new_ann[field] = snippets if len(snippets) > 1 else snippets[0]
                else:
                    new_ann[field] = val
            entry.setdefault("content", {})["annotations"] = new_ann
        parsed_info[corpusid] = entry
    return parsed_info

def save_single_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def extract_and_parse(INPUT_PATH, FILTER_PATH, BASE_OUT, MAX_NOT_FOUND_SAVE=100):
    INFO_PATH = BASE_OUT / "info_combined.json"
    RAW_PATH = BASE_OUT / "raw_text_combined.json"
    NOT_FOUND_INFO = BASE_OUT / "info_not_found_combined.json"
    NOT_FOUND_RAW = BASE_OUT / "raw_text_not_found_combined.json"
    PARSED_INFO = BASE_OUT / "parsed_info_combined.json"
    PARSED_NOT_FOUND = BASE_OUT / "parsed_info_not_found_combined.json"

    for p in [INFO_PATH, RAW_PATH, NOT_FOUND_INFO, NOT_FOUND_RAW]:
        delete_if_exists(p)

    automaton = build_automaton_from_filter(FILTER_PATH)
    total, matched, not_found_seen = 0, 0, 0
    reservoir = []

    with gzip.open(INPUT_PATH, "rt", encoding="utf-8", errors="ignore") as fin:
        for line in tqdm(fin, desc="Scanning"):
            total += 1
            try: record = json.loads(line)
            except json.JSONDecodeError: continue
            line_norm = string_proc(line)
            found = any(True for _, _ in automaton.iter(line_norm))
            _, meta, text = split_payloads_from_record(record)
            if found:
                matched += 1
                append_json_line(INFO_PATH, meta)
                append_json_line(RAW_PATH, text)
            else:
                not_found_seen += 1
                if len(reservoir) < MAX_NOT_FOUND_SAVE:
                    reservoir.append((meta, text))
                else:
                    r = random.randrange(not_found_seen)
                    if r < MAX_NOT_FOUND_SAVE:
                        reservoir[r] = (meta, text)
    for meta, text in reservoir:
        append_json_line(NOT_FOUND_INFO, meta)
        append_json_line(NOT_FOUND_RAW, text)

    print(f"✅ Done scanning. Total={total}, matched={matched}")
    info_found = load_ndjson_to_dict(INFO_PATH)
    raw_found = load_ndjson_texts_to_dict(RAW_PATH)
    parsed = parse_annotations(info_found, raw_found)
    save_single_json(PARSED_INFO, parsed)

# ==========================================================
# =============== PART 2: SEMANTIC SCHOLAR API =============
# ==========================================================

DELAY = 1.2
BATCH_SIZE = 50
MAX_RETRIES = 5
MISSING_PATH = "/home/dtth/proj_paper/duck/data/missing_corpusid.json"

mapping = {}
true_mapping = {}
missing_dict = {}
invalid_rec = 0

def safe_post(url, headers, params, body, delay, retries=MAX_RETRIES):
    for attempt in range(retries):
        try:
            resp = requests.post(url, headers=headers, params=params, json=body)
            if resp.status_code == 429:
                wait = delay * (2 ** attempt)
                print(f"⚠️ Rate limit, retry in {wait:.1f}s...")
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                print(f"⚠️ HTTP {resp.status_code}: {resp.text}")
                time.sleep(delay)
                continue
            return resp
        except requests.exceptions.RequestException as e:
            wait = delay * (2 ** attempt)
            print(f"❌ Error: {e}, retrying in {wait:.1f}s...")
            time.sleep(wait)
    print("❌ Max retries exceeded.")
    return None

def build_api_mapping(input_json_path, output_mapping_path, api_key, chunk_size=BATCH_SIZE, delay=DELAY):
    global mapping
    with open(input_json_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    headers = {"x-api-key": api_key}
    all_ids = list(corpus.keys())
    total = len(all_ids)
    print(f"🔍 Mapping {total} corpus IDs...")
    for i in range(0, total, chunk_size):
        batch = all_ids[i:i+chunk_size]
        body = {"ids": [f"CorpusId:{cid}" for cid in batch]}
        params = {"fields": "paperId,corpusId"}
        resp = safe_post("https://api.semanticscholar.org/graph/v1/paper/batch", headers, params, body, delay)
        if not resp: continue
        for rec in resp.json():
            if rec and rec.get("paperId") and rec.get("corpusId"):
                mapping[str(rec["corpusId"])] = str(rec["paperId"])
        time.sleep(delay)
    with open(output_mapping_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)
    print(f"✅ Mapping complete: {len(mapping)} entries")

def enrich_with_semanticscholar(input_json_path, output_json_path, api_key, fields, output_map, missing_output_path=MISSING_PATH):
    global true_mapping, missing_dict
    with open(input_json_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    with open(output_map, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    true_mapping = {v: k for k, v in mapping.items()}
    headers = {"x-api-key": api_key}
    all_ids = list(corpus.keys())
    total = len(all_ids)
    print(f"🔍 Fetching data for {total} corpus...")
    for field in fields:
        print(f"🚀 Fetching field: {field}")
        for i in range(0, total, BATCH_SIZE):
            batch = all_ids[i:i+BATCH_SIZE]
            body = {"ids": [f"CorpusId:{cid}" for cid in batch]}
            params = {"fields": field}
            resp = safe_post("https://api.semanticscholar.org/graph/v1/paper/batch", headers, params, body, DELAY)
            if not resp: continue
            for rec in resp.json():
                if not rec or not rec.get("paperId"): continue
                paperid = str(rec["paperId"])
                corpus_id = true_mapping.get(paperid)
                if corpus_id not in corpus:
                    missing_dict[corpus_id] = {}
                    continue
                corpus[corpus_id][f"api_{field}"] = rec.get(field)
            time.sleep(DELAY)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)
    if missing_dict:
        with open(missing_output_path, "w", encoding="utf-8") as f:
            json.dump(missing_dict, f, indent=2, ensure_ascii=False)
    print(f"✅ Done! Saved enriched corpus to {output_json_path}")
#!/usr/bin/env python3
import os
from pathlib import Path

# === IMPORT YOUR FUNCTIONS ===
# make sure these are imported or defined in the same script
# from your_module import extract_and_parse, build_api_mapping, enrich_with_semanticscholar

# === CONFIG ===
INPUT_DIR = Path("/home/dtth/proj_paper/S2ORC_real")  # folder containing *.gz files
FILTER_PATH = Path("/home/dtth/proj_paper/duy/filter_v1.json")
BASE_OUT = Path("/home/dtth/proj_paper/duy/extracted_combined")
API_KEY = "kUTNILOIk5BhPQNXrYif3vQqdxguwE46KM3tWYJ3"
FIELDS = [
    "paperId",
    "corpusId",
    "url",
    "title",
    "abstract",
    "venue",
    "publicationVenue",
    "referenceCount",
    "citationCount",
    "influentialCitationCount",
    "isOpenAccess",
    "openAccessPdf",
    "fieldsOfStudy",
    "s2FieldsOfStudy",
    "publicationTypes",
    "publicationDate",
    "journal",
    "citationStyles",
    "authors",
    "year"
    ]

# === LOOP THROUGH ALL GZ FILES ===
for gz_file in sorted(INPUT_DIR.glob("*.gz")):
    folder_name = gz_file.stem  # e.g. "0000" from "0000.gz"
    out_dir = BASE_OUT / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Processing {gz_file.name} ===")

    try:
        # Step 1: extract and parse
        extract_and_parse(
            INPUT_PATH=gz_file,
            FILTER_PATH=FILTER_PATH,
            BASE_OUT=out_dir
        )

        # Step 2: build mapping
        parsed_info = out_dir / "parsed_info_combined.json"
        mapping_combined = out_dir / "mapping_combined.json"
        build_api_mapping(
            str(parsed_info),
            str(mapping_combined),
            API_KEY
        )

        # Step 3: enrich with Semantic Scholar
        output_combined = out_dir / "output_combined.json"
        enrich_with_semanticscholar(
            str(parsed_info),
            str(output_combined),
            API_KEY,
            FIELDS,
            str(mapping_combined)
        )

        print(f"✅ Done: {gz_file.name} → {out_dir}")

    except Exception as e:
        print(f"❌ Error processing {gz_file.name}: {e}")

print("\n🎉 All files processed successfully!")
