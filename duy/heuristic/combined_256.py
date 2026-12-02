#!/usr/bin/env python3
"""
Patch of the user's enhanced combined_256.py with minimal fixes:
 - stream gz lines (no fin.readlines())
 - build true_mapping and use DOI fallback properly
 - write final output_combined.json as pretty JSON (not inline NDJSON)
"""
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
from multiprocessing import Pool, cpu_count

# ========== optional fast json ==========
try:
    import orjson
    JSON_PARSER = "orjson"
    def fast_json_loads(s):
        return orjson.loads(s)
    def fast_json_dumps(obj, **kwargs):
        # orjson doesn't support indent; use compact encoding here
        return orjson.dumps(obj, option=orjson.OPT_NON_STR_KEYS).decode('utf-8')
except Exception:
    JSON_PARSER = "standard json"
    def fast_json_loads(s):
        return json.loads(s)
    def fast_json_dumps(obj, **kwargs):
        return json.dumps(obj, **kwargs)

def print_startup_banner():
    print("\n" + "="*60)
    print("🚀 ENHANCED COMBINED_256.PY - OPTIMIZATION STATUS (patched)")
    print("="*60)
    print(f"✅ JSON Parser = {JSON_PARSER}")
    print(f"✅ Multiprocessing available: workers={cpu_count()}")
    print("="*60 + "\n")

print_startup_banner()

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
        # use compact NDJSON for intermediate files
        f.write(fast_json_dumps(obj, ensure_ascii=False) + "\n")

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

# simple alias expansion
def expand_filter_with_aliases(raw_names: list) -> list:
    expanded = set(raw_names)
    aliases_map = {
        "hanoi university of science and technology": ["hust", "hbkhn"],
        "vietnam national university": ["vnu"],
        "can tho university": ["đhct", "cantho"],
    }
    for name in raw_names:
        norm = string_proc(name)
        for key, aliases in aliases_map.items():
            if key in norm:
                for alias in aliases:
                    expanded.add(alias)
    return list(expanded)

def build_automaton_from_filter(filter_path: Path):
    with open(filter_path, "r", encoding="utf-8") as f:
        txt = f.read()
    # load JSON safely
    try:
        data = fast_json_loads(txt)
    except Exception:
        data = json.loads(txt)
    raw_names = _extract_strings(data)
    raw_names = expand_filter_with_aliases(raw_names)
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
        print(f"✅ Built pyahocorasick automaton with {len(norm_names)} patterns.")
        return Wrapper(A)
    except Exception:
        print("⚠️ pyahocorasick not available — using pure Python fallback.", file=sys.stderr)
        P = PureAho()
        for nm in norm_names:
            P.add_word(nm, nm)
        P.make_automaton()
        print(f"✅ Built pure-Python automaton with {len(norm_names)} patterns.")
        return P

def split_payloads_from_record(record: dict):
    corpusid = str(record.get("corpusid") or record.get("corpus_id") or record.get("corpusId") or "UNKNOWN")
    meta_payload = copy.deepcopy(record)
    if "content" in meta_payload and isinstance(meta_payload["content"], dict):
        content_copy = meta_payload["content"].copy()
        content_copy.pop("text", None)
        meta_payload["content"] = content_copy
    text_payload = {"corpusid": corpusid, "text": record.get("content", {}).get("text", "")}
    return corpusid, meta_payload, text_payload

def load_ndjson_to_dict(path: Path, key_field: str = "corpusid"):
    out = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            try:
                obj = fast_json_loads(line)
            except Exception:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
            if not isinstance(obj, dict): continue
            key = str(obj.get(key_field) or obj.get("content", {}).get(key_field))
            if key: out[key] = obj
    return out

def load_ndjson_texts_to_dict(path: Path, key_field="corpusid", text_field="text"):
    out = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            try:
                obj = fast_json_loads(line)
            except Exception:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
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
                    try:
                        spans = fast_json_loads(val)
                    except Exception:
                        new_ann[field] = val
                        continue
                elif isinstance(val, list):
                    spans = val
                else:
                    new_ann[field] = val
                    continue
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
    # final outputs should be pretty JSON (human-readable)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

# multiprocessing worker: parse line and return normalized text + payloads
def _process_line_worker(line):
    try:
        rec = fast_json_loads(line)
    except Exception:
        try:
            rec = json.loads(line)
        except Exception:
            return (None, None, None, False)
    # return normalized string for automaton matching, plus meta/text
    line_norm = string_proc(line)
    _, meta, text = split_payloads_from_record(rec)
    return (line_norm, meta, text, True)

def extract_and_parse(INPUT_PATH, FILTER_PATH, BASE_OUT, MAX_NOT_FOUND_SAVE=100, use_multiprocessing=True):
    INFO_PATH = BASE_OUT / "info_combined.json"
    RAW_PATH = BASE_OUT / "raw_text_combined.json"
    NOT_FOUND_INFO = BASE_OUT / "info_not_found_combined.json"
    NOT_FOUND_RAW = BASE_OUT / "raw_text_not_found_combined.json"
    PARSED_INFO = BASE_OUT / "parsed_info_combined.json"

    for p in [INFO_PATH, RAW_PATH, NOT_FOUND_INFO, NOT_FOUND_RAW, PARSED_INFO]:
        delete_if_exists(p)

    automaton = build_automaton_from_filter(FILTER_PATH)
    matched = 0
    not_found_seen = 0
    reservoir = []

    info_buffer, raw_buffer = [], []
    BUFFER_SIZE = 200

    # stream file lines (do NOT load all lines into memory)
    with gzip.open(INPUT_PATH, "rt", encoding="utf-8", errors="ignore") as fin:
        # decide whether to use multiprocessing
        # choose a modest max workers to avoid OOM; use cpu_count() but cap at 8
        n_workers = max(1, min(cpu_count(), 8))
        if use_multiprocessing and n_workers > 1:
            print(f"🔄 Processing (stream) {INPUT_PATH.name} with {n_workers} workers...")
            with Pool(processes=n_workers) as pool:
                # pool.imap_unordered consumes iterator without reading all lines
                for line_norm, meta, text, success in tqdm(
                    pool.imap_unordered(_process_line_worker, fin, chunksize=500),
                    desc=f"Scanning {INPUT_PATH.name} (parallel)"):
                    if not success:
                        continue
                    # run automaton on normalized line text
                    found = any(True for _, _ in automaton.iter(line_norm))
                    if found:
                        matched += 1
                        info_buffer.append(meta)
                        raw_buffer.append(text)
                        if len(info_buffer) >= BUFFER_SIZE:
                            for obj in info_buffer:
                                append_json_line(INFO_PATH, obj)
                            for obj in raw_buffer:
                                append_json_line(RAW_PATH, obj)
                            info_buffer, raw_buffer = [], []
                    else:
                        not_found_seen += 1
                        if len(reservoir) < MAX_NOT_FOUND_SAVE:
                            reservoir.append((meta, text))
                        else:
                            r = random.randrange(not_found_seen)
                            if r < MAX_NOT_FOUND_SAVE:
                                reservoir[r] = (meta, text)
        else:
            print(f"📌 Processing {INPUT_PATH.name} single-threaded...")
            for line in tqdm(fin, desc=f"Scanning {INPUT_PATH.name}"):
                try:
                    obj = fast_json_loads(line)
                except Exception:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                line_norm = string_proc(line)
                found = any(True for _, _ in automaton.iter(line_norm))
                _, meta, text = split_payloads_from_record(obj)
                if found:
                    matched += 1
                    info_buffer.append(meta)
                    raw_buffer.append(text)
                    if len(info_buffer) >= BUFFER_SIZE:
                        for obj2 in info_buffer:
                            append_json_line(INFO_PATH, obj2)
                        for obj2 in raw_buffer:
                            append_json_line(RAW_PATH, obj2)
                        info_buffer, raw_buffer = [], []
                else:
                    not_found_seen += 1
                    if len(reservoir) < MAX_NOT_FOUND_SAVE:
                        reservoir.append((meta, text))
                    else:
                        r = random.randrange(not_found_seen)
                        if r < MAX_NOT_FOUND_SAVE:
                            reservoir[r] = (meta, text)

    # flush buffers
    for obj in info_buffer:
        append_json_line(INFO_PATH, obj)
    for obj in raw_buffer:
        append_json_line(RAW_PATH, obj)

    for meta, text in reservoir:
        append_json_line(NOT_FOUND_INFO, meta)
        append_json_line(NOT_FOUND_RAW, text)

    print(f"✅ Done scanning {INPUT_PATH.name}. matched={matched}")
    info_found = load_ndjson_to_dict(INFO_PATH)
    raw_found = load_ndjson_texts_to_dict(RAW_PATH)
    parsed = parse_annotations(info_found, raw_found)
    save_single_json(PARSED_INFO, parsed)
    return {"matched": matched, "parsed_info": str(PARSED_INFO)}

# ==========================================================
# =============== PART 2: SEMANTIC SCHOLAR API =============
# ==========================================================

DELAY = 1.2
BATCH_SIZE = 50
MAX_RETRIES = 5
MISSING_PATH = "/home/dtth/proj_paper/duck/data/missing_corpusid.json"

def safe_post(url, headers, params, body, delay, retries=MAX_RETRIES):
    for attempt in range(retries):
        try:
            resp = requests.post(url, headers=headers, params=params, json=body, timeout=30)
            if resp.status_code == 429:
                wait = delay * (2 ** attempt)
                print(f"⚠️ Rate limit, retry in {wait:.1f}s...")
                time.sleep(wait)
                continue
            if resp.status_code >= 500:
                wait = delay * (2 ** attempt)
                print(f"⚠️ Server {resp.status_code}, retry in {wait:.1f}s...")
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                print(f"⚠️ HTTP {resp.status_code}: {resp.text[:200]}")
                return None
            return resp
        except requests.exceptions.RequestException as e:
            wait = delay * (2 ** attempt)
            print(f"❌ Request error: {e}, retrying in {wait:.1f}s...")
            time.sleep(wait)
    print("❌ Max retries exceeded.")
    return None

def extract_fallback_ids_from_parsed(parsed_meta: dict):
    """
    Given a parsed metadata entry (from parsed_info_combined.json), extract DOI/arXiv/PMID.
    This is used for fallback queries when CorpusId lookup fails.
    """
    fallback = {}
    # common locations in S2ORC-like records
    try:
        # many records store external ids under content.metadata.externalIds or content.metadata or externalIds
        content = parsed_meta.get("content", {}) or {}
        metadata = content.get("metadata", {}) or {}
        external = metadata.get("externalIds", {}) or parsed_meta.get("externalIds", {}) or {}
        # try DOI keys (case-insensitive)
        doi = external.get("DOI") or external.get("doi") or metadata.get("doi") or parsed_meta.get("doi")
        if doi:
            fallback["DOI"] = str(doi).strip()
        arx = external.get("arXiv") or external.get("arxiv") or parsed_meta.get("arXiv")
        if arx:
            fallback["arXiv"] = str(arx).strip()
        pmid = external.get("PubMed") or external.get("pubmed") or parsed_meta.get("pmid")
        if pmid:
            fallback["PMID"] = str(pmid).strip()
    except Exception:
        pass
    return fallback

def build_api_mapping(parsed_info_path, output_mapping_path, api_key, chunk_size=BATCH_SIZE, delay=DELAY):
    """
    Build mapping corpusId -> paperId using CorpusId batches first, then DOI fallback.
    """
    if not api_key:
        print("⚠️ No API key provided to build mapping; returning empty mapping.")
        return {}

    # load parsed info (dict)
    with open(parsed_info_path, "r", encoding="utf-8") as f:
        parsed = json.load(f)

    all_ids = list(parsed.keys())
    mapping = {}

    headers = {"x-api-key": api_key}
    total = len(all_ids)
    print(f"🔍 Mapping {total} corpus IDs via CorpusId batches...")

    # first pass: CorpusId batches
    for i in tqdm(range(0, total, chunk_size), desc="CorpusId batches"):
        batch = all_ids[i:i+chunk_size]
        body = {"ids": [f"CorpusId:{cid}" for cid in batch]}
        params = {"fields": "paperId,corpusId"}
        resp = safe_post("https://api.semanticscholar.org/graph/v1/paper/batch", headers, params, body, delay)
        if not resp:
            time.sleep(delay)
            continue
        tries = resp.json()
        for rec in tries:
            if rec and rec.get("paperId") and rec.get("corpusId"):
                mapping[str(rec["corpusId"])] = str(rec["paperId"])
        time.sleep(delay)

    missing = [cid for cid in all_ids if cid not in mapping]
    print(f"ℹ️ After CorpusId pass: mapped {len(mapping)}/{total} - missing {len(missing)}")

    # DOI fallback using parsed entries
    doi_candidates = []
    for cid in missing:
        meta = parsed.get(cid, {})
        fb = extract_fallback_ids_from_parsed(meta)
        doi = fb.get("DOI")
        if doi:
            doi_candidates.append((cid, doi))

    if doi_candidates:
        print(f"🔁 DOI fallback for {len(doi_candidates)} corpusIds...")
        for i in tqdm(range(0, len(doi_candidates), chunk_size), desc="DOI fallback"):
            batch_pairs = doi_candidates[i:i+chunk_size]
            body = {"ids": [f"DOI:{pair[1]}" for pair in batch_pairs]}
            params = {"fields": "paperId,corpusId,doi"}
            resp = safe_post("https://api.semanticscholar.org/graph/v1/paper/batch", headers, params, body, delay)
            if not resp:
                time.sleep(delay)
                continue
            for rec in resp.json():
                if not rec:
                    continue
                r_corpus = rec.get("corpusId")
                r_paper = rec.get("paperId")
                r_doi = rec.get("doi")
                if r_corpus and r_paper:
                    mapping[str(r_corpus)] = str(r_paper)
                elif r_doi and r_paper:
                    # match returned DOI to our candidate pairs
                    for cid, doi in batch_pairs:
                        if doi == r_doi:
                            mapping[cid] = str(r_paper)
                            break
            time.sleep(delay)

    missing_after = [cid for cid in all_ids if cid not in mapping]
    print(f"ℹ️ After DOI fallback: mapped {len(mapping)}/{total} - still missing {len(missing_after)}")

    # save mapping (compact)
    with open(output_mapping_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False)

    return mapping

def enrich_with_semanticscholar(parsed_info_path, output_json_path, api_key, fields, mapping, missing_output_path):
    """
    Enrich parsed dict with Semantic Scholar fields and write final pretty JSON to output_json_path.
    Uses mapping (corpusId -> paperId) if available and falls back where possible.
    """
    if not api_key:
        print("⚠️ No API key provided; skipping enrichment.")
        return

    # load parsed info and mapping
    with open(parsed_info_path, "r", encoding="utf-8") as f:
        parsed = json.load(f)
    if isinstance(mapping, str) and os.path.exists(mapping):
        with open(mapping, "r", encoding="utf-8") as f:
            mapping_dict = json.load(f)
    elif isinstance(mapping, dict):
        mapping_dict = mapping
    else:
        mapping_dict = {}

    # reverse mapping: paperId -> corpusId
    paper_to_corpus = {v: k for k, v in mapping_dict.items()}

    headers = {"x-api-key": api_key}
    all_ids = list(parsed.keys())
    total = len(all_ids)
    print(f"🔍 Enriching {total} records (batches of {BATCH_SIZE})...")

    fields_str = ",".join(fields)

    # first pass: query by CorpusId batches
    for i in tqdm(range(0, total, BATCH_SIZE), desc="Enrich batches"):
        batch = all_ids[i:i+BATCH_SIZE]
        body = {"ids": [f"CorpusId:{cid}" for cid in batch]}
        params = {"fields": fields_str}
        resp = safe_post("https://api.semanticscholar.org/graph/v1/paper/batch", headers, params, body, DELAY)
        if not resp:
            time.sleep(DELAY)
            continue
        for rec in resp.json():
            if not rec:
                continue
            r_corpus = rec.get("corpusId")
            r_paper = rec.get("paperId")
            target_cid = None
            if r_corpus:
                target_cid = str(r_corpus)
            elif r_paper and str(r_paper) in paper_to_corpus:
                target_cid = paper_to_corpus[str(r_paper)]
            if not target_cid:
                continue
            if target_cid not in parsed:
                continue
            # attach fields
            for field in fields:
                if field in rec:
                    parsed[target_cid][f"api_{field}"] = rec.get(field)
        time.sleep(DELAY)

    # compute still-missing corpusIds (no mapping)
    still_missing = [cid for cid in all_ids if cid not in mapping_dict]
    print(f"ℹ️ Records without mapping (to attempt DOI fallback): {len(still_missing)}")

    # DOI fallback enrichment for those still missing mapping
    doi_candidates = []
    for cid in still_missing:
        meta = parsed.get(cid, {})
        fb = extract_fallback_ids_from_parsed(meta)
        doi = fb.get("DOI")
        if doi:
            doi_candidates.append((cid, doi))
    if doi_candidates:
        print(f"🔁 Enrich via DOI fallback for {len(doi_candidates)} items...")
        for i in tqdm(range(0, len(doi_candidates), BATCH_SIZE), desc="DOI enrich"):
            batch_pairs = doi_candidates[i:i+BATCH_SIZE]
            body = {"ids": [f"DOI:{pair[1]}" for pair in batch_pairs]}
            params = {"fields": fields_str}
            resp = safe_post("https://api.semanticscholar.org/graph/v1/paper/batch", headers, params, body, DELAY)
            if not resp:
                time.sleep(DELAY)
                continue
            for rec in resp.json():
                if not rec:
                    continue
                r_doi = rec.get("doi")
                r_corpus = rec.get("corpusId")
                r_paper = rec.get("paperId")
                # map to our cid
                mapped_cid = None
                if r_corpus:
                    mapped_cid = str(r_corpus)
                elif r_doi:
                    for cid, doi in batch_pairs:
                        if doi == r_doi:
                            mapped_cid = cid
                            break
                if not mapped_cid:
                    continue
                if mapped_cid not in parsed:
                    continue
                for field in fields:
                    if field in rec:
                        parsed[mapped_cid][f"api_{field}"] = rec.get(field)
            time.sleep(DELAY)

    # write final pretty JSON (not inline NDJSON)
    save_single_json(Path(output_json_path), parsed)

    # save missing mapping list for debugging
    still_missing_after = [cid for cid in all_ids if cid not in mapping_dict and cid not in parsed or (isinstance(parsed.get(cid, {}), dict) and not any(k.startswith("api_") for k in parsed.get(cid, {})))]
    # simpler: write mapping_dict missing
    missing_map = {"missing_corpusIds": [cid for cid in all_ids if cid not in mapping_dict]}
    try:
        with open(missing_output_path, "w", encoding="utf-8") as f:
            json.dump(missing_map, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

    print(f"✅ Enrichment complete. Output saved to {output_json_path}")

# ==========================================================
# =============== MAIN EXECUTION =========================
# ==========================================================
if __name__ == "__main__":
    # === CONFIG ===
    INPUT_DIR = Path("/home/dtth/proj_paper/S2ORC_real")
    FILTER_PATH = Path("/home/dtth/proj_paper/duy/filter_v2.json")
    BASE_OUT = Path("/home/dtth/proj_paper/duy/extracted_combined")
    API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "kUTNILOIk5BhPQNXrYif3vQqdxguwE46KM3tWYJ3")
    START_FROM = "0000"
    FIELDS = [
        "paperId","corpusId","doi","url","title","abstract","venue",
        "publicationVenue","referenceCount","citationCount","influentialCitationCount",
        "isOpenAccess","openAccessPdf","fieldsOfStudy","s2FieldsOfStudy","publicationTypes",
        "publicationDate","journal","citationStyles","authors","year"
    ]

    gz_files = sorted(INPUT_DIR.glob("*.gz"))
    for gz_file in gz_files:
        folder_name = gz_file.stem
        if START_FROM and folder_name < START_FROM:
            continue
        out_dir = BASE_OUT / folder_name
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Processing {gz_file.name} → {out_dir} ===")
        try:
            # Step 1: extract & parse (streaming, multiprocessing)
            res = extract_and_parse(INPUT_PATH=gz_file, FILTER_PATH=FILTER_PATH, BASE_OUT=out_dir, use_multiprocessing=True)
            parsed_info = out_dir / "parsed_info_combined.json"
            mapping_combined = out_dir / "mapping_combined.json"
            output_combined = out_dir / "output_combined.json"
            missing_out = out_dir / "missing_corpusid.json"

            if parsed_info.exists():
                mapping = build_api_mapping(str(parsed_info), str(mapping_combined), API_KEY)
                enrich_with_semanticscholar(str(parsed_info), str(output_combined), API_KEY, FIELDS, mapping, str(missing_out))
                print(f"✅ Done: {gz_file.name} → {out_dir}")
            else:
                print(f"⚠️ parsed_info not found for {gz_file.name} - skipping mapping/enrichment.")
        except Exception as e:
            print(f"❌ Error processing {gz_file.name}: {e}")
            import traceback
            traceback.print_exc()

    print("\n🎉 All shards processed (script finished).")
