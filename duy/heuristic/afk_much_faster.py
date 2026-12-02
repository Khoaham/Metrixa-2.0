#!/usr/bin/env python3
import gzip
import json
import unicodedata
from tqdm import tqdm
from pathlib import Path
import copy
import os
from collections import deque
import random
import sys

# ---------- CONFIG ----------
INPUT_PATH = Path("/home/dtth/proj_paper/duy/0000.gz")
FILTER_PATH = Path("/home/dtth/proj_paper/duy/filter_v1.json")

BASE_OUT = Path("/home/dtth/proj_paper/duy/extracted")
INFO_PATH = BASE_OUT / "info_khoa.json"         # NDJSON (found metadata)
RAW_TEXT_PATH = BASE_OUT / "raw_text_khoa.json" # NDJSON (found text)

NOT_FOUND_INFO_PATH = BASE_OUT / "info_not_found_khoa.json"
NOT_FOUND_RAW_PATH  = BASE_OUT / "raw_text_not_found_khoa.json"

PARSED_INFO_PATH = BASE_OUT / "parsed_info.json"
PARSED_NOT_FOUND_PATH = BASE_OUT / "parsed_info_not_found.json"

MAX_NOT_FOUND_SAVE = 100
# ----------------------------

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
    # Append a single JSON object as one line (NDJSON)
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

# ---------- Aho-Corasick implementations ----------
class PureAho:
    """Pure-Python fallback Aho-Corasick automaton."""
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
    """Build automaton from filter JSON. Prefer pyahocorasick if available."""
    with open(filter_path, "r", encoding="utf-8") as f:
        filter_data = json.load(f)

    raw_names = _extract_strings(filter_data)
    # normalize and deduplicate
    seen = set()
    norm_names = []
    for name in raw_names:
        n = string_proc(name)
        if n and n not in seen:
            seen.add(n)
            norm_names.append(n)

    # Try to use fast C-backed pyahocorasick if available
    try:
        import ahocorasick  # module from pyahocorasick package
        A = ahocorasick.Automaton()
        for nm in norm_names:
            A.add_word(nm, nm)
        A.make_automaton()
        class Wrapper:
            def __init__(self, autom):
                self._a = autom
            def iter(self, text):
                for end_index, value in self._a.iter(text):
                    yield end_index, value
        print(f"Built pyahocorasick automaton with {len(norm_names)} patterns.")
        return Wrapper(A)
    except Exception:
        print("pyahocorasick not available — using pure-Python Aho-Corasick (slower).", file=sys.stderr)
        P = PureAho()
        for nm in norm_names:
            P.add_word(nm, nm)
        P.make_automaton()
        print(f"Built pure-Python automaton with {len(norm_names)} patterns.")
        return P

# ----------------------------
def split_payloads_from_record(record: dict):
    """Return (corpusid, meta_payload, text_payload) for this record."""
    corpusid = str(record.get("corpusid") or record.get("corpus_id") or "UNKNOWN")

    meta_payload = copy.deepcopy(record)
    if "content" in meta_payload and isinstance(meta_payload["content"], dict):
        content_copy = meta_payload["content"].copy()
        content_copy.pop("text", None)
        meta_payload["content"] = content_copy

    text_payload = {"corpusid": corpusid, "text": record.get("content", {}).get("text", "")}
    return corpusid, meta_payload, text_payload

# ----------------------------
# NDJSON loaders + parser (used later)
def load_ndjson_to_dict(path: Path, key_field: str = "corpusid"):
    out = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = None
            if isinstance(obj, dict):
                if key_field in obj:
                    key = str(obj.get(key_field))
                else:
                    # look for corpusid under content
                    if "content" in obj and isinstance(obj["content"], dict) and "corpusid" in obj["content"]:
                        key = str(obj["content"]["corpusid"])
            if not key:
                # skip entries without corpusid (parser expects mapping by corpusid)
                continue
            out[key] = obj
    return out

def load_ndjson_texts_to_dict(path: Path, key_field: str = "corpusid", text_field: str = "text"):
    out = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            cid = obj.get(key_field)
            if cid is None:
                continue
            cid = str(cid)
            out[cid] = {"text": obj.get(text_field, "")}
    return out

def parse_annotations(info_dict: dict, raw_text_dict: dict):
    parsed_info = {}
    for corpusid, meta in tqdm(info_dict.items(), desc="Parsing info entries", unit="entry"):
        entry = copy.deepcopy(meta)  # preserve everything
        content = entry.get("content", {})
        ann_fields = content.get("annotations")
        text = raw_text_dict.get(corpusid, {}).get("text", "") or ""

        if isinstance(ann_fields, dict):
            new_ann = {}
            for field_name, ann_value in ann_fields.items():
                if ann_value is None:
                    new_ann[field_name] = None
                    continue

                spans = None
                if isinstance(ann_value, (list, tuple)):
                    spans = ann_value
                elif isinstance(ann_value, str):
                    try:
                        spans = json.loads(ann_value)
                    except Exception:
                        new_ann[field_name] = ann_value
                        continue
                else:
                    new_ann[field_name] = ann_value
                    continue

                if isinstance(spans, list) and all(isinstance(s, dict) for s in spans):
                    snippets = []
                    for s in spans:
                        start = s.get("start")
                        end = s.get("end")
                        snippet = ""
                        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
                            snippet = text[start:end]
                        else:
                            snippet = s.get("text", "") or ""
                        snippets.append(snippet)
                    if len(snippets) == 1:
                        new_ann[field_name] = snippets[0]
                    else:
                        new_ann[field_name] = snippets
                else:
                    new_ann[field_name] = ann_value

            entry.setdefault("content", {})["annotations"] = new_ann
        else:
            entry.setdefault("content", {})["annotations"] = ann_fields

        parsed_info[corpusid] = entry
    return parsed_info

def save_single_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# ----------------------------
def main():
    # remove previous outputs once
    delete_if_exists(INFO_PATH)
    delete_if_exists(RAW_TEXT_PATH)
    delete_if_exists(NOT_FOUND_INFO_PATH)
    delete_if_exists(NOT_FOUND_RAW_PATH)
    # parsed outputs will be overwritten later by save_single_json

    automaton = build_automaton_from_filter(FILTER_PATH)

    total = 0
    matched = 0
    not_found_seen = 0
    # reservoir sampler (store tuples of (meta_payload, text_payload))
    reservoir = []

    with gzip.open(INPUT_PATH, "rt", encoding="utf-8", errors="ignore") as fin:
        for line in tqdm(fin, desc="Processing", unit="lines"):
            total += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # skip bad JSON lines
                continue

            # normalize line for matching (same normalization used for patterns)
            line_norm = string_proc(line)

            found = False
            for _end_idx, _val in automaton.iter(line_norm):
                found = True
                break

            if found:
                matched += 1
                _, meta_payload, text_payload = split_payloads_from_record(record)
                append_json_line(INFO_PATH, meta_payload)
                append_json_line(RAW_TEXT_PATH, text_payload)
            else:
                # reservoir sample for not-found
                not_found_seen += 1
                _, meta_payload, text_payload = split_payloads_from_record(record)
                if len(reservoir) < MAX_NOT_FOUND_SAVE:
                    reservoir.append((meta_payload, text_payload))
                else:
                    # replace with decreasing probability
                    r = random.randrange(not_found_seen)
                    if r < MAX_NOT_FOUND_SAVE:
                        reservoir[r] = (meta_payload, text_payload)

    # write reservoir to not-found NDJSON
    for meta_payload, text_payload in reservoir:
        append_json_line(NOT_FOUND_INFO_PATH, meta_payload)
        append_json_line(NOT_FOUND_RAW_PATH, text_payload)

    print("\n✅ Scan finished")
    print(f"Total scanned: {total}")
    print(f"Matched records: {matched}")
    print(f"Not-found seen: {not_found_seen}")
    print(f"Saved not-found (sampled): {len(reservoir)}")
    print(f"Found NDJSON: {INFO_PATH} , {RAW_TEXT_PATH}")
    print(f"Not-found NDJSON: {NOT_FOUND_INFO_PATH} , {NOT_FOUND_RAW_PATH}")

    # ----------------------------
    # Now parse annotations -> text for both found and not-found
    # ----------------------------
    # Found
    print("\n🔍 Converting annotation spans to text for FOUND → parsed_info.json ...")
    info_found = load_ndjson_to_dict(INFO_PATH)
    raw_found = load_ndjson_texts_to_dict(RAW_TEXT_PATH)
    parsed_found = parse_annotations(info_found, raw_found)
    save_single_json(PARSED_INFO_PATH, parsed_found)
    print(f"✅ Done. parsed_info saved to: {PARSED_INFO_PATH}")
    print(f"Parsed entries (found): {len(parsed_found)}")

    # Not found
    info_not = load_ndjson_to_dict(NOT_FOUND_INFO_PATH)
    raw_not = load_ndjson_texts_to_dict(NOT_FOUND_RAW_PATH)
    if info_not:
        print("\n🔍 Converting annotation spans to text for NOT FOUND → parsed_info_not_found.json ...")
        parsed_not = parse_annotations(info_not, raw_not)
        save_single_json(PARSED_NOT_FOUND_PATH, parsed_not)
        print(f"✅ Done. parsed_info_not_found saved to: {PARSED_NOT_FOUND_PATH}")
        print(f"Parsed entries (not found): {len(parsed_not)}")
    else:
        print("\nℹ️ No not-found entries to parse (file missing or empty).")

if __name__ == "__main__":
    main()
