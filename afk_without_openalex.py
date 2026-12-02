import gzip
import json
import unicodedata
from tqdm import tqdm
from pathlib import Path
import copy

# ---------- CONFIG ----------
INPUT_PATH = Path("/home/dtth/proj_paper/duy/0000.gz")
FILTER_PATH = Path("/home/dtth/proj_paper/duy/filter_v1.json")
INFO_PATH = Path("/home/dtth/proj_paper/duy/extracted/info_without_openalex.json")        # content OUT of text
RAW_TEXT_PATH = Path("/home/dtth/proj_paper/duy/extracted/raw_text_without_openalex.json") # content IN text
# ----------------------------

def string_proc(a):
    if not isinstance(a, str):
        a = str(a)
    nfkd_form = unicodedata.normalize('NFKD', a)
    return "".join(c for c in nfkd_form if c.isalpha() or c.isdigit()).lower()

def _ensure_store(path: Path) -> dict:
    if not path.exists():
        return {}
    content = path.read_text().strip()
    if not content:
        return {}
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    return {}

def _save_store(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

def split_in_out_text(record: dict, info_path: Path = INFO_PATH, raw_path: Path = RAW_TEXT_PATH):
    """Split record into content OUT of 'text' vs content IN 'text' and save."""
    corpusid = str(record.get("corpusid") or record.get("corpus_id") or "UNKNOWN")

    # Content OUT of "text"
    meta_payload = copy.deepcopy(record)
    if "content" in meta_payload and isinstance(meta_payload["content"], dict):
        content_copy = meta_payload["content"].copy()
        content_copy.pop("text", None)   # remove text part
        meta_payload["content"] = content_copy

    # Content IN "text"
    text_payload = {"text": record.get("content", {}).get("text", "")}

    # Update info & raw_text files
    info_store = _ensure_store(info_path)
    raw_store = _ensure_store(raw_path)
    info_store[corpusid] = meta_payload
    raw_store[corpusid] = text_payload

    _save_store(info_path, info_store)
    _save_store(raw_path, raw_store)

# ----------------------------

# Load filter list
with open(FILTER_PATH, "r", encoding="utf-8") as f:
    filter_data = json.load(f)

total = 0
matched = 0

with gzip.open(INPUT_PATH, "rt", encoding="utf-8", errors="ignore") as fin:
    for line in tqdm(fin, desc="Processing", unit="lines"):
        total += 1
        line_norm = string_proc(line)

        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue

        found = False
        for school in filter_data:
            for name in school:
                name_norm = string_proc(name)
                if name_norm and name_norm in line_norm:
                    found = True
                    break
            if found:
                break

        if found:
            matched += 1
            split_in_out_text(record, INFO_PATH, RAW_TEXT_PATH)

print(f"\n✅ Finished")
print(f"Total scanned: {total}")
print(f"Matched records: {matched}")
print(f"📝 Metadata (out of text) → {INFO_PATH}")
print(f"📄 Text content (in text) → {RAW_TEXT_PATH}")
