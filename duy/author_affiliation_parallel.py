#!/usr/bin/env python3
"""
Utility that combines external identifiers from <shard>/output_combined.json,
downloads landing pages behind the IDs, and asks an LLM to summarize author affiliations.

Example:
    python author_affiliation_parallel.py \
        --shard 0xxx \
        --api-key .... \
        --max-papers 5
"""
from __future__ import annotations
import sys     
import argparse
import concurrent.futures
import json
import logging
import os
import textwrap
import time
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urljoin
from tqdm import tqdm

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Global configuration (no DEFAULT_SHARD; CLI provides shard)
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).parent.resolve()

# Env defaults (can be overridden by CLI)
LLM_API_KEY = os.environ.get("LLM_API_KEY")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "x-ai/grok-4.1-fast")
LLM_ENDPOINT = os.environ.get("LLM_ENDPOINT", "https://openrouter.ai/api/v1/chat/completions")

PROMPT_TEXT_LIMIT = 500000
CHUNK_SIZE = 10

ID_URL_BUILDERS = {
    "doi": lambda value: f"https://doi.org/{value}",
    "arxiv": lambda value: f"https://arxiv.org/html/{value}",
    "pubmed": lambda value: f"https://pubmed.ncbi.nlm.nih.gov/{value}/",
    "pubmedcentral": lambda value: f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{value}/",
    "dblp": lambda value: f"https://dblp.org/rec/{value}",
    "acl": lambda value: f"https://aclanthology.org/{value}/",
    "mag": lambda value: f"https://openalex.org/W{value}",
}

LOGGER = logging.getLogger("author_affiliation_extractor")

# ---------------------------------------------------------------------------
# Vietnamese institution list
# ---------------------------------------------------------------------------

def load_vietnamese_institutions(path: Path) -> List[str]:
    if not path.exists():
        LOGGER.warning("Vietnamese institution list not found at %s", path)
        return []

    try:
        data = json.load(path.open("r", encoding="utf-8"))
    except json.JSONDecodeError as exc:
        LOGGER.warning("Failed to parse %s: %s", path, exc)
        return []

    names: List[str] = []
    seen = set()

    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, list):
                for name in entry:
                    name = str(name).strip()
                    if name and name not in seen:
                        seen.add(name)
                        names.append(name)
            elif isinstance(entry, str):
                name = entry.strip()
                if name and name not in seen:
                    seen.add(name)
                    names.append(name)

    return names


VIET_FILTER_PATH = SCRIPT_DIR / "filter_v1.json"
VIETNAMESE_SCHOOLS = load_vietnamese_institutions(VIET_FILTER_PATH)
VIETNAMESE_SCHOOLS_TEXT = "\n".join(f"- {name}" for name in VIETNAMESE_SCHOOLS)

# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def configure_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s %(message)s")


def load_json_records(paths: Sequence[Path]) -> Iterable[Tuple[str, dict]]:
    for path in paths:
        try:
            data = json.load(path.open("r", encoding="utf-8"))
        except json.JSONDecodeError as exc:
            LOGGER.error("Failed to parse %s: %s", path, exc)
            continue

        for pid, record in data.items():
            if isinstance(record, dict):
                yield str(pid), record


def build_chunks(records: Sequence[Tuple[str, dict]], chunk_size: int) -> List[List[Tuple[str, dict]]]:
    chunks = []
    current = []

    for item in records:
        current.append(item)
        if len(current) == chunk_size:
            chunks.append(current)
            current = []

    if current:
        chunks.append(current)

    return chunks


def normalize_text(value: str) -> str:
    return " ".join(value.split())


def collect_author_names(record: dict) -> List[str]:
    candidates: List[str] = []
    sources = [
        record.get("authors"),
        record.get("content", {}).get("annotations", {}).get("author"),
        record.get("body", {}).get("annotations", {}).get("author"),
    ]

    for entry in sources:
        if not entry:
            continue
        if isinstance(entry, list):
            candidates.extend(str(v).strip() for v in entry if v)
        else:
            candidates.append(str(entry).strip())

    seen = set()
    out = []
    for name in candidates:
        clean = normalize_text(name)
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)

    return out


def extract_external_ids(record: dict) -> Dict[str, str]:
    containers = []
    if isinstance(record.get("externalids"), dict):
        containers.append(record["externalids"])

    oa = record.get("openaccessinfo", {}).get("externalids")
    if isinstance(oa, dict):
        containers.append(oa)

    merged: Dict[str, str] = {}
    for c in containers:
        for key, value in c.items():
            if value:
                merged[key.lower()] = str(value).strip()

    return merged


def resolve_arxiv_html_url(arxiv_id: str, session: requests.Session) -> Optional[str]:
    abs_url = f"https://arxiv.org/abs/{arxiv_id}"

    try:
        response = session.get(abs_url, timeout=45)
        response.raise_for_status()
    except requests.RequestException as exc:
        LOGGER.warning("Failed to resolve arXiv HTML for %s: %s", arxiv_id, exc)
        return None

    soup = BeautifulSoup(response.text, "html.parser")
    for link in soup.find_all("a", href=True):
        text = link.get_text(strip=True)
        if text and "html" in text.lower():
            return urljoin(abs_url, link["href"].strip())

    return None


def build_candidate_urls(record: dict, external_ids: Dict[str, str], session: requests.Session) -> List[str]:
    urls: List[str] = []

    # 1. arXiv HTML
    arxiv_id = external_ids.get("arxiv")
    if arxiv_id:
        html = resolve_arxiv_html_url(arxiv_id, session)
        if html:
            urls.append(html)

    # 2. other ID URLs
    for key, value in external_ids.items():
        if key == "arxiv":
            continue
        builder = ID_URL_BUILDERS.get(key)
        if builder:
            urls.append(builder(value))

    # 3. openaccess URL
    open_url = record.get("openaccessinfo", {}).get("url")
    if open_url:
        urls.append(open_url)

    dedup = []
    seen = set()
    for u in urls:
        if u and u not in seen:
            seen.add(u)
            dedup.append(u)

    return dedup


def fetch_html(url: str, session: requests.Session) -> Optional[str]:
    try:
        r = session.get(url, timeout=45)
        r.raise_for_status()
        return r.text
    except requests.RequestException as exc:
        LOGGER.warning("Failed to download %s: %s", url, exc)
        return None


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return "\n".join(s.strip() for s in soup.stripped_strings if s)


def gather_context_text(record: dict, urls: List[str], session: requests.Session, max_sources: int = 3) -> List[Dict[str, str]]:
    out = []

    for url in urls:
        if len(out) >= max_sources:
            break
        html = fetch_html(url, session)
        if not html:
            continue
        txt = html_to_text(html)
        if txt:
            out.append({"url": url, "text": txt})

    # fallback
    if not out:
        for path in [
            ("body", "text"),
            ("content", "annotations", "abstract"),
            ("content", "annotations", "body_text"),
        ]:
            value = record
            for part in path:
                value = value.get(part) if isinstance(value, dict) else None
                if value is None:
                    break
            if isinstance(value, str) and value.strip():
                out.append({"url": "local_record", "text": value.strip()})
                break

    return out


# ---------------------------------------------------------------------------
# LLM Prompt + API
# ---------------------------------------------------------------------------

def build_llm_prompt(title: str, author_names: List[str], external_ids: Dict[str, str], context_text: str) -> str:
    ext_lines = "\n".join(f"- {k.upper()}: {v}" for k, v in external_ids.items())
    authors = ", ".join(author_names) if author_names else "Unknown"
    snippet = context_text[:PROMPT_TEXT_LIMIT]

    viet_ref = VIETNAMESE_SCHOOLS_TEXT if VIETNAMESE_SCHOOLS_TEXT else "- No Vietnamese institutions provided."

    prompt = f"""
You are a research assistant that extracts author affiliation data from papers.

Known external identifiers:
{ext_lines if ext_lines else "- None"}

Document snippet (HTML converted to text):
\"\"\"{snippet}\"\"\"


Reference list of Vietnamese universities/institutions:
{viet_ref}

List each author along with the Vietnamese institutions they are affiliated with.
Follow the JSON schema:
{{
  "author_affiliations": [
    {{"author": "Full Name", "affiliations": ["Canonical Vietnam School Name"]}}
  ]
}}

Rules:
- Priority of data sources: (1) DOI landing page, (2) arXiv HTML page, (3) others.
- Skip unreachable sources and continue down the priority list.
- Only output institutions from the Vietnamese reference list.
- Authors with no Vietnamese match get an empty list.
"""

    return textwrap.dedent(prompt).strip()


def call_llm(prompt: str) -> str:
    if not (LLM_API_KEY and LLM_MODEL_NAME and LLM_ENDPOINT):
        raise RuntimeError("LLM credentials missing. Provide via env or --api-key.")

    headers = {"Authorization": f"Bearer {LLM_API_KEY}"}
    body = {
        "model": LLM_MODEL_NAME,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "You extract author affiliations from scientific articles."},
            {"role": "user", "content": prompt},
        ],
    }

    try:
        r = requests.post(LLM_ENDPOINT, headers=headers, json=body, timeout=60)
        r.raise_for_status()
        payload = r.json()
        return payload["choices"][0]["message"]["content"]
    except Exception as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc


def parse_llm_json(text: str) -> Dict[str, object]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "", 1).strip()

    if cleaned.count("{") > 1 and not cleaned.endswith("}"):
        cleaned = cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM output invalid JSON: {exc}\nOutput:\n{cleaned}") from exc


def process_record(paper_id: str, record: dict, session: requests.Session) -> Optional[Dict[str, object]]:
    external_ids = extract_external_ids(record)
    if not external_ids:
        LOGGER.info("Skipping %s (no external IDs)", paper_id)
        return None

    title = (
        record.get("title")
        or record.get("content", {}).get("annotations", {}).get("title")
        or f"Paper {paper_id}"
    )

    authors = collect_author_names(record)
    urls = build_candidate_urls(record, external_ids, session)
    contexts = gather_context_text(record, urls, session)

    combined_text = "\n\n".join(ctx["text"] for ctx in contexts)
    prompt = build_llm_prompt(title, authors, external_ids, combined_text)

    llm_raw = call_llm(prompt)
    llm_json = parse_llm_json(llm_raw)

    return {
        "paper_id": paper_id,
        "title": title,
        "external_ids": external_ids,
        "source_urls": [c["url"] for c in contexts],
        "llm_result": llm_json,
    }


def build_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "AuthorAffiliationExtractor/1.0",
        "Accept-Language": "en-US,en;q=0.9",
    })
    return s


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch external IDs and summarize affiliations with an LLM.")

    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="LLM API key (overrides env LLM_API_KEY)."
    )

    parser.add_argument(
        "--shard",
        type=str,
        required=True,
        help="Shard name in format xxxx (e.g., 0001)."
    )

    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--num-prompts", type=int, default=1000)
    parser.add_argument("--verbose", action="store_true")

    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    # Validate shard
    if len(args.shard) != 4 or not args.shard.isdigit():
        LOGGER.error("Shard must be 4 digits (e.g., 0001). Got: %s", args.shard)
        return 1

    # Apply API key override
    global LLM_API_KEY
    if args.api_key:
        LLM_API_KEY = args.api_key

    # Build shard paths
    shard_dir = SCRIPT_DIR
    input_file = SCRIPT_DIR / "extracted_combined" / args.shard / "output_combined.json"
    output_file = SCRIPT_DIR / "extracted_combined" / args.shard / f"author_affiliations_{args.shard}.json"
    log_file = SCRIPT_DIR / "extracted_combined" / args.shard / f"author_affiliation_extractor_{args.shard}.log"
    print(input_file)
    print(output_file)
    print(log_file)
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Logging to file
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(fh)

    if not input_file.exists():
        LOGGER.error("Input file not found: %s", input_file)
        return 1

    start_time = datetime.now()

    records_iter = load_json_records([input_file])
    if args.max_papers > 0:
        records = list(islice(records_iter, args.max_papers))
    else:
        records = list(records_iter)

    if args.num_prompts > 0:
        target = args.num_prompts * CHUNK_SIZE
        records = records[:target] if target < len(records) else records

    if not records:
        LOGGER.error("No records found.")
        print(f"Start time: {start_time.isoformat()}")
        print(f"End time: {datetime.now().isoformat()}")
        return 1

    chunks = build_chunks(records, CHUNK_SIZE)
    output: Dict[str, dict] = {}
    processed = 0

    # tqdm live counter
    progress_bar = tqdm(total=len(records), desc="Processed papers", dynamic_ncols=True)

    def worker(chunk):
        session = build_session()
        results = []
        try:
            for paper_id, record in chunk:
                try:
                    res = process_record(paper_id, record, session)
                except Exception as exc:
                    LOGGER.error("Failed to process %s: %s", paper_id, exc)
                    continue
                if res:
                    results.append(res)
                if args.sleep:
                    time.sleep(args.sleep)
        finally:
            session.close()
        return results

    max_workers = max(1, CHUNK_SIZE)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(worker, c) for c in chunks]
        for f in concurrent.futures.as_completed(futures):
            try:
                batch = f.result()
            except Exception as exc:
                LOGGER.error("Batch failed: %s", exc)
                continue

            for result in batch:
                paper_id = result.get("paper_id")
                llm = result.get("llm_result", {})

                output[paper_id] = {
                    "title": result.get("title"),
                    "external_ids": result.get("external_ids"),
                    "source_urls": result.get("source_urls"),
                    "summary": llm.get("summary"),
                    "author_affiliations": llm.get("author_affiliations", []),
                }

                processed += 1
                progress_bar.update(1)

    progress_bar.close()


    with output_file.open("w", encoding="utf-8") as out:
        json.dump(output, out, indent=2, ensure_ascii=False)
        out.write("\n")

    LOGGER.info("Wrote %d papers to %s", len(output), output_file)

    print(f"Start time: {start_time.isoformat()}")
    print(f"End time: {datetime.now().isoformat()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
