#!/usr/bin/env python3
"""
Utility that combines external identifiers from multiple extracted_combined
JSON files, downloads the landing pages behind the IDs, and asks an LLM to
summarize author affiliations.

Example:
    python author_affiliation_extractor.py \
        --output author_affiliations.json --max-papers 5
"""

from __future__ import annotations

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

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Configuration (fill or export env vars before running the script)
# ---------------------------------------------------------------------------

# LLM credentials (fill with your provider of choice, e.g., OpenAI).
LLM_API_KEY = os.environ.get("LLM_API_KEY", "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")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "x-ai/grok-4.1-fast")
LLM_ENDPOINT = os.environ.get("LLM_ENDPOINT", "https://openrouter.ai/api/v1/chat/completions")

# Default input files to scan for external IDs.
SCRIPT_DIR = Path(__file__).resolve().parent


def build_default_input_files(start: int = 0, end: int = 508) -> List[Path]:
    """Return the output_combined.json paths for 0xxx directories in range."""
    files: List[Path] = []
    base_dir = SCRIPT_DIR / "extracted_combined"
    for idx in range(start, end + 1):
        dirname = f"0{idx:03d}"
        files.append(base_dir / dirname / "output_combined.json")
    return files


DEFAULT_INPUT_FILES = [SCRIPT_DIR / "extracted_combined" / "0001" / "output_combined.json"]  # Only shard 0001

# Output file fallback.
DEFAULT_OUTPUT = SCRIPT_DIR / "author_affiliations_0001.json"

# Limit the amount of HTML text we pass to the LLM.
PROMPT_TEXT_LIMIT = 500000

# Number of papers to include in each concurrent batch.
CHUNK_SIZE = 10

# Build URL formats for each supported external identifier.
ID_URL_BUILDERS = {
    "doi": lambda value: f"https://doi.org/{value}",
    "arxiv": lambda value: f"https://arxiv.org/html/{value}",
    "pubmed": lambda value: f"https://pubmed.ncbi.nlm.nih.gov/{value}/",
    "pubmedcentral": lambda value: f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{value}/",
    "dblp": lambda value: f"https://dblp.org/rec/{value}",
    "acl": lambda value: f"https://aclanthology.org/{value}/",
    "mag": lambda value: f"https://openalex.org/W{value}",
}


def resolve_arxiv_html_url(arxiv_id: str, session: requests.Session) -> Optional[str]:
    """Return the HTML view URL for an arXiv paper by inspecting its ABS page."""
    abs_url = f"https://arxiv.org/abs/{arxiv_id}"
    try:
        response = session.get(abs_url, timeout=45)
        response.raise_for_status()
    except requests.RequestException as exc:  # pragma: no cover - network
        LOGGER.warning("Failed to resolve arXiv HTML for %s: %s", arxiv_id, exc)
        return None

    soup = BeautifulSoup(response.text, "html.parser")
    for link in soup.find_all("a", href=True):
        text = link.get_text(strip=True)
        if not text or "html" not in text.lower():
            continue
        href = link["href"].strip()
        if not href:
            continue
        return urljoin(abs_url, href)

    LOGGER.debug("arXiv HTML button not found for %s; skipping arXiv HTML URL", arxiv_id)
    return None


LOGGER = logging.getLogger("author_affiliation_extractor")


def load_vietnamese_institutions(path: Path) -> List[str]:
    """Load Vietnamese university names (both local + English variants)."""
    if not path.exists():
        LOGGER.warning("Vietnamese institution list not found at %s", path)
        return []
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        LOGGER.warning("Failed to parse %s: %s", path, exc)
        return []

    names: List[str] = []
    seen = set()
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, list):
                for name in entry:
                    normalized = str(name).strip()
                    if normalized and normalized not in seen:
                        seen.add(normalized)
                        names.append(normalized)
            elif isinstance(entry, str):
                normalized = entry.strip()
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    names.append(normalized)
    return names


VIET_FILTER_PATH = SCRIPT_DIR / "filter_v1.json"
VIETNAMESE_SCHOOLS = load_vietnamese_institutions(VIET_FILTER_PATH)
VIETNAMESE_SCHOOLS_TEXT = "\n".join(f"- {name}" for name in VIETNAMESE_SCHOOLS)


def configure_logging(verbose: bool = False):
    """Initialize logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s %(message)s")


def load_json_records(paths: Sequence[Path]) -> Iterable[Tuple[str, dict]]:
    """Yield (paper_id, record) pairs for every JSON file provided."""
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            try:
                data = json.load(handle)
            except json.JSONDecodeError as exc:
                LOGGER.error("Failed to parse %s: %s", path, exc)
                continue

        for pid, record in data.items():
            if not isinstance(record, dict):
                continue
            yield str(pid), record


def build_chunks(records: Sequence[Tuple[str, dict]], chunk_size: int) -> List[List[Tuple[str, dict]]]:
    """Group records into consecutive chunks for concurrent processing."""
    chunks: List[List[Tuple[str, dict]]] = []
    current: List[Tuple[str, dict]] = []
    for paper_id, record in records:
        current.append((paper_id, record))
        if len(current) == chunk_size:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def normalize_text(value: str) -> str:
    """Collapse whitespace and trim stray characters."""
    return " ".join(value.split())


def collect_author_names(record: dict) -> List[str]:
    """Return a deduplicated list of author names embedded in the record."""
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
            candidates.extend(str(item).strip() for item in entry if item)
        else:
            candidates.append(str(entry).strip())

    seen = set()
    names: List[str] = []
    for name in candidates:
        clean = normalize_text(name)
        if clean and clean not in seen:
            seen.add(clean)
            names.append(clean)
    return names


def extract_external_ids(record: dict) -> Dict[str, str]:
    """Locate external IDs in both formats encountered in the dataset."""
    containers = []
    if isinstance(record.get("externalids"), dict):
        containers.append(record["externalids"])
    openaccess_external = record.get("openaccessinfo", {}).get("externalids")
    if isinstance(openaccess_external, dict):
        containers.append(openaccess_external)

    merged: Dict[str, str] = {}
    for container in containers:
        for key, value in container.items():
            if value in (None, ""):
                continue
            merged[key.lower()] = str(value).strip()
    return merged


def build_candidate_urls(record: dict, external_ids: Dict[str, str], session: requests.Session) -> List[str]:
    """Construct a prioritized list of URLs to fetch for HTML scraping."""
    urls: List[str] = []

    arxiv_id = external_ids.get("arxiv")
    if arxiv_id:
        arxiv_html = resolve_arxiv_html_url(arxiv_id, session=session)
        if arxiv_html:
            urls.append(arxiv_html)

    for key, value in external_ids.items():
        normalized = key.lower()
        if normalized == "arxiv":
            continue
        builder = ID_URL_BUILDERS.get(normalized)
        if builder:
            urls.append(builder(value))

    open_url = record.get("openaccessinfo", {}).get("url")
    if open_url:
        urls.append(open_url)

    deduped: List[str] = []
    seen = set()
    for url in urls:
        if not url:
            continue
        if url in seen:
            continue
        seen.add(url)
        deduped.append(url)
    return deduped



def fetch_html(url: str, session: requests.Session) -> Optional[str]:
    """Download HTML for the given URL."""
    try:
        response = session.get(url, timeout=45)
        response.raise_for_status()
        return response.text
    except requests.RequestException as exc:  # pragma: no cover - network
        LOGGER.warning("Failed to download %s: %s", url, exc)
        return None


def html_to_text(html: str) -> str:
    """Convert HTML into a newline-delimited text blob."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = "\n".join(chunk.strip() for chunk in soup.stripped_strings if chunk)
    return text


def gather_context_text(record: dict, urls: List[str], session: requests.Session, max_sources: int = 3) -> List[Dict[str, str]]:
    """Fetch HTML from candidate URLs and convert it to clean text."""
    contexts: List[Dict[str, str]] = []
    for url in urls:
        if len(contexts) >= max_sources:
            break
        html = fetch_html(url, session=session)
        if not html:
            continue
        text = html_to_text(html)
        if not text:
            continue
        contexts.append({"url": url, "text": text})

    # Fallback to locally available text if HTML fetch failed.
    if not contexts:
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
                contexts.append({"url": "local_record", "text": value.strip()})
                break
    return contexts


def build_llm_prompt(
    title: str,
    author_names: List[str],
    external_ids: Dict[str, str],
    context_text: str,
) -> str:
    """Create the instruction passed to the LLM."""
    ext_lines = "\n".join(f"- {key.upper()}: {value}" for key, value in external_ids.items())
    authors = ", ".join(author_names) if author_names else "Unknown"
    snippet = context_text[:PROMPT_TEXT_LIMIT]
    vietnamese_reference = (
        VIETNAMESE_SCHOOLS_TEXT if VIETNAMESE_SCHOOLS_TEXT else "- No Vietnamese institutions provided."
    )
    prompt = f"""
You are a research assistant that extracts author affiliation data from papers.

Known external identifiers:
{ext_lines if ext_lines else "- None"}

Document snippet (HTML converted to text):
\"\"\"{snippet}\"\"\"

Reference list of Vietnamese universities/institutions (both Vietnamese and English names):
{vietnamese_reference}

List each author along with the universities or institutions they are affiliated with.
If an affiliation is uncertain, clearly say so. Respond with valid JSON that follows this schema:
{{
  "author_affiliations": [
    {{"author": "Full Name", "affiliations": ["Canonical Vietnam School Name"]}}
  ]
}}
Rules:
- Use the following source priority when interpreting the snippet: (1) DOI landing pages, (2) arXiv landing pages, (3) all other sources.
- Work through that priority order sequentially. Once a higher-priority source yields clear affiliation information, stop and base your answer on it.
- If a source in the priority list is unreachable or the affiliation details remain uncertain/not found, skip it and continue with the next source in the list.
- Compare every affiliation against the Vietnamese reference list above. Treat spelling variations and clear synonyms as matches.
- When you recognize a Vietnamese institution even with spelling or wording differences, output the exact canonical string from the reference list.
- Only include institution names using the canonical strings from that list.
- For authors without Vietnamese affiliations, return an empty list for "affiliations".
- Do not list non-Vietnamese institutions anywhere in the JSON output.
"""
    return textwrap.dedent(prompt).strip()


def call_llm(prompt: str) -> str:
    """Send the prompt to the configured LLM endpoint."""
    if not (LLM_API_KEY and LLM_MODEL_NAME and LLM_ENDPOINT):
        raise RuntimeError(
            "LLM credentials are not configured. "
            "Set LLM_API_KEY, LLM_MODEL_NAME, and LLM_ENDPOINT before running."
        )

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
        response = requests.post(LLM_ENDPOINT, headers=headers, json=body, timeout=60)
        response.raise_for_status()
        payload = response.json()
        message = payload["choices"][0]["message"]["content"]
        return message
    except (requests.RequestException, KeyError, IndexError) as exc:  # pragma: no cover - network
        raise RuntimeError(f"LLM request failed: {exc}") from exc


def parse_llm_json(text: str) -> Dict[str, object]:
    """Extract JSON content from the LLM response."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "", 1).strip()

    if cleaned.count("{") > 1 and not cleaned.endswith("}"):
        cleaned = cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM output is not valid JSON: {exc}\nOutput:\n{cleaned}") from exc


def process_record(
    paper_id: str,
    record: dict,
    session: requests.Session,
) -> Optional[Dict[str, object]]:
    """End-to-end processing for a single paper record."""
    external_ids = extract_external_ids(record)
    if not external_ids:
        LOGGER.info("Skipping %s (no external IDs)", paper_id)
        return None

    title = record.get("title") or record.get("content", {}).get("annotations", {}).get("title") or f"Paper {paper_id}"
    author_names = collect_author_names(record)
    candidate_urls = build_candidate_urls(record, external_ids, session=session)
    contexts = gather_context_text(record, candidate_urls, session=session)
    combined_text = "\n\n".join(context["text"] for context in contexts)
    prompt = build_llm_prompt(title, author_names, external_ids, combined_text)

    llm_raw = call_llm(prompt)
    llm_data = parse_llm_json(llm_raw)

    result = {
        "paper_id": paper_id,
        "title": title,
        "external_ids": external_ids,
        "source_urls": [context["url"] for context in contexts],
        "llm_result": llm_data,
    }
    return result


def build_session() -> requests.Session:
    """Return a persistent HTTP session with friendly defaults."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "AuthorAffiliationExtractor/1.0 (+https://github.com/)",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description="Fetch external IDs and summarize affiliations with an LLM.")
    parser.add_argument(
        "--data-files",
        nargs="*",
        type=Path,
        default=DEFAULT_INPUT_FILES,
        help="Paths to the JSON files produced by extracted_combined.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Where to write the resulting JSON (default: %(default)s).",
    )
    parser.add_argument("--max-papers", type=int, default=0, help="Only process the first N papers (0 = all).")
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to sleep between papers to avoid rate limits.")
    parser.add_argument("--num-prompts", type=int, default=10, help="How many batches to process concurrently.")
    parser.add_argument("--log-file", type=Path, default=SCRIPT_DIR / "author_affiliation_extractor_0001.log", help="Where to write the execution log (default: %(default)s).")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(args.log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(file_handler)

    data_files = [path for path in args.data_files if path.exists()]
    if not data_files:
        LOGGER.error("No valid input files provided.")
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    start_time = datetime.now()

    records_iter = load_json_records(data_files)
    if args.max_papers > 0:
        records = list(islice(records_iter, args.max_papers))
    else:
        records = list(records_iter)

    if args.num_prompts > 0:
        target = args.num_prompts * CHUNK_SIZE
        records = records[:target] if target < len(records) else records

    if not records:
        LOGGER.error("No records found in the provided input files.")
        end_time = datetime.now()
        print(f"Start time: {start_time.isoformat()}")
        print(f"End time: {end_time.isoformat()}")
        return 1

    chunks = build_chunks(records, CHUNK_SIZE)
    if not chunks:
        LOGGER.error("No chunks were created from the input records.")
        end_time = datetime.now()
        print(f"Start time: {start_time.isoformat()}")
        print(f"End time: {end_time.isoformat()}")
        return 1

    output: Dict[str, dict] = {}
    processed = 0

    def worker(chunk: List[Tuple[str, dict]]):
        session = build_session()
        results = []
        try:
            for paper_id, record in chunk:
                try:
                    result = process_record(paper_id, record, session=session)
                except Exception as exc:
                    LOGGER.error("Failed to process %s: %s", paper_id, exc)
                    continue
                if result is None:
                    continue
                results.append(result)
                if args.sleep:
                    time.sleep(args.sleep)
        finally:
            session.close()
        return results

    max_workers = max(1, args.num_prompts)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker, chunk) for chunk in chunks]
        print(f"Future size: {len(futures)}")
        for future in concurrent.futures.as_completed(futures):
            try:
                batch_results = future.result()
            except Exception as exc:
                LOGGER.error("A batch failed: %s", exc)
                continue
            for result in batch_results:
                llm_result = result.get("llm_result") if isinstance(result, dict) else None
                paper_id = result.get("paper_id") if isinstance(result, dict) else None
                if not paper_id:
                    continue
                output[paper_id] = {
                    "title": result.get("title"),
                    "external_ids": result.get("external_ids"),
                    "source_urls": result.get("source_urls"),
                    "summary": llm_result.get("summary") if isinstance(llm_result, dict) else None,
                    "author_affiliations": llm_result.get("author_affiliations") if isinstance(llm_result, dict) else [],
                }
                processed += 1
                LOGGER.info("Processed %s (%d collected)", paper_id, processed)

    if not output:
        LOGGER.warning("No papers were processed successfully; nothing to write.")
        end_time = datetime.now()
        print(f"Start time: {start_time.isoformat()}")
        print(f"End time: {end_time.isoformat()}")
        return 1

    with args.output.open("w", encoding="utf-8") as fout:
        json.dump(output, fout, indent=2, ensure_ascii=False)
        fout.write("\n")

    LOGGER.info("Wrote %d papers to %s", len(output), args.output)

    end_time = datetime.now()
    print(f"Start time: {start_time.isoformat()}")
    print(f"End time: {end_time.isoformat()}")
    return 0



if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
