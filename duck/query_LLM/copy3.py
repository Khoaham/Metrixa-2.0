#!/usr/bin/env python3
import html
import os
import json
import re
import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import requests

OPENROUTER_API_KEY = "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"

MODEL = "openrouter/sherlock-think-alpha"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

INPUT_PATH = Path("/home/dtth/proj_paper/duck/output_shard/fix/merged_filled_all_infor_with_pdfurls_author_unresolved.csv")
OUTPUT_PATH = "/home/dtth/proj_paper/duck/output_shard/fix/afterLLM.csv"
OUTPUT_BATCH_PATH = Path("/home/dtth/proj_paper/duck/output_shard/fix/afterLLM.csv")
FIELDS_CSV_PATH = Path("/home/dtth/proj_paper/duck/data/fields.csv")
BATCH_SIZE = 50
BASE_COOLDOWN = 1.5
MAX_SUBFIELDS = 5
MAX_MAIN_FIELDS = 1
MAIN_FIELDS = [
    "Mathematics",
    "Medicine",
    "Computer Science",
    "Physics",
    "Biology",
    "Engineering",
    "Environmental Science",
    "Materials Science",
    "Business",
    "Chemistry",
    "Economics",
    "Psychology",
    "Education",
    "Geography",
    "Political Science",
    "Agricultural and Food Sciences",
    "Sociology",
    "Geology",
    "History",
    "Linguistics",
    "Law",
    "Philosophy",
    "Art",
]
_MAIN_FIELD_LOOKUP = {field.casefold(): field for field in MAIN_FIELDS}

HEADERS = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "https://your-app.example",
    "X-Title": "FieldOfStudyClassifier",
}

SUBFIELD_SYSTEM_PROMPT = (
    "You are an expert research librarian. "
    f"Always reply with a JSON array containing 1 to {MAX_SUBFIELDS} subfields that describe the paper. "
    "Each subfield should represent a recognized area of study that is commonly taught as a major or specialization in universities and is frequently studied or published about in scientific papers. "
    "Subfields must be specific enough to represent distinct areas of research or education, but not too narrow or technical. "
    "Never include commentary, leave the array empty, or include any main-discipline names in the result."
)

MAIN_FIELD_SYSTEM_PROMPT = (
    "You are an expert research librarian. "
    f"Always reply with a JSON array containing exactly {MAX_MAIN_FIELDS} main discipline chosen only from the allowed list supplied by the user. "
    "Base your decision on the provided subfields and paper context, choosing the single discipline that best represents the work. "
    "Never include commentary, empty arrays, duplicate disciplines, or items outside the allowed list."
)
ABSTRACT_SUMMARY_SYSTEM_PROMPT = (
    "You are an expert scientific writer who specializes in drafting precise research abstracts. "
    "Given a paper's paragraph (and title when available), produce a concise abstract of 8-10 sentences that states the problem, "
    "method, and key findings without adding speculation or external knowledge."
)


def _build_abstract_summary_prompt(paragraph: str, title: Optional[str]) -> str:
    sections = [
        "The following passage is taken from the body of a research paper. "
        "Write a concise abstract (8-10 sentences) that summarizes the problem, method, and key findings without inventing facts.",
    ]
    if title:
        sections.append(f"Title:\n{title}")
    sections.append(f"Paragraph:\n{paragraph}")
    sections.append(
        "Return only the abstract text as polished prose. Do not include headings, bullet lists, or markdown."
    )
    return "\n\n".join(sections)


def summarize_paragraph_to_abstract(
    paragraph: str,
    title: Optional[str],
    max_retries: int = 5,
    cooldown: float = 1.5,
) -> Optional[str]:
    paragraph = (paragraph or "").strip()
    if not paragraph:
        return None
    title = (title or "").strip()
    messages = [
        {"role": "system", "content": ABSTRACT_SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": _build_abstract_summary_prompt(paragraph, title)},
    ]
    for attempt in range(1, max_retries + 1):
        payload = {"model": MODEL, "messages": messages, "temperature": 0.2}
        try:
            response = session.post(ENDPOINT, json=payload, timeout=120)
        except requests.exceptions.RequestException as exc:
            wait = BASE_COOLDOWN * attempt
            print(f"    Abstract request failed ({exc}). Retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue
        if response.status_code == 401:
            wait = cooldown * attempt
            print(f"    Abstract request received 401 (auth). Retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue

        if response.status_code >= 500:
            wait = cooldown * attempt
            print(f"    Abstract server error {response.status_code}; retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue
        if response.status_code != 200:
            raise RuntimeError(f"OpenRouter error {response.status_code}: {response.text}")
        try:
            payload_json = response.json()
        except (requests.exceptions.JSONDecodeError, ValueError) as exc:
            wait = BASE_COOLDOWN * attempt
            snippet = " ".join(response.text.strip().splitlines())[:200]
            print(f"    Could not decode abstract JSON ({exc}); snippet: {snippet!r}. Retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue
        try:
            summary = payload_json["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            wait = BASE_COOLDOWN * attempt
            preview = json.dumps(payload_json)[:200]
            print(f"    Malformed abstract payload ({exc}); preview: {preview!r}. Retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue
        if summary:
            return summary
        retry_sections = [
            "The previous output was empty or invalid.",
            "Provide only the abstract text as complete sentences without headings or placeholders.",
        ]
        if title:
            retry_sections.append(f"Title:\n{title}")
        retry_sections.append(f"Paragraph:\n{paragraph}")
        messages = [
            {"role": "system", "content": ABSTRACT_SUMMARY_SYSTEM_PROMPT},
            {"role": "assistant", "content": summary},
            {"role": "user", "content": "\n\n".join(retry_sections)},
        ]
        time.sleep(cooldown * attempt)
    return None

def _load_all_subfields(path: Path) -> list[str]:
    df = pd.read_csv(path)
    subfields: set[str] = set()
    for row in df.itertuples(index=False):
        raw_text = str(getattr(row, "subfields", "")).strip()
        if not raw_text:
            continue
        try:
            parsed = json.loads(raw_text)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON in subfields column: {exc}") from exc
        cleaned = [item.strip() for item in parsed if isinstance(item, str) and item.strip()]
        subfields.update(cleaned)
    if not subfields:
        raise ValueError("No subfield definitions loaded from fields.csv")
    return sorted(subfields)


ALL_SUBFIELDS = _load_all_subfields(FIELDS_CSV_PATH)
session = requests.Session()
session.headers.update(HEADERS)


def clean_scientific_text(text: str) -> str:
    """
    Clean text while preserving essential scientific content.
    Removes noise but keeps words useful for topic modeling or context extraction.
    """
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = re.sub(r"\$[^$]*\$", " ", text)
    text = re.sub(r"\\\[.*?\\\]", " ", text)
    text = re.sub(r"\\\((.*?)\\\)", " ", text)
    text = re.sub(r"http\S+|www\S+|doi\S+|@\S+", " ", text)
    text = re.sub(r"\[[0-9,\s\-]+\]", " ", text)
    text = re.sub(r"\([A-Z][a-z]+ et al\.,? \d{4}\)", " ", text)
    text = re.sub(r"(Figure|Table|Eq\.?|Equation)\s*\d+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\-.,;:()/%\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _format_list_block(values: list[str]) -> str:
    return "\n".join(f"- {value}" for value in values)


def _normalize_main_field_response(values: list[str]) -> tuple[Optional[list[str]], str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        match = _MAIN_FIELD_LOOKUP.get(value.casefold())
        if not match:
            return None, f"'{value}' is not one of the allowed main disciplines."
        if match in seen:
            return None, f"'{match}' appears more than once in the main-field array."
        normalized.append(match)
        seen.add(match)
    if not normalized:
        return None, "the main-field array is empty"
    if len(normalized) > MAX_MAIN_FIELDS:
        return None, f"You provided {len(normalized)} disciplines but the maximum allowed is {MAX_MAIN_FIELDS}."
    return normalized, ""


def _validate_subfield_response(values: list[str]) -> tuple[Optional[list[str]], str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            return None, "the subfield array contains a non-string item"
        stripped = item.strip()
        if not stripped:
            return None, "the subfield array contains an empty string"
        if stripped.casefold() in _MAIN_FIELD_LOOKUP:
            return None, f"'{stripped}' is a main discipline and cannot appear in the subfield array."
        if stripped in seen:
            return None, f"'{stripped}' appears more than once in the subfield array."
        cleaned.append(stripped)
        seen.add(stripped)
    if not cleaned:
        return None, "the subfield array is empty"
    if len(cleaned) > MAX_SUBFIELDS:
        return None, f"The subfield array contains {len(cleaned)} items but the maximum allowed is {MAX_SUBFIELDS}."
    return cleaned, ""


def _parse_subfield_response(raw_text: str) -> tuple[Optional[list[str]], str]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return None, "the response is not valid JSON"

    if not isinstance(parsed, list):
        return None, "the response must be a JSON array of strings"

    subfields, error = _validate_subfield_response(parsed)
    if subfields is None:
        return None, error
    return subfields, ""


def _parse_main_field_response(raw_text: str) -> tuple[Optional[list[str]], str]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return None, "the response is not valid JSON"

    if not isinstance(parsed, list):
        return None, "the response must be a JSON array of strings"

    main_fields, error = _normalize_main_field_response(parsed)
    if main_fields is None:
        return None, error
    return main_fields, ""


def _build_subfield_prompt(title: str, abstract: str) -> str:
    sections = [
        "Use the provided paper information to determine detailed university subfields that describe the research.",
        f"Return exactly one JSON array containing between 1 and {MAX_SUBFIELDS} non-empty subfields of universities describing the paper.",
        "Each subfield should represent a recognized area of study that is commonly taught as a major or specialization in universities and is frequently studied or published about in scientific papers.",
        "Subfields must be specific enough to represent distinct areas of research or education, but not too narrow or technical.",
        "Do NOT include any of the allowed main disciplines in this array.",
        "All items must be unique; do not repeat any subfield.",
        "Allowed main disciplines (none of these may appear in the subfield array):\n" + _format_list_block(MAIN_FIELDS),
    ]
    if ALL_SUBFIELDS:
        sections.append(
            "Allowed subfields list (choose strictly from this list unless none fit; any fallback must still be a widely taught university discipline):\n"
            + _format_list_block(ALL_SUBFIELDS)
        )
    if title:
        sections.append(f"Title:\n{title}")
    if abstract:
        sections.append(f"Abstract:\n{abstract}")
    sections.append("Return only the JSON array of subfields. No commentary or headings.")
    return "\n\n".join(sections)


def _build_subfield_retry_prompt(title: str, abstract: str, error_reason: str) -> str:
    sections = [
        f"That output is invalid because {error_reason}.",
        f"Respond with exactly one JSON array containing 1 to {MAX_SUBFIELDS} subfields that describe the paper.",
        "Each subfield should represent a recognized area of study commonly offered as a university major or specialization and frequently appears in scientific literature.",
        "Subfields must remain reasonably broad (no overly technical terms) and cannot include any main-discipline names from the allowed list below.",
        "All entries must be unique and non-empty.",
        "Allowed main disciplines (none of these may appear in the subfield array):\n" + _format_list_block(MAIN_FIELDS),
    ]
    if ALL_SUBFIELDS:
        sections.append(
            "Allowed subfields list (choose strictly from this list unless none fit; any fallback must still be a widely taught university discipline):\n"
            + _format_list_block(ALL_SUBFIELDS)
        )
    if title:
        sections.append(f"Title:\n{title}")
    if abstract:
        sections.append(f"Abstract:\n{abstract}")
    sections.append("Return only the JSON array of subfields with no commentary.")
    return "\n\n".join(sections)


def _build_main_field_prompt(title: str, abstract: str, subfields: list[str]) -> str:
    sections = [
        "Based on the previously identified subfields, determine the broader main disciplines for this paper.",
        f"Return exactly one JSON array containing a single discipline chosen ONLY from the allowed main-discipline list (array length must be {MAX_MAIN_FIELDS}).",
        "Select the single discipline that best and most directly aligns with the subfields and paper context.",
        "The discipline must be tightly connected to the research scope; avoid generic or tangential options.",
        "Do not invent new disciplines or include anything outside the allowed list.",
        "Subfields identified earlier:\n" + _format_list_block(subfields),
        "Allowed main disciplines:\n" + _format_list_block(MAIN_FIELDS),
    ]
    # if title:
    #     sections.append(f"Title:\n{title}")
    # if abstract:
    #     sections.append(f"Abstract:\n{abstract}")
    sections.append("Return only the JSON array of the chosen main discipline. No commentary or additional text.")
    return "\n\n".join(sections)


def _build_main_field_retry_prompt(
    title: str,
    abstract: str,
    subfields: list[str],
    error_reason: str,
) -> str:
    sections = [
        f"That output is invalid because {error_reason}.",
        f"Respond with exactly one JSON array containing a single main discipline chosen only from the allowed list below (array length must be {MAX_MAIN_FIELDS}).",
        "Base the selection on the provided subfields and paper context, prioritizing the most relevant discipline.",
        "Do not repeat items or list anything outside the allowed list.",
        "Subfields identified earlier:\n" + _format_list_block(subfields),
        "Allowed main disciplines:\n" + _format_list_block(MAIN_FIELDS),
    ]
    # if title:
    #     sections.append(f"Title:\n{title}")
    # if abstract:
    #     sections.append(f"Abstract:\n{abstract}")
    sections.append("Return only the JSON array with the chosen main discipline.")
    return "\n\n".join(sections)


def _request_llm_response(
    system_prompt: str,
    user_content: str,
    parse_fn: Callable[[str], tuple[Optional[list[str]], str]],
    retry_builder: Callable[[str, str], str],
    max_retries: int = 5,
    cooldown: float = 1.5,
) -> Optional[list[str]]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    for attempt in range(1, max_retries + 1):
        payload = {"model": MODEL, "messages": messages, "temperature": 0.2}

        try:
            response = session.post(ENDPOINT, json=payload, timeout=120)
        except requests.exceptions.RequestException as exc:
            wait = BASE_COOLDOWN * attempt
            print(f"    Request failed ({exc}). Retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue

        if response.status_code == 401:
            wait = BASE_COOLDOWN * attempt
            print(f"    Authentication error 401; retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue

        if response.status_code >= 500:
            wait = cooldown * attempt
            print(f"    Server error {response.status_code}; retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue

        if response.status_code != 200:
            raise RuntimeError(f"OpenRouter error {response.status_code}: {response.text}")

        try:
            payload_json = response.json()
        except (requests.exceptions.JSONDecodeError, ValueError) as exc:
            wait = BASE_COOLDOWN * attempt
            snippet = " ".join(response.text.strip().splitlines())[:200]
            print(f"    Could not decode JSON ({exc}); snippet: {snippet!r}. Retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue

        try:
            text = payload_json["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            wait = BASE_COOLDOWN * attempt
            preview = json.dumps(payload_json)[:200]
            print(f"    Malformed JSON payload ({exc}); preview: {preview!r}. Retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue

        parsed, error_reason = parse_fn(text)
        if parsed is not None:
            return parsed

        retry_content = retry_builder(error_reason, text)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "assistant", "content": text},
            {"role": "user", "content": retry_content},
        ]
        time.sleep(cooldown * attempt)

    return None


def classify_subfields(
    title: Optional[str],
    abstract: Optional[str],
    max_retries: int = 5,
    cooldown: float = 1.5,
) -> Optional[list[str]]:
    title = (title or "").strip()
    abstract = (abstract or "").strip()
    if not (title or abstract):
        raise ValueError("classify_subfields requires at least one non-empty title or abstract.")

    user_prompt = _build_subfield_prompt(title, abstract)
    return _request_llm_response(
        SUBFIELD_SYSTEM_PROMPT,
        user_prompt,
        _parse_subfield_response,
        lambda error, _: _build_subfield_retry_prompt(title, abstract, error),
        max_retries=max_retries,
        cooldown=cooldown,
    )


def classify_main_fields(
    title: Optional[str],
    abstract: Optional[str],
    subfields: list[str],
    max_retries: int = 5,
    cooldown: float = 1.5,
) -> Optional[list[str]]:
    if not subfields:
        raise ValueError("classify_main_fields requires at least one subfield.")

    title = (title or "").strip()
    abstract = (abstract or "").strip()
    user_prompt = _build_main_field_prompt(title, abstract, subfields)
    return _request_llm_response(
        MAIN_FIELD_SYSTEM_PROMPT,
        user_prompt,
        _parse_main_field_response,
        lambda error, _: _build_main_field_retry_prompt(title, abstract, subfields, error),
        max_retries=max_retries,
        cooldown=cooldown,
    )


def main() -> None:
    df = pd.read_csv(INPUT_PATH)

    for col in ("title", "abstract", "paragraph", "fieldsOfStudy"):
        if col not in df.columns:
            df[col] = ""

    title_series = df["title"].fillna("").astype(str)
    abstract_series = df["abstract"].fillna("").astype(str)
    paragraph_series = df["paragraph"].fillna("").astype(str)

    clean_abstract_series = abstract_series.map(clean_scientific_text)
    clean_paragraph_series = paragraph_series.map(clean_scientific_text)

    has_title = title_series.str.strip().ne("")
    has_abstract = clean_abstract_series.str.strip().ne("")
    has_paragraph = clean_paragraph_series.str.strip().ne("")
    usable_mask = has_abstract | has_paragraph

    df["predicted_fieldsOfStudy"] = None
    df["main_fields"] = None

    total = int(usable_mask.sum())
    print(f"Found {total} rows with at least one of two: abstract or paragraph.")
    if total == 0:
        print("Nothing to process.")
        return

    for processed, idx in enumerate(df.index[usable_mask], start=1):
        title = title_series.at[idx] if has_title.at[idx] else None
        abstract = clean_abstract_series.at[idx] if has_abstract.at[idx] else None
        raw_paragraph = paragraph_series.at[idx] if has_paragraph.at[idx] else None

        if (abstract is None or len(abstract) <= 150) and raw_paragraph:
            print("    No abstract available; generating one from paragraph...", flush=True)
            generated_abstract = summarize_paragraph_to_abstract(
                paragraph=raw_paragraph,
                title=title,
            )
            if generated_abstract:
                df.at[idx, "abstract"] = generated_abstract
                abstract_series.at[idx] = generated_abstract
                cleaned_generated = clean_scientific_text(generated_abstract)
                clean_abstract_series.at[idx] = cleaned_generated
                has_abstract.at[idx] = bool(cleaned_generated.strip())
                abstract = cleaned_generated if has_abstract.at[idx] else None
                print("        Abstract generated successfully.", flush=True)
            else:
                print("        Failed to generate abstract.", flush=True)

        text_available = bool((title or "").strip() or (abstract or "").strip())
        if not text_available:
            print(f"[{processed}/{total}] Processing row index {idx}... skipped (no title or abstract).")
            continue

        print(f"[{processed}/{total}] Processing row index {idx}...", end="", flush=True)
        predicted_subfields = classify_subfields(title, abstract)
        sub_status = "ok" if predicted_subfields else "failed"
        main_fields = None

        if predicted_subfields:
            main_fields = classify_main_fields(title, abstract, predicted_subfields)
            main_status = "ok" if main_fields else "failed"
        else:
            main_status = "skipped"

        df.at[idx, "predicted_fieldsOfStudy"] = predicted_subfields
        df.at[idx, "main_fields"] = main_fields

        print(f" subfields {sub_status}; main fields {main_status}")
        time.sleep(2)

        if processed % BATCH_SIZE == 0 or processed == total:
            batch_num = processed // BATCH_SIZE + (processed % BATCH_SIZE > 0)
            batch_path = OUTPUT_BATCH_PATH.with_name(f"{OUTPUT_BATCH_PATH.stem}_batch_{batch_num:03d}.csv")
            # Lấy thư mục gốc và tạo thư mục 'batch' nếu chưa có
            batch_dir = OUTPUT_BATCH_PATH.parent.parent / "batch"
            os.makedirs(batch_dir, exist_ok=True)
            df.to_csv(batch_path, index=False)
            print(f"    Saved batch {batch_num} to {batch_path}")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Annotated CSV written to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
