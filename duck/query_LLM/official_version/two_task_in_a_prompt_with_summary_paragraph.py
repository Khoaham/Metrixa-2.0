#!/usr/bin/env python3
import html
import os
import json
import re
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

OPENROUTER_API_KEY = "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"

MODEL = "tngtech/deepseek-r1t2-chimera:free"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

INPUT_PATH = Path("/home/dtth/proj_paper/duck/output_shard/0268/filled_all_infor_without_predicted_fields.csv")
OUTPUT_PATH = "/home/dtth/proj_paper/duck/output_shard/0268/filled_all_infor_with_predicted_fields.csv"
OUTPUT_BATCH_PATH = Path("/home/dtth/proj_paper/duck/output_shard/0268/batch/filled_all_infor_with_predicted_fields.csv")
FIELDS_CSV_PATH = Path("/home/dtth/proj_paper/duck/data/fields.csv")
BATCH_SIZE = 50
BASE_COOLDOWN = 1.5
MAX_SUBFIELDS = 5
_SPLIT_PATTERN = re.compile(r"[;,]")
MAX_MAIN_FIELDS = 3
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

SYSTEM_PROMPT_TEMPLATE = (
    "You are an expert research librarian. "
    f"Always reply with a JSON array of exactly two items: "
    f"the first item is an array containing 1 to {MAX_SUBFIELDS} subfields that describe the paper. "
    "Each subfield should represent a recognized area of study that is commonly taught as a major or specialization in universities and is frequently studied or published about in scientific papers. "
    "Subfields must be specific enough to represent distinct areas of research or education, but not too narrow or technical. "
    f"and the second item is an array containing 1 to {MAX_MAIN_FIELDS} main disciplines chosen only from the allowed list supplied by the user. "
    "Never include commentary or return an empty structure, and exclude any main-discipline names from the subfield array."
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

def _load_field_lookup(path: Path) -> dict[str, dict[str, list[str]]]:
    df = pd.read_csv(path)
    lookup: dict[str, dict[str, list[str]]] = {}
    for row in df.itertuples(index=False):
        label = str(row.fieldsOfStudy).strip()
        if not label:
            continue
        try:
            parsed = json.loads(row.subfields)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in subfields for '{label}': {exc}") from exc
        cleaned = [item.strip() for item in parsed if isinstance(item, str) and item.strip()]
        if cleaned:
            lookup[label.casefold()] = {"label": label, "subfields": cleaned}
    if not lookup:
        raise ValueError("No subfield definitions loaded from fields.csv")
    return lookup


FIELD_LOOKUP = _load_field_lookup(FIELDS_CSV_PATH)
ALL_SUBFIELDS = sorted(
    {subfield for entry in FIELD_LOOKUP.values() for subfield in entry["subfields"]}
)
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


def _normalize_fields_of_study(raw_value: str) -> list[str]:
    text = (raw_value or "").strip()
    if not text:
        return []

    if text[0] in "[{":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]

    return [token.strip() for token in _SPLIT_PATTERN.split(text) if token.strip()]


def _resolve_field_context(raw_field_value: str) -> tuple[list[str], list[str]]:
    tokens = _normalize_fields_of_study(raw_field_value)
    matched_fields: list[str] = []
    candidate_subfields: list[str] = []
    seen_fields: set[str] = set()
    seen_subfields: set[str] = set()

    for token in tokens:
        entry = FIELD_LOOKUP.get(token.casefold())
        if not entry:
            continue
        label = entry["label"]
        if label not in seen_fields:
            matched_fields.append(label)
            seen_fields.add(label)
        for subfield in entry["subfields"]:
            if subfield not in seen_subfields:
                candidate_subfields.append(subfield)
                seen_subfields.add(subfield)

    return matched_fields, candidate_subfields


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


def _parse_joint_response(raw_text: str) -> tuple[Optional[list[str]], Optional[list[str]], str]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return None, None, "the response is not valid JSON"

    if not isinstance(parsed, list) or len(parsed) < 2:
        return None, None, "the response must be a JSON array with two nested arrays"

    subfields_raw = parsed[0]
    main_fields_raw = parsed[1]

    if not isinstance(subfields_raw, list):
        return None, None, "the first item (subfields) is not a JSON array"
    if not isinstance(main_fields_raw, list):
        return None, None, "the second item (main fields) is not a JSON array"

    subfields, sub_error = _validate_subfield_response(subfields_raw)
    if subfields is None:
        return None, None, sub_error

    main_fields, main_error = _normalize_main_field_response(main_fields_raw)
    if main_fields is None:
        return None, None, main_error

    return subfields, main_fields, ""


def _build_user_prompt(
    title: str,
    abstract: str,
    raw_fields_label: str,
    parent_fields: list[str],
    allowed_subfields: list[str],
) -> str:
    sections = [
        "Use the provided paper information to determine both detailed subfields and broader main disciplines.",
        f"1. Subfields array: include between 1 and {MAX_SUBFIELDS} non-empty subfields of universities describing the paper.",
        "Each subfield should represent a recognized area of study that is commonly taught as a major or specialization in universities and is frequently studied or published about in scientific papers.",
        "Subfields must be specific enough to represent distinct areas of research or education, but not too narrow or technical.",
        "Do NOT include any of the allowed main disciplines in this array.",
        "Each array must contain unique items only; do not repeat any subfield or any main-field entry.",
        f"2. Main fields array: include between 1 and {MAX_MAIN_FIELDS} disciplines chosen ONLY from the allowed main discipline list.",
        "Output exactly two JSON arrays in this order: [[subfields...], [main_fields...]]. No commentary or extra text."
    ]
    sections.append(
        "Allowed main disciplines for the main-fields array (none of these may appear in the subfield array):\n"
        + _format_list_block(MAIN_FIELDS)
    )
    if ALL_SUBFIELDS:
        sections.append(
            "Allowed subfields list (choose strictly from this list unless none fit; any fallback must still be a widely taught university discipline):\n"
            + _format_list_block(ALL_SUBFIELDS)
        )
    if title:
        sections.append(f"Title:\n{title}")
    if abstract:
        sections.append(f"Abstract:\n{abstract}")

    return "\n\n".join(sections)


def call_llm(
    title: Optional[str],
    abstract: Optional[str],
    raw_field_label: str,
    parent_fields: list[str],
    allowed_subfields: list[str],
    system_prompt: str,
    max_retries: int = 5,
    cooldown: float = 1.5,
) -> Optional[tuple[list[str], list[str]]]:
    title = (title or "").strip()
    abstract = (abstract or "").strip()

    if not (title or abstract):
        raise ValueError("call_llm requires at least one non-empty title or abstract.")

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": _build_user_prompt(title, abstract, raw_field_label.strip(), parent_fields, allowed_subfields),
        },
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

        subfields, main_fields, error_reason = _parse_joint_response(text)
        if subfields is not None and main_fields is not None:
            return subfields, main_fields

        retry_sections = [
            f"That output is invalid because {error_reason}.",
            "Respond with exactly two JSON arrays structured like [[subfield1, ...], [mainField1, ...]].",
            f"The first array must contain 1 to {MAX_SUBFIELDS} general subfields of universities that are not main disciplines, ",
            "Each subfield should represent a recognized area of study that is commonly taught as a major or specialization in universities and is frequently studied or published about in scientific papers. ",
            "Subfields must be specific enough to represent distinct areas of research or education, but not too narrow or technical.",
            f"The second array must contain 1 to {MAX_MAIN_FIELDS} disciplines chosen ONLY from the allowed main discipline list below.",
            "Allowed main disciplines for main field array (subfields must not contain any field in this list):\n" + _format_list_block(MAIN_FIELDS),
        ]
        if ALL_SUBFIELDS:
            retry_sections.append(
                "Allowed subfields list (choose strictly from this list unless none fit; any fallback must still be a widely taught university discipline):\n"
                + _format_list_block(ALL_SUBFIELDS)
            )
        if title:
            retry_sections.append(f"Title:\n{title}")
        if abstract:
            retry_sections.append(f"Abstract:\n{abstract}")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "assistant", "content": text},
            {"role": "user", "content": "\n\n".join(retry_sections)},
        ]
        time.sleep(cooldown * attempt)

    return None


def main() -> None:
    df = pd.read_csv(INPUT_PATH)

    for col in ("title", "abstract", "paragraph", "fieldsOfStudy"):
        if col not in df.columns:
            df[col] = ""

    title_series = df["title"].fillna("").astype(str)
    abstract_series = df["abstract"].fillna("").astype(str)
    paragraph_series = df["paragraph"].fillna("").astype(str)
    fields_series = df["fieldsOfStudy"].fillna("").astype(str)

    clean_abstract_series = abstract_series.map(clean_scientific_text)
    clean_paragraph_series = paragraph_series.map(clean_scientific_text)

    field_context = fields_series.map(_resolve_field_context)
    matched_fields_series = field_context.map(lambda pair: pair[0])
    candidate_subfields_series = field_context.map(lambda pair: pair[1])

    has_title = title_series.str.strip().ne("")
    has_abstract = clean_abstract_series.str.strip().ne("")
    has_paragraph = clean_paragraph_series.str.strip().ne("")
    usable_mask = has_title | has_abstract | has_paragraph

    df["predicted_fieldsOfStudy"] = None
    df["main_fields"] = None

    total = int(usable_mask.sum())
    print(f"Found {total} rows with at least one text field.")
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

        parent_fields = matched_fields_series.at[idx]
        allowed_subfields = candidate_subfields_series.at[idx]

        raw_field_label = fields_series.at[idx]
        raw_field_value = fields_series.at[idx].strip()
        system_field = parent_fields[0] if parent_fields else (raw_field_value or "interdisciplinary research")
        system_prompt = SYSTEM_PROMPT_TEMPLATE

        print(f"[{processed}/{total}] Processing row index {idx}...", end="", flush=True)
        joint_result = call_llm(title, abstract, raw_field_label, parent_fields, allowed_subfields, system_prompt)

        predicted_subfields = None
        main_fields = None
        joint_status = "failed"
        if joint_result is not None:
            predicted_subfields, main_fields = joint_result
            joint_status = "ok"

        df.at[idx, "predicted_fieldsOfStudy"] = predicted_subfields
        df.at[idx, "main_fields"] = main_fields

        print(f" joint classification {joint_status}")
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
