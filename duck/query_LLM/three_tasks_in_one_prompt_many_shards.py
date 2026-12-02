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

# Update this list with the shard identifiers (e.g., "0268") you want to process.
SHARD_IDS = [
    "0002", "0003"
]
SHARD_BASE_DIR = Path("/home/dtth/proj_paper/duck/output_shard")
INPUT_FILENAME = "original_data.csv"
OUTPUT_FILENAME = "result_70.csv"
BATCH_SUBDIR = "batch"
FIELDS_CSV_PATH = Path("/home/dtth/proj_paper/duck/data/fields.csv")
BATCH_SIZE = 50
BASE_COOLDOWN = 1.5
MAX_SUBFIELDS = 5
_SPLIT_PATTERN = re.compile(r"[;,]")
MAX_MAIN_FIELDS = 3
MIN_MATCH = 70.0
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
    "Always reply with a JSON array of exactly three items: "
    f"the first item is an array containing 1 to {MAX_SUBFIELDS} unique subfields that describe the paper. "
    "Each subfield should represent a recognized area of study that is commonly taught as a major or specialization in universities and is frequently studied or published about in scientific papers. "
    "Subfields must be specific enough to represent distinct areas of research or education, and you must include only those that are strongly justified by the provided title, abstract, or context—omit any weakly related subfield and never output probabilities for subfields. "
    f"The second item is an array containing between 1 and {MAX_MAIN_FIELDS} unique main disciplines chosen only from the allowed list supplied by the user. "
    "Each discipline must be strongly supported by the provided title, abstract, and context, listed from highest to lowest relevance, and the list must never exceed the allowed maximum. "
    f"The third item is an array of integer match percentages (0-100) corresponding to the main-disciplines array, sorted from highest to lowest confidence, and you must omit any discipline whose match probability is below {MIN_MATCH} percent. "
    "Never include commentary or return an empty structure, and exclude any main-discipline names from the subfield array."
)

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


def _normalize_shard_id(shard_id: str) -> str:
    shard_text = str(shard_id).strip()
    if not shard_text:
        raise ValueError("Shard ID cannot be empty.")
    if shard_text.isdigit():
        shard_text = shard_text.zfill(4)
    return shard_text


def _build_shard_paths(shard_id: str) -> tuple[str, Path, Path, Path]:
    shard_label = _normalize_shard_id(shard_id)
    shard_dir = SHARD_BASE_DIR / shard_label
    input_path = shard_dir / INPUT_FILENAME
    output_path = shard_dir / OUTPUT_FILENAME
    batch_template = shard_dir / BATCH_SUBDIR / OUTPUT_FILENAME
    return shard_label, input_path, output_path, batch_template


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
        return None, (
            f"The main-field array contains {len(normalized)} items but the maximum allowed is {MAX_MAIN_FIELDS}."
        )
    return normalized, ""


def _normalize_match_scores(values: list, expected_len: int) -> tuple[Optional[list[float]], str]:
    if len(values) != expected_len:
        return None, (
            f"the match-score array contains {len(values)} items but must match the {expected_len} main-field entries."
        )
    normalized: list[float] = []
    for item in values:
        if isinstance(item, (int, float)):
            score = float(item)
        elif isinstance(item, str):
            stripped = item.strip()
            if stripped.endswith("%"):
                stripped = stripped[:-1].strip()
            if not stripped:
                return None, "the match-score array contains an empty string"
            try:
                score = float(stripped)
            except ValueError:
                return None, f"'{item}' is not a valid percentage."
        else:
            return None, "the match-score array contains a non-numeric item"
        if not 0 <= score <= 100:
            return None, f"{score} is outside the 0-100 percentage range."
        normalized.append(score)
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


def _parse_joint_response(raw_text: str) -> tuple[Optional[list[str]], Optional[list[str]], Optional[list[float]], str]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return None, None, None, "the response is not valid JSON"

    if not isinstance(parsed, list) or len(parsed) != 3:
        return None, None, None, "the response must be a JSON array with three nested arrays"

    subfields_raw = parsed[0]
    main_fields_raw = parsed[1]
    match_scores_raw = parsed[2]

    if not isinstance(subfields_raw, list):
        return None, None, None, "the first item (subfields) is not a JSON array"
    if not isinstance(main_fields_raw, list):
        return None, None, None, "the second item (main fields) is not a JSON array"
    if not isinstance(match_scores_raw, list):
        return None, None, None, "the third item (match percentages) is not a JSON array"

    subfields, sub_error = _validate_subfield_response(subfields_raw)
    if subfields is None:
        return None, None, None, sub_error

    main_fields, main_error = _normalize_main_field_response(main_fields_raw)
    if main_fields is None:
        return None, None, None, main_error

    match_scores, score_error = _normalize_match_scores(match_scores_raw, len(main_fields))
    if match_scores is None:
        return None, None, None, score_error

    return subfields, main_fields, match_scores, ""


def _build_user_prompt(
    title: str,
    abstract: str,
    raw_fields_label: str,
    parent_fields: list[str],
    allowed_subfields: list[str],
) -> str:
    sections = [
        "Use the provided paper information to determine both detailed subfields and broader main disciplines.",
        f"1. Subfields array: include between 1 and {MAX_SUBFIELDS} non-empty unique subfields of universities describing the paper.",
        "Each subfield should represent a recognized area of study that is commonly taught as a major or specialization in universities and is frequently studied or published about in scientific papers.",
        "Subfields must be specific enough to represent distinct areas of research or education, and you must only list subfields that are clearly and strongly supported by the provided information—omit any weak or tangential matches.",
        "Do NOT include any of the allowed main disciplines in this array.",
        "Each textual array must contain unique items only; do not repeat any subfield or any main-field entry.",
        f"2. Main fields array: include between 1 and {MAX_MAIN_FIELDS} unique disciplines chosen ONLY from the allowed main discipline list, sorted from highest to lowest relevance, and only if their match probability is at least {MIN_MATCH} percent.",
        f"Select up to {MAX_MAIN_FIELDS} disciplines that are most strongly justified by the provided title, abstract, or surrounding context, and omit weakly related areas.",
        f"If several appear relevant, list only the strongest options without exceeding {MAX_MAIN_FIELDS}, in descending order of support.",
        f"3. Probability array: provide integer match percentages (0-100) corresponding to the second array in the same order, sorted from strongest to weakest evidence, and omit any discipline whose probability is below {MIN_MATCH} percent.",
        "Output exactly three JSON arrays in this order: [[subfields...], [main_fields...], [probabilities...]]. No commentary or extra text."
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
    max_retries: int = 7,
    cooldown: float = 5,
) -> Optional[tuple[list[str], list[str], list[float]]]:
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

        if response.status_code == 429:
            try:
                error_payload = response.json()
                error_message = error_payload.get("error", {}).get("message")
            except (ValueError, requests.exceptions.JSONDecodeError):
                error_message = None
            message = error_message or response.text.strip() or "rate limit reached"
            wait = min(120, BASE_COOLDOWN * attempt * 2)
            print(f"    Rate limited (429): {message}. Waiting {wait:.1f}s before retry...", flush=True)
            time.sleep(wait)
            continue

        if response.status_code == 401:
            wait = BASE_COOLDOWN * attempt
            print(f"    Authentication error 401; retrying in {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue

        if response.status_code >= 500:
            wait = BASE_COOLDOWN * attempt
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

        subfields, main_fields, match_scores, error_reason = _parse_joint_response(text)
        if subfields is not None and main_fields is not None and match_scores is not None:
            filtered_pairs = [
                (field, score)
                for field, score in zip(main_fields, match_scores)
                if score >= MIN_MATCH
            ]
            filtered_pairs.sort(key=lambda item: item[1], reverse=True)
            filtered_pairs = filtered_pairs[:MAX_MAIN_FIELDS]
            filtered_fields = [field for field, _ in filtered_pairs]
            filtered_scores = [int(round(score)) for _, score in filtered_pairs]
            return subfields, filtered_fields, filtered_scores

        retry_sections = [
            f"That output is invalid because {error_reason}.",
            "Respond with exactly three JSON arrays structured like [[subfield1, ...], [mainField1, ...], [matchPercent1, ...]].",
            f"The first array must contain 1 to {MAX_SUBFIELDS} general unique subfields of universities that are not main disciplines.",
            "Each subfield should represent a recognized area of study that is commonly taught as a major or specialization in universities and is frequently studied or published about in scientific papers. ",
            "Subfields must be specific enough to represent distinct areas of research or education, and you must only include subfields that are clearly and strongly supported by the provided information; omit any weakly related option.",
            f"The second array must contain between 1 and {MAX_MAIN_FIELDS} unique disciplines chosen ONLY from the allowed main discipline list below, again sorted from the strongest evidence to the weakest, and each item must have a match probability of at least {MIN_MATCH} percent.",
            f"Each discipline must be strongly supported by the paper, you must never exceed {MAX_MAIN_FIELDS} items or repeat any entry, and weaker matches below {MIN_MATCH} percent must be omitted.",
            f"The third array must provide integer match percentages (0-100) for each listed main discipline in the same order, sorted from strongest to weakest, and contain only numeric values. Do not provide probabilities for the subfield array.",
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


def _process_shard(shard_id: str) -> None:
    shard_label, input_path, output_path, batch_template = _build_shard_paths(shard_id)
    print(f"\n=== Processing shard {shard_label} ===")

    if not input_path.exists():
        print(f"    Input CSV not found: {input_path}. Skipping shard.")
        return

    df = pd.read_csv(input_path)

    for col in ("title", "abstract", "fieldsOfStudy"):
        if col not in df.columns:
            df[col] = ""

    title_series = df["title"].fillna("").astype(str)
    abstract_series = df["abstract"].fillna("").astype(str)
    fields_series = df["fieldsOfStudy"].fillna("").astype(str)

    clean_abstract_series = abstract_series.map(clean_scientific_text)

    field_context = fields_series.map(_resolve_field_context)
    matched_fields_series = field_context.map(lambda pair: pair[0])
    candidate_subfields_series = field_context.map(lambda pair: pair[1])

    has_title = title_series.str.strip().ne("")
    has_abstract = clean_abstract_series.str.strip().ne("")
    usable_mask = has_abstract

    df["predicted_fieldsOfStudy"] = None
    df["main_fields"] = None
    df["probability"] = None

    total = int(usable_mask.sum())
    print(f"Found {total} rows with an abstract in shard {shard_label}.")
    if total == 0:
        print("Nothing to process.")
        return

    for processed, idx in enumerate(df.index[usable_mask], start=1):
        title = title_series.at[idx] if has_title.at[idx] else None
        abstract = clean_abstract_series.at[idx] if has_abstract.at[idx] else None

        if not (abstract or "").strip():
            print(f"[{shard_label} {processed}/{total}] Row {idx} skipped (no abstract).")
            continue

        parent_fields = matched_fields_series.at[idx]
        allowed_subfields = candidate_subfields_series.at[idx]

        raw_field_label = fields_series.at[idx]
        system_prompt = SYSTEM_PROMPT_TEMPLATE

        print(f"[{shard_label} {processed}/{total}] Processing row index {idx}...", end="", flush=True)
        joint_result = call_llm(title, abstract, raw_field_label, parent_fields, allowed_subfields, system_prompt)

        predicted_subfields = None
        main_fields = None
        probabilities = None
        joint_status = "failed"
        if joint_result is not None:
            predicted_subfields, main_fields, probabilities = joint_result
            joint_status = "ok"

        df.at[idx, "predicted_fieldsOfStudy"] = predicted_subfields
        df.at[idx, "main_fields"] = main_fields
        df.at[idx, "probability"] = json.dumps(probabilities) if probabilities is not None else None

        print(f" joint classification {joint_status}")
        time.sleep(3)

        if processed % BATCH_SIZE == 0 or processed == total:
            batch_num = processed // BATCH_SIZE + (1 if processed % BATCH_SIZE else 0)
            batch_dir = batch_template.parent
            os.makedirs(batch_dir, exist_ok=True)
            batch_path = batch_dir / f"{batch_template.stem}_batch_{batch_num:03d}.csv"
            df.to_csv(batch_path, index=False)
            print(f"    Saved batch {batch_num} to {batch_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Annotated CSV written to: {output_path}")


def main() -> None:
    if not SHARD_IDS:
        print("No shard IDs configured in SHARD_IDS; please update the list before running.")
        return

    success_count = 0
    failures = 0
    total = len(SHARD_IDS)

    for shard_id in SHARD_IDS:
        try:
            _process_shard(shard_id)
        except Exception as exc:
            failures += 1
            print(f"Error while processing shard {shard_id}: {exc}")
            continue
        success_count += 1

    print(f"Completed {success_count} / {total} shards without errors (100% success for those shards).")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
