#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

FIELD_CATEGORY_MAP: Dict[str, Tuple[str, str]] = {
    "Agricultural and Food Sciences": ("Agricultural Sciences", "Agricultural and Food Sciences"),
    "Art": ("Arts & Humanities", "Art"),
    "Biology": ("Life Sciences & Medicine", "Biology"),
    "Business": ("Business & Economics", "Business"),
    "Chemistry": ("Natural Sciences", "Chemistry"),
    "Computer Science": ("Engineering & Technology", "Computer Science"),
    "Economics": ("Business & Economics", "Economics"),
    "Education": ("Education", "Education"),
    "Engineering": ("Engineering & Technology", "Engineering"),
    "Environmental Science": ("Environmental & Earth Sciences", "Environmental Science"),
    "Geography": ("Environmental & Earth Sciences", "Geography"),
    "Geology": ("Environmental & Earth Sciences", "Geology"),
    "History": ("Arts & Humanities", "History"),
    "Law": ("Social Sciences", "Law"),
    "Linguistics": ("Arts & Humanities", "Linguistics"),
    "Materials Science": ("Engineering & Technology", "Materials Science"),
    "Mathematics": ("Natural Sciences", "Mathematics"),
    "Medicine": ("Life Sciences & Medicine", "Medicine"),
    "Philosophy": ("Arts & Humanities", "Philosophy"),
    "Physics": ("Natural Sciences", "Physics"),
    "Political Science": ("Social Sciences", "Political Science"),
    "Psychology": ("Social Sciences", "Psychology"),
    "Sociology": ("Social Sciences", "Sociology"),
}


@dataclass(frozen=True)
class InstitutionRecord:
    canonical_name: str
    website: str
    normalized_variants: Tuple[str, ...]


def normalize_text(text: Optional[str]) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


def load_institution_index(csv_path: Path) -> List[InstitutionRecord]:
    records: List[InstitutionRecord] = []
    seen_keys: Set[Tuple[str, str]] = set()
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            website = (row.get("Website") or "").strip()
            if ".edu.vn" not in website.lower():
                continue
            english = (row.get("English Name") or "").strip()
            vietnamese = (row.get("Vietnamese Name") or "").strip()
            canonical = english or vietnamese
            if not canonical:
                continue
            variants = {normalize_text(english), normalize_text(vietnamese)}
            variants.discard("")
            if not variants:
                continue
            dedupe_key = (canonical.lower(), website.lower())
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            records.append(
                InstitutionRecord(
                    canonical_name=canonical,
                    website=website,
                    normalized_variants=tuple(sorted(variants)),
                )
            )
    return records


def extract_affiliation_segments(raw: str) -> List[str]:
    segments = [raw]
    for delimiter in ("\n", ";", "|"):
        updated: List[str] = []
        for seg in segments:
            updated.extend(seg.split(delimiter))
        segments = updated
    # comma is handled last to avoid breaking entity names prematurely
    final_segments: List[str] = []
    for segment in segments:
        if len(segment) > 150:
            final_segments.extend(segment.split(","))
        else:
            final_segments.append(segment)
    cleaned = [seg.strip() for seg in final_segments if seg.strip()]
    return cleaned or [raw]


def find_vietnamese_institutions(
    affiliations: Iterable[str], index: Sequence[InstitutionRecord]
) -> List[InstitutionRecord]:
    matched: Dict[str, InstitutionRecord] = {}
    for aff in affiliations:
        if not aff:
            continue
        norm_aff = normalize_text(aff)
        if not norm_aff:
            continue
        segments = extract_affiliation_segments(aff)
        normalized_segments = {normalize_text(seg) for seg in segments}
        normalized_segments.add(norm_aff)
        normalized_segments.discard("")
        for inst in index:
            for variant in inst.normalized_variants:
                if not variant or len(variant) < 4:
                    continue
                if any(variant in seg for seg in normalized_segments):
                    matched[inst.canonical_name] = inst
                    break
    return list(matched.values())


def collect_field_categories(record: dict) -> Dict[str, List[str]]:
    categories: List[str] = []
    fos_entries = record.get("api_s2FieldsOfStudy") or []
    for item in fos_entries:
        if isinstance(item, dict):
            cat = item.get("category")
            if cat:
                categories.append(cat)
    if not categories:
        fallback = record.get("api_fieldsOfStudy") or []
        categories.extend([cat for cat in fallback if isinstance(cat, str)])
    if not categories:
        return {"Uncategorized": ["Unlabeled"]}
    grouped: Dict[str, Set[str]] = defaultdict(set)
    for cat in categories:
        level1, level2 = FIELD_CATEGORY_MAP.get(cat, ("Other Fields", cat))
        grouped[level1].add(level2)
    return {level1: sorted(level2s) for level1, level2s in grouped.items()}


def extract_title(record: dict) -> Optional[str]:
    title = record.get("api_title")
    if title:
        return title
    annotations = record.get("content", {}).get("annotations", {})
    ann_title = annotations.get("title")
    if isinstance(ann_title, list) and ann_title:
        return ann_title[0]
    if isinstance(ann_title, str):
        return ann_title
    content_title = record.get("content", {}).get("title")
    if content_title:
        return content_title
    return None


def extract_affiliations(record: dict) -> List[str]:
    annotations = record.get("content", {}).get("annotations", {})
    aff = annotations.get("authoraffiliation")
    if isinstance(aff, list):
        return [item for item in aff if isinstance(item, str) and item.strip()]
    if isinstance(aff, str) and aff.strip():
        return [aff]
    return []


def extract_doi(record: dict) -> Optional[str]:
    ext_ids = record.get("externalids") or {}
    doi = ext_ids.get("doi")
    if doi:
        return doi
    api_doi = record.get("api_externalids", {}).get("doi") if isinstance(record.get("api_externalids"), dict) else None
    return api_doi


def load_database(db_path: Path) -> Dict[str, dict]:
    existing: Dict[str, dict] = {}
    if not db_path.exists():
        return existing
    with db_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            corpusid = str(obj.get("corpusid"))
            if corpusid and corpusid not in existing:
                existing[corpusid] = obj
    return existing


def append_records(db_path: Path, records: Sequence[dict]) -> None:
    if not records:
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_path.open("a", encoding="utf-8") as f:
        for record in records:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")


def process_input_file(
    input_path: Path,
    db_records: Dict[str, dict],
    institution_index: Sequence[InstitutionRecord],
) -> Tuple[int, int, List[dict]]:
    with input_path.open("r", encoding="utf-8") as f:
        dataset = json.load(f)
    processed, stored = 0, 0
    new_records: List[dict] = []
    for corpusid_str, payload in dataset.items():
        processed += 1
        if corpusid_str in db_records:
            continue
        affiliations = extract_affiliations(payload)
        institutions = find_vietnamese_institutions(affiliations, institution_index)
        if not institutions:
            continue
        fields = collect_field_categories(payload)
        title = extract_title(payload)
        if not title:
            continue
        entry = {
            "corpusid": int(corpusid_str),
            "doi": extract_doi(payload),
            "title": title,
            "vietnamese_institutions": [inst.canonical_name for inst in institutions],
            "academic_fields": fields,
        }
        db_records[corpusid_str] = entry
        new_records.append(entry)
        stored += 1
    return processed, stored, new_records


def aggregate_rankings(db_records: Dict[str, dict]) -> Tuple[Dict[str, int], Dict[str, Dict[str, int]]]:
    institution_counts: Dict[str, int] = defaultdict(int)
    field_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for record in db_records.values():
        institutions = record.get("vietnamese_institutions") or []
        fields = record.get("academic_fields") or {}
        for inst in set(institutions):
            institution_counts[inst] += 1
            for level1, subs in fields.items():
                for level2 in subs:
                    field_counts[level1][inst] += 1
    return institution_counts, field_counts


def render_markdown(
    total_counts: Dict[str, int],
    field_counts: Dict[str, Dict[str, int]],
    output_path: Path,
) -> None:
    lines: List[str] = []
    lines.append("# Vietnam Research Rankings")
    lines.append("")
    lines.append("## Overall Leaderboard")
    lines.append("")
    lines.append("| Rank | Institution | Publications |")
    lines.append("| --- | --- | --- |")
    for rank, (institution, count) in enumerate(sorted(total_counts.items(), key=lambda x: (-x[1], x[0])), start=1):
        lines.append(f"| {rank} | {institution} | {count} |")
    lines.append("")
    for level1 in sorted(field_counts.keys()):
        lines.append(f"## {level1}")
        lines.append("")
        lines.append("| Rank | Institution | Publications |")
        lines.append("| --- | --- | --- |")
        sorted_counts = sorted(field_counts[level1].items(), key=lambda x: (-x[1], x[0]))
        for rank, (institution, count) in enumerate(sorted_counts, start=1):
            lines.append(f"| {rank} | {institution} | {count} |")
        lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process S2ORC exports and update Vietnam research rankings.")
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Path(s) to output_combined.json files to process.",
    )
    parser.add_argument(
        "--database",
        default="proj_paper/duy/agent_combined/vietnam_ranking_database.jsonl",
        help="Path to the JSONL database file.",
    )
    parser.add_argument(
        "--university-csv",
        default="proj_paper/universities_with_websites.csv",
        help="CSV with Vietnamese institutions and their websites.",
    )
    parser.add_argument(
        "--report",
        default="proj_paper/duy/agent_combined/VIETNAM_RESEARCH_RANKINGS.md",
        help="Path to write the Markdown ranking report.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    db_path = Path(args.database)
    institution_index = load_institution_index(Path(args.university_csv))
    db_records = load_database(db_path)
    total_processed = 0
    total_stored = 0
    newly_inserted: List[dict] = []
    for input_path in args.inputs:
        processed, stored, new_records = process_input_file(Path(input_path), db_records, institution_index)
        total_processed += processed
        total_stored += stored
        newly_inserted.extend(new_records)
    append_records(db_path, newly_inserted)
    total_counts, field_counts = aggregate_rankings(db_records)
    render_markdown(total_counts, field_counts, Path(args.report))
    print(f"Processed {total_processed} records, stored {total_stored} Vietnamese-affiliated papers.")
    print(f"Database now contains {len(db_records)} unique entries.")
    print(f"Report written to {args.report}")


if __name__ == "__main__":
    main()
