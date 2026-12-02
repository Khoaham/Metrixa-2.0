#!/usr/bin/env python3
"""
Quick utility to verify whether S2ORC shards (or any extracted files) actually
carry affiliation annotations. Optionally, you can poke the Semantic Scholar API
to confirm whether requesting `authors.affiliations` returns anything useful for
the IDs you care about.

Examples:
    python verify_affiliations.py S2ORC_real/0508.gz --max-records 10000
    python verify_affiliations.py S2ORC_real --sample 5
    python verify_affiliations.py S2ORC_real/0508.gz \\
        --semantic-paper-ids 255840421 110295175 --api-key YOUR_KEY
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

try:
    import requests
except ImportError:  # pragma: no cover - requests should already exist
    requests = None

# Default paths so the script can run without arguments.
DEFAULT_INPUTS = ["/home/dtth/proj_paper/S2ORC_real/0508.gz"]


def preview(value, max_len: int = 160) -> str:
    """Return a short textual preview of arbitrary values."""
    try:
        text = json.dumps(value, ensure_ascii=False)
    except TypeError:
        text = str(value)
    if len(text) > max_len:
        return text[:max_len] + "..."
    return text


def extract_affiliation_sources(record: dict) -> List[Dict[str, str]]:
    """Return a list describing where affiliation data appears inside record."""
    hits: List[Dict[str, str]] = []

    def add_hit(location: str, value):
        if value in (None, "", [], {}):
            return
        hits.append({"location": location, "value": preview(value)})

    content_ann = record.get("content", {}).get("annotations")
    if isinstance(content_ann, dict) and "affiliation" in content_ann:
        add_hit("content.annotations.affiliation", content_ann["affiliation"])

    body_ann = record.get("body", {}).get("annotations")
    if isinstance(body_ann, dict) and "affiliation" in body_ann:
        add_hit("body.annotations.affiliation", body_ann["affiliation"])

    bibliography_ann = record.get("bibliography", {}).get("annotations")
    if isinstance(bibliography_ann, dict) and "affiliation" in bibliography_ann:
        add_hit("bibliography.annotations.affiliation", bibliography_ann["affiliation"])

    if "affiliations" in record:
        add_hit("top_level.affiliations", record.get("affiliations"))

    authors = record.get("authors")
    if isinstance(authors, list):
        # Some S2ORC records embed per-author metadata already.
        aff_values = []
        for entry in authors:
            if isinstance(entry, dict) and entry.get("affiliations"):
                aff_values.append(entry["affiliations"])
        if aff_values:
            add_hit("authors[].affiliations", aff_values)

    return hits


def scan_s2orc_file(path: Path, max_records: int, sample_limit: int):
    """Scan a gzipped S2ORC file for affiliation annotations."""
    scanned = 0
    hits = 0
    samples: List[Dict[str, str]] = []

    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fin:
        for line in fin:
            if max_records and scanned >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            scanned += 1
            sources = extract_affiliation_sources(record)
            if not sources:
                continue

            hits += 1
            if len(samples) < sample_limit:
                cid = record.get("corpusid") or record.get("corpus_id") or "UNKNOWN"
                samples.append(
                    {
                        "corpusid": str(cid),
                        "sources": sources,
                    }
                )

    return {
        "file": str(path),
        "scanned": scanned,
        "hits": hits,
        "hit_rate": (hits / scanned) if scanned else 0.0,
        "samples": samples,
    }


def resolve_inputs(inputs: Sequence[str]) -> List[Path]:
    """Expand directories to *.gz files; validate existence."""
    paths: List[Path] = []
    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            print(f"⚠️  Path not found: {p}", file=sys.stderr)
            continue
        if p.is_dir():
            paths.extend(sorted(p.glob("*.gz")))
        else:
            paths.append(p)
    return paths


def semantic_scholar_probe(ids: Sequence[str], api_key: str, id_type: str = "CorpusId"):
    """Ask the Semantic Scholar API whether authors.affiliations is populated."""
    if requests is None:
        print("❌ requests is not installed; cannot query Semantic Scholar.", file=sys.stderr)
        return []
    if not ids:
        return []

    batches = []
    chunk = 50
    headers = {"x-api-key": api_key} if api_key else {}
    endpoint = "https://api.semanticscholar.org/graph/v1/paper/batch"

    for start in range(0, len(ids), chunk):
        batch_ids = ids[start : start + chunk]
        body = {"ids": [f"{id_type}:{pid}" for pid in batch_ids]}
        params = {"fields": "title,authors.name,authors.affiliations"}

        try:
            resp = requests.post(endpoint, headers=headers, params=params, json=body, timeout=30)
        except Exception as exc:  # pragma: no cover - network issues
            print(f"❌ Semantic Scholar request failed: {exc}", file=sys.stderr)
            continue

        if resp.status_code != 200:
            print(
                f"⚠️  Semantic Scholar returned {resp.status_code}: {resp.text}",
                file=sys.stderr,
            )
            continue

        batches.extend(resp.json())
        time.sleep(1.2)  # match the rate-limit cadence used elsewhere

    summary = []
    for rec in batches:
        if not isinstance(rec, dict):
            continue
        authors = rec.get("authors") or []
        aff_count = sum(
            1 for author in authors if isinstance(author, dict) and author.get("affiliations")
        )
        summary.append(
            {
                "paperId": rec.get("paperId"),
                "corpusId": rec.get("corpusId"),
                "authors_with_affiliation": aff_count,
                "total_authors": len(authors),
                "title_preview": preview(rec.get("title", ""), 80),
            }
        )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Verify whether S2ORC shards and Semantic Scholar provide affiliation data.",
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=None,
        help=(
            "Paths to .gz shards or directories containing them. "
            "Defaults to /home/dtth/proj_paper/S2ORC_real/0508.gz."
        ),
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=5000,
        help="Max records to inspect per file (0 = no limit).",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=5,
        help="How many example hits to keep per file.",
    )
    parser.add_argument(
        "--semantic-paper-ids",
        nargs="+",
        help="Optional list of CorpusId/PaperId values to query via Semantic Scholar.",
    )
    parser.add_argument(
        "--semantic-id-type",
        choices=["CorpusId", "PaperId"],
        default="CorpusId",
        help="Interpretation of --semantic-paper-ids (default: CorpusId).",
    )
    parser.add_argument(
        "--api-key",
        help="Semantic Scholar API key (set if you plan to probe the API).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_paths = args.inputs or DEFAULT_INPUTS
    gz_files = resolve_inputs(input_paths)

    if not gz_files:
        print("❌ No valid .gz inputs found.", file=sys.stderr)
        return 1

    total_scanned = 0
    total_hits = 0
    for path in gz_files:
        result = scan_s2orc_file(path, args.max_records, args.sample)
        total_scanned += result["scanned"]
        total_hits += result["hits"]

        print(f"\n📄 {result['file']}")
        print(f"   Scanned records : {result['scanned']}")
        print(f"   Records w/ affs : {result['hits']}")
        hit_rate = result["hit_rate"] * 100 if result["scanned"] else 0
        print(f"   Hit rate        : {hit_rate:.2f}%")

        if result["samples"]:
            print("   Sample hits:")
            for sample in result["samples"]:
                print(f"     - corpusid={sample['corpusid']}")
                for src in sample["sources"]:
                    print(f"         {src['location']}: {src['value']}")
        else:
            print("   No affiliation annotations found in sampled records.")

    if len(gz_files) > 1:
        overall_rate = (total_hits / total_scanned * 100) if total_scanned else 0
        print(
            f"\n📊 Overall: {total_hits} / {total_scanned} records "
            f"({overall_rate:.2f}%) carried affiliation annotations."
        )

    if args.semantic_paper_ids:
        if not args.api_key:
            print("\n⚠️  Provide --api-key to probe Semantic Scholar.", file=sys.stderr)
        else:
            print("\n🌐 Probing Semantic Scholar for authors.affiliations ...")
            summary = semantic_scholar_probe(
                args.semantic_paper_ids,
                api_key=args.api_key,
                id_type=args.semantic_id_type,
            )
            if not summary:
                print("No API records returned.")
            else:
                for rec in summary:
                    print(
                        f" - corpusId={rec.get('corpusId')} "
                        f"({rec['authors_with_affiliation']}/{rec['total_authors']} authors "
                        "reported affiliations)"
                    )
                    print(f"     title: {rec['title_preview']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
