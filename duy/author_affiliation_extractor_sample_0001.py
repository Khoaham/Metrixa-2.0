#!/usr/bin/env python3
"""
Wrapper around author_affiliation_extractor that only processes the first 70
papers from extracted_combined/0001/output_combined.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import time
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import author_affiliation_extractor as extractor

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_FILE = SCRIPT_DIR / "extracted_combined" / "0001" / "output_combined.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "author_affiliations_0001_first70.json"
CHUNK_SIZE = 10
LOGGER = logging.getLogger("author_affiliation_extractor_sample_0001")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process the first 70 papers from shard 0001.")
    parser.add_argument(
        "--data-file",
        type=Path,
        default=DEFAULT_DATA_FILE,
        help="Path to extracted_combined/0001/output_combined.json (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Where to write the summarized affiliations (default: %(default)s).",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=70,
        help="How many papers to process (default: %(default)s).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Seconds to sleep between papers to avoid rate limits.",
    )
    parser.add_argument("--num-prompts", type=int, default=10, help="How many prompts to send concurrently.")
    parser.add_argument(
        "--log-file",
        type=Path,
        default=SCRIPT_DIR / "author_affiliation_sample.log",
        help="Where to write the execution log (default: %(default)s).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    return parser.parse_args(argv)


def build_chunks(records: Sequence[Tuple[str, dict]], chunk_size: int) -> List[List[Tuple[str, dict]]]:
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    extractor.configure_logging(verbose=args.verbose)

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(args.log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(file_handler)

    if not args.data_file.exists():
        raise FileNotFoundError(f"Data file not found: {args.data_file}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    start_time = datetime.now()

    records_iter = extractor.load_json_records([args.data_file])
    if args.max_papers > 0:
        records = list(islice(records_iter, args.max_papers))
    else:
        records = list(records_iter)

    chunks = build_chunks(records, CHUNK_SIZE)
    if not chunks:
        LOGGER.error("No eligible records found in %s", args.data_file)
        end_time = datetime.now()
        print(f"Start time: {start_time.isoformat()}")
        print(f"End time: {end_time.isoformat()}")
        return 1

    output: Dict[str, dict] = {}
    processed = 0

    def worker(chunk: List[Tuple[str, dict]]):
        session = extractor.build_session()
        results = []
        try:
            for paper_id, record in chunk:
                try:
                    result = extractor.process_record(paper_id, record, session=session)
                except Exception as exc:  # pragma: no cover - processing errors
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
        future_map = {executor.submit(worker, chunk): idx for idx, chunk in enumerate(chunks)}
        for future in concurrent.futures.as_completed(future_map):
            try:
                batch_results = future.result()
            except Exception as exc:  # pragma: no cover - worker failure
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
        LOGGER.error("No papers were processed successfully; nothing to write.")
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
