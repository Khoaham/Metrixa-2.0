#!/usr/bin/env python3
"""
Scan extracted S2ORC chunks and record which filter strings matched each paper.

The script rebuilds the filter automaton that combined_256.py used, walks a
configurable range of folders (e.g. 0000 → 0508), and for every paper in each
folder's parsed/output JSON files stores the corpus ID, best-effort title, and
the list of matched filter strings.
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


def string_proc(a: str | int | float) -> str:
    """Normalize a string similar to combined_256.py."""
    if not isinstance(a, str):
        a = str(a)
    nfkd_form = unicodedata.normalize("NFKD", a)
    return "".join(c for c in nfkd_form if c.isalpha() or c.isdigit()).lower()


def _extract_strings(obj) -> List[str]:
    """Recursively pull out raw strings from nested dict/list structures."""
    out: List[str] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(_extract_strings(v))
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            out.extend(_extract_strings(v))
    elif isinstance(obj, str):
        out.append(obj)
    return out


class PureAho:
    """Lightweight Aho-Corasick automaton (fallback when pyahocorasick is missing)."""

    def __init__(self):
        self.nodes = [{"next": {}, "fail": 0, "out": []}]

    def add_word(self, word: str, value: str | None = None):
        node = 0
        for ch in word:
            nxt = self.nodes[node]["next"].get(ch)
            if nxt is None:
                nxt = len(self.nodes)
                self.nodes.append({"next": {}, "fail": 0, "out": []})
                self.nodes[node]["next"][ch] = nxt
            node = nxt
        self.nodes[node]["out"].append(value if value is not None else word)

    def make_automaton(self):
        q = deque()
        for _, node in self.nodes[0]["next"].items():
            self.nodes[node]["fail"] = 0
            q.append(node)
        while q:
            r = q.popleft()
            for ch, u in list(self.nodes[r]["next"].items()):
                q.append(u)
                f = self.nodes[r]["fail"]
                while f and ch not in self.nodes[f]["next"]:
                    f = self.nodes[f]["fail"]
                self.nodes[u]["fail"] = self.nodes[f]["next"].get(ch, 0)
                self.nodes[u]["out"].extend(self.nodes[self.nodes[u]["fail"]]["out"])

    def iter(self, text: str) -> Iterable[Tuple[int, str]]:
        node = 0
        for i, ch in enumerate(text):
            while node and ch not in self.nodes[node]["next"]:
                node = self.nodes[node]["fail"]
            node = self.nodes[node]["next"].get(ch, 0)
            if self.nodes[node]["out"]:
                for val in self.nodes[node]["out"]:
                    yield i, val


def build_automaton(filter_path: Path):
    """Return automaton + mapping from normalized string to original strings."""
    with filter_path.open("r", encoding="utf-8") as f:
        filter_data = json.load(f)

    norm_to_originals: Dict[str, List[str]] = {}
    for raw in _extract_strings(filter_data):
        norm = string_proc(raw)
        if not norm:
            continue
        norm_to_originals.setdefault(norm, [])
        if raw not in norm_to_originals[norm]:
            norm_to_originals[norm].append(raw)

    patterns = list(norm_to_originals.keys())
    try:
        import ahocorasick  # type: ignore

        automaton = ahocorasick.Automaton()
        for norm in patterns:
            automaton.add_word(norm, norm)
        automaton.make_automaton()

        class Wrapper:
            def __init__(self, autom):
                self._a = autom

            def iter(self, text: str):
                for idx, value in self._a.iter(text):
                    yield idx, value

        aho = Wrapper(automaton)
        print(f"Built pyahocorasick automaton with {len(patterns)} patterns.")
    except Exception:
        aho = PureAho()
        for norm in patterns:
            aho.add_word(norm, norm)
        aho.make_automaton()
        print(f"Built pure-Python automaton with {len(patterns)} patterns.")

    return aho, norm_to_originals


def collect_blob(parsed_obj: dict | None, output_obj: dict | None) -> str:
    """Gather searchable text from parsed + API-enriched entries."""
    strings: List[str] = []
    if parsed_obj:
        strings.extend(_extract_strings(parsed_obj))
    if output_obj:
        strings.extend(_extract_strings(output_obj))
    return " ".join(strings)


def pick_title(output_obj: dict | None, parsed_obj: dict | None) -> str | None:
    """Best-effort title extraction for reporting."""
    candidates: Sequence[str] = ()
    if output_obj:
        candidates = (
            output_obj.get("api_title"),
            output_obj.get("title"),
        )
    for cand in candidates:
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
    if parsed_obj:
        maybe_title = parsed_obj.get("content", {}).get("annotations", {}).get("title")
        if isinstance(maybe_title, str) and maybe_title.strip():
            return maybe_title.strip()
    return None


def pick_fields(output_obj: dict | None) -> Tuple[list | None, list | None]:
    """Return available fieldsOfStudy and s2FieldsOfStudy data."""
    if not output_obj:
        return None, None
    fos = output_obj.get("api_fieldsOfStudy") or output_obj.get("fieldsOfStudy")
    s2fos = output_obj.get("api_s2FieldsOfStudy") or output_obj.get("s2FieldsOfStudy")
    return fos, s2fos


def scan_folder(
    folder: Path,
    automaton,
    norm_to_originals: Dict[str, List[str]],
) -> Tuple[List[dict], int]:
    """Process a single folder, returning match entries and total records seen."""
    parsed_path = folder / "parsed_info_combined.json"
    output_path = folder / "output_combined.json"
    if not parsed_path.exists() or not output_path.exists():
        print(f"⚠️ Missing parsed/output files inside {folder}")
        return [], 0

    with parsed_path.open("r", encoding="utf-8") as f:
        parsed_data = json.load(f)
    with output_path.open("r", encoding="utf-8") as f:
        output_data = json.load(f)

    matches: List[dict] = []
    for corpusid, output_obj in output_data.items():
        parsed_obj = parsed_data.get(corpusid) or parsed_data.get(str(corpusid))
        blob = collect_blob(parsed_obj, output_obj)
        if not blob:
            continue
        norm_text = string_proc(blob)
        raw_matches = {val for _, val in automaton.iter(norm_text)}
        if not raw_matches:
            continue
        match_strings = []
        for norm in raw_matches:
            match_strings.extend(norm_to_originals.get(norm, [norm]))
        deduped = sorted({s.strip() for s in match_strings if s and s.strip()})
        fos, s2fos = pick_fields(output_obj)
        matches.append(
            {
                "corpusid": str(corpusid),
                "title": pick_title(output_obj, parsed_obj),
                "matched_strings": deduped,
                "folder": folder.name,
                "fieldsOfStudy": fos,
                "s2FieldsOfStudy": s2fos,
            }
        )
    return matches, len(output_data)


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect filter matches per paper.")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("/home/dtth/proj_paper/duy/extracted_combined"),
        help="Folder containing the 0xxx subdirectories.",
    )
    parser.add_argument(
        "--filter-path",
        type=Path,
        default=Path("/home/dtth/proj_paper/duy/filter_v1.json"),
        help="Filter JSON used when running combined_256.py.",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Starting folder index (inclusive).",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=508,
        help="Ending folder index (inclusive).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to store the aggregated JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    args = parse_args(argv)
    if args.start > args.end:
        print("Start index must be <= end index.", file=sys.stderr)
        return 1

    base_dir = args.base_dir
    base_dir.mkdir(parents=True, exist_ok=True)

    automaton, norm_to_originals = build_automaton(args.filter_path)

    start_idx, end_idx = args.start, args.end
    folders = [
        base_dir / f"{i:04d}"
        for i in range(start_idx, end_idx + 1)
        if (base_dir / f"{i:04d}").exists()
    ]
    if not folders:
        print("No folders found in the requested range.", file=sys.stderr)
        return 1

    all_matches: List[dict] = []
    total_records = 0
    for folder in folders:
        folder_matches, seen = scan_folder(folder, automaton, norm_to_originals)
        total_records += seen
        all_matches.extend(folder_matches)
        print(f"Processed {folder.name}: {len(folder_matches)} matches out of {seen} records.")

    out_path = args.output
    if out_path is None:
        out_path = base_dir.parent / f"match_summary_{start_idx:04d}_{end_idx:04d}.json"

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "filter": str(args.filter_path),
        "range": {"start": start_idx, "end": end_idx},
        "base_dir": str(base_dir),
        "stats": {
            "folders_found": len(folders),
            "records_seen": total_records,
            "records_with_matches": len(all_matches),
        },
        "results": all_matches,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(all_matches)} match entries to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
