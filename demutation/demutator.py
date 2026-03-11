# coding: utf-8
"""
Demutation pipeline:
1) formate (direct or llm)
2) depattern1..4 (apply all recognized reverse patterns)

Input can be one JSONL file or a directory containing JSONL files.
Output mirrors path under source/dataset_demut by default.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from typing import Dict, Iterator, List, Tuple

from formate import format_code
from pattern1 import apply_depattern_assignment_temp_var
from pattern2 import apply_depattern_if_and_true
from pattern3 import apply_depattern_print_and_try
from pattern4 import apply_depattern_not_neq

# Import centralized configuration
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import get_settings

# Get paths from centralized configuration
_settings = get_settings()
SOURCE_DATASET_ROOT = str(_settings.get_source_dataset_path())
DEFAULT_OUTPUT_ROOT = str(_settings.get_source_demut_path())


def _iter_jsonl_files(path: str) -> Iterator[str]:
    if os.path.isfile(path):
        if path.endswith(".jsonl"):
            yield path
        return
    for root, _, files in os.walk(path):
        for name in files:
            if name.endswith(".jsonl"):
                yield os.path.join(root, name)


def _resolve_output_path(input_file: str, output_root: str) -> str:
    input_abs = os.path.abspath(input_file)
    dataset_abs = os.path.abspath(SOURCE_DATASET_ROOT)

    if os.path.commonpath([input_abs, dataset_abs]) == dataset_abs:
        rel_path = os.path.relpath(input_abs, dataset_abs)
        return os.path.join(output_root, rel_path)

    # Fallback: keep file name when input is outside SOURCE_DATASET_ROOT
    return os.path.join(output_root, os.path.basename(input_file))


def _apply_depatterns(code: str, max_rounds: int = 4) -> str:
    current = code
    for _ in range(max_rounds):
        try:
            root = ast.parse(current)
        except SyntaxError:
            return current

        root = apply_depattern_assignment_temp_var(root)
        root = apply_depattern_if_and_true(root)
        root = apply_depattern_print_and_try(root)
        root = apply_depattern_not_neq(root)
        root = ast.fix_missing_locations(root)

        try:
            new_code = ast.unparse(root)
        except Exception:
            return current
        if new_code == current:
            break
        current = new_code
    return current


def demutate_code(
    code: str,
    method: str = "direct",
) -> str:
    # Step 1: formate
    formatted = format_code(code, method=method)
    # Step 2: depattern1..4
    return _apply_depatterns(formatted)


def process_file(
    input_file: str,
    output_file: str,
    method: str = "direct",
) -> Tuple[int, int]:
    processed = 0
    skipped = 0

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(input_file, "r", encoding="utf-8") as infile, open(output_file, "w", encoding="utf-8") as outfile:
        for line_num, line in enumerate(infile, 1):
            raw = line.strip()
            if not raw:
                skipped += 1
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                skipped += 1
                continue

            code = item.get("input")
            if not isinstance(code, str):
                skipped += 1
                continue

            try:
                demutated = demutate_code(code, method=method)
            except Exception as exc:
                print(f"Warning: demutate failed at {input_file}:{line_num}: {type(exc).__name__}: {exc}")
                skipped += 1
                continue

            out = item.copy()
            out["input"] = demutated
            outfile.write(json.dumps(out, ensure_ascii=False) + "\n")
            processed += 1

    return processed, skipped


def process_path(
    input_path: str,
    output_root: str = DEFAULT_OUTPUT_ROOT,
    method: str = "direct",
) -> Dict[str, str]:
    os.makedirs(output_root, exist_ok=True)
    mapping: Dict[str, str] = {}

    files: List[str] = sorted(_iter_jsonl_files(input_path))
    if not files:
        print(f"No JSONL files found under: {input_path}")
        return mapping

    total_processed = 0
    total_skipped = 0
    for in_file in files:
        out_file = _resolve_output_path(in_file, output_root)
        p, s = process_file(in_file, out_file, method=method)
        mapping[in_file] = out_file
        total_processed += p
        total_skipped += s
        print(f"[done] {in_file} -> {out_file} | processed={p}, skipped={s}")

    print("-" * 60)
    print(f"Total processed={total_processed}, skipped={total_skipped}, files={len(files)}")
    return mapping


def main():
    parser = argparse.ArgumentParser(description="Demutate JSONL code dataset.")
    parser.add_argument(
        "--input_path",
        required=True,
        help="Input JSONL file or directory (e.g. source/dataset/memall or nmeall)",
    )
    parser.add_argument(
        "--output_root",
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Output root directory (default: {DEFAULT_OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--method",
        choices=["direct", "llm"],
        default="direct",
        help="Formate method: direct or llm",
    )
    args = parser.parse_args()

    process_path(
        input_path=args.input_path,
        output_root=args.output_root,
        method=args.method,
    )


if __name__ == "__main__":
    main()

