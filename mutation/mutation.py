# coding: utf-8
"""
Top-level Mutation Orchestrator.

This module orchestrates all mutation levels to generate a comprehensive
dataset of semantically equivalent code variants.

Output files generated:
- level1.jsonl           # Random yapf formatting
- level2_1.jsonl         # LLM-based rewriting
- level2_3.jsonl         # Random identifier replacement
- level3_sim0.5.jsonl    # Pattern transforms, similarity=0.5
- level3_sim0.7.jsonl    # Pattern transforms, similarity=0.7
- level3_sim0.9.jsonl    # Pattern transforms, similarity=0.9
- level3_0.8RE.jsonl     # Pattern transforms on level2_1, similarity=0.8

Usage:
    python3 mutation.py --input_file dataset.jsonl --output_dir ./mutations

    # Or force overwrite existing files
    python3 mutation.py --input_file dataset.jsonl --output_dir ./mutations --force
"""
import os
import argparse
import json
from typing import Dict, List, Optional

# Import mutator modules
from mutaor1 import process_file as process_level1, mutate1
from mutaor2 import process_file_variant as process_level2_variant
from mutaor3 import process_file as process_level3, mutate3


def read_jsonl(file_path: str) -> List[dict]:
    """Read JSONL file and return list of dicts."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def write_jsonl(file_path: str, data: List[dict]):
    """Write list of dicts to JSONL file."""
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def generate_all_mutations(
    input_file: str,
    output_dir: str,
    skip_existing: bool = True,
    level3_similarities: List[float] = None
) -> Dict[str, str]:
    """
    Generate all mutation levels from input file.

    Args:
        input_file: Path to input JSONL file
        output_dir: Directory to write output files
        skip_existing: Skip files that already exist
        level3_similarities: List of similarity values for level 3 (default: [0.5, 0.7, 0.9])

    Returns:
        Dict mapping output type to file path
    """
    os.makedirs(output_dir, exist_ok=True)

    if level3_similarities is None:
        level3_similarities = [0.5, 0.7, 0.9]

    output_files = {}

    # Level 1: Random yapf formatting
    level1_file = os.path.join(output_dir, "level1.jsonl")
    output_files['level1'] = level1_file

    if not skip_existing or not os.path.exists(level1_file):
        print("\n" + "=" * 60)
        print("Generating Level 1: Random yapf formatting")
        print("=" * 60)
        process_level1(input_file, level1_file)
    else:
        print(f"Skipping Level 1 (file exists): {level1_file}")

    # Level 2 Variant 1: LLM-based rewriting
    level2_1_file = os.path.join(output_dir, "level2_1.jsonl")
    output_files['level2_1'] = level2_1_file

    if not skip_existing or not os.path.exists(level2_1_file):
        print("\n" + "=" * 60)
        print("Generating Level 2 Variant 1: LLM-based rewriting")
        print("=" * 60)
        process_level2_variant(input_file, level2_1_file, variant='1')
    else:
        print(f"Skipping Level 2_1 (file exists): {level2_1_file}")

    # Level 2 Variant 3: Random identifier replacement
    level2_3_file = os.path.join(output_dir, "level2_3.jsonl")
    output_files['level2_3'] = level2_3_file

    if not skip_existing or not os.path.exists(level2_3_file):
        print("\n" + "=" * 60)
        print("Generating Level 2 Variant 3: Random identifier replacement")
        print("=" * 60)
        process_level2_variant(input_file, level2_3_file, variant='3')
    else:
        print(f"Skipping Level 2_3 (file exists): {level2_3_file}")

    # Level 3: Pattern-based transformations with different similarities
    for sim in level3_similarities:
        level3_file = os.path.join(output_dir, f"level3_sim{sim}.jsonl")
        output_files[f'level3_sim{sim}'] = level3_file

        if not skip_existing or not os.path.exists(level3_file):
            print("\n" + "=" * 60)
            print(f"Generating Level 3: Pattern transforms (similarity={sim})")
            print("=" * 60)
            process_level3(input_file, level3_file, similarity=sim)
        else:
            print(f"Skipping Level 3 sim{sim} (file exists): {level3_file}")

    # Level 3 0.8RE: Pattern transforms on Level 2_1 (LLM rewritten)
    level3_re_file = os.path.join(output_dir, "level3_0.8RE.jsonl")
    output_files['level3_0.8RE'] = level3_re_file

    if not skip_existing or not os.path.exists(level3_re_file):
        # Ensure level2_1 exists
        if not os.path.exists(level2_1_file):
            print(f"Warning: Cannot generate level3_0.8RE - level2_1.jsonl not found: {level2_1_file}")
        else:
            print("\n" + "=" * 60)
            print("Generating Level 3 0.8RE: Pattern transforms on LLM output (similarity=0.8)")
            print("=" * 60)
            process_level3(level2_1_file, level3_re_file, similarity=0.8)
    else:
        print(f"Skipping Level 3 0.8RE (file exists): {level3_re_file}")

    return output_files


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate multi-level mutation dataset from JSONL file."
    )
    parser.add_argument(
        "--input_file", required=True,
        help="Input JSONL file path"
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="Output directory for mutation files"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite existing files"
    )
    parser.add_argument(
        "--level3_similarities", nargs="+", type=float,
        default=[0.5, 0.7, 0.9],
        help="Similarity values for level 3 (default: 0.5 0.7 0.9)"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Mutation Dataset Generator")
    print("=" * 60)
    print(f"Input file: {args.input_file}")
    print(f"Output directory: {args.output_dir}")
    print(f"Level 3 similarities: {args.level3_similarities}")
    print(f"Force overwrite: {args.force}")

    if not os.path.exists(args.input_file):
        print(f"Error: Input file not found: {args.input_file}")
        return

    output_files = generate_all_mutations(
        input_file=args.input_file,
        output_dir=args.output_dir,
        skip_existing=not args.force,
        level3_similarities=args.level3_similarities
    )

    print("\n" + "=" * 60)
    print("Generation Complete!")
    print("=" * 60)
    print("Output files:")
    for name, path in output_files.items():
        exists = "✓" if os.path.exists(path) else "✗"
        print(f"  {exists} {name}: {path}")


if __name__ == "__main__":
    main()
