# coding: utf-8
"""
Level 2 Mutation Module.

This module provides two variants of level 2 mutations:
- Variant 1 (_1): LLM-based code rewriting with semantic preservation
- Variant 3 (_3): Random identifier replacement (variables, functions, strings)

Usage:
    from mutaor2 import mutate2_llm, mutate2_randomize, process_file

    # Single code transformation
    llm_code = mutate2_llm(original_code)
    random_code = mutate2_randomize(original_code)

    # File processing
    process_file(input_file, output_dir, variants=['1', '3'])
"""
import os
import json
import argparse
from typing import Optional, List, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from llm_rewriter import (
    rewrite_with_llm,
    load_prompt_template,
    clean_llm_output,
    get_api_keys
)
from identifier_randomizer import randomize_identifiers


def mutate2_llm(code: str, prompt_template: str = None) -> Optional[str]:
    """
    Level 2 Variant 1: LLM-based code rewriting.

    This function uses an LLM to rewrite the code while preserving
    semantics, then cleans the output to extract valid Python code.

    Args:
        code: Python code to rewrite
        prompt_template: Prompt template (default: prompt1_random.txt)

    Returns:
        Rewritten and cleaned code, or None on failure
    """
    if prompt_template is None:
        prompt_template = load_prompt_template("prompt1_random.txt")

    result = rewrite_with_llm(code, prompt_template)
    if result:
        return clean_llm_output(result)
    return None


def mutate2_randomize(code: str) -> Optional[str]:
    """
    Level 2 Variant 3: Random identifier replacement.

    This function replaces all identifiers (variables, functions, strings)
    with random strings while preserving code structure.

    Args:
        code: Python code to transform

    Returns:
        Transformed code with randomized identifiers, or None on failure
    """
    return randomize_identifiers(code)


def _process_single_line(data: Dict[str, Any], variant: str, prompt_template: str = None) -> Optional[Dict[str, Any]]:
    """
    Process a single JSON line for the specified variant.

    Args:
        data: JSON data dict with 'input' key
        variant: '1' for LLM, '3' for randomize
        prompt_template: Prompt template for LLM variant

    Returns:
        Transformed data dict, or None on failure
    """
    if "input" not in data:
        return None

    original_code = data["input"]

    if variant == '1':
        transformed_code = mutate2_llm(original_code, prompt_template)
    elif variant == '3':
        transformed_code = mutate2_randomize(original_code)
    else:
        print(f"Error: Unknown variant '{variant}'")
        return None

    if transformed_code is None:
        return None

    new_data = data.copy()
    new_data["input"] = transformed_code
    return new_data


def _process_single_line_parallel(
    line_num: int,
    line: str,
    variant: str,
    prompt_template: str = None
) -> Tuple[int, Optional[Dict[str, Any]], str]:
    """
    Process a single line for parallel execution.

    Args:
        line_num: Line number (1-indexed)
        line: Raw JSON line
        variant: '1' for LLM, '3' for randomize
        prompt_template: Prompt template for LLM variant

    Returns:
        Tuple of (line_num, result_data_or_None, status_message)
    """
    try:
        data = json.loads(line.strip())
    except json.JSONDecodeError:
        return (line_num, None, "invalid_json")

    result = _process_single_line(data, variant, prompt_template)

    if result:
        return (line_num, result, "success")
    else:
        return (line_num, None, "transform_failed")


def process_file_variant(input_file: str, output_file: str, variant: str, concurrent: int = 1):
    """
    Process input JSONL file for a single variant.

    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
        variant: '1' for LLM, '3' for randomize
        concurrent: Number of concurrent threads (default: 1)
    """
    if variant not in ['1', '3']:
        raise ValueError(f"Invalid variant: {variant}. Must be '1' or '3'.")

    prompt_template = None
    if variant == '1':
        prompt_template = load_prompt_template("prompt1_random.txt")
        # Check if API keys are available
        if not get_api_keys():
            print("Error: No API keys available for LLM variant. Set MUTATION_API_KEYS environment variable or configure llm_rewriter.API_KEYS")
            return

    print(f"Processing Level 2 Variant {variant}: {input_file} -> {output_file} (concurrent={concurrent})")
    lines_processed = 0
    lines_failed = 0

    # Read all lines first
    try:
        with open(input_file, 'r', encoding='utf-8') as infile:
            lines = list(infile)
    except FileNotFoundError:
        print(f"Error: Input file not found: {input_file}")
        raise

    # Results storage with line order
    results: Dict[int, Tuple[Optional[Dict[str, Any]], str]] = {}
    results_lock = Lock()

    def handle_result(future):
        """Callback to store results."""
        line_num, data, status = future.result()
        with results_lock:
            results[line_num] = (data, status)
        if status == "success":
            print(f"Line {line_num} processed successfully.")
        else:
            print(f"Line {line_num} failed: {status}")

    try:
        if concurrent <= 1:
            # Sequential processing
            for line_num, line in enumerate(lines, 1):
                print(f"Processing line {line_num}...")
                line_num_out, data, status = _process_single_line_parallel(
                    line_num, line, variant, prompt_template
                )
                if status == "success":
                    results[line_num] = (data, status)
                    lines_processed += 1
                    print(f"Line {line_num} processed successfully.")
                else:
                    results[line_num] = (None, status)
                    lines_failed += 1
                    print(f"Warning: Line {line_num} {status}.")
        else:
            # Parallel processing
            with ThreadPoolExecutor(max_workers=concurrent) as executor:
                futures = []
                for line_num, line in enumerate(lines, 1):
                    future = executor.submit(
                        _process_single_line_parallel,
                        line_num, line, variant, prompt_template
                    )
                    future.add_done_callback(handle_result)
                    futures.append(future)

                # Wait for all to complete
                for future in as_completed(futures):
                    pass

            # Count results
            for line_num in range(1, len(lines) + 1):
                if line_num in results:
                    data, status = results[line_num]
                    if status == "success":
                        lines_processed += 1
                    else:
                        lines_failed += 1

        # Write results in order
        with open(output_file, 'w', encoding='utf-8') as outfile:
            for line_num in range(1, len(lines) + 1):
                if line_num in results:
                    data, status = results[line_num]
                    if status == "success" and data:
                        outfile.write(json.dumps(data, ensure_ascii=False) + '\n')

    except Exception as e:
        print(f"Error during file processing: {e}")
        raise
    finally:
        print(f"\nProcessing complete.")
        print(f"Successfully processed: {lines_processed}")
        print(f"Failed: {lines_failed}")


def process_file(input_file: str, output_dir: str, variants: List[str] = None, concurrent: int = 1):
    """
    Process input JSONL file and generate all level 2 mutation variants.

    This function creates:
    - {output_dir}/level2_1.jsonl - LLM rewritten
    - {output_dir}/level2_3.jsonl - Random identifiers

    Args:
        input_file: Path to input JSONL file
        output_dir: Directory to write output files
        variants: List of variants to generate (default: ['1', '3'])
        concurrent: Number of concurrent threads (default: 1)
    """
    if variants is None:
        variants = ['1', '3']

    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(input_file))[0]

    for variant in variants:
        output_file = os.path.join(output_dir, f"level2_{variant}.jsonl")
        process_file_variant(input_file, output_file, variant, concurrent)


def test_line(input_file: str, line_index: int = 1, variant: str = '1'):
    """
    Test a single line transformation.

    Args:
        input_file: Path to input JSONL file
        line_index: Line number to test (1-indexed)
        variant: '1' for LLM, '3' for randomize
    """
    print(f"--- Testing Level 2 Variant {variant}, Line {line_index} ---")

    try:
        with open(input_file, 'r', encoding='utf-8') as infile:
            for current_index, line in enumerate(infile, 1):
                if current_index == line_index:
                    target_line = line
                    break
            else:
                print(f"Error: Input file has fewer than {line_index} lines.")
                return

            try:
                data = json.loads(target_line.strip())
            except json.JSONDecodeError:
                print(f"Error: Line {line_index} is not valid JSON")
                return

            if "input" not in data:
                print(f"Error: Line {line_index} missing 'input' key")
                return

            original_code = data["input"]
            print("\n--- Original Code ---")
            print(original_code)

            prompt_template = None
            if variant == '1':
                prompt_template = load_prompt_template("prompt1_random.txt")

            result = _process_single_line(data, variant, prompt_template)

            if result:
                print(f"\n--- Transformed Code (Variant {variant}) ---")
                print(result["input"])
            else:
                print("\n--- Transformation Failed ---")

    except FileNotFoundError:
        print(f"Error: Input file not found: {input_file}")
    except Exception as e:
        print(f"Error during test: {e}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Level 2 mutation: LLM rewriting and identifier randomization."
    )
    parser.add_argument("--input_file", required=True, help="Input JSONL file path")
    parser.add_argument("--output_file", help="Output JSONL file path (for single variant)")
    parser.add_argument("--output_dir", help="Output directory (for all variants)")
    parser.add_argument("--variant", choices=['1', '3'], default='1',
                        help="Variant to use: 1=LLM, 3=randomize (default: 1)")
    parser.add_argument("--concurrent", type=int, default=1,
                        help="Number of concurrent threads (default: 1)")
    parser.add_argument("--test", nargs="?", const=1, type=int,
                        help="Test mode: process only line i (default: 1)")
    args = parser.parse_args()

    if args.test is not None:
        test_line(args.input_file, args.test, args.variant)
    elif args.output_dir:
        # Generate all variants to output directory
        process_file(args.input_file, args.output_dir, concurrent=args.concurrent)
    elif args.output_file:
        # Single variant to single output file
        process_file_variant(args.input_file, args.output_file, args.variant, args.concurrent)
    else:
        print("Error: Either --output_file or --output_dir is required for batch mode.")
        return


if __name__ == "__main__":
    main()
