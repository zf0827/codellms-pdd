# coding: utf-8
"""
Level 1 Mutation Module.

This module provides random code formatting using yapf with randomized style options.
Transformations include:
- Random indentation width (2, 4, or 8 spaces)
- Random column limit (60, 80, 100, or 120)
- Random bracket alignment
- Random blank line configuration
- Random space inside brackets
- Random line splitting before logical operators
- Random tab/space preference

Usage:
    from mutaor1 import mutate1, process_file

    # Single code transformation
    new_code = mutate1(original_code)

    # File processing
    process_file(input_file, output_file)
"""
import random
import subprocess
import json
import os
import argparse
import sys


def mutate1(code: str) -> str:
    """
    Level 1 mutation: Apply random yapf formatting to code.

    This is the public API for level 1 mutation.

    Args:
        code: Python code to format

    Returns:
        Formatted code with randomized style
    """
    return format_code_with_yapf(code)


def generate_random_style():
    indent_width = random.choice([2, 4, 8])  # Randomly select indentation width
    column_limit = random.choice([60, 80, 100, 120])  # Randomly select column limit
    align_closing_bracket_with_visual_indent = random.choice([True, False])  # Whether to align closing bracket with visual indent
    blank_lines_around_top_level_definition = random.choice([1, 2])  # Number of blank lines around top-level definitions
    space_inside_brackets = random.choice([True, False])  # Whether to add space inside brackets
    split_before_logical_operator = random.choice([True, False])  # Whether to break line before logical operator
    use_tabs = random.choice([True, False])  # Whether to use tabs instead of spaces

    style = f"""
    [style]
    based_on_style = pep8
    indent_width = {indent_width}
    column_limit = {column_limit}
    align_closing_bracket_with_visual_indent = {align_closing_bracket_with_visual_indent}
    blank_lines_around_top_level_definition = {blank_lines_around_top_level_definition}
    space_inside_brackets = {space_inside_brackets}
    split_before_logical_operator = {split_before_logical_operator}
    use_tabs = {use_tabs}
    """
    return style

def format_code_with_yapf(code):
    style = generate_random_style()
    style_file_name = ".yapf_style_temp.ini"
    temp_code_file_name = "temp_code_for_yapf.py"

    try:
        with open(style_file_name, "w") as f:
            f.write(style)
        
        with open(temp_code_file_name, "w") as f:
            f.write(code)

        subprocess.run(["yapf", "--in-place", temp_code_file_name, f"--style={style_file_name}"], check=True)

        with open(temp_code_file_name, "r") as f:
            formatted_code = f.read()
        
        return formatted_code
    finally:
        try:
            if os.path.exists(style_file_name):
                os.remove(style_file_name)
            if os.path.exists(temp_code_file_name):
                os.remove(temp_code_file_name)
        except OSError as e:
            print(f"Warning: Error cleaning up temp files: {e}")

def process_file(input_file, output_file):
    """
    Process input JSONL file and apply random formatting to each code snippet.

    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
    """
    processed_count = 0
    skipped_count = 0
    try:
        with open(input_file, "r", encoding="utf-8") as infile, \
             open(output_file, "w", encoding="utf-8") as outfile:
            for line_num, line in enumerate(infile, 1):
                line_content = line.strip()
                if not line_content:
                    skipped_count += 1
                    continue
                try:
                    data = json.loads(line_content)
                    original_code = data.get("input")
                    label = data.get("label")
                    if original_code is not None and label is not None:
                        mutated_code = format_code_with_yapf(original_code)
                        new_data = {"input": mutated_code, "label": label}
                        outfile.write(json.dumps(new_data, ensure_ascii=False) + '\n')
                        processed_count += 1
                    else:
                        print(f"Warning: Line {line_num} missing 'input' or 'label' field, skipping.")
                        skipped_count += 1
                except json.JSONDecodeError as e:
                    print(f"Warning: JSON parse error on line {line_num}: {e}, skipping.")
                    skipped_count += 1
                except subprocess.CalledProcessError as e:
                    print(f"Warning: yapf formatting error on line {line_num}: {e}, skipping.")
                    skipped_count += 1
                except Exception as e:
                    print(f"Warning: Unknown error on line {line_num}: {type(e).__name__} - {e}, skipping.")
                    skipped_count += 1
        print(f"Processing complete. Success: {processed_count}, Skipped: {skipped_count}")
        if processed_count > 0:
            print(f"Output written to '{output_file}'")
    except Exception as e:
        print(f"Error processing file: {type(e).__name__} - {e}")

def test_line(input_file, line_index=1):
    """
    Test formatting on a single line from input file.

    Args:
        input_file: Path to input JSONL file
        line_index: Line number to test (1-indexed)
    """
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        if not lines:
            print(f"Error: File '{input_file}' is empty.")
            return
        if not (1 <= line_index <= len(lines)):
            print(f"Error: Line {line_index} out of range (file has {len(lines)} lines).")
            return
        line_content = lines[line_index-1].strip()
        if not line_content:
            print(f"Error: Line {line_index} is empty.")
            return
        data = json.loads(line_content)
        original_code = data.get("input")
        if original_code is None:
            print(f"Error: Line {line_index} missing 'input' field.")
            return
        print(f"--- Testing line {line_index} from '{input_file}' ---")
        print("Original code:")
        print(original_code)
        mutated_code = format_code_with_yapf(original_code)
        print("\nFormatted code:")
        print(mutated_code)
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found.")
    except json.JSONDecodeError as e:
        print(f"Error: JSON parse error on line {line_index}: {e}")
    except subprocess.CalledProcessError as e:
        print(f"Error: yapf formatting error: {e}")
    except Exception as e:
        print(f"Error during test: {type(e).__name__} - {e}")

def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Level 1 mutation: Random yapf formatting for Python code."
    )
    parser.add_argument("--input_file", required=True, help="Input JSONL file path")
    parser.add_argument("--output_file", help="Output JSONL file path")
    parser.add_argument("--test", nargs="?", const=1, type=int,
                        help="Test mode: process only line i (default: 1)")
    args = parser.parse_args()

    if args.test is not None:
        test_line(args.input_file, args.test)
    else:
        if not args.output_file:
            print("Error: --output_file is required for batch mode.")
            sys.exit(1)
        process_file(args.input_file, args.output_file)

if __name__ == "__main__":
    main()
