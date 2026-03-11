# coding: utf-8
"""
Identifier randomizer module.

This module provides utilities for randomizing identifiers (variable names,
function names, and string literals) in Python code using AST transformation.

Usage:
    from identifier_randomizer import randomize_identifiers

    new_code = randomize_identifiers(original_code)
"""
import ast
import json
import random
import string
import argparse
from typing import Optional


def random_str(length: int = 8) -> str:
    """Generate a random string of specified length."""
    return ''.join(random.choices(string.ascii_letters, k=length))


class RenameTransformer(ast.NodeTransformer):
    """
    AST transformer that randomizes identifiers, function names, and strings.

    This transformer:
    - Replaces variable names with random strings
    - Replaces function names with random strings
    - Replaces string literals with random strings
    - Preserves code structure and logic
    """

    def __init__(self):
        super().__init__()
        self.var_map = {}
        self.str_map = {}
        self.func_map = {}

    def _get_var(self, name: str) -> str:
        """Get or create random replacement for variable name."""
        if name not in self.var_map:
            self.var_map[name] = random_str()
        return self.var_map[name]

    def _get_str(self, s: str) -> str:
        """Get or create random replacement for string literal."""
        if s not in self.str_map:
            self.str_map[s] = random_str()
        return self.str_map[s]

    def _get_func(self, name: str) -> str:
        """Get or create random replacement for function name."""
        if name not in self.func_map:
            self.func_map[name] = random_str()
        return self.func_map[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        """Transform function definition name."""
        node.name = self._get_func(node.name)
        self.generic_visit(node)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        """Transform async function definition name."""
        node.name = self._get_func(node.name)
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """Transform variable name."""
        if isinstance(node.ctx, (ast.Store, ast.Load, ast.Del)):
            node.id = self._get_var(node.id)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        """Transform function argument name."""
        node.arg = self._get_var(node.arg)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        """Visit attribute but don't transform attribute names (e.g., obj.attr)."""
        self.generic_visit(node)
        return node

    def visit_Str(self, node: ast.Str) -> ast.AST:
        """Transform string literal (Python 3.7 compatibility)."""
        node.s = self._get_str(node.s)
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        """Transform string constants (Python 3.8+)."""
        if isinstance(node.value, str):
            node.value = self._get_str(node.value)
        return node


def randomize_identifiers(code_snippet: str) -> Optional[str]:
    """
    Randomize identifiers in Python code snippet.

    This function parses the code, transforms all identifiers (variables,
    functions, strings) to random strings, and returns the transformed code.

    Args:
        code_snippet: Python code to transform

    Returns:
        Transformed code with randomized identifiers, or None on parse error
    """
    try:
        tree = ast.parse(code_snippet)
        transformer = RenameTransformer()
        tree = transformer.visit(tree)
        ast.fix_missing_locations(tree)
        new_code = ast.unparse(tree)
        return new_code.strip()
    except SyntaxError as e:
        print(f"Syntax error parsing code: {e}")
        return None
    except Exception as e:
        print(f"Error transforming code: {e}")
        return None


def process_file(input_file: str, output_file: str):
    """
    Process input JSONL file and randomize identifiers in each code snippet.

    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
    """
    print(f"Processing: {input_file} -> {output_file}")
    lines_processed = 0
    lines_failed = 0

    try:
        with open(input_file, 'r', encoding='utf-8') as infile, \
             open(output_file, 'w', encoding='utf-8') as outfile:

            for line_num, line in enumerate(infile, 1):
                try:
                    data = json.loads(line.strip())
                except json.JSONDecodeError:
                    print(f"Warning: Line {line_num} is not valid JSON, skipping")
                    continue

                if "input" not in data:
                    print(f"Warning: Line {line_num} missing 'input' key, skipping")
                    continue

                original_code = data["input"]
                print(f"Processing line {line_num}...")

                transformed_code = randomize_identifiers(original_code)

                if transformed_code:
                    data["input"] = transformed_code
                    outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
                    lines_processed += 1
                    print(f"Line {line_num} processed successfully.")
                else:
                    print(f"Error: Line {line_num} transformation failed.")
                    lines_failed += 1

    except FileNotFoundError:
        print(f"Error: Input file not found: {input_file}")
        raise
    except Exception as e:
        print(f"Error during file processing: {e}")
        raise
    finally:
        print(f"\nProcessing complete.")
        print(f"Successfully processed: {lines_processed}")
        print(f"Failed: {lines_failed}")


def test_line(input_file: str, line_index: int = 1):
    """
    Test identifier randomization on a single line from input file.

    Args:
        input_file: Path to input JSONL file
        line_index: Line number to test (1-indexed)
    """
    print(f"--- Testing line {line_index} ---")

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
                print(f"Error: Line {line_index} is not valid JSON: {target_line.strip()[:50]}...")
                return

            if "input" not in data:
                print(f"Error: Line {line_index} JSON missing 'input' key.")
                return

            original_code = data["input"]
            print("\n--- Original Code ---")
            print(original_code)

            transformed_code = randomize_identifiers(original_code)

            if transformed_code:
                print("\n--- Transformed Code ---")
                print(transformed_code)
            else:
                print("\n--- Transformation Failed ---")

    except FileNotFoundError:
        print(f"Error: Input file not found: {input_file}")
    except Exception as e:
        print(f"Error during test: {e}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Randomize identifiers (variables, functions, strings) in Python code."
    )
    parser.add_argument("--input_file", help="Input JSONL file path")
    parser.add_argument("--output_file", help="Output JSONL file path")
    parser.add_argument("--test", nargs="?", const=1, type=int,
                        help="Test mode: process only line i (default: 1)")
    args = parser.parse_args()

    if args.test is not None:
        test_line(args.input_file, args.test)
    else:
        if not args.output_file:
            print("Error: --output_file required for batch mode.")
            return
        process_file(args.input_file, args.output_file)


if __name__ == "__main__":
    main()
