# coding: utf-8
"""
Level 3 Mutation Module.

This module provides pattern-based syntactic transformations:
- if_condition_and_true: Add 'and True' to if conditions
- assignment_to_temp_var: Convert assignments to use temp variables
- print_log_after_assignment: Add print statements after assignments
- try_except_reraise_wrapper: Wrap function calls in try-except
- equality_to_not_in_equality: Convert == to not !=

Transformations are controlled by a similarity parameter that determines
how aggressively to apply changes.

Usage:
    from mutaor3 import mutate3, process_file

    # Single code transformation
    new_code = mutate3(original_code, similarity=0.8)

    # File processing
    process_file(input_file, output_file, similarity=0.8)
"""
import ast
import json
import os
import argparse
import sys

from pattern2 import apply_perturbation_if_and_true
from pattern4 import apply_perturbation_equality_to_not_in_equality
from pattern1 import apply_perturbation_assignment_temp_var
from pattern3 import apply_perturbation_print_log, apply_perturbation_try_except_reraise

# Perturbation strategy registry
# Keys are unique strategy names, values are functions that apply those strategies
PERTURBATION_REGISTRY = {
    "if_condition_and_true": apply_perturbation_if_and_true,
    # Add other pattern perturbation functions here, for example:
    "assignment_to_temp_var": apply_perturbation_assignment_temp_var,
    "print_log_after_assignment": apply_perturbation_print_log,
    "try_except_reraise_wrapper": apply_perturbation_try_except_reraise,
    "equality_to_not_in_equality": apply_perturbation_equality_to_not_in_equality,
}

# Default perturbation magnitude configuration, used by make_dataset
DEFAULT_MUTATION_THRESHOLDS = {
    "if_condition_and_true": 0.5,
    "assignment_to_temp_var": 0.5,
    "print_log_after_assignment": 0.3,
    "try_except_reraise_wrapper": 0.5,
    "equality_to_not_in_equality": 0.5
}

def perturb_python_code(code_string, perturbation_configs):
    """
    Apply a series of specified perturbations to Python code string.

    Args:
        code_string (str): Python source code to perturb.
        perturbation_configs (list): A list of configurations, each specifying a perturbation and its parameters.
                                     Example: [
                                         {"name": "if_condition_and_true", "threshold_ratio": 0.5},
                                         # {"name": "assignment_to_temp_var", "threshold_ratio": 1.0}
                                     ]

    Returns:
        str: Perturbed Python code string.
    """
    try:
        current_ast = ast.parse(code_string)
    except SyntaxError as e:
        print(f"Code parsing error: {e} for code: \n{code_string[:200]}...") # Print partial code to help locate
        return code_string

    for config in perturbation_configs:
        strategy_name = config.get("name")
        if not strategy_name:
            # print(f"Warning: Configuration item missing 'name': {config}") # May be too verbose in batch processing
            continue
        strategy_func = PERTURBATION_REGISTRY.get(strategy_name)
        if not strategy_func:
            # print(f"Warning: Perturbation strategy '{strategy_name}' not found. Skipping.")
            continue
        params = {key: value for key, value in config.items() if key != "name"}
        # print(f"Applying perturbation: {strategy_name} with parameters: {params}") # May be too verbose in batch processing
        try:
            current_ast = strategy_func(current_ast, **params)
        except Exception as e:
            print(f"Warning: Error applying strategy '{strategy_name}': {e} for code: \n{code_string[:200]}...")
            # In batch processing, when encountering single strategy error, can choose to continue processing AST instead of returning original code
            # return code_string

    try:
        perturbed_code = ast.unparse(current_ast)
    except Exception as e:
        print(f"Error converting AST back to source code: {e}")
        return code_string
    return perturbed_code

# --- Public API ---

def mutate3(code_snippet: str, perturbation_thresholds: dict = None, similarity: float = None) -> str:
    """
    Level 3 mutation: Apply pattern-based transformations to code.

    This is the public API for level 3 mutation.

    Args:
        code_snippet: Python code to transform
        perturbation_thresholds: Dict of strategy name -> threshold ratio
        similarity: Target similarity (0~1), auto-generates thresholds if provided

    Returns:
        Transformed Python code
    """
    if similarity is not None:
        perturbation_thresholds = compute_mutation_ratios_by_similarity(code_snippet, similarity)
    elif perturbation_thresholds is None:
        perturbation_thresholds = DEFAULT_MUTATION_THRESHOLDS
    configs_to_apply = []
    for strategy_name, threshold in perturbation_thresholds.items():
        if strategy_name in PERTURBATION_REGISTRY and isinstance(threshold, (float, int)) and 0 < threshold <= 1.0:
            configs_to_apply.append({"name": strategy_name, "threshold_ratio": float(threshold)})
        # Can optionally add logging for invalid strategy names or thresholds, but usually omitted in batch processing

    if not configs_to_apply:
        # print("No valid perturbation strategies configured for application. Returning original code.")
        return code_snippet

    # Reset counters (if needed, specific to certain patterns)
    if "assignment_to_temp_var" in perturbation_thresholds and perturbation_thresholds["assignment_to_temp_var"] > 0:
            from pattern1 import AssignmentToTempVarTransformer
            AssignmentToTempVarTransformer.reset_counter()
    # Reset logic for other pattern counters can be added similarly

    return perturb_python_code(code_snippet, configs_to_apply)

# --- Dataset Creation Function ---

def process_file(input_file, output_file, mutation_thresholds=None, similarity=None):
    """
    Batch perturb files. Supports auto-generating perturbation thresholds via similarity parameter.
    """
    processed_count = 0
    skipped_count = 0
    print(f"\n--- Batch perturbation: Processing file '{input_file}' -> '{output_file}' ---")
    if similarity is not None:
        print(f"Using similarity parameter: {similarity}, will auto-generate perturbation thresholds for each code snippet.")
    else:
        thresholds_to_use = mutation_thresholds if mutation_thresholds is not None else DEFAULT_MUTATION_THRESHOLDS
        print(f"Using perturbation thresholds: {thresholds_to_use}")
    try:
        with open(input_file, "r", encoding="utf-8") as infile, \
             open(output_file, "w", encoding="utf-8") as outfile:
            for line_num, line in enumerate(infile, 1):
                line_content = line.strip()
                if not line_content:
                    skipped_count +=1
                    continue
                try:
                    data = json.loads(line_content)
                    original_code = data.get("input")
                    label = data.get("label")
                    # For each code snippet, if similarity parameter exists, dynamically generate thresholds
                    if original_code is not None and label is not None:
                        try:
                            if similarity is not None:
                                thresholds_to_use = compute_mutation_ratios_by_similarity(original_code, similarity)
                            elif mutation_thresholds is not None:
                                thresholds_to_use = mutation_thresholds
                            else:
                                thresholds_to_use = DEFAULT_MUTATION_THRESHOLDS
                            mutated_code = mutate3(original_code, thresholds_to_use)
                        except SyntaxError as e:
                            print(f"Warning: Line {line_num} code has syntax error: {e}, skipping.")
                            skipped_count += 1
                            continue
                        except Exception as e:
                            print(f"Warning: Exception occurred when perturbing line {line_num} code: {type(e).__name__} - {e}, skipping.")
                            skipped_count += 1
                            continue
                        # Create new data point, keep all attributes of original data point except input and label
                        new_data = data.copy()
                        new_data["input"] = mutated_code
                        new_data["label"] = label
                        outfile.write(json.dumps(new_data, ensure_ascii=False) + '\n')
                        processed_count += 1
                    else:
                        print(f"Warning: Line {line_num} missing 'input' or 'label', skipping.")
                        skipped_count += 1
                except json.JSONDecodeError as e:
                    print(f"Warning: Error parsing JSON on line {line_num}: {e}, skipping.")
                    skipped_count += 1
        print(f"Processing complete. Successfully processed {processed_count} records, skipped {skipped_count} records.")
        if processed_count > 0:
            print(f"Results written to '{output_file}'")
    except Exception as e:
        print(f"Fatal error processing file: {type(e).__name__} - {e}")

def test_line(input_file, line_index=1, mutation_thresholds=None, similarity=None):
    """
    Single-line perturbation test. Supports auto-generating perturbation thresholds via similarity parameter.
    """
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        if not lines:
            print(f"Error: File '{input_file}' is empty.")
            return
        if not (1 <= line_index <= len(lines)):
            print(f"Error: Line number {line_index} out of range for file '{input_file}' (total {len(lines)} lines).")
            return
        line_content = lines[line_index-1].strip()
        if not line_content:
            print(f"Error: Line {line_index} of file '{input_file}' is empty.")
            return
        data = json.loads(line_content)
        original_code = data.get("input")
        if original_code is None:
            print(f"Error: 'input' field not found in JSON or is null on line {line_index} of file '{input_file}'.")
            return
        print(f"\n--- Single-line perturbation: Processing '{input_file}' line {line_index} ---")
        print("Original code:")
        print(original_code)
        # Dynamically generate thresholds based on similarity parameter
        if similarity is not None:
            thresholds_to_use = compute_mutation_ratios_by_similarity(original_code, similarity)
            print(f"Using similarity parameter: {similarity}, auto-generated perturbation thresholds: {thresholds_to_use}")
        elif mutation_thresholds is not None:
            thresholds_to_use = mutation_thresholds
            print(f"Using perturbation thresholds: {thresholds_to_use}")
        else:
            thresholds_to_use = DEFAULT_MUTATION_THRESHOLDS
            print(f"Using default perturbation thresholds: {thresholds_to_use}")
        mutated_code = mutate3(original_code, thresholds_to_use)
        print("\nPerturbed code:")
        print(mutated_code)
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found.")
    except json.JSONDecodeError as e:
        print(f"Error: Error parsing JSON on line {line_index} of '{input_file}': {e}")
    except Exception as e:
        print(f"Unknown error occurred during single-line test: {type(e).__name__} - {e}")

def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Level 3 mutation: Pattern-based syntactic transformations."
    )
    parser.add_argument("--input_file", required=True, help="Input JSONL file path")
    parser.add_argument("--output_file", help="Output JSONL file path")
    parser.add_argument("--test", nargs="?", const=1, type=int,
                        help="Test mode: process only line i (default: 1)")
    parser.add_argument("--similarity", nargs="?", const=0.8, type=float,
                        help="Similarity parameter (default: 0.8)")
    args = parser.parse_args()

    # Custom thresholds, not currently used
    mutation_thresholds = {
        "if_condition_and_true": 1,
        "assignment_to_temp_var": 0.8,
        "print_log_after_assignment": 0.5,
        "try_except_reraise_wrapper": 0.7,
        "equality_to_not_in_equality": 0.5
    }

    # Similarity parameter
    similarity = args.similarity

    if args.test is not None:
        test_line(args.input_file, args.test, mutation_thresholds, similarity)
    else:
        if not args.output_file:
            print("Error: --output_file is required for batch mode.")
            sys.exit(1)
        process_file(args.input_file, args.output_file, mutation_thresholds, similarity)

def compute_mutation_ratios_by_similarity(code_string, target_similarity):
    import ast
    from pattern1 import count_perturbation_candidates as count_assign
    from pattern2 import count_perturbation_candidates as count_if
    from pattern3 import count_perturbation_candidates_log, count_perturbation_candidates_try
    from pattern4 import count_perturbation_candidates as count_eq

    ast_root = ast.parse(code_string)
    total_lines = len(code_string.splitlines())
    n_if = count_if(ast_root)
    n_assign = count_assign(ast_root)
    n_log = count_perturbation_candidates_log(ast_root)
    n_try = count_perturbation_candidates_try(ast_root)
    n_eq = count_eq(ast_root)
    c_if, c_assign, c_log, c_try, c_eq = 1, 2, 1, 3, 1
    max_contrib = n_if*c_if + n_assign*c_assign + n_log*c_log + n_try*c_try + n_eq*c_eq
    if max_contrib == 0 or total_lines == 0:
        return {k: 0.0 for k in [
            "if_condition_and_true", "assignment_to_temp_var", "print_log_after_assignment",
            "try_except_reraise_wrapper", "equality_to_not_in_equality"
        ]}
    target_diff_lines = int(target_similarity * total_lines)
    per_type = max(1, target_diff_lines // 5)
    r_if = min(1.0, per_type / n_if) if n_if else 0.0
    r_assign = min(1.0, per_type / n_assign) if n_assign else 0.0
    r_log = min(1.0, per_type / n_log) if n_log else 0.0
    r_try = min(1.0, per_type / n_try) if n_try else 0.0
    r_eq = min(1.0, per_type / n_eq) if n_eq else 0.0
    return {
        "if_condition_and_true": r_if,
        "assignment_to_temp_var": r_assign,
        "print_log_after_assignment": r_log,
        "try_except_reraise_wrapper": r_try,
        "equality_to_not_in_equality": r_eq
    }

if __name__ == "__main__":
    main()