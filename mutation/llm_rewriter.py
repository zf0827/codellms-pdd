# coding: utf-8
"""
LLM-based code rewriter module.

This module provides utilities for rewriting Python code using LLM APIs.
It supports:
- Loading prompt templates
- Rewriting code with retry logic and API key rotation
- Cleaning LLM output to extract valid Python code

Usage:
    from llm_rewriter import rewrite_with_llm, clean_llm_output, load_prompt_template

    prompt = load_prompt_template("prompt1_random.txt")
    result = rewrite_with_llm(code, prompt)
    clean_code = clean_llm_output(result)
"""
import os
import json
import time
import requests
import argparse
from typing import List, Optional, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from pathlib import Path
import sys

# Add parent directory to path to import config
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import get_settings

# Get LLM configuration from centralized settings
_settings = get_settings()
API_KEY = _settings.get_llm_api_key()
API_URL = _settings.get_llm_api_url()
DEFAULT_MODEL = _settings.get_llm_model()

# API Keys - from centralized settings
API_KEYS = [API_KEY]


def get_api_keys() -> List[str]:
    """Get API keys from environment or centralized settings."""
    # First check for legacy environment variable
    keys = os.environ.get("MUTATION_API_KEYS", "")
    if keys:
        return [k.strip() for k in keys.split(",") if k.strip()]
    # Fall back to centralized settings
    try:
        api_key = _settings.get_llm_api_key()
        return [api_key] if api_key else []
    except ValueError:
        return []


def load_prompt_template(prompt_name: str = "prompt1_random.txt") -> str:
    """
    Load prompt template from the mutation directory.

    Args:
        prompt_name: Name of the prompt file

    Returns:
        Prompt template string
    """
    prompt_path = os.path.join(os.path.dirname(__file__), prompt_name)
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


def clean_llm_output(code: str) -> str:
    """
    Clean LLM output to extract valid Python code.

    This function:
    - Removes content before the first 'def' keyword
    - Removes trailing ``` markers and content after

    Args:
        code: Raw LLM output

    Returns:
        Cleaned Python code
    """
    if not code:
        return code

    # Remove content before first 'def'
    idx = code.find('def')
    if idx != -1:
        code = code[idx:]

    # Remove trailing ``` and any content after it
    idx = code.rfind('```')
    if idx != -1:
        code = code[:idx]

    return code.strip()


def rewrite_with_llm(
    code_snippet: str,
    prompt_template: str,
    api_url: str = None,
    api_keys: List[str] = None,
    model: str = None,
    max_retries: int = 3,
    initial_delay: float = 15.0,
) -> Optional[str]:
    """
    Rewrite code using LLM API with retry logic and API key rotation.

    Args:
        code_snippet: Python code to rewrite
        prompt_template: Prompt template with <Insert your function here> placeholder
        api_url: API endpoint URL (default: siliconflow)
        api_keys: List of API keys (default: from get_api_keys())
        model: Model name (default: Qwen/Qwen2.5-Coder-32B-Instruct)
        max_retries: Maximum retries per API key
        initial_delay: Initial delay for exponential backoff

    Returns:
        Rewritten code string, or None if all attempts fail
    """
    if api_url is None:
        api_url = API_URL
    if api_keys is None:
        api_keys = get_api_keys()
    if model is None:
        model = DEFAULT_MODEL

    if not api_keys:
        print("Error: No valid API keys available.")
        return None

    last_exception = None

    for key_index, api_key in enumerate(api_keys):
        print(f"--- Trying API Key #{key_index + 1} ---")
        current_delay = initial_delay

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }

        user_content = prompt_template.replace("<Insert your function here>", code_snippet)
        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": user_content}
            ],
        }

        for attempt in range(max_retries):
            try:
                response = requests.post(api_url, json=payload, headers=headers, timeout=60)
                response.raise_for_status()

                response_data = response.json()

                if response_data.get("choices") and len(response_data["choices"]) > 0:
                    message = response_data["choices"][0].get("message")
                    if message and message.get("content"):
                        rewritten_code = message["content"]
                        print(f"--- API Key #{key_index + 1} succeeded ---")
                        return rewritten_code.strip()
                    else:
                        print(f"Warning: Response format error (Key #{key_index + 1}, attempt {attempt + 1}): no content")
                        last_exception = ValueError("Response format error: no content")
                        break
                else:
                    print(f"Warning: Response format error (Key #{key_index + 1}, attempt {attempt + 1}): no choices")
                    last_exception = ValueError("Response format error: no choices")
                    break

            except requests.exceptions.Timeout as e:
                last_exception = e
                print(f"Warning: Timeout (Key #{key_index + 1}, attempt {attempt + 1}/{max_retries}). Retrying in {current_delay:.2f}s...")
                time.sleep(current_delay)
                current_delay *= 2

            except requests.exceptions.HTTPError as e:
                last_exception = e
                if e.response.status_code == 401:
                    print(f"Error: Authentication failed for API Key #{key_index + 1}. Trying next key.")
                    break
                elif e.response.status_code == 429:
                    print(f"Warning: Rate limited (Key #{key_index + 1}, attempt {attempt + 1}/{max_retries}). Retrying in {current_delay:.2f}s...")
                    time.sleep(current_delay)
                    current_delay *= 2
                elif 500 <= e.response.status_code < 600:
                    print(f"Warning: Server error (Key #{key_index + 1}, attempt {attempt + 1}/{max_retries}). Retrying in {current_delay:.2f}s...")
                    time.sleep(current_delay)
                    current_delay *= 2
                else:
                    print(f"Error: HTTP error (Key #{key_index + 1}, status {e.response.status_code}). Trying next key.")
                    break

            except requests.exceptions.RequestException as e:
                last_exception = e
                print(f"Warning: Request failed (Key #{key_index + 1}, attempt {attempt + 1}/{max_retries}). Retrying in {current_delay:.2f}s...")
                time.sleep(current_delay)
                current_delay *= 2

            except json.JSONDecodeError as e:
                last_exception = e
                print(f"Error: Invalid JSON response (Key #{key_index + 1}, attempt {attempt + 1}): {e}")
                break

            except Exception as e:
                print(f"Error: Unknown exception (Key #{key_index + 1}): {e}")
                last_exception = e
                break
        else:
            print(f"Warning: API Key #{key_index + 1} exhausted retries.")
            continue

    print(f"Error: All API keys failed. Last error: {last_exception}")
    return None


def _process_single_line(
    line_num: int,
    line: str,
    prompt_template: str
) -> Tuple[int, Optional[Dict[str, Any]], str]:
    """
    Process a single line for parallel execution.

    Args:
        line_num: Line number (1-indexed)
        line: Raw JSON line
        prompt_template: Prompt template

    Returns:
        Tuple of (line_num, result_data_or_None, status_message)
    """
    try:
        data = json.loads(line.strip())
    except json.JSONDecodeError:
        return (line_num, None, f"invalid_json")

    if "input" not in data:
        return (line_num, None, "missing_input")

    original_code = data["input"]
    rewritten_code = rewrite_with_llm(original_code, prompt_template)

    if rewritten_code:
        cleaned_code = clean_llm_output(rewritten_code)
        data["input"] = cleaned_code
        return (line_num, data, "success")
    else:
        return (line_num, None, "rewrite_failed")


def process_file(input_file: str, output_file: str, prompt_template: str = None, concurrent: int = 1):
    """
    Process input JSONL file and rewrite each code snippet using LLM.

    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
        prompt_template: Prompt template (default: load from prompt1_random.txt)
        concurrent: Number of concurrent threads (default: 1)
    """
    if prompt_template is None:
        prompt_template = load_prompt_template("prompt1_random.txt")

    print(f"Processing: {input_file} -> {output_file} (concurrent={concurrent})")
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
    results: Dict[int, Optional[Dict[str, Any]]] = {}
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
                print(f"\nProcessing line {line_num}...")
                line_num_out, data, status = _process_single_line(line_num, line, prompt_template)
                if status == "success":
                    results[line_num] = (data, status)
                    lines_processed += 1
                    print(f"Line {line_num} processed successfully.")
                else:
                    results[line_num] = (None, status)
                    lines_failed += 1
                    print(f"Error: Line {line_num} {status}.")
        else:
            # Parallel processing
            with ThreadPoolExecutor(max_workers=concurrent) as executor:
                futures = []
                for line_num, line in enumerate(lines, 1):
                    future = executor.submit(_process_single_line, line_num, line, prompt_template)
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


def test_line(input_file: str, line_index: int = 1, prompt_template: str = None):
    """
    Test rewriting a single line from input file.

    Args:
        input_file: Path to input JSONL file
        line_index: Line number to test (1-indexed)
        prompt_template: Prompt template (default: load from prompt1_random.txt)
    """
    if prompt_template is None:
        prompt_template = load_prompt_template("prompt1_random.txt")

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

            rewritten_code = rewrite_with_llm(original_code, prompt_template)

            if rewritten_code:
                cleaned_code = clean_llm_output(rewritten_code)
                print("\n--- Rewritten Code (cleaned) ---")
                print(cleaned_code)
            else:
                print("\n--- Rewrite Failed ---")

    except FileNotFoundError:
        print(f"Error: Input file not found: {input_file}")
    except Exception as e:
        print(f"Error during test: {e}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="LLM-based Python code rewriter.")
    parser.add_argument("--input_file", help="Input JSONL file path")
    parser.add_argument("--output_file", help="Output JSONL file path")
    parser.add_argument("--test", nargs="?", const=1, type=int,
                        help="Test mode: process only line i (default: 1)")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--prompt", default="prompt1_random.txt",
                        help="Prompt template file name")
    parser.add_argument("--concurrent", type=int, default=1,
                        help="Number of concurrent threads (default: 1)")
    args = parser.parse_args()

    prompt_template = load_prompt_template(args.prompt)

    if args.test is not None:
        test_line(args.input_file, args.test, prompt_template)
    else:
        if not args.output_file:
            print("Error: --output_file required for batch mode.")
            return
        process_file(args.input_file, args.output_file, prompt_template, args.concurrent)


if __name__ == "__main__":
    main()
