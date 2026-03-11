#!/usr/bin/env python3
"""
Offline precomputation script

Functions:
- Round 1: Direct logprob computation for memall, nmeall, memall_nb, nmeall_nb
- Round 2: Prefix-based token-level logprob computation for memall, nmeall

Input parameters:
- model_path: Local model path
- dataset_path: Dataset directory
- output_path: Output directory
- prefix_path: Prefix file path

Output format (consistent for both rounds):
{index, input, label, tokens: [{token, logprob}]}

Output directory structure:
- output_path/memall/       # Round 1 memall
- output_path/nmeall/       # Round 1 nmeall
- output_path/memall_nb/    # Round 1 memall_nb
- output_path/nmeall_nb/    # Round 1 nmeall_nb
- output_path/memall_rec/   # Round 2 memall (with prefix)
- output_path/nmeall_rec/   # Round 2 nmeall (with prefix)
- output_path/memall_norm/  # Round 1 memall (normalized)
- output_path/nmeall_norm/  # Round 1 nmeall (normalized)

Example:
python3 compute.py \\
    --model_path /path/to/hfmodels/models--bigcode--starcoder2-7b \\
    --dataset_path source/dataset \\
    --output_path source/starcoder2-7b \\
    --prefix_path source/dataset/prefix_ID.txt

Or use environment variable to configure root directory:
export PROJECT_ROOT=/path/to/your/project
python3 compute.py \\
    --model_path $PROJECT_ROOT/hfmodels/models--bigcode--starcoder2-7b \\
    --dataset_path $PROJECT_ROOT/source/dataset \\
    --output_path $PROJECT_ROOT/source/starcoder2-7b \\
    --prefix_path $PROJECT_ROOT/source/dataset/prefix_ID.txt
"""

import argparse
import json
import os
import copy
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Fixed to use cuda:0
DEVICE = torch.device("cuda:0")
# Fixed field names
INPUT_KEY = "input"
LABEL_KEY = "label"


def load_model(model_path):
    """Load local model and tokenizer"""
    logging.info(f"Loading local model: {model_path}")
    logging.info(f"Using device: {DEVICE}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        return_dict=True,
        torch_dtype="auto",
        trust_remote_code=True
    )
    model = model.to(DEVICE).eval()

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    logging.info("Model and tokenizer loaded.")
    return model, tokenizer


def load_prefix(prefix_path):
    """Load prefix text"""
    try:
        with open(prefix_path, 'r', encoding='utf-8') as f:
            prefix = f.read()
        logging.info(f"Prefix loaded, length: {len(prefix)} characters")
        return prefix
    except Exception as e:
        logging.error(f"Error loading prefix file: {e}")
        return ""


def get_token_logprobs(text, model, tokenizer):
    """
    Calculate conditional log generation probability for each token in input text.
    Returns: list[dict]: List containing {"token": str, "logprob": float}
    """
    try:
        input_ids = torch.tensor(tokenizer.encode(text)).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(input_ids, labels=input_ids)
        logits = outputs.logits

        log_probabilities = torch.nn.functional.log_softmax(logits, dim=-1)

        tokens_with_logprobs = []
        input_tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

        for i in range(1, len(input_tokens)):
            token_id = input_ids[0, i].item()
            logprob = log_probabilities[0, i-1, token_id].item()
            tokens_with_logprobs.append({"token": input_tokens[i], "logprob": logprob})

        return tokens_with_logprobs
    except Exception as e:
        logging.error(f"计算文本 '{text[:50]}...' 的 token 对数概率时出错: {e}")
        return []


def get_token_logprobs_normalized(text, model, tokenizer):
    """
    Calculate normalized conditional log generation probability for each token in input text.
    Normalization formula: norm_logprob = (logprob - mu) / sigma
    mu: Mean of all token logprobs in vocabulary
    sigma: Standard deviation of all token logprobs in vocabulary
    Returns: list[dict]: List containing {"token": str, "logprob": float}
    """
    try:
        input_ids = torch.tensor(tokenizer.encode(text)).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(input_ids, labels=input_ids)
        logits = outputs.logits

        log_probabilities = torch.nn.functional.log_softmax(logits, dim=-1)

        tokens_with_logprobs = []
        input_tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

        for i in range(1, len(input_tokens)):
            token_id = input_ids[0, i].item()
            # 获取整个词表的 logprob 分布
            vocab_logprobs = log_probabilities[0, i-1, :]  # shape: [vocab_size]

            # 计算均值和标准差
            mu = vocab_logprobs.mean().item()
            sigma = vocab_logprobs.std().item()

            # 归一化
            raw_logprob = vocab_logprobs[token_id].item()
            if sigma > 0:
                norm_logprob = (raw_logprob - mu) / sigma
            else:
                norm_logprob = 0.0  # 如果标准差为0，所有token概率相同，归一化为0

            tokens_with_logprobs.append({"token": input_tokens[i], "logprob": norm_logprob})

        return tokens_with_logprobs
    except Exception as e:
        logging.error(f"计算文本 '{text[:50]}...' 的归一化 token 对数概率时出错: {e}")
        return []


def initialize_prefix_cache(prefix, model, tokenizer):
    """
    Initialize KV cache with prefix
    Returns: tuple: (past_key_values, prefix_last_logits)
    """
    prefix_ids = tokenizer.encode(prefix, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model(prefix_ids, use_cache=True)

    prefix_last_logits = outputs.logits[:, -1:, :]
    return outputs.past_key_values, prefix_last_logits


def get_token_logprobs_with_cache(text, model, tokenizer, past_key_values, prefix_last_logits):
    """
    Calculate token-level logprob for input text using pre-computed prefix KV cache.
    Returns: list[dict]: List containing {"token": str, "logprob": float}
    """
    try:
        input_ids = tokenizer.encode(text, return_tensors="pt").to(DEVICE)

        if input_ids.shape[1] == 0:
            return []

        with torch.no_grad():
            outputs = model(input_ids, past_key_values=past_key_values, use_cache=True)

        logits = outputs.logits
        # 组合前缀的最后一个logit和当前文本的logit
        all_logits = torch.cat([prefix_last_logits, logits[:, :-1, :]], dim=1)
        log_probabilities = torch.nn.functional.log_softmax(all_logits, dim=-1)

        tokens_with_logprobs = []
        input_tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

        # 计算每个token的对数概率
        for i in range(len(input_tokens)):
            token_id = input_ids[0, i].item()
            logprob = log_probabilities[0, i, token_id].item()
            tokens_with_logprobs.append({"token": input_tokens[i], "logprob": logprob})

        return tokens_with_logprobs
    except Exception as e:
        logging.error(f"计算文本 '{text[:50]}...' 的 token 对数概率时出错: {e}")
        return []


def check_output_exists(input_path, output_path):
    """Check if output file exists and has same line count as input file"""
    if not os.path.exists(output_path):
        return False

    with open(input_path, 'r', encoding='utf-8') as fin:
        in_lines = sum(1 for _ in fin)
    with open(output_path, 'r', encoding='utf-8') as fout:
        out_lines = sum(1 for _ in fout)

    return in_lines == out_lines


def process_jsonl_logprob(input_path, output_path, model, tokenizer):
    """
    Round 1 computation: Calculate token logprob
    Output format: {index, input, label, tokens: [{token, logprob}]}
    """
    if check_output_exists(input_path, output_path):
        logging.info(f"Skip: {output_path} already exists and line count matches")
        return

    logging.info(f"Processing file (logprob): {input_path}")
    with open(input_path, 'r', encoding='utf-8') as infile, \
         open(output_path, 'w', encoding='utf-8') as outfile:

        lines = infile.readlines()
        for line in tqdm(lines, desc=f"Processing {os.path.basename(input_path)}"):
            try:
                data = json.loads(line.strip())
            except json.JSONDecodeError:
                logging.warning(f"Skip invalid JSON line")
                continue

            if INPUT_KEY not in data:
                logging.warning(f"Skip line missing '{INPUT_KEY}' key")
                continue

            text = data[INPUT_KEY]
            if not isinstance(text, str) or not text.strip():
                logging.warning(f"Skip line where '{INPUT_KEY}' is empty or not a string")
                continue

            tokens_data = get_token_logprobs(text, model, tokenizer)

            output_data = dict(data)
            output_data["tokens"] = tokens_data
            outfile.write(json.dumps(output_data, ensure_ascii=False) + '\n')

    logging.info(f"Complete: {output_path}")


def process_jsonl_logprob_normalized(input_path, output_path, model, tokenizer):
    """
    Round 1 computation: Calculate normalized token logprob
    Output format: {index, input, label, tokens: [{token, logprob}]}
    """
    if check_output_exists(input_path, output_path):
        logging.info(f"Skip: {output_path} already exists and line count matches")
        return

    logging.info(f"Processing file (normalized logprob): {input_path}")
    with open(input_path, 'r', encoding='utf-8') as infile, \
         open(output_path, 'w', encoding='utf-8') as outfile:

        lines = infile.readlines()
        for line in tqdm(lines, desc=f"Processing {os.path.basename(input_path)}"):
            try:
                data = json.loads(line.strip())
            except json.JSONDecodeError:
                logging.warning(f"Skip invalid JSON line")
                continue

            if INPUT_KEY not in data:
                logging.warning(f"Skip line missing '{INPUT_KEY}' key")
                continue

            text = data[INPUT_KEY]
            if not isinstance(text, str) or not text.strip():
                logging.warning(f"Skip line where '{INPUT_KEY}' is empty or not a string")
                continue

            tokens_data = get_token_logprobs_normalized(text, model, tokenizer)

            output_data = dict(data)
            output_data["tokens"] = tokens_data
            outfile.write(json.dumps(output_data, ensure_ascii=False) + '\n')

    logging.info(f"Complete: {output_path}")


def process_jsonl_recall(input_path, output_path, model, tokenizer, prefix):
    """
    Round 2 computation: Prefix-based token-level logprob computation
    Output format: {index, input, label, tokens: [{token, logprob}]} (consistent with Phase 1 format)
    """
    if check_output_exists(input_path, output_path):
        logging.info(f"Skip: {output_path} already exists and line count matches")
        return

    logging.info(f"Processing file (ReCall): {input_path}")

    # Initialize prefix KV cache
    initial_prefix_cache = initialize_prefix_cache(prefix, model, tokenizer)

    with open(input_path, 'r', encoding='utf-8') as infile, \
         open(output_path, 'w', encoding='utf-8') as outfile:

        lines = infile.readlines()
        for line in tqdm(lines, desc=f"Processing {os.path.basename(input_path)}"):
            try:
                data = json.loads(line.strip())
            except json.JSONDecodeError:
                logging.warning(f"Skip invalid JSON line")
                continue

            if INPUT_KEY not in data:
                logging.warning(f"Skip line missing '{INPUT_KEY}' key")
                continue

            text = data[INPUT_KEY]

            if not isinstance(text, str) or not text.strip():
                logging.warning(f"Skip line where '{INPUT_KEY}' is empty or not a string")
                continue

            # Deep copy KV cache to prevent pollution
            pkv, prefix_last_logits = initial_prefix_cache
            past_key_values_clone = copy.deepcopy(pkv)

            tokens_data = get_token_logprobs_with_cache(
                text, model, tokenizer, past_key_values_clone, prefix_last_logits
            )

            # Output format consistent with Phase 1
            output_data = dict(data)
            output_data["tokens"] = tokens_data
            outfile.write(json.dumps(output_data, ensure_ascii=False) + '\n')

    logging.info(f"Complete: {output_path}")


def process_dataset_phase1(dataset_name, dataset_path, output_path, model, tokenizer):
    """
    Round 1: Process single dataset's logprob computation
    dataset_name: memall, nmeall, memall_nb, nmeall_nb
    """
    input_dir = os.path.join(dataset_path, dataset_name)
    output_dir = output_path  # Directly under output_path

    if not os.path.exists(input_dir):
        logging.warning(f"Dataset directory does not exist: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    for fname in os.listdir(input_dir):
        if fname.endswith('.jsonl'):
            in_path = os.path.join(input_dir, fname)
            out_path = os.path.join(output_dir, fname + '_')
            process_jsonl_logprob(in_path, out_path, model, tokenizer)


def process_dataset_phase1_norm(dataset_name, dataset_path, output_path, model, tokenizer):
    """
    Round 1: Process single dataset's normalized logprob computation
    dataset_name: memall, nmeall
    Output directory: memall_norm, nmeall_norm
    """
    input_dir = os.path.join(dataset_path, dataset_name)
    output_dir = os.path.join(output_path, f"{dataset_name}_norm")

    if not os.path.exists(input_dir):
        logging.warning(f"Dataset directory does not exist: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    for fname in os.listdir(input_dir):
        if fname.endswith('.jsonl'):
            in_path = os.path.join(input_dir, fname)
            out_path = os.path.join(output_dir, fname + '_')
            process_jsonl_logprob_normalized(in_path, out_path, model, tokenizer)


def process_dataset_phase2(dataset_name, dataset_path, output_path, model, tokenizer, prefix):
    """
    Round 2: Process single dataset's prefix-based token logprob computation
    dataset_name: memall, nmeall
    Output directory: memall_rec, nmeall_rec
    """
    input_dir = os.path.join(dataset_path, dataset_name)
    output_dir = os.path.join(output_path, f"{dataset_name}_rec")

    if not os.path.exists(input_dir):
        logging.warning(f"Dataset directory does not exist: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    for fname in os.listdir(input_dir):
        if fname.endswith('.jsonl'):
            in_path = os.path.join(input_dir, fname)
            out_path = os.path.join(output_dir, fname + '_')
            process_jsonl_recall(in_path, out_path, model, tokenizer, prefix)


def main():
    parser = argparse.ArgumentParser(description="Offline precomputation script: Calculate logprob and ReCall Loss")
    parser.add_argument("--model_path", required=True, help="Local model path")
    parser.add_argument("--dataset_path", required=True, help="Dataset directory")
    parser.add_argument("--output_path", required=True, help="Output directory")
    parser.add_argument("--prefix_path", required=True, help="Prefix file path")
    parser.add_argument(
        "--skip_nb",
        action="store_true",
        help="Skip memall_nb / nmeall_nb datasets (for datasets without _nb)"
    )
    args = parser.parse_args()

    # Load model
    model, tokenizer = load_model(args.model_path)

    # Load prefix
    prefix = load_prefix(args.prefix_path)

    # Round 1: Direct logprob computation
    # Process memall, nmeall, memall_nb, nmeall_nb
    phase1_datasets = ["memall", "nmeall"]
    if not args.skip_nb:
        phase1_datasets.extend(["memall_nb", "nmeall_nb"])

    logging.info("=" * 50)
    logging.info("Round 1: Direct logprob computation")
    logging.info("=" * 50)

    for dataset_name in phase1_datasets:
        logging.info(f"\nProcessing dataset: {dataset_name}")
        # Output directory name: memall -> memall, nmeall -> nmeall, etc.
        output_subdir = os.path.join(args.output_path, dataset_name)
        process_dataset_phase1(dataset_name, args.dataset_path, output_subdir, model, tokenizer)

    # Round 1 supplement: Normalized logprob computation
    # Only process memall, nmeall (not _nb)
    phase1_norm_datasets = ["memall", "nmeall"]

    logging.info("=" * 50)
    logging.info("Round 1 supplement: Normalized logprob computation")
    logging.info("=" * 50)

    for dataset_name in phase1_norm_datasets:
        logging.info(f"\nProcessing dataset (normalized): {dataset_name}")
        process_dataset_phase1_norm(dataset_name, args.dataset_path, args.output_path, model, tokenizer)

    # Round 2: Prefix-based token logprob computation
    # Only process memall, nmeall (not _nb)
    phase2_datasets = ["memall", "nmeall"]

    logging.info("=" * 50)
    logging.info("Round 2: Prefix-based token logprob computation")
    logging.info("=" * 50)

    for dataset_name in phase2_datasets:
        logging.info(f"\nProcessing dataset: {dataset_name}")
        process_dataset_phase2(dataset_name, args.dataset_path, args.output_path, model, tokenizer, prefix)

    logging.info("=" * 50)
    logging.info("All processing complete!")
    logging.info("=" * 50)


if __name__ == "__main__":
    main()
