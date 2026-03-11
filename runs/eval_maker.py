#!/usr/bin/env python3
"""Stage 3: Generate evaluation results.

This script runs evaluation on test datasets and generates AUC results.
Always recalculates all metrics (no skip_existing logic).

Usage:
    python runs/eval_maker.py --exp_name exp_len100 --attempt_id 1
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

# Add parent directory to path for imports
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import get_settings
from core.data_accessor import DataAccessor, extract_logprobs
from core.calc import calculate_all_scores
from core.eval import fig_fpr_tpr

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def build_samples(
    raw_records: List[Dict],
    accessor: DataAccessor,
    model_keys: List[str],
) -> List[Dict[str, Any]]:
    """Build sample dictionaries with multi-model logprobs.

    Args:
        raw_records: Raw records from dataset
        accessor: DataAccessor instance
        model_keys: List of model keys to fetch

    Returns:
        List of sample dictionaries ready for metric calculation
    """
    processed: List[Dict[str, Any]] = []

    for rec in tqdm(raw_records, desc="Building samples"):
        try:
            idx: int = rec["index"]
            tag: int = rec["tag"]
            level_code: str = rec["level"]
            label_val: int = rec["label"]

            # Get text from first model's origin variant
            first_model = model_keys[0]
            first_origin = accessor.fetch(tag, level_code, idx, variant="origin", model_key=first_model)
            text_val = first_origin.get("input", "")

            sample_dict: Dict[str, Any] = {
                "text": text_val,
                "label": label_val,
            }

            # Fetch data for all models
            for mkey in model_keys:
                try:
                    # Origin variant (current level)
                    origin_obj = accessor.fetch(tag, level_code, idx, variant="origin", model_key=mkey)
                    sample_dict[f"{mkey}_logprobs"] = extract_logprobs(origin_obj)

                    # NB variant (optional - may not exist for demut dataset)
                    try:
                        nb_obj = accessor.fetch(tag, level_code, idx, variant="nb", model_key=mkey)
                        sample_dict[f"{mkey}_nb_logprobs"] = extract_logprobs(nb_obj)
                    except Exception as nb_e:
                        logger.debug(f"Missing nb data for {mkey}, idx={idx}: {nb_e}")
                        sample_dict[f"{mkey}_nb_logprobs"] = []

                    # REC variant (current level) - for ReCall metric
                    rec_obj = accessor.fetch(tag, level_code, idx, variant="rec", model_key=mkey)
                    sample_dict[f"{mkey}_rec_logprobs"] = extract_logprobs(rec_obj)

                    # NORM variant for Min-K%++ (pre-normalized logprobs, current level)
                    try:
                        norm_obj = accessor.fetch(tag, level_code, idx, variant="norm", model_key=mkey)
                        sample_dict[f"{mkey}_norm_logprobs"] = extract_logprobs(norm_obj)
                    except Exception as norm_e:
                        logger.debug(f"Missing norm data for {mkey}, idx={idx}: {norm_e}")
                        sample_dict[f"{mkey}_norm_logprobs"] = []

                except Exception as inner_e:
                    logger.warning(f"Failed to fetch data for model {mkey}, index={idx}: {inner_e}")

            processed.append(sample_dict)
        except Exception as e:
            logger.warning(f"Skipping sample index={rec.get('index')}: {e}")

    return processed


def inference(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Calculate scores for a single sample.

    Args:
        sample: Sample dictionary with logprobs

    Returns:
        Sample dictionary with added 'pred' field
    """
    try:
        sample["pred"] = calculate_all_scores(sample)
    except Exception as e:
        logger.error(f"Error calculating scores: {e}")
        sample["pred"] = {"error": str(e)}
    return sample


def evaluate(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Run inference on all samples.

    Args:
        data: List of sample dictionaries

    Returns:
        List of samples with predictions
    """
    logger.info(f"Evaluating {len(data)} samples...")
    output = []
    for ex in tqdm(data, desc="Calculating metrics"):
        output.append(inference(ex))
    return output


def process_dataset_file(
    dataset_path: Path,
    output_dir: Path,
    accessor: DataAccessor,
    model_keys: List[str],
) -> Optional[Dict[str, float]]:
    """Process a single dataset file.

    Args:
        dataset_path: Path to the dataset JSONL file
        output_dir: Output directory for results
        accessor: DataAccessor instance
        model_keys: List of model keys

    Returns:
        Dictionary of metrics or None if failed
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    auc_file = output_dir / "auc.txt"

    logger.info(f"Processing: {dataset_path}")

    # Load dataset
    with open(dataset_path, "r", encoding="utf-8") as f:
        raw_records = [json.loads(line) for line in f]

    if not raw_records:
        logger.warning(f"No records in {dataset_path}")
        return None

    # Build samples with logprobs
    samples = build_samples(raw_records, accessor, model_keys)
    if not samples:
        logger.error(f"Failed to build any samples from {dataset_path}")
        return None

    # Run evaluation
    all_output = evaluate(samples)

    # Generate results
    try:
        written = fig_fpr_tpr(all_output, str(output_dir), skip_existing=False)
        if written:
            logger.info(f"Results written to {auc_file}")
    except Exception as e:
        logger.error(f"Error generating evaluation results: {e}")
        return None

    # Read and return results
    results = {}
    if auc_file.exists():
        with open(auc_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 4:
                    metric_name = parts[0]
                    try:
                        auc_val = float(parts[3].rstrip(','))
                        results[metric_name] = auc_val
                    except ValueError:
                        continue

    return results


def run_evaluation(
    exp_name: str,
    attempt_id: int = 1,
    baseset_dir: Path = None,
    dataset_dir: Path = None,
    result_dir: Path = None,
    source_base: Path = None,
) -> Dict[str, Dict[str, float]]:
    """Run evaluation on all test files.

    Args:
        exp_name: Experiment name
        attempt_id: Attempt identifier
        baseset_dir: Baseset directory
        dataset_dir: Dataset directory
        result_dir: Result output directory
        source_base: Source data directory (deprecated, uses settings.active_source_dir if None)

    Returns:
        Dictionary mapping test name to metrics
    """
    settings = get_settings()
    baseset_dir = baseset_dir or settings.BASESET_DIR
    dataset_dir = dataset_dir or settings.DATASET_DIR
    result_dir = result_dir or settings.RESULT_DIR
    source_base = source_base or settings.active_source_dir

    # Get available models with complete data
    model_keys = settings.get_available_model_keys()
    if not model_keys:
        raise RuntimeError("No models with complete data found in source directory")

    logger.info(f"Available models for evaluation: {model_keys}")

    # Initialize accessor
    accessor = DataAccessor(source_base=source_base)

    # Find all dataset files
    dataset_path = dataset_dir / exp_name / f"attempt{attempt_id}"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    results: Dict[str, Dict[str, float]] = {}

    # Find all JSONL files
    jsonl_files = list(dataset_path.rglob("*.jsonl"))
    logger.info(f"Found {len(jsonl_files)} test files")

    for jsonl_file in tqdm(jsonl_files, desc="Processing tests"):
        # Determine relative path for output
        rel_path = jsonl_file.relative_to(dataset_path)
        test_name = str(rel_path.with_suffix("")).replace("/", "_")

        # Create output directory
        output_subdir = result_dir / exp_name / f"attempt{attempt_id}" / rel_path.parent / rel_path.stem

        try:
            result = process_dataset_file(
                dataset_path=jsonl_file,
                output_dir=output_subdir,
                accessor=accessor,
                model_keys=model_keys,
            )
            if result:
                results[test_name] = result
        except Exception as e:
            logger.error(f"Error processing {jsonl_file}: {e}")

    logger.info(f"Evaluation complete. Processed {len(results)} tests.")
    return results


def main():
    parser = argparse.ArgumentParser(description="Generate evaluation results (Stage 3)")
    parser.add_argument("--exp_name", required=True, help="Experiment name")
    parser.add_argument("--attempt_id", type=int, default=1, help="Attempt identifier")

    args = parser.parse_args()

    run_evaluation(
        exp_name=args.exp_name,
        attempt_id=args.attempt_id,
    )


if __name__ == "__main__":
    main()
