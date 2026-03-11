"""Evaluation metrics module for MIA experiments.

This module provides functions to calculate and report evaluation metrics:
- AUC (Area Under ROC Curve)
- Accuracy
- TPR@5%FPR (True Positive Rate at 5% False Positive Rate)
"""

import logging
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import auc, roc_curve
from tqdm import tqdm

# Configure logging
logging.basicConfig(level='ERROR')
logger = logging.getLogger(__name__)


def sweep(score: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compute ROC curve and return metrics.

    Args:
        score: Prediction scores (higher = more likely member)
        x: Ground truth labels (True = member)

    Returns:
        Tuple of (FPR, TPR, AUC, Accuracy)
    """
    fpr, tpr, _ = roc_curve(x, -score)  # Negate score: lower loss = higher member probability
    acc = np.max(1 - (fpr + (1 - tpr)) / 2)
    return fpr, tpr, auc(fpr, tpr), acc


def do_plot(
    prediction: List[float],
    answers: List[bool],
    sweep_fn=sweep,
    metric: str = 'auc',
    legend: str = "",
    output_dir: str = None
) -> Tuple[str, float, float, float]:
    """Generate ROC curve metrics.

    Args:
        prediction: List of prediction scores
        answers: List of ground truth labels
        sweep_fn: Function to compute ROC metrics
        metric: Which metric to display ('auc' or 'acc')
        legend: Legend prefix for the curve
        output_dir: Output directory (unused, kept for compatibility)

    Returns:
        Tuple of (legend, AUC, Accuracy, TPR@5%FPR)
    """
    fpr, tpr, auc_val, acc = sweep_fn(np.array(prediction), np.array(answers, dtype=bool))

    # Get TPR at 5% FPR
    low = tpr[np.where(fpr < .05)[0][-1]] if len(np.where(fpr < .05)[0]) > 0 else 0.0

    metric_text = ''
    if metric == 'auc':
        metric_text = 'auc=%.3f' % auc_val
    elif metric == 'acc':
        metric_text = 'acc=%.3f' % acc

    return legend, auc_val, acc, low


def _get_canonical_metric_order(model_keys: List[str]) -> List[str]:
    """Get the canonical order of metrics for output.

    Metrics are ordered: global metrics first, then per-model metrics grouped together.

    Args:
        model_keys: List of model keys (e.g., ["starcoder2_7b", "deepseekcoder_6.7b"])

    Returns:
        List of metric names in canonical order
    """
    order = ["zlib_entropy"]

    for m in model_keys:
        order.extend([
            f"{m}_ppl",
            f"{m}_ppl/zlib",
            f"{m}_Min_5%", f"{m}_Min_10%", f"{m}_Min_20%", f"{m}_Min_30%", f"{m}_Min_40%",
            f"{m}_Min_5%++", f"{m}_Min_10%++", f"{m}_Min_20%++", f"{m}_Min_30%++", f"{m}_Min_40%++",
            f"{m}_Neighbor",
            f"{m}_ReCall",
            f"{m}_loss", f"{m}_nb_loss", f"{m}_rec_loss",
        ])

    # Cross-model Ref metrics (added at the end)
    order.extend([
        "starcoder2_7b_Ref",
        "deepseekcoder_6.7b_Ref",
        "codellama_13b_Ref",
        "deepseekcoder_33b_Ref",
    ])

    return order


def _read_existing_metrics(auc_file: Path) -> Dict[str, str]:
    """Read existing metrics from auc.txt.

    Args:
        auc_file: Path to auc.txt file

    Returns:
        Dictionary mapping metric name to the full output line
    """
    existing = {}
    if not auc_file.exists():
        return existing

    with open(auc_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if parts:
                metric_name = parts[0]
                existing[metric_name] = line

    return existing


def _extract_model_keys_from_metrics(metric_names: List[str]) -> List[str]:
    """Extract model keys from metric names.

    Args:
        metric_names: List of metric names

    Returns:
        List of unique model keys in order of first appearance
    """
    model_keys = []
    for name in metric_names:
        # Metric format is typically "{model}_{metric}" or "{model}_{metric}_{suffix}"
        # Model keys contain underscore, so we need to identify the model prefix
        for known_model in ["starcoder2_7b", "starcoder2_3b", "deepseekcoder_6.7b",
                           "deepseekcoder_1.3b", "deepseekcoder_33b", "codellama_7b",
                           "codellama_13b", "santacoder_1.1b"]:
            if name.startswith(known_model + "_") and known_model not in model_keys:
                model_keys.append(known_model)
                break

    return model_keys


def fig_fpr_tpr(all_output: List[Dict], output_dir: str, skip_existing: bool = True) -> bool:
    """Generate evaluation report for all metrics.

    Supports incremental addition of new metrics while preserving order.

    Args:
        all_output: List of sample dictionaries with 'label' and 'pred' keys
        output_dir: Directory to write auc.txt
        skip_existing: If True, skip computation if all metrics already exist

    Returns:
        True if results were written, False if skipped
    """
    answers = []
    metric2predictions = defaultdict(list)

    for ex in all_output:
        answers.append(ex["label"])
        for metric in ex["pred"].keys():
            # Skip certain internal metrics
            if ("raw" in metric) and ("clf" not in metric):
                continue
            metric2predictions[metric].append(ex["pred"][metric])

    # Ensure output directory exists
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    auc_file = Path(output_dir) / "auc.txt"

    # Read existing metrics
    existing_metrics = _read_existing_metrics(auc_file)

    # Check if all computed metrics already exist
    if skip_existing and auc_file.exists():
        computed_set = set(metric2predictions.keys())
        existing_set = set(existing_metrics.keys())
        new_metrics = computed_set - existing_set

        if not new_metrics:
            logger.info(f"All metrics already exist in {auc_file}, skipping.")
            return False
        else:
            logger.info(f"New metrics to add: {new_metrics}")

    # Extract model keys from computed metrics for ordering
    model_keys = _extract_model_keys_from_metrics(list(metric2predictions.keys()))

    # Get canonical order
    canonical_order = _get_canonical_metric_order(model_keys)

    # Compute all results
    computed_results = {}
    for metric, predictions in metric2predictions.items():
        # Filter out NaN values
        predictions_arr = np.array(predictions)
        answers_arr = np.array(answers, dtype=bool)
        valid_mask = ~np.isnan(predictions_arr)

        if not np.any(valid_mask):
            logger.warning(f"All predictions are NaN for metric {metric}, skipping.")
            continue

        valid_predictions = predictions_arr[valid_mask]
        valid_answers = answers_arr[valid_mask]

        if len(valid_predictions) < 2:
            logger.warning(f"Not enough valid samples for metric {metric}, skipping.")
            continue

        legend, auc_val, acc, low = do_plot(
            valid_predictions.tolist(), valid_answers.tolist(), legend=metric, metric='auc', output_dir=output_dir
        )
        computed_results[metric] = '%s   AUC %.4f, Accuracy %.4f, TPR@5%%FPR of %.4f\n' % (legend, auc_val, acc, low)

    # Write results in canonical order
    # First, metrics in canonical order
    # Then, any remaining metrics not in the canonical order (appended at end)
    written_metrics = set()

    with open(auc_file, "w") as f:
        # Write metrics in canonical order
        for metric in canonical_order:
            if metric in computed_results:
                f.write(computed_results[metric])
                written_metrics.add(metric)

        # Write any remaining metrics not in canonical order (e.g., new experimental metrics)
        for metric in computed_results:
            if metric not in written_metrics:
                f.write(computed_results[metric])

    logger.info(f"Results written to {auc_file}")
    return True


def load_jsonl(input_path: str) -> List[Dict]:
    """Load data from a JSONL file.

    Args:
        input_path: Path to the JSONL file

    Returns:
        List of dictionaries
    """
    with open(input_path, 'r') as f:
        data = [json.loads(line) for line in tqdm(f, desc=f"Loading {input_path}")]
    random.seed(0)
    random.shuffle(data)
    return data


def dump_jsonl(data: List[Dict], path: str) -> None:
    """Dump data to a JSONL file.

    Args:
        data: List of dictionaries to write
        path: Output file path
    """
    with open(path, 'w') as f:
        for line in tqdm(data, desc=f"Writing {path}"):
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> List[Dict]:
    """Read data from a JSONL file.

    Args:
        path: Path to the JSONL file

    Returns:
        List of dictionaries
    """
    with open(path, 'r') as f:
        return [json.loads(line) for line in tqdm(f, desc=f"Reading {path}")]
