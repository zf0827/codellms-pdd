#!/usr/bin/env python3
"""Stage 2: Create dataset based on sampling strategies.

This script creates test datasets by combining samples from different levels
according to predefined sampling strategies.

Usage:
    python runs/dataset_maker.py --exp_name exp_len100 --attempt_id 1 --sample_per_label 1000
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

# Add parent directory to path for imports
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import get_settings
from core.sampling import SAMPLING_STRATEGIES, LEVEL_ORDER, create_sampling_vector

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_index_files(baseset_path: Path, tag: int) -> Dict[str, List[int]]:
    """Load index files for a given tag.

    Args:
        baseset_path: Path to baseset directory
        tag: 0=nonmember, 1=member

    Returns:
        Dictionary mapping level code to list of indices
    """
    subfolder = "member" if tag == 1 else "nonmember"
    indices_dir = baseset_path / subfolder

    if not indices_dir.exists():
        raise FileNotFoundError(f"Index directory not found: {indices_dir}")

    level_to_indices: Dict[str, List[int]] = {}
    settings = get_settings()

    for feat, level_code in settings.LEVEL_ORDER.items():
        index_file = indices_dir / f"index_{level_code}.jsonl"
        if not index_file.exists():
            logger.warning(f"Index file not found: {index_file}")
            continue

        indices = []
        with open(index_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    indices.append(obj["index"])
                except json.JSONDecodeError:
                    continue
        level_to_indices[level_code] = indices
        logger.debug(f"Loaded {len(indices)} indices for level {level_code}")

    return level_to_indices


def sample_from_proportions(
    indices: Dict[str, List[int]],
    proportions: List[float],
    files: List[str],
    sample_per_label: int,
    tag: int,
    label: int,
    valid_levels: List[str]
) -> List[Dict]:
    """Sample data points according to proportions.

    Args:
        indices: Dictionary mapping level code to list of indices
        proportions: Proportion for each file
        files: List of file names
        sample_per_label: Total samples to generate
        tag: Tag value (0 or 1)
        label: Label value (0 or 1)
        valid_levels: List of valid level codes

    Returns:
        List of sample dictionaries
    """
    samples = []
    settings = get_settings()

    for i, (prop, file) in enumerate(zip(proportions, files)):
        if prop <= 0:
            continue

        # Extract level from file name
        feat = None
        for f in settings.FEATURES:
            if f in file:
                feat = f
                break
        if feat is None:
            continue

        level_code = settings.LEVEL_ORDER[feat]
        if level_code not in indices or not indices[level_code]:
            continue

        # Calculate number of samples
        n_samples = int(prop * sample_per_label)
        if n_samples <= 0:
            continue

        # Sample indices
        available = indices[level_code]
        if len(available) < n_samples:
            logger.warning(f"Not enough indices for level {level_code}: {len(available)} < {n_samples}")
            sampled = available
        else:
            sampled = random.sample(available, n_samples)

        for idx in sampled:
            samples.append({
                "index": idx,
                "tag": tag,
                "level": level_code,
                "label": label
            })

    return samples


def create_dataset(
    exp_name: str,
    attempt_id: int = 1,
    sample_per_label: int = 1000,
    settings_list: List[str] = None,
    k_values: List[int] = None,
    type2_values: List[str] = None,
    skip_existing: bool = True,
    baseset_dir: Path = None,
    dataset_dir: Path = None,
) -> Dict[str, Path]:
    """Create dataset.

    Args:
        exp_name: Experiment name
        attempt_id: Attempt identifier
        sample_per_label: Number of samples per label
        settings_list: List of settings to use (default: setting0-3)
        k_values: List of K values (default: 0-6)
        type2_values: List of type2 values (default: 2a, 2b, 2c)
        skip_existing: Skip existing output files
        baseset_dir: Baseset directory
        dataset_dir: Dataset output directory

    Returns:
        Dictionary mapping test name to output path
    """
    settings = get_settings()
    baseset_dir = baseset_dir or settings.BASESET_DIR
    dataset_dir = dataset_dir or settings.DATASET_DIR

    # Default values
    if settings_list is None:
        settings_list = ["setting0", "setting1", "setting2", "setting3"]
    if k_values is None:
        k_values = list(range(7))  # 0-6
    if type2_values is None:
        type2_values = ["2a", "2b", "2c"]

    # Load index files
    baseset_path = baseset_dir / exp_name
    if not baseset_path.exists():
        raise FileNotFoundError(f"Baseset not found: {baseset_path}")

    tag0_indices = load_index_files(baseset_path, tag=0)  # nonmember
    tag1_indices = load_index_files(baseset_path, tag=1)  # member

    output_dir = dataset_dir / exp_name / f"attempt{attempt_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_files: Dict[str, Path] = {}

    # Process setting0 (original MIA)
    if "setting0" in settings_list:
        setting0_path = output_dir / "setting0.jsonl"
        if not skip_existing or not setting0_path.exists():
            v0_samples = []
            v1_samples = []
            # V0: tag0 level=0, label=0
            if "0" in tag0_indices:
                for idx in tag0_indices["0"][:sample_per_label]:
                    v0_samples.append({"index": idx, "tag": 0, "level": "0", "label": 0})
            # V1: tag1 level=0, label=1
            if "0" in tag1_indices:
                for idx in tag1_indices["0"][:sample_per_label]:
                    v1_samples.append({"index": idx, "tag": 1, "level": "0", "label": 1})

            # Balance: take min count for both labels
            min_count = min(len(v0_samples), len(v1_samples))
            if min_count == 0:
                logger.warning(f"setting0: no samples for one or both labels, skipping")
            else:
                setting0_samples = v0_samples[:min_count] + v1_samples[:min_count]
                random.shuffle(setting0_samples)
                with open(setting0_path, "w", encoding="utf-8") as f:
                    for s in setting0_samples:
                        f.write(json.dumps(s, ensure_ascii=False) + "\n")
                logger.info(f"Created {setting0_path} with {len(setting0_samples)} samples ({min_count} per label)")
        output_files["setting0"] = setting0_path

    # Process setting1, setting2, setting3
    for type2 in type2_values:
        valid_levels = settings.get_valid_level_sequence(type2)

        # Build file list for tag0 and tag1
        folder_0_files = []
        folder_1_files = []
        for lvl in valid_levels:
            feat = settings.LEVEL_TO_FEATURE[lvl]
            folder_0_files.append(f"nme_{feat}.jsonl_")
            folder_1_files.append(f"mem_{feat}.jsonl_")

        for k in k_values:
            for setting_name in settings_list:
                if setting_name == "setting0":
                    continue  # Already handled above

                if setting_name not in SAMPLING_STRATEGIES:
                    logger.warning(f"Unknown setting: {setting_name}")
                    continue

                strategy_fn = SAMPLING_STRATEGIES[setting_name]

                # Create output directory
                test_dir = output_dir / f"K{k}_{type2}"
                test_dir.mkdir(parents=True, exist_ok=True)
                output_path = test_dir / f"{setting_name}.jsonl"

                if skip_existing and output_path.exists():
                    logger.debug(f"Skipping existing: {output_path}")
                    continue

                # Prepare kwargs for strategy
                kwargs = {"K": k}
                if setting_name == "setting3":
                    kwargs = {"i": k}  # setting3 uses 'i' instead of 'K'

                try:
                    all_files, v0_props, v1_props = create_sampling_vector(
                        folder_0_files=folder_0_files,
                        folder_1_files=folder_1_files,
                        type2=type2,
                        sampling_strategy=strategy_fn,
                        **kwargs
                    )
                except Exception as e:
                    logger.error(f"Error creating sampling vector for {setting_name}: {e}")
                    continue

                # Sample from V0 (label=0) and V1 (label=1)
                v0_samples = sample_from_proportions(
                    tag0_indices, v0_props[:len(folder_0_files)], folder_0_files,
                    sample_per_label, tag=0, label=0, valid_levels=valid_levels
                )
                v1_samples = sample_from_proportions(
                    tag1_indices, v1_props[len(folder_0_files):], folder_1_files,
                    sample_per_label, tag=1, label=1, valid_levels=valid_levels
                )

                # Balance: take min count for both labels
                min_count = min(len(v0_samples), len(v1_samples))
                if min_count == 0:
                    logger.warning(f"No samples generated for {setting_name} K={k} type2={type2}")
                    continue

                samples = v0_samples[:min_count] + v1_samples[:min_count]
                logger.info(f"Balanced to {min_count} samples per label (total {len(samples)})")

                random.shuffle(samples)
                with open(output_path, "w", encoding="utf-8") as f:
                    for s in samples:
                        f.write(json.dumps(s, ensure_ascii=False) + "\n")

                logger.info(f"Created {output_path} with {len(samples)} samples")
                output_files[f"K{k}_{type2}/{setting_name}"] = output_path

    logger.info(f"Dataset created at: {output_dir}")
    return output_files


def main():
    parser = argparse.ArgumentParser(description="Create dataset (Stage 2)")
    parser.add_argument("--exp_name", required=True, help="Experiment name")
    parser.add_argument("--attempt_id", type=int, default=1, help="Attempt identifier")
    parser.add_argument("--sample_per_label", type=int, default=1000, help="Samples per label")
    parser.add_argument("--settings", nargs="+", help="Specific settings to use (setting0, setting1, setting2, setting3)")
    parser.add_argument("--k_values", type=int, nargs="+", help="K values to use")
    parser.add_argument("--type2_values", nargs="+", default=["2a", "2b", "2c"], help="type2 values")
    parser.add_argument("--skip_existing", action="store_true", default=True, help="Skip existing files")
    parser.add_argument("--no_skip_existing", action="store_false", dest="skip_existing", help="Overwrite existing files")

    args = parser.parse_args()

    create_dataset(
        exp_name=args.exp_name,
        attempt_id=args.attempt_id,
        sample_per_label=args.sample_per_label,
        settings_list=args.settings,
        k_values=args.k_values,
        type2_values=args.type2_values,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
