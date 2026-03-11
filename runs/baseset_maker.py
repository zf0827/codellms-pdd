#!/usr/bin/env python3
"""Stage 1: Create base dataset (baseset).

This script creates index files by sampling from source data based on input length.
Only index files are created; actual data remains in source directory.

Usage:
    python runs/baseset_maker.py --exp_name exp_len100 --size 100 --lb 100 --rb 200 --seed 42
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Set

# Add parent directory to path for imports
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import get_settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_candidate_indices_len(feature_file: str, lb: int, rb: int) -> List[int]:
    """Load candidate indices from a feature file filtered by input length.

    Args:
        feature_file: Path to the feature JSONL file
        lb: Lower bound for input length (inclusive)
        rb: Upper bound for input length (inclusive)

    Returns:
        List of candidate indices
    """
    idxs: List[int] = []
    with open(feature_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            inp = obj.get("input", "")
            if not isinstance(inp, str):
                inp = str(inp)
            if lb <= len(inp) <= rb and "index" in obj:
                idxs.append(obj["index"])
    return idxs


def get_feature_file_map(dir_abs: str, settings) -> Dict[str, str]:
    """Get mapping from feature name to filename.

    Args:
        dir_abs: Absolute path to directory
        settings: Settings object

    Returns:
        Dictionary mapping feature name to filename

    Raises:
        FileNotFoundError: If a feature doesn't have exactly one matching file
    """
    files = [f for f in os.listdir(dir_abs) if os.path.isfile(os.path.join(dir_abs, f))]
    mapping: Dict[str, str] = {}
    for feat in settings.FEATURES:
        matched = [f for f in files if feat in f]
        if len(matched) != 1:
            raise FileNotFoundError(
                f"Directory {dir_abs} has {len(matched)} files for feature {feat}, expected 1"
            )
        mapping[feat] = matched[0]
    return mapping


def sample_indices(candidates: List[int], size: int) -> Set[int]:
    """Sample a set of indices from candidates.

    Args:
        candidates: List of candidate indices
        size: Number of samples to draw

    Returns:
        Set of sampled indices (may be less than size if not enough candidates)
    """
    actual_size = min(len(candidates), size)
    if actual_size < size:
        logger.warning(f"Not enough candidates: using {actual_size} instead of {size}")
    return set(random.sample(candidates, actual_size))


def indices_exist_in_feature_all_dirs(
    sample_set: Set[int],
    dirs_abs: List[str],
    feature: str,
    settings
) -> bool:
    """Check if all indices in sample_set exist in the feature file across all directories.

    Args:
        sample_set: Set of indices to check
        dirs_abs: List of absolute directory paths
        feature: Feature name to check
        settings: Settings object

    Returns:
        True if all indices exist in all directories
    """
    for d in dirs_abs:
        try:
            feat_file_map = get_feature_file_map(d, settings)
            fname = feat_file_map[feature]
        except Exception as e:
            logger.error(f"Error getting feature file: {e}")
            return False

        fpath = os.path.join(d, fname)
        found = set()
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    idx = json.loads(line)["index"]
                except Exception:
                    continue
                if idx in sample_set:
                    found.add(idx)
                    if len(found) == len(sample_set):
                        break
        if len(found) < len(sample_set):
            missing = sample_set - found
            logger.warning(f"Directory {d} feature {feature} missing indices: {missing}")
            return False
    return True


def write_index_files(dest_root: str, sample_sets: Dict[str, Set[int]]) -> None:
    """Write index files for each level.

    Args:
        dest_root: Root directory for output
        sample_sets: Dictionary mapping feature name to set of indices
    """
    os.makedirs(dest_root, exist_ok=True)
    settings = get_settings()

    for feat, idx_set in sample_sets.items():
        level_code = settings.LEVEL_ORDER[feat]
        index_path = os.path.join(dest_root, f"index_{level_code}.jsonl")
        with open(index_path, "w", encoding="utf-8") as f:
            for idx in sorted(idx_set):
                f.write(json.dumps({"index": idx}, ensure_ascii=False) + "\n")
        logger.info(f"Wrote {len(idx_set)} indices to {index_path}")


def get_member_dirs_rel(settings, available_models: Dict[str, str] = None) -> List[str]:
    """Get list of member directory relative paths for available models.

    Args:
        settings: Settings object
        available_models: Dictionary of available models (if None, auto-detect)

    Returns:
        List of relative paths to member directories
    """
    if available_models is None:
        available_models = settings.get_available_models()

    dirs = []
    for model_key, model_dir in available_models.items():
        # origin
        dirs.append(f"{model_dir}/memall")
        # nb
        dirs.append(f"{model_dir}/memall_nb")
        # rec
        dirs.append(f"{model_dir}/memall_rec")
    return dirs


def get_nonmember_dirs_rel(settings, available_models: Dict[str, str] = None) -> List[str]:
    """Get list of nonmember directory relative paths for available models.

    Args:
        settings: Settings object
        available_models: Dictionary of available models (if None, auto-detect)

    Returns:
        List of relative paths to nonmember directories
    """
    return [p.replace("memall", "nmeall") for p in get_member_dirs_rel(settings, available_models)]


def create_baseset(
    exp_name: str,
    size: int,
    lb: int,
    rb: int,
    seed: int = 42,
    source_base: Path = None,
    baseset_dir: Path = None,
    force: bool = False,
) -> Path:
    """Create base dataset (baseset).

    Args:
        exp_name: Experiment name
        size: Number of samples per level
        lb: Lower bound for input length
        rb: Upper bound for input length
        seed: Random seed
        source_base: Source data directory (deprecated, uses settings.active_source_dir if None)
        baseset_dir: Output directory for baseset
        force: Overwrite existing baseset

    Returns:
        Path to the created baseset directory
    """
    settings = get_settings()
    source_base = source_base or settings.active_source_dir
    baseset_dir = baseset_dir or settings.BASESET_DIR

    random.seed(seed)

    # Get available models with complete data
    available_models = settings.get_available_models()
    if not available_models:
        raise RuntimeError("No models with complete data found in source directory")

    logger.info(f"Available models: {list(available_models.keys())}")

    baseset_root = baseset_dir / exp_name
    if baseset_root.exists() and not force:
        logger.info(f"Baseset already exists: {baseset_root}, skipping creation.")
        return baseset_root

    # Create directories
    os.makedirs(baseset_root / "member", exist_ok=True)
    os.makedirs(baseset_root / "nonmember", exist_ok=True)

    member_dirs_rel = get_member_dirs_rel(settings, available_models)
    nonmember_dirs_rel = get_nonmember_dirs_rel(settings, available_models)

    # Process member data
    logger.info(f"Processing member data for {exp_name}...")
    member_samples: Dict[str, Set[int]] = {}
    member_dirs_abs = [os.path.join(source_base, p) for p in member_dirs_rel]

    for feat in settings.FEATURES:
        if feat == "original":
            fname = "original.jsonl_"
        else:
            fname = f"mem_{feat}.jsonl_"
        feature_file = os.path.join(source_base, member_dirs_rel[0], fname)

        if not os.path.exists(feature_file):
            logger.warning(f"Feature file not found: {feature_file}, skipping...")
            continue

        candidates = load_candidate_indices_len(feature_file, lb, rb)
        logger.info(f"Feature {feat}: {len(candidates)} candidates")

        actual_size = min(len(candidates), size)
        if actual_size < size:
            logger.warning(f"Not enough candidates for feature {feat}: using {actual_size} instead of {size}")

        if actual_size == 0:
            logger.warning(f"No candidates for feature {feat}, skipping...")
            continue

        attempts = 0
        max_attempts = 100
        while attempts < max_attempts:
            sample_set = sample_indices(candidates, actual_size)
            if indices_exist_in_feature_all_dirs(sample_set, member_dirs_abs, feat, settings):
                member_samples[feat] = sample_set
                break
            attempts += 1
            logger.info(f"[member] feature={feat} attempt {attempts}: some indices missing, resampling...")

        if attempts >= max_attempts:
            raise RuntimeError(f"Failed to find valid sample set for member feature {feat}")

    write_index_files(os.path.join(baseset_root, "member"), member_samples)

    # Process nonmember data
    logger.info(f"Processing nonmember data for {exp_name}...")
    nonmember_samples: Dict[str, Set[int]] = {}
    nonmember_dirs_abs = [os.path.join(source_base, p) for p in nonmember_dirs_rel]

    for feat in settings.FEATURES:
        if feat == "original":
            fname = "original.jsonl_"
        else:
            fname = f"nme_{feat}.jsonl_"
        feature_file = os.path.join(source_base, nonmember_dirs_rel[0], fname)

        if not os.path.exists(feature_file):
            logger.warning(f"Feature file not found: {feature_file}, skipping...")
            continue

        candidates = load_candidate_indices_len(feature_file, lb, rb)
        logger.info(f"Feature {feat}: {len(candidates)} candidates")

        actual_size = min(len(candidates), size)
        if actual_size < size:
            logger.warning(f"Not enough candidates for feature {feat}: using {actual_size} instead of {size}")

        if actual_size == 0:
            logger.warning(f"No candidates for feature {feat}, skipping...")
            continue

        attempts = 0
        max_attempts = 100
        while attempts < max_attempts:
            sample_set = sample_indices(candidates, actual_size)
            if indices_exist_in_feature_all_dirs(sample_set, nonmember_dirs_abs, feat, settings):
                nonmember_samples[feat] = sample_set
                break
            attempts += 1
            logger.info(f"[nonmember] feature={feat} attempt {attempts}: some indices missing, resampling...")

        if attempts >= max_attempts:
            raise RuntimeError(f"Failed to find valid sample set for nonmember feature {feat}")

    write_index_files(os.path.join(baseset_root, "nonmember"), nonmember_samples)

    logger.info(f"Baseset created at: {baseset_root}")
    return baseset_root


def main():
    parser = argparse.ArgumentParser(description="Create base dataset (Stage 1)")
    parser.add_argument("--exp_name", required=True, help="Experiment name (e.g., exp_len100)")
    parser.add_argument("--size", type=int, required=True, help="Number of samples per level")
    parser.add_argument("--lb", type=int, required=True, help="Input length lower bound (inclusive)")
    parser.add_argument("--rb", type=int, required=True, help="Input length upper bound (inclusive)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--force", action="store_true", help="Overwrite existing baseset")

    args = parser.parse_args()

    create_baseset(
        exp_name=args.exp_name,
        size=args.size,
        lb=args.lb,
        rb=args.rb,
        seed=args.seed,
        force=args.force,
    )


if __name__ == "__main__":
    main()
