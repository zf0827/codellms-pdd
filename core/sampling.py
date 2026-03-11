"""Sampling strategies for dataset creation.

This module defines various sampling strategies used to create test datasets
from the base experiment data.
"""

import json
import random
from typing import Callable, Dict, List, Tuple

import sys
from pathlib import Path

# Add parent directory to path for config import
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import get_settings

# ---------------------- Basic Mappings ----------------------

# Get mappings from settings
settings = get_settings()
LEVEL_ORDER = settings.LEVEL_ORDER
LEVEL_TO_FEATURE = settings.LEVEL_TO_FEATURE


# ---------------------- Utility Functions ----------------------

def get_valid_level_sequence(type2: str) -> List[str]:
    """Get valid level sequence based on type2 parameter."""
    return settings.get_valid_level_sequence(type2)


def extract_feature_from_filename(basename: str) -> str:
    """Extract feature name from filename (ignoring prefix)."""
    # Prioritize matching the longest key to avoid level3_sim0.9 being identified as level3
    candidates = sorted(LEVEL_ORDER.keys(), key=lambda x: -len(x))
    for cand in candidates:
        if cand in basename:
            return cand
    if basename == "original.jsonl_":
        return "original"
    return basename.split('.jsonl_')[0]


# ---------------------- Sampling Vector ----------------------

def create_sampling_vector(
    folder_0_files: List[str],
    folder_1_files: List[str],
    type2: str,
    sampling_strategy: Callable,
    **kwargs
) -> Tuple[List[str], List[float], List[float]]:
    """Create V0, V1 frequency vectors based on sampling strategy.

    Args:
        folder_0_files: List of files from folder 0 (nonmember/tag0)
        folder_1_files: List of files from folder 1 (member/tag1)
        type2: Type2 parameter ("2a", "2b", "2c")
        sampling_strategy: Strategy function to compute proportions
        **kwargs: Additional parameters for the strategy

    Returns:
        Tuple of (all_files, v0_proportions, v1_proportions)
    """
    valid_levels = get_valid_level_sequence(type2)

    # Assign level codes to files in both folders
    folder_0_levels: List[str] = []
    folder_1_levels: List[str] = []

    for file in folder_0_files:
        feature = extract_feature_from_filename(file.split('/')[-1])
        if feature in LEVEL_ORDER:
            level = LEVEL_ORDER[feature]
            if level in valid_levels:
                folder_0_levels.append(level)

    for file in folder_1_files:
        feature = extract_feature_from_filename(file.split('/')[-1])
        if feature in LEVEL_ORDER:
            level = LEVEL_ORDER[feature]
            if level in valid_levels:
                folder_1_levels.append(level)

    # Sort files by valid_levels order to align indices
    folder_0_sorted: List[str] = []
    folder_1_sorted: List[str] = []

    for lvl in valid_levels:
        for i, l in enumerate(folder_0_levels):
            if l == lvl:
                folder_0_sorted.append(folder_0_files[i])
        for i, l in enumerate(folder_1_levels):
            if l == lvl:
                folder_1_sorted.append(folder_1_files[i])

    all_files = folder_0_sorted + folder_1_sorted

    # Call the specific sampling strategy
    v0_props, v1_props = sampling_strategy(
        folder_0_files=folder_0_sorted,
        folder_1_files=folder_1_sorted,
        valid_levels=valid_levels,
        **kwargs
    )

    return all_files, v0_props, v1_props


# ---------------------- Sampling Strategy Implementations ----------------------

def _init_vectors(total_len: int) -> Tuple[List[float], List[float]]:
    """Initialize zero-filled vectors."""
    return [0.0] * total_len, [0.0] * total_len


def setting1_basic_infringement(
    folder_0_files: List[str],
    folder_1_files: List[str],
    valid_levels: List[str],
    K: int,
    **kwargs
) -> Tuple[List[float], List[float]]:
    """Setting 1: Basic infringement detection.

    Member is mutated at level K, nonmember stays original.
    V0 = S0 (tag0 level=0)
    V1 = S_{1<=K} (tag1 level <= K, uniformly distributed)
    """
    v0, v1 = _init_vectors(len(folder_0_files) + len(folder_1_files))

    # V0: folder0 with level=0
    for i, f in enumerate(folder_0_files):
        if LEVEL_ORDER[extract_feature_from_filename(f)] == "0":
            v0[i] = 1.0
            break

    # V1: folder1 with level <= K
    for i, f in enumerate(folder_1_files):
        lvl = LEVEL_ORDER[extract_feature_from_filename(f)]
        if valid_levels.index(lvl) <= K:
            v1[i + len(folder_0_files)] = 1.0 / (K + 1)

    return v0, v1


def setting2_mixed_mutation(
    folder_0_files: List[str],
    folder_1_files: List[str],
    valid_levels: List[str],
    K: int,
    **kwargs
) -> Tuple[List[float], List[float]]:
    """Setting 2: Mixed mutation scenario.

    Member is mutated at levels <= K, nonmember includes both original and mutations > K.
    V1: 100% * tag1 level in [0, K] (uniform)
    V0: 50% * tag0 level in [0, K] (uniform) + 50% * tag1 level>K (uniform)
    """
    total_len = len(folder_0_files) + len(folder_1_files)
    v0, v1 = _init_vectors(total_len)

    # V1
    indices_v1: List[int] = []
    for idx, f in enumerate(folder_1_files):
        lvl = LEVEL_ORDER[extract_feature_from_filename(f)]
        if valid_levels.index(lvl) <= K:
            indices_v1.append(idx + len(folder_0_files))
    if indices_v1:
        w_each = 1.0 / len(indices_v1)
        for i in indices_v1:
            v1[i] = w_each

    # V0 tag0 part (50%)
    indices_v0_tag0: List[int] = [
        i for i, f in enumerate(folder_0_files)
        if valid_levels.index(LEVEL_ORDER[extract_feature_from_filename(f)]) <= K
    ]
    if indices_v0_tag0:
        w_tag0 = 0.50 / len(indices_v0_tag0)
        for i in indices_v0_tag0:
            v0[i] = w_tag0

    # V0 tag1 part (50% >K)
    indices_v0_tag1_high: List[int] = []
    for idx, f in enumerate(folder_1_files):
        lvl = LEVEL_ORDER[extract_feature_from_filename(f)]
        if valid_levels.index(lvl) > K:
            indices_v0_tag1_high.append(idx + len(folder_0_files))
    if indices_v0_tag1_high:
        w_tag1 = 0.50 / len(indices_v0_tag1_high)
        for i in indices_v0_tag1_high:
            v0[i] = w_tag1

    return v0, v1


def setting3_per_level_sync(
    folder_0_files: List[str],
    folder_1_files: List[str],
    valid_levels: List[str],
    i: int,
    **kwargs
) -> Tuple[List[float], List[float]]:
    """Setting 3: Per-level synchronization.

    Member and nonmember both experience mutation at the same level K.
    V1 = S_{1i} (tag1 at specific level i)
    V0 = S_{0i} (tag0 at same level i)
    """
    v0, v1 = _init_vectors(len(folder_0_files) + len(folder_1_files))
    target_level = valid_levels[i]
    target_feature = LEVEL_TO_FEATURE[target_level]

    for idx, f in enumerate(folder_0_files):
        if extract_feature_from_filename(f) == target_feature:
            v0[idx] = 1.0
            break

    for idx, f in enumerate(folder_1_files):
        if extract_feature_from_filename(f) == target_feature:
            v1[idx + len(folder_0_files)] = 1.0
            break

    return v0, v1


# ---------------------- Strategy Registry ----------------------

SAMPLING_STRATEGIES: Dict[str, Callable] = {
    "setting1": setting1_basic_infringement,
    "setting2": setting2_mixed_mutation,
    "setting3": setting3_per_level_sync,
}
