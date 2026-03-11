"""Data access layer for reading precomputed data from source directory.

This module provides a unified interface to access precomputed data files,
with built-in caching for performance optimization.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import sys

# Add parent directory to path for config import
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import get_settings

logger = logging.getLogger(__name__)


class DataAccessor:
    """Data access layer for reading precomputed data.

    This class provides methods to fetch sample data from the source directory
    based on (tag, level_code, index, variant) coordinates.

    Attributes:
        source_base: Root directory for source data
        _file_cache: Cache for loaded files to avoid repeated I/O
    """

    def __init__(self, source_base: Optional[Path] = None, use_cache: bool = True):
        """Initialize the DataAccessor.

        Args:
            source_base: Root directory for source data. Defaults to settings.active_source_dir.
            use_cache: Whether to use file caching for performance.
        """
        settings = get_settings()
        self.source_base = Path(source_base) if source_base else settings.active_source_dir
        assert self.source_base.exists(), f"source_base does not exist: {self.source_base}"

        self.use_cache = use_cache
        self._file_cache: Dict[Path, Dict[int, Dict[str, Any]]] = {}

        # Load mappings from settings
        self.model_dirs = settings.MODEL_DIRS
        self.level_to_feature = settings.LEVEL_TO_FEATURE
        self.features = settings.FEATURES

    def _resolve_file_path(self, tag: int, level_code: str, variant: str, model_key: str) -> Path:
        """Resolve the file path for a given (tag, level_code, variant, model_key) combination.

        Directory structure:
        - origin: source/<model>/<memall|nmeall>/<prefix>_<feature>.jsonl_
        - nb:     source/<model>/<memall|nmeall>_nb/<prefix>_<feature>.jsonl_
        - rec:    source/<model>/<memall|nmeall>_rec/<prefix>_<feature>.jsonl_
        - norm:   source/<model>/<memall|nmeall>_norm/<prefix>_<feature>.jsonl_

        Args:
            tag: 0=nonmember, 1=member
            level_code: Level code like "0", "1", "2a", etc.
            variant: "origin", "nb", "rec", or "norm"
            model_key: Model prefix like "starcoder2_7b"

        Returns:
            Path to the data file

        Raises:
            ValueError: If variant is unknown
            FileNotFoundError: If the file cannot be found
        """
        if variant not in ["origin", "nb", "rec", "norm"]:
            raise ValueError(f"Unknown variant: {variant}")

        if model_key not in self.model_dirs:
            raise ValueError(f"Unknown model key: {model_key}")

        # Determine base directory name and file prefix
        base_name = "memall" if tag == 1 else "nmeall"
        prefix = "mem" if tag == 1 else "nme"
        model_dir = self.model_dirs[model_key]
        feature = self.level_to_feature[level_code]

        # Special case: original files don't have prefix
        if feature == "original":
            filename = "original.jsonl_"
        else:
            filename = f"{prefix}_{feature}.jsonl_"

        # Build path based on variant
        if variant == "origin":
            rel_path = f"{model_dir}/{base_name}/{filename}"
            dir_suffix = ""
        elif variant == "nb":
            rel_path = f"{model_dir}/{base_name}_nb/{filename}"
            dir_suffix = "_nb"
        elif variant == "rec":
            rel_path = f"{model_dir}/{base_name}_rec/{filename}"
            dir_suffix = "_rec"
        else:  # norm
            rel_path = f"{model_dir}/{base_name}_norm/{filename}"
            dir_suffix = "_norm"

        dir_path = self.source_base / f"{model_dir}/{base_name}{dir_suffix}"

        # Verify file exists
        full_path = self.source_base / rel_path
        if not full_path.exists():
            # Try to find the file by listing directory
            if dir_path.exists():
                for fname in os.listdir(dir_path):
                    if feature in fname and fname.endswith(".jsonl_"):
                        return dir_path / fname
            raise FileNotFoundError(f"File not found: {full_path}")

        return full_path

    def _load_file_to_cache(self, fpath: Path) -> None:
        """Load a file into cache.

        Args:
            fpath: Path to the file to load
        """
        mapping: Dict[int, Dict[str, Any]] = {}
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    idx = obj.get("index")
                    if idx is not None:
                        mapping[int(idx)] = obj
                except (json.JSONDecodeError, KeyError):
                    continue
        self._file_cache[fpath] = mapping

    def fetch(
        self,
        tag: int,
        level_code: str,
        idx: int,
        variant: str = "origin",
        model_key: str = "starcoder2_7b",
    ) -> Dict[str, Any]:
        """Fetch a single sample from the source data.

        Args:
            tag: 0=nonmember, 1=member
            level_code: Level code like "0", "1", "2a", etc.
            idx: Sample index
            variant: "origin", "nb", "rec", or "norm"
            model_key: Model prefix like "starcoder2_7b"

        Returns:
            Sample data dictionary containing:
            - input: The text content
            - label: Member/non-member label
            - index: Sample index
            - tokens: List of {token, logprob} dictionaries

        Raises:
            KeyError: If the sample is not found in the file
        """
        fpath = self._resolve_file_path(tag, level_code, variant, model_key)

        if self.use_cache:
            if fpath not in self._file_cache:
                self._load_file_to_cache(fpath)
            sample = self._file_cache[fpath].get(int(idx))
        else:
            sample = None
            with open(fpath, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        if obj.get("index") == idx:
                            sample = obj
                            break
                    except json.JSONDecodeError:
                        continue

        if sample is None:
            raise KeyError(f"Sample not found: index={idx} in {fpath}")

        return sample

    def get_model_keys(self) -> List[str]:
        """Get list of available model keys."""
        return list(self.model_dirs.keys())

    def clear_cache(self) -> None:
        """Clear the file cache."""
        self._file_cache.clear()


def extract_logprobs(sample: Dict[str, Any]) -> List[float]:
    """Extract logprob values from a sample's tokens field.

    Args:
        sample: Sample dictionary containing a 'tokens' field

    Returns:
        List of logprob float values
    """
    log_probs: List[float] = []
    tokens = sample.get("tokens", [])
    if not isinstance(tokens, list):
        return log_probs
    for item in tokens:
        if isinstance(item, dict) and "logprob" in item:
            try:
                log_probs.append(float(item["logprob"]))
            except (TypeError, ValueError):
                continue
    return log_probs
