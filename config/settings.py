"""Centralized configuration management.

All paths, model lists, and level mappings are defined here.
Paths are relative to PROJECT root, allowing flexible deployment.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set
import logging

logger = logging.getLogger(__name__)


# Required subdirectories for a complete model
REQUIRED_SUBDIRS = ["memall", "memall_nb", "memall_rec", "nmeall", "nmeall_nb", "nmeall_rec"]
REQUIRED_FILE_COUNT = 9  # Each subdir should have 9 jsonl_ files


@dataclass
class Settings:
    """Global configuration settings.

    All paths are computed relative to PROJECT_ROOT, which defaults to the
    directory containing this config file. You can override paths by setting
    environment variables or by modifying these values after instantiation.

    Environment Variables:
        PROJECT_ROOT: Override the project root directory
        SOURCE_BASE: Override the source data directory
        HF_MODELS_ROOT: Override the HuggingFace models directory
        LLM_API_KEY: Override the LLM API key
        LLM_API_URL: Override the LLM API endpoint URL
        LLM_MODEL: Override the LLM model name
        LLM_TIMEOUT: Override the LLM API timeout in seconds
    """

    # Path configuration - defaults to the directory containing this file
    PROJECT_ROOT: Path = field(default_factory=lambda: Path(__file__).parent.parent)

    # LLM Configuration
    LLM_API_KEY: str = field(init=False)
    LLM_API_URL: str = field(init=False)
    LLM_MODEL: str = field(init=False)
    LLM_TIMEOUT: int = field(init=False)

    # Derived paths (computed in __post_init__)
    SOURCE_BASE: Path = field(init=False)       # source dataset directory
    BASESET_DIR: Path = field(init=False)       # baseset index directory
    DATASET_DIR: Path = field(init=False)       # dataset directory
    RESULT_DIR: Path = field(init=False)        # evaluation result directory

    # Demutation related paths
    SOURCE_DEMUT_DIR: Path = field(init=False)  # demutation source data directory
    DEMUT_DIR: Path = field(init=False)         # demutation result directory
    DEMUT_REC_DIR: Path = field(init=False)     # ReCall related directory

    # Pre-computed model paths
    HF_MODELS_ROOT: Path = field(init=False)    # HuggingFace models root directory
    DEMUT_LOG_DIR: Path = field(init=False)     # log directory

    def __post_init__(self):
        """Initialize derived paths based on PROJECT_ROOT."""
        # Allow environment variable override for PROJECT_ROOT
        env_root = os.environ.get("PROJECT_ROOT")
        if env_root:
            self.PROJECT_ROOT = Path(env_root)

        # Core directories
        self.SOURCE_BASE = self.PROJECT_ROOT / "source"
        self.BASESET_DIR = self.PROJECT_ROOT / "baseset"
        self.DATASET_DIR = self.PROJECT_ROOT / "dataset"
        self.RESULT_DIR = self.PROJECT_ROOT / "result"

        # Demutation related paths
        self.SOURCE_DEMUT_DIR = self.PROJECT_ROOT / "source" / "dataset_demut"
        self.DEMUT_DIR = self.PROJECT_ROOT / "demut"
        self.DEMUT_REC_DIR = self.PROJECT_ROOT / "demut_rec"

        # Logging directory
        self.DEMUT_LOG_DIR = self.PROJECT_ROOT / "logs"

        # HuggingFace models root - allow environment variable override
        env_hf_root = os.environ.get("HF_MODELS_ROOT")
        if env_hf_root:
            self.HF_MODELS_ROOT = Path(env_hf_root)
        else:
            self.HF_MODELS_ROOT = self.PROJECT_ROOT / "hfmodels"

        # LLM Configuration - allow environment variable override
        self.LLM_API_KEY = os.environ.get("LLM_API_KEY")
        self.LLM_API_URL = os.environ.get(
            "LLM_API_URL"
        )
        self.LLM_MODEL = os.environ.get(
            "LLM_MODEL",
            "qwen3-coder-30b-a3b-instruct"
        )
        self.LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "120"))

        # Dataset mode: "mut" (default) or "demut"
        # Can be overridden by USE_DEMUT environment variable
        self._use_demut = os.environ.get("USE_DEMUT", "").lower() in ("true", "1", "yes", "on")

    # Model prefix -> directory name mapping
    MODEL_DIRS: Dict[str, str] = field(default_factory=lambda: {
        "deepseekcoder_1_3b": "deepseekcoder-1-3b",
        "starcoder2_3b": "starcoder2-3b",
        "starcoder2_7b": "starcoder2-7b",
        "deepseekcoder_1.3b": "deepseek-coder-1.3b",
        "deepseekcoder_6.7b": "deepseek-coder-6.7b",
        "santacoder_1.1b": "santacoder-1.1b",
        "codellama_7b": "codellama-7b",
        "codellama_13b": "codellama-13b",
        "deepseekcoder_33b": "deepseek-coder-33b",
    })

    # Level mapping: feature name -> level code
    LEVEL_ORDER: Dict[str, str] = field(default_factory=lambda: {
        "original": "0",
        "level1": "1",
        "level2_1": "2a",
        "level2_2": "2b",
        "level2_3": "2c",
        "level3_sim0.9": "3a",
        "level3_sim0.7": "3b",
        "level3_sim0.5": "3c",
        "level3_0.8RE": "3d",
    })

    # Reverse mapping: level code -> feature name
    @property
    def LEVEL_TO_FEATURE(self) -> Dict[str, str]:
        return {v: k for k, v in self.LEVEL_ORDER.items()}

    # Feature list (for baseset_maker)
    FEATURES: List[str] = field(default_factory=lambda: [
        "original",
        "level1",
        "level2_1",
        "level2_2",
        "level2_3",
        "level3_sim0.5",
        "level3_sim0.7",
        "level3_sim0.9",
        "level3_0.8RE",
    ])

    # Variant types
    VARIANTS: List[str] = field(default_factory=lambda: ["origin", "nb", "rec"])

    def get_valid_level_sequence(self, type2: str) -> List[str]:
        """Get valid level sequence based on type2 parameter."""
        if type2 == "2a":
            return ["0", "1", "2a", "3a", "3b", "3c", "3d"]
        if type2 == "2b":
            return ["0", "1", "2b", "3a", "3b", "3c", "3d"]
        if type2 == "2c":
            return ["0", "1", "2c", "3a", "3b", "3c", "3d"]
        raise ValueError(f"Unsupported type2 value: {type2}")

    def _check_model_complete(self, model_dir: str) -> bool:
        """Check if a model directory has complete data.

        A complete model has:
        - All 6 required subdirectories (memall, memall_nb, memall_rec, nmeall, nmeall_nb, nmeall_rec)
        - Each subdirectory has exactly 9 jsonl_ files

        Args:
            model_dir: Model directory name (e.g., "starcoder2-7b")

        Returns:
            True if the model has complete data
        """
        model_path = self.SOURCE_BASE / model_dir

        if not model_path.exists():
            return False

        for subdir in REQUIRED_SUBDIRS:
            subdir_path = model_path / subdir

            # Check subdirectory exists
            if not subdir_path.exists() or not subdir_path.is_dir():
                logger.debug(f"Missing subdirectory: {subdir_path}")
                return False

            # Count jsonl_ files
            jsonl_files = list(subdir_path.glob("*.jsonl_"))
            if len(jsonl_files) != REQUIRED_FILE_COUNT:
                logger.debug(f"Wrong file count in {subdir_path}: {len(jsonl_files)} != {REQUIRED_FILE_COUNT}")
                return False

        return True

    def get_available_models(self) -> Dict[str, str]:
        """Get models with complete data.

        Returns:
            Dictionary mapping model prefix to directory name for available models
        """
        available = {}
        for model_key, model_dir in self.MODEL_DIRS.items():
            if self._check_model_complete(model_dir):
                available[model_key] = model_dir
                logger.debug(f"Model {model_key} ({model_dir}) is available")
            else:
                logger.info(f"Model {model_key} ({model_dir}) is NOT available (incomplete data)")
        return available

    def get_available_model_keys(self) -> List[str]:
        """Get list of model keys with complete data."""
        return list(self.get_available_models().keys())

    # ========================================
    # Convenience methods for common paths
    # ========================================

    @property
    def active_source_dir(self) -> Path:
        """Get the active source directory based on USE_DEMUT setting.

        Returns:
            Path to the active dataset source directory (dataset or dataset_demut)
        """
        if self._use_demut:
            return self.SOURCE_DEMUT_DIR
        return self.SOURCE_BASE

    def get_source_dataset_path(self) -> Path:
        """Get the source dataset directory path.

        Returns the path to the dataset directory, considering USE_DEMUT flag.
        When USE_DEMUT is enabled, returns SOURCE_DEMUT_DIR directly.
        Otherwise, returns SOURCE_BASE / "dataset".

        Returns:
            Path to the dataset directory
        """
        if self._use_demut:
            return self.SOURCE_DEMUT_DIR
        return self.SOURCE_BASE / "dataset"

    def get_source_demut_path(self) -> Path:
        """Get the source demutated dataset directory path."""
        return self.SOURCE_DEMUT_DIR

    def get_prefix_path(self, prefix_name: str = "prefix_ID.txt") -> Path:
        """Get the path to a prefix file.

        The prefix file is always read from the original dataset directory,
        regardless of the USE_DEMUT setting.

        Args:
            prefix_name: Name of the prefix file (default: prefix_ID.txt)

        Returns:
            Path to the prefix file
        """
        return self.SOURCE_BASE / "dataset" / prefix_name

    def get_model_source_path(self, model_dir: str) -> Path:
        """Get the source directory for a specific model.

        Args:
            model_dir: Model directory name (e.g., "starcoder2-7b")

        Returns:
            Path to the model's source directory
        """
        return self.SOURCE_BASE / model_dir

    def get_hf_model_path(self, model_name: str) -> Path:
        """Get the path to a HuggingFace model.

        Args:
            model_name: Model name or identifier

        Returns:
            Path to the HuggingFace model
        """
        return self.HF_MODELS_ROOT / f"models--{model_name.replace('/', '--')}"

    # ========================================
    # LLM Configuration methods
    # ========================================

    def get_llm_api_key(self) -> str:
        """Get the LLM API key.

        Returns:
            LLM API key string

        Raises:
            ValueError: If no API key is configured
        """
        if not self.LLM_API_KEY:
            raise ValueError(
                "LLM API key not configured. Please set the LLM_API_KEY "
                "environment variable."
            )
        return self.LLM_API_KEY

    def get_llm_api_url(self) -> str:
        """Get the LLM API URL.

        Returns:
            LLM API URL string
        """
        return self.LLM_API_URL

    def get_llm_model(self) -> str:
        """Get the LLM model name.

        Returns:
            LLM model name string
        """
        return self.LLM_MODEL

    def get_llm_timeout(self) -> int:
        """Get the LLM API timeout in seconds.

        Returns:
            Timeout in seconds
        """
        return self.LLM_TIMEOUT

    def get_llm_config(self) -> dict:
        """Get all LLM configuration as a dictionary.

        Returns:
            Dictionary with keys: api_key, api_url, model, timeout
        """
        return {
            "api_key": self.get_llm_api_key(),
            "api_url": self.get_llm_api_url(),
            "model": self.get_llm_model(),
            "timeout": self.get_llm_timeout(),
        }


# Global singleton
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get the global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Reset the global settings instance (useful for testing)."""
    global _settings
    _settings = None
