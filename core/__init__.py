"""Core modules for MIA evaluation pipeline.

This package contains:
- data_accessor: Data access layer for reading precomputed data
- sampling: Sampling strategies for dataset creation
- calc: Metric calculation (PPL, Min-K, ReCall, etc.)
- eval: Evaluation metrics (AUC, ROC, TPR@5%FPR)
"""

from .data_accessor import DataAccessor
from .calc import calculate_all_scores
from .eval import fig_fpr_tpr, sweep

__all__ = [
    "DataAccessor",
    "calculate_all_scores",
    "fig_fpr_tpr",
    "sweep",
]
