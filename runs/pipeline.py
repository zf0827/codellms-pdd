#!/usr/bin/env python3
"""Complete experiment pipeline entry point.

This script runs all three stages in sequence:
1. baseset_maker: Create base dataset
2. dataset_maker: Create test dataset
3. eval_maker: Generate evaluation results

Usage:
    python runs/pipeline.py --exp_name exp_len100 --size 100 --lb 100 --rb 200 --seed 42
"""

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Add parent directory to path for imports
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from runs.baseset_maker import create_baseset
from runs.dataset_maker import create_dataset
from runs.eval_maker import run_evaluation

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""
    exp_name: str
    size: int  # samples per level for baseset (deprecated, use baseset_size)
    lb: int
    rb: int
    seed: int = 42
    attempt_id: int = 1
    sample_per_label: int = 1000
    baseset_size: Optional[int] = None  # if None, auto-calculate from sample_per_label

    def get_baseset_size(self) -> int:
        """Get the actual baseset size to use.

        If baseset_size is explicitly set, use it.
        Otherwise, auto-calculate based on sample_per_label with a multiplier
        to ensure enough samples for all sampling strategies.
        """
        if self.baseset_size is not None:
            return self.baseset_size
        # Auto-calculate: use max of size and sample_per_label * 2
        # The multiplier ensures enough samples for strategies that sample
        # from multiple levels (like setting2_mixed_mutation)
        return max(self.size, self.sample_per_label * 2)


def run_pipeline(
    config: ExperimentConfig,
    skip_baseset: bool = False,
    skip_dataset: bool = False,
    skip_eval: bool = False,
    force_baseset: bool = False,
    skip_existing_dataset: bool = True,
    skip_existing_eval: bool = True,
) -> bool:
    """Run the complete experiment pipeline.

    Args:
        config: Experiment configuration
        skip_baseset: Skip baseset creation
        skip_dataset: Skip dataset creation
        skip_eval: Skip evaluation
        force_baseset: Force overwrite existing baseset
        skip_existing_dataset: Skip existing dataset files
        skip_existing_eval: Skip existing evaluation results

    Returns:
        True if all stages completed successfully
    """
    logger.info(f"Starting pipeline for experiment: {config.exp_name}")

    # Stage 1: Create baseset
    if not skip_baseset:
        logger.info("=" * 50)
        logger.info("Stage 1: Creating base dataset (baseset)")
        logger.info("=" * 50)
        try:
            baseset_size = config.get_baseset_size()
            logger.info(f"Using baseset_size={baseset_size} (sample_per_label={config.sample_per_label})")
            create_baseset(
                exp_name=config.exp_name,
                size=baseset_size,
                lb=config.lb,
                rb=config.rb,
                seed=config.seed,
                force=force_baseset,
            )
        except Exception as e:
            logger.error(f"Stage 1 failed: {e}")
            return False
    else:
        logger.info("Skipping Stage 1 (baseset creation)")

    # Stage 2: Create dataset
    if not skip_dataset:
        logger.info("=" * 50)
        logger.info("Stage 2: Creating dataset")
        logger.info("=" * 50)
        try:
            create_dataset(
                exp_name=config.exp_name,
                attempt_id=config.attempt_id,
                sample_per_label=config.sample_per_label,
                skip_existing=skip_existing_dataset,
            )
        except Exception as e:
            logger.error(f"Stage 2 failed: {e}")
            return False
    else:
        logger.info("Skipping Stage 2 (dataset creation)")

    # Stage 3: Run evaluation
    if not skip_eval:
        logger.info("=" * 50)
        logger.info("Stage 3: Running evaluation")
        logger.info("=" * 50)
        try:
            run_evaluation(
                exp_name=config.exp_name,
                attempt_id=config.attempt_id,
            )
        except Exception as e:
            logger.error(f"Stage 3 failed: {e}")
            return False
    else:
        logger.info("Skipping Stage 3 (evaluation)")

    logger.info(f"Pipeline completed successfully for {config.exp_name}")
    return True


def quick_experiment(
    exp_name: str,
    size: int = 100,
    lb: int = 100,
    rb: int = 200,
    seed: int = 42,
    attempt_id: int = 1,
    sample_per_label: int = 1000,
    baseset_size: Optional[int] = None,
) -> bool:
    """Quickly run a complete experiment.

    This is a convenience function for running a complete experiment
    with default settings.

    Args:
        exp_name: Experiment name
        size: Samples per level (deprecated, used as fallback for baseset_size)
        lb: Input length lower bound
        rb: Input length upper bound
        seed: Random seed
        attempt_id: Attempt identifier
        sample_per_label: Samples per label
        baseset_size: Baseset size per level (auto-calculated if None)

    Returns:
        True if successful
    """
    config = ExperimentConfig(
        exp_name=exp_name,
        size=size,
        lb=lb,
        rb=rb,
        seed=seed,
        attempt_id=attempt_id,
        sample_per_label=sample_per_label,
        baseset_size=baseset_size,
    )
    return run_pipeline(config)


def main():
    parser = argparse.ArgumentParser(description="Run complete experiment pipeline")

    # Experiment parameters
    parser.add_argument("--exp_name", required=True, help="Experiment name")
    parser.add_argument("--size", type=int, required=True, help="Samples per level")
    parser.add_argument("--lb", type=int, required=True, help="Input length lower bound")
    parser.add_argument("--rb", type=int, required=True, help="Input length upper bound")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--attempt_id", type=int, default=1, help="Attempt identifier")
    parser.add_argument("--sample_per_label", type=int, default=1000, help="Samples per label")
    parser.add_argument("--baseset_size", type=int, default=None, help="Baseset size per level (auto-calculated if not set)")

    # Skip options
    parser.add_argument("--skip_baseset", action="store_true", help="Skip baseset creation")
    parser.add_argument("--skip_dataset", action="store_true", help="Skip dataset creation")
    parser.add_argument("--skip_eval", action="store_true", help="Skip evaluation")

    # Force options
    parser.add_argument("--force_baseset", action="store_true", help="Force overwrite baseset")
    parser.add_argument("--no_skip_existing", action="store_false", dest="skip_existing", help="Don't skip existing files")

    args = parser.parse_args()

    config = ExperimentConfig(
        exp_name=args.exp_name,
        size=args.size,
        lb=args.lb,
        rb=args.rb,
        seed=args.seed,
        attempt_id=args.attempt_id,
        sample_per_label=args.sample_per_label,
        baseset_size=args.baseset_size,
    )

    success = run_pipeline(
        config=config,
        skip_baseset=args.skip_baseset,
        skip_dataset=args.skip_dataset,
        skip_eval=args.skip_eval,
        force_baseset=args.force_baseset,
        skip_existing_dataset=args.skip_existing,
        skip_existing_eval=args.skip_existing,
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
