"""Metric calculation module for MIA scores.

This module implements various Membership Inference Attack metrics including:
- PPL (Perplexity)
- PPL/zlib
- Min-K% Prob
- Min-K%++ (normalized)
- Ref (Reference-based)
- Neighbor
- ReCall

Note: ReCall now computes from rec_logprobs (tokens) instead of rec_new_Loss field.
"""

import numpy as np
import zlib
import logging
import traceback
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def calculate_ppl(all_log_probs: List[float]) -> tuple[float, Optional[float]]:
    """Calculate perplexity from log probabilities.

    Args:
        all_log_probs: List of log probability values

    Returns:
        Tuple of (PPL value, average log probability)
    """
    if not all_log_probs:
        return float('nan'), None

    try:
        avg_log_prob = np.mean(all_log_probs)
        if avg_log_prob is not None and not np.isnan(avg_log_prob):
            ppl = np.exp(-avg_log_prob).item()
            return ppl, avg_log_prob
        else:
            return float('nan'), avg_log_prob
    except Exception as e:
        logger.error(f"Error calculating PPL: {e}")
        traceback.print_exc()
        return float('nan'), None


def calculate_zlib_entropy(text: str) -> int:
    """Calculate zlib entropy of text."""
    if isinstance(text, (str, bytes)):
        try:
            return len(zlib.compress(bytes(str(text), 'utf-8')))
        except Exception as e:
            logger.error(f"Error calculating zlib entropy: {e}")
            return 0
    return 0


def calculate_ppl_zlib(text: str, avg_log_prob: Optional[float], ppl_val: float) -> float:
    """Calculate PPL/zlib ratio."""
    zlib_entropy = calculate_zlib_entropy(text)
    if zlib_entropy == 0:
        return float('nan')

    ppl_zlib_score = float('nan')
    if not np.isnan(ppl_val):
        try:
            if avg_log_prob is not None and not np.isnan(avg_log_prob):
                ppl_zlib_score = (-avg_log_prob) / zlib_entropy
            elif not np.isnan(ppl_val) and ppl_val > 0:
                ppl_zlib_score = np.log(ppl_val) / zlib_entropy
        except Exception as e:
            logger.error(f"Error calculating PPL/zlib: {e}")
            traceback.print_exc()
    return ppl_zlib_score


def calculate_mink_scores(all_prob: List[float]) -> Dict[str, float]:
    """Calculate Min-K% Prob scores.

    Args:
        all_prob: List of probability values

    Returns:
        Dictionary mapping 'Min_X%' to scores
    """
    mink_scores = {}
    ratios = [0.05, 0.1, 0.2, 0.3, 0.4]

    if not all_prob:
        for ratio in ratios:
            mink_scores[f"Min_{int(ratio*100)}%"] = float('nan')
        return mink_scores

    try:
        for ratio in ratios:
            k_length = int(len(all_prob) * ratio)
            sorted_probs = np.sort(all_prob)
            topk_prob = sorted_probs[:k_length]

            if k_length == 0:
                mink_scores[f"Min_{int(ratio*100)}%"] = float('nan')
            else:
                mink_scores[f"Min_{int(ratio*100)}%"] = -np.mean(topk_prob).item()

        # Fill in NaN values with next valid value
        reverse_ratios = sorted(ratios, reverse=True)
        for i in range(len(reverse_ratios)):
            curr_key = f"Min_{int(reverse_ratios[i]*100)}%"
            if curr_key in mink_scores and np.isnan(mink_scores[curr_key]):
                for j in range(i - 1, -1, -1):
                    prev_key = f"Min_{int(reverse_ratios[j]*100)}%"
                    if prev_key in mink_scores and not np.isnan(mink_scores[prev_key]):
                        mink_scores[curr_key] = mink_scores[prev_key]
                        break
    except Exception as e:
        logger.error(f"Error calculating Min-K Prob: {e}")
        traceback.print_exc()
        for ratio in ratios:
            mink_scores[f"Min_{int(ratio*100)}%"] = float('nan')

    return mink_scores


def _get_loss_from_logprobs(lp_list: List[float]) -> float:
    """Calculate loss from log probability list.

    Loss = -avg(logprobs)
    """
    if not lp_list:
        return float('nan')
    try:
        return -float(np.mean(lp_list))
    except Exception:
        return float('nan')


def _calculate_min_k_plus_scores(
    norm_lp_list: List[float],
    ratios: Optional[List[float]] = None
) -> Dict[str, float]:
    """Calculate Min-K%++ scores from pre-normalized logprobs.

    The input should be pre-normalized logprobs (from memall_norm/nmeall_norm).
    This function takes the smallest K% of normalized values and averages them.

    Args:
        norm_lp_list: List of pre-normalized log probability values
        ratios: List of ratio values (default: [0.05, 0.1, 0.2, 0.3, 0.4])

    Returns:
        Dictionary mapping 'Min_X%++' to scores
    """
    result: Dict[str, float] = {}
    if ratios is None:
        ratios = [0.05, 0.1, 0.2, 0.3, 0.4]

    if not norm_lp_list:
        for r in ratios:
            result[f"Min_{int(r*100)}%++"] = float('nan')
        return result

    try:
        norm_arr = np.array(norm_lp_list, dtype=float)
        sorted_norm = np.sort(norm_arr)  # Ascending order
        n = len(sorted_norm)

        for r in ratios:
            k = max(int(n * r), 1)  # At least 1
            avg_val = float(np.mean(sorted_norm[:k]))
            result[f"Min_{int(r*100)}%++"] = -avg_val
    except Exception as e:
        logger.error(f"Error calculating Min_K%++: {e}")
        traceback.print_exc()
        for r in ratios:
            result[f"Min_{int(r*100)}%++"] = float('nan')

    return result


def calculate_all_scores(sample: Dict) -> Dict[str, float]:
    """Calculate all MIA scores for a sample.

    Expected sample fields:
        text: The input text
        <model>_logprobs: Log probabilities from origin variant
        <model>_nb_logprobs: Log probabilities from nb variant
        <model>_rec_logprobs: Log probabilities from rec variant (NEW: tokens, not Loss)

    For each model, calculates:
        - ppl, ppl/zlib
        - Min_K%, Min_K%++
        - Neighbor (origin loss - nb loss)
        - ReCall (-rec_loss / origin_loss)
        - Ref (cross-model comparison)

    Args:
        sample: Sample dictionary containing text and model logprobs

    Returns:
        Dictionary of all calculated scores
    """
    text: str = sample.get("text", "") or ""

    # Extract model keys from sample
    # Only extract from origin logprobs (exclude nb, rec, norm variants)
    model_keys: List[str] = []
    for k in sample.keys():
        if k.endswith("_logprobs") and "nb" not in k and "rec" not in k and "norm" not in k:
            model_keys.append(k[:-len("_logprobs")])
    model_keys = sorted(set(model_keys))

    if not model_keys:
        logger.error("No *_logprobs fields found in sample!")
        return {}

    scores: Dict[str, float] = {}
    zlib_entropy_val = calculate_zlib_entropy(text)
    scores["zlib_entropy"] = zlib_entropy_val

    # Store losses for Ref calculation
    model_loss_map: Dict[str, float] = {}

    for m in model_keys:
        lp = sample.get(f"{m}_logprobs", [])
        nb_lp = sample.get(f"{m}_nb_logprobs", [])
        rec_lp = sample.get(f"{m}_rec_logprobs", [])  # NEW: logprobs, not Loss

        # PPL & avg logprob
        ppl_val, avg_lp_val = calculate_ppl(lp)
        scores[f"{m}_ppl"] = ppl_val

        # PPL/zlib
        if zlib_entropy_val == 0:
            scores[f"{m}_ppl/zlib"] = float('nan')
        else:
            scores[f"{m}_ppl/zlib"] = calculate_ppl_zlib(text, avg_lp_val, ppl_val)

        # Min-K and Min-K++
        mink_scores = calculate_mink_scores(lp)
        scores.update({f"{m}_{k}": v for k, v in mink_scores.items()})

        # Min-K%++ uses pre-normalized logprobs (from memall_norm/nmeall_norm)
        norm_lp = sample.get(f"{m}_norm_logprobs", [])
        minkpp_scores = _calculate_min_k_plus_scores(norm_lp)
        scores.update({f"{m}_{k}": v for k, v in minkpp_scores.items()})

        # Neighbor
        loss_orig = _get_loss_from_logprobs(lp)
        loss_nb = _get_loss_from_logprobs(nb_lp)
        scores[f"{m}_Neighbor"] = (
            loss_orig - loss_nb
            if not np.isnan(loss_orig) and not np.isnan(loss_nb) else float('nan')
        )

        # ReCall - compute from rec_logprobs
        loss_rec = _get_loss_from_logprobs(rec_lp)
        scores[f"{m}_ReCall"] = (
            -loss_rec / loss_orig
            if not np.isnan(loss_rec) and not np.isnan(loss_orig) and not np.isclose(loss_orig, 0)
            else float('nan')
        )

        # Store loss for Ref calculation
        model_loss_map[m] = loss_orig

        # Debug info
        scores[f"{m}_loss"] = loss_orig
        scores[f"{m}_nb_loss"] = loss_nb
        scores[f"{m}_rec_loss"] = loss_rec

    # Ref metrics (cross-model comparisons)
    if "starcoder2_7b" in model_loss_map and "starcoder2_3b" in model_loss_map:
        big_loss = model_loss_map["starcoder2_7b"]
        small_loss = model_loss_map["starcoder2_3b"]
        scores["starcoder2_7b_Ref"] = (
            big_loss - small_loss
            if not np.isnan(big_loss) and not np.isnan(small_loss) else float('nan')
        )

    if "deepseekcoder_6.7b" in model_loss_map and "deepseekcoder_1.3b" in model_loss_map:
        big_loss = model_loss_map["deepseekcoder_6.7b"]
        small_loss = model_loss_map["deepseekcoder_1.3b"]
        scores["deepseekcoder_6.7b_Ref"] = (
            big_loss - small_loss
            if not np.isnan(big_loss) and not np.isnan(small_loss) else float('nan')
        )

    if "codellama_13b" in model_loss_map and "codellama_7b" in model_loss_map:
        big_loss = model_loss_map["codellama_13b"]
        small_loss = model_loss_map["codellama_7b"]
        scores["codellama_13b_Ref"] = (
            big_loss - small_loss
            if not np.isnan(big_loss) and not np.isnan(small_loss) else float('nan')
        )

    if "deepseekcoder_33b" in model_loss_map and "deepseekcoder_6.7b" in model_loss_map:
        big_loss = model_loss_map["deepseekcoder_33b"]
        small_loss = model_loss_map["deepseekcoder_6.7b"]
        scores["deepseekcoder_33b_Ref"] = (
            big_loss - small_loss
            if not np.isnan(big_loss) and not np.isnan(small_loss) else float('nan')
        )

    return scores


if __name__ == '__main__':
    # Test case
    logging.basicConfig(level=logging.INFO)

    sample_text = "This is a sample text for testing."
    dummy_sample = {
        "text": sample_text,
        "starcoder2_7b_logprobs": [-1.0, -0.5, -1.2, -2.0, -1.5, -0.8, -2.5, -0.2],
        "starcoder2_7b_nb_logprobs": [-1.1, -0.6, -1.3, -2.1, -1.6, -0.9, -2.6, -0.3],
        "starcoder2_7b_rec_logprobs": [-1.2, -0.7, -1.4, -2.2, -1.7, -1.0, -2.7, -0.4],
    }

    scores = calculate_all_scores(dummy_sample)
    logger.info(f"Test scores: {scores}")
