"""Level 1 fixed fusion. Thresholds and the tie rule do not depend on the case."""

from __future__ import annotations

import numpy as np

from segagent.ensemble.voting import (
    hard_vote,
    normalize_weights,
    threshold_mask,
    weighted_probability,
)

PROBABILITY_THRESHOLD = 0.5
TIE_PRIORITY_EXPERT = 1


def fuse_panel(
    probabilities: np.ndarray,
    weights: np.ndarray | list[float],
) -> dict[str, np.ndarray]:
    """Return hard-vote, uniform-mean, and weighted-mean masks for one case.

    ``probabilities`` is (N, ...) foreground softmax. The weighted mask uses the
    supplied weights. Uniform mean always uses equal weights, ignoring ``weights``.
    """
    values = np.asarray(probabilities, dtype=np.float32)
    masks = threshold_mask(values, PROBABILITY_THRESHOLD)
    uniform = np.full(values.shape[0], 1.0 / values.shape[0], dtype=np.float64)
    mean_probability = weighted_probability(values, uniform)
    weighted = weighted_probability(values, weights)
    return {
        "hard_vote": hard_vote(masks, values, priority_index=TIE_PRIORITY_EXPERT),
        "probability_mean": threshold_mask(mean_probability, PROBABILITY_THRESHOLD),
        "weighted_mean": threshold_mask(weighted, PROBABILITY_THRESHOLD),
        "probability_mean_map": mean_probability,
        "weighted_mean_map": weighted,
    }


def subset_weighted_mask(
    probabilities: np.ndarray,
    weights: np.ndarray | list[float],
    expert_ids: tuple[int, ...] | list[int],
) -> np.ndarray:
    """Renormalize locked weights over the retained experts and threshold."""
    if not expert_ids:
        raise ValueError("subset fusion needs at least one expert")
    selected = np.asarray(probabilities, dtype=np.float32)[list(expert_ids)]
    subset_weights = normalize_weights(np.asarray(weights, dtype=np.float64)[list(expert_ids)])
    fused = weighted_probability(selected, subset_weights)
    return threshold_mask(fused, PROBABILITY_THRESHOLD)
