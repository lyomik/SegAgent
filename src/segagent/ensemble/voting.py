"""Hard voting and probability fusion for a fixed expert panel."""

from __future__ import annotations

from itertools import product

import numpy as np


def normalize_weights(weights: np.ndarray | list[float]) -> np.ndarray:
    """Return non-negative weights that sum to one."""
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("weights must be a non-empty vector")
    if np.any(values < 0) or not np.isfinite(values).all():
        raise ValueError("weights must be finite and non-negative")
    total = float(values.sum())
    if total <= 0:
        raise ValueError("weights must have a positive sum")
    return values / total


def simplex_weights(n_experts: int, step: float) -> list[tuple[float, ...]]:
    """Enumerate non-negative weights on a regular simplex that sum to one."""
    if n_experts < 1:
        raise ValueError("n_experts must be positive")
    if step <= 0 or step > 1:
        raise ValueError("step must be in (0, 1]")
    units = round(1.0 / step)
    if not np.isclose(units * step, 1.0):
        raise ValueError("step must divide 1 exactly")
    weights: list[tuple[float, ...]] = []
    for parts in product(range(units + 1), repeat=n_experts):
        if sum(parts) == units:
            weights.append(tuple(part / units for part in parts))
    return weights


def threshold_mask(probability: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Foreground is a strict greater-than, matching two-class argmax ties."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1)")
    return np.asarray(probability > threshold, dtype=np.uint8)


def weighted_probability(probabilities: np.ndarray, weights: np.ndarray | list[float]) -> np.ndarray:
    """probabilities shape is (N, ...)."""
    values = np.asarray(probabilities, dtype=np.float32)
    normalized = normalize_weights(weights).astype(np.float32)
    if values.shape[0] != normalized.size:
        raise ValueError("weight count must match the expert axis")
    return np.tensordot(normalized, values, axes=(0, 0))


def hard_vote(
    masks: np.ndarray,
    probabilities: np.ndarray,
    priority_index: int = 1,
) -> np.ndarray:
    """Majority vote. An exact tie uses mean probability, then one expert.

    With four experts a tie is two foreground votes. Mean probability must be
    strictly above 0.5. If that mean is exactly 0.5, the priority expert mask
    breaks the tie. The default priority is expert 1 (SE), the Stage 2
    single-run Dice leader.
    """
    votes = np.asarray(masks, dtype=np.uint8)
    probs = np.asarray(probabilities, dtype=np.float32)
    if votes.shape != probs.shape:
        raise ValueError("masks and probabilities must have the same shape")
    if votes.ndim < 2:
        raise ValueError("expected an expert axis plus spatial axes")
    n_experts = votes.shape[0]
    if not 0 <= priority_index < n_experts:
        raise ValueError("priority_index is outside the expert axis")
    vote_count = votes.sum(axis=0)
    selected = vote_count > (n_experts / 2)
    tie = vote_count * 2 == n_experts
    if np.any(tie):
        mean_probability = probs.mean(axis=0)
        resolved = mean_probability > 0.5
        exact_half = tie & np.isclose(mean_probability, 0.5)
        resolved = resolved | (exact_half & votes[priority_index].astype(bool))
        selected = selected | (tie & resolved)
    return selected.astype(np.uint8)


def dice_from_counts(true_positive: int, false_positive: int, false_negative: int) -> float:
    prediction = true_positive + false_positive
    target = true_positive + false_negative
    if prediction == 0 and target == 0:
        return 1.0
    return (2.0 * true_positive) / (prediction + target)
