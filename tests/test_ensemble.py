import numpy as np
import pytest

from segagent.ensemble.consistency import cross_expert_features, overlap_scores
from segagent.ensemble.uncertainty import expert_features
from segagent.ensemble.voting import (
    dice_from_counts,
    hard_vote,
    normalize_weights,
    simplex_weights,
    threshold_mask,
    weighted_probability,
)


def test_weights_and_simplex() -> None:
    weights = normalize_weights([1, 3, 0, 0])
    assert weights.tolist() == pytest.approx([0.25, 0.75, 0.0, 0.0])
    grid = simplex_weights(4, 0.25)
    assert len(grid) == 35
    assert all(sum(item) == pytest.approx(1.0) for item in grid)
    assert (0.25, 0.25, 0.25, 0.25) in grid
    with pytest.raises(ValueError):
        normalize_weights([-1, 1])


def test_threshold_matches_argmax_tie() -> None:
    assert threshold_mask(np.asarray([0.5, 0.5001])).tolist() == [0, 1]


def test_hard_vote_majority_and_tie() -> None:
    masks = np.zeros((4, 2), dtype=np.uint8)
    probs = np.zeros((4, 2), dtype=np.float32)
    masks[:, 0] = [1, 1, 1, 0]
    masks[:, 1] = [1, 1, 0, 0]
    probs[:, 1] = [0.9, 0.9, 0.1, 0.1]
    voted = hard_vote(masks, probs, priority_index=1)
    assert voted.tolist() == [1, 1]

    probs[:, 1] = 0.2
    voted = hard_vote(masks, probs, priority_index=1)
    assert voted[1] == 0

    probs[:, 1] = 0.5
    masks[:, 1] = [0, 1, 0, 1]
    voted = hard_vote(masks, probs, priority_index=1)
    assert voted[1] == 1


def test_weighted_probability_and_empty_dice() -> None:
    probabilities = np.asarray([[0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    fused = weighted_probability(probabilities, [0.25, 0.75])
    assert fused.tolist() == pytest.approx([0.75, 1.0])
    assert dice_from_counts(0, 0, 0) == 1.0
    assert dice_from_counts(0, 0, 2) == 0.0


def test_empty_expert_features_are_finite() -> None:
    probability = np.zeros((4, 4, 4), dtype=np.float32)
    features = expert_features(0, "baseline", probability, probability > 0.5, (1.0, 1.0, 1.0))
    assert features.prediction_empty
    assert features.volume_mm3 == 0
    assert features.component_count == 0
    assert features.lesion_mean_probability == 0
    assert features.entropy_mean > 0


def test_components_and_order_invariant_agreement() -> None:
    probability = np.zeros((6, 6, 6), dtype=np.float32)
    probability[1, 1, 1] = 0.9
    probability[4, 4, 4] = 0.8
    features = expert_features(1, "se", probability, probability > 0.5, (1.0, 1.0, 2.0))
    assert features.component_count == 2
    assert features.small_component_count == 2
    assert features.volume_mm3 == pytest.approx(4.0)

    first = np.zeros((2, 2), dtype=bool)
    second = first.copy()
    third = first.copy()
    first[0, 0] = True
    second[0, 0] = True
    third[0, 1] = True
    panel = np.stack([first, second, third])
    forward = cross_expert_features(panel, ("a", "b", "c"), (1.0, 1.0, 1.0))
    backward = cross_expert_features(panel[::-1], ("c", "b", "a"), (1.0, 1.0, 1.0))
    assert forward.pair_keys == backward.pair_keys
    assert forward.pair_dice == backward.pair_dice
    assert forward.intersection_over_union == pytest.approx(0.0)
    assert forward.union_over_intersection == float("inf")
    assert overlap_scores(first, ~first)[0] == 0.0
