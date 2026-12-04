from segagent.agent.level1 import fuse_panel, subset_weighted_mask
from segagent.agent.level2 import RuleThresholds, decide_case
from segagent.ensemble.uncertainty import ExpertPredictionFeatures


def _expert(expert_id: int, name: str, *, mean: float, volume: float, small: int) -> ExpertPredictionFeatures:
    return ExpertPredictionFeatures(
        expert_id=expert_id,
        expert=name,
        prediction_empty=volume == 0,
        lesion_mean_probability=mean,
        lesion_p50_probability=mean,
        lesion_p90_probability=mean,
        lesion_max_probability=mean,
        volume_max_probability=mean,
        volume_mm3=volume,
        component_count=0 if volume == 0 else 1,
        largest_component_mm3=volume,
        small_component_count=small,
        component_volumes_mm3="",
        probability_mean=0.01,
        probability_std=0.01,
        entropy_mean=0.01,
    )


def _panel(volume: float = 20.0, small: int = 0, mean: float = 0.8) -> list[ExpertPredictionFeatures]:
    names = ("baseline", "se", "eca", "ca")
    return [
        _expert(index, name, mean=mean, volume=volume, small=small) for index, name in enumerate(names)
    ]


THRESHOLDS = RuleThresholds(
    high_agreement_dice=0.7,
    low_agreement_dice=0.3,
    low_confidence=0.4,
    volume_ratio=2.0,
    min_outlier_mm3=50.0,
    small_component_count=3,
)


def test_high_agreement_uses_level1() -> None:
    decision = decide_case(_panel(), 0.9, 10, THRESHOLDS)
    assert decision.source == "level1"
    assert "high_agreement" in decision.triggered
    assert decision.review is False


def test_disagreement_prefers_se_and_requests_review() -> None:
    decision = decide_case(_panel(), 0.1, 10, THRESHOLDS)
    assert decision.source == "expert:se"
    assert decision.review is True


def test_low_confidence_blocks_single_expert() -> None:
    experts = _panel(mean=0.1, small=5)
    experts[1] = _expert(1, "se", mean=0.1, volume=20.0, small=0)
    decision = decide_case(experts, 0.5, 10, THRESHOLDS)
    assert decision.source == "level1"
    assert decision.review is True
    assert "fallback_level1" in decision.triggered


def test_tiny_components_drop_that_expert() -> None:
    experts = _panel()
    experts[3] = _expert(3, "ca", mean=0.8, volume=20.0, small=5)
    decision = decide_case(experts, 0.5, 10, THRESHOLDS)
    assert decision.source == "weighted_subset"
    assert decision.expert_ids == (0, 1, 2)


def test_empty_panel() -> None:
    decision = decide_case(_panel(volume=0, mean=0.0), 1.0, 0, THRESHOLDS)
    assert decision.source == "empty"
    assert decision.review is False


def test_fusion_shapes_and_subset() -> None:
    import numpy as np

    probabilities = np.zeros((4, 2, 2), dtype=np.float32)
    probabilities[1] = 1
    fused = fuse_panel(probabilities, [0.1, 0.7, 0.1, 0.1])
    assert fused["hard_vote"].shape == (2, 2)
    assert fused["hard_vote"].sum() == 0
    assert fused["weighted_mean"].sum() == 4
    subset = subset_weighted_mask(probabilities, [0.1, 0.7, 0.1, 0.1], (1,))
    assert subset.sum() == 4
