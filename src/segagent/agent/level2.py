"""Validation-locked rule cascade for Stage 3 level 2."""

from __future__ import annotations

from dataclasses import dataclass

from segagent.ensemble.uncertainty import ExpertPredictionFeatures

# Stage 2 non-empty Dice order: SE, ECA, baseline, CA.
RELIABILITY_ORDER = (1, 2, 0, 3)
MIN_OUTLIER_VOLUME_MM3 = 50.0


@dataclass(frozen=True)
class RuleThresholds:
    high_agreement_dice: float
    low_agreement_dice: float
    low_confidence: float
    volume_ratio: float
    min_outlier_mm3: float = MIN_OUTLIER_VOLUME_MM3
    small_component_count: int = 3

    def to_dict(self) -> dict[str, float | int]:
        return {
            "high_agreement_dice": self.high_agreement_dice,
            "low_agreement_dice": self.low_agreement_dice,
            "low_confidence": self.low_confidence,
            "volume_ratio": self.volume_ratio,
            "min_outlier_mm3": self.min_outlier_mm3,
            "small_component_count": self.small_component_count,
        }


@dataclass(frozen=True)
class RuleDecision:
    source: str
    expert_ids: tuple[int, ...]
    triggered: tuple[str, ...]
    review: bool
    reason: str


def _rank(expert_id: int) -> int:
    return RELIABILITY_ORDER.index(expert_id)


def decide_case(
    experts: tuple[ExpertPredictionFeatures, ...] | list[ExpertPredictionFeatures],
    mean_pairwise_dice: float,
    union_voxels: int,
    thresholds: RuleThresholds,
    *,
    use_high_agreement: bool = True,
    use_volume_outlier: bool = True,
    use_tiny_components: bool = True,
    use_low_confidence: bool = True,
    use_high_disagreement: bool = True,
) -> RuleDecision:
    """Apply the v1 cascade. The first matching selection rule sets the mask source.

    Priority is: empty panel, high agreement, then disagreement with exclusions,
    then exclusion reweighting, then low confidence, then the level-1 mask.
    Low confidence never accepts a single remaining expert; it keeps the level-1
    mask and requests review. High disagreement always requests review.
    """
    ordered = tuple(sorted(experts, key=lambda item: item.expert_id))
    if [item.expert_id for item in ordered] != list(range(len(ordered))):
        raise ValueError("expert ids must be a contiguous range starting at 0")
    triggered: list[str] = []
    confidence = float(np_mean([item.lesion_mean_probability for item in ordered]))
    low_confidence = use_low_confidence and confidence < thresholds.low_confidence
    if low_confidence:
        triggered.append("low_confidence")

    if union_voxels == 0:
        triggered.append("all_empty")
        return RuleDecision("empty", (), tuple(triggered), False, "四個專家皆無前景，輸出空遮罩")

    if use_high_agreement and mean_pairwise_dice >= thresholds.high_agreement_dice:
        triggered.append("high_agreement")
        return RuleDecision(
            "level1",
            tuple(item.expert_id for item in ordered),
            tuple(triggered),
            False,
            "專家一致性高，採用層級一融合",
        )

    excluded: set[int] = set()
    positive = [item for item in ordered if item.volume_mm3 > 0]
    median_volume = float(np_median([item.volume_mm3 for item in positive])) if positive else 0.0
    for item in ordered:
        outlier = (
            use_volume_outlier
            and len(positive) >= 2
            and item.volume_mm3 >= thresholds.min_outlier_mm3
            and median_volume > 0
            and item.volume_mm3 >= thresholds.volume_ratio * median_volume
        )
        if outlier:
            excluded.add(item.expert_id)
            triggered.append(f"volume_outlier:{item.expert}")
        if use_tiny_components and item.small_component_count >= thresholds.small_component_count:
            excluded.add(item.expert_id)
            triggered.append(f"tiny_components:{item.expert}")
    kept = [item for item in ordered if item.expert_id not in excluded]
    disagreement = use_high_disagreement and mean_pairwise_dice <= thresholds.low_agreement_dice
    if disagreement:
        triggered.append("high_disagreement")
        if not kept or low_confidence:
            return RuleDecision(
                "level1",
                tuple(item.expert_id for item in kept),
                tuple(triggered),
                True,
                "分歧高且信心不足或沒有可留用的專家，保留層級一並標記審查",
            )
        chosen = min(kept, key=lambda item: _rank(item.expert_id))
        return RuleDecision(
            f"expert:{chosen.expert}",
            (chosen.expert_id,),
            tuple(triggered),
            True,
            "分歧高，改採驗證集可靠度較高且未被排除的專家，並標記審查",
        )

    if excluded:
        triggered.append("reweight_remaining")
        if not kept or (len(kept) == 1 and low_confidence):
            triggered.append("fallback_level1")
            return RuleDecision(
                "level1",
                tuple(item.expert_id for item in kept),
                tuple(triggered),
                True,
                "排除後不足以安全採用單一專家，回退層級一並標記審查",
            )
        if len(kept) == 1:
            chosen = kept[0]
            return RuleDecision(
                f"expert:{chosen.expert}",
                (chosen.expert_id,),
                tuple(triggered),
                False,
                "排除異常專家後只剩一個專家",
            )
        return RuleDecision(
            "weighted_subset",
            tuple(item.expert_id for item in kept),
            tuple(triggered),
            low_confidence,
            "排除異常專家後，對其餘專家重正規化層級一權重",
        )

    if low_confidence:
        return RuleDecision(
            "level1",
            tuple(item.expert_id for item in ordered),
            tuple(triggered),
            True,
            "整體信心低，不接受單一專家，保留層級一並標記審查",
        )
    triggered.append("default_level1")
    return RuleDecision(
        "level1",
        tuple(item.expert_id for item in ordered),
        tuple(triggered),
        False,
        "沒有規則改寫預測，採用層級一融合",
    )


def np_mean(values: list[float]) -> float:
    if not values:
        raise ValueError("mean of an empty list is undefined")
    return sum(values) / len(values)


def np_median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0
