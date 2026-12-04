"""Per-expert confidence, volume, and component features."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import label

SMALL_COMPONENT_MM3 = 8.0


@dataclass(frozen=True)
class ExpertPredictionFeatures:
    expert_id: int
    expert: str
    prediction_empty: bool
    lesion_mean_probability: float
    lesion_p50_probability: float
    lesion_p90_probability: float
    lesion_max_probability: float
    volume_max_probability: float
    volume_mm3: float
    component_count: int
    largest_component_mm3: float
    small_component_count: int
    component_volumes_mm3: str
    probability_mean: float
    probability_std: float
    entropy_mean: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def binary_entropy(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1 - 1e-6)
    return -(clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped))


def expert_features(
    expert_id: int,
    expert: str,
    probability: np.ndarray,
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    small_component_mm3: float = SMALL_COMPONENT_MM3,
) -> ExpertPredictionFeatures:
    """Summarize one expert. Empty predictions stay numeric and do not error."""
    probability = np.asarray(probability, dtype=np.float32)
    foreground = np.asarray(mask, dtype=bool)
    if probability.shape != foreground.shape:
        raise ValueError("probability and mask shapes differ")
    voxel_mm3 = float(np.prod(spacing_mm))
    foreground_probability = probability[foreground]
    empty = foreground_probability.size == 0
    if empty:
        lesion_mean = lesion_p50 = lesion_p90 = lesion_max = 0.0
    else:
        lesion_mean = float(foreground_probability.mean())
        lesion_p50 = float(np.quantile(foreground_probability, 0.50))
        lesion_p90 = float(np.quantile(foreground_probability, 0.90))
        lesion_max = float(foreground_probability.max())
    labeled, component_count = label(foreground)
    if component_count == 0:
        largest = 0.0
        small_count = 0
        component_volumes = ""
    else:
        counts = np.bincount(labeled.ravel())[1:]
        volumes = counts.astype(np.float64) * voxel_mm3
        largest = float(volumes.max())
        small_count = int(np.count_nonzero(volumes < small_component_mm3))
        component_volumes = " ".join(f"{volume:.3f}" for volume in sorted(volumes, reverse=True))
    entropy = binary_entropy(probability)
    return ExpertPredictionFeatures(
        expert_id=expert_id,
        expert=expert,
        prediction_empty=empty,
        lesion_mean_probability=lesion_mean,
        lesion_p50_probability=lesion_p50,
        lesion_p90_probability=lesion_p90,
        lesion_max_probability=lesion_max,
        volume_max_probability=float(probability.max()),
        volume_mm3=float(foreground.sum()) * voxel_mm3,
        component_count=int(component_count),
        largest_component_mm3=largest,
        small_component_count=small_count,
        component_volumes_mm3=component_volumes,
        probability_mean=float(probability.mean()),
        probability_std=float(probability.std()),
        entropy_mean=float(entropy.mean()),
    )
