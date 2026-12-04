"""Order-invariant agreement features across a fixed expert panel."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class CrossExpertFeatures:
    pair_keys: tuple[str, ...]
    pair_dice: tuple[float, ...]
    pair_iou: tuple[float, ...]
    mean_pairwise_dice: float
    mean_pairwise_iou: float
    intersection_voxels: int
    union_voxels: int
    intersection_over_union: float
    union_over_intersection: float
    disagreement_fraction: float
    volume_mm3: tuple[float, ...]
    volume_ratio_max_median: float

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "mean_pairwise_dice": self.mean_pairwise_dice,
            "mean_pairwise_iou": self.mean_pairwise_iou,
            "intersection_voxels": self.intersection_voxels,
            "union_voxels": self.union_voxels,
            "intersection_over_union": self.intersection_over_union,
            "union_over_intersection": self.union_over_intersection,
            "disagreement_fraction": self.disagreement_fraction,
            "volume_ratio_max_median": self.volume_ratio_max_median,
        }
        for key, dice, iou in zip(self.pair_keys, self.pair_dice, self.pair_iou, strict=True):
            payload[f"dice_{key}"] = dice
            payload[f"iou_{key}"] = iou
        for index, volume in enumerate(self.volume_mm3):
            payload[f"volume_mm3_expert_{index}"] = volume
        return payload


def overlap_scores(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    left = np.asarray(left, dtype=bool)
    right = np.asarray(right, dtype=bool)
    intersection = int(np.count_nonzero(left & right))
    left_count = int(np.count_nonzero(left))
    right_count = int(np.count_nonzero(right))
    if left_count == 0 and right_count == 0:
        return 1.0, 1.0
    union = left_count + right_count - intersection
    dice = (2.0 * intersection) / (left_count + right_count)
    iou = intersection / union
    return float(dice), float(iou)


def cross_expert_features(
    masks: np.ndarray,
    names: tuple[str, ...],
    spacing_mm: tuple[float, float, float],
) -> CrossExpertFeatures:
    """masks shape is (N, ...). Pair keys are sorted names, so order does not matter."""
    panel = np.asarray(masks, dtype=bool)
    if panel.shape[0] != len(names):
        raise ValueError("each mask needs a name")
    if len(set(names)) != len(names):
        raise ValueError("expert names must be unique")
    order = sorted(range(len(names)), key=lambda index: names[index])
    ordered_names = [names[index] for index in order]
    pair_keys: list[str] = []
    pair_dice: list[float] = []
    pair_iou: list[float] = []
    for left, right in combinations(range(len(order)), 2):
        dice, iou = overlap_scores(panel[order[left]], panel[order[right]])
        pair_keys.append(f"{ordered_names[left]}__{ordered_names[right]}")
        pair_dice.append(dice)
        pair_iou.append(iou)
    intersection = np.logical_and.reduce(panel, axis=0)
    union = np.logical_or.reduce(panel, axis=0)
    intersection_voxels = int(np.count_nonzero(intersection))
    union_voxels = int(np.count_nonzero(union))
    if union_voxels == 0:
        overlap_ratio = 1.0
        union_over_intersection = 1.0
        disagreement = 0.0
    else:
        overlap_ratio = intersection_voxels / union_voxels
        union_over_intersection = (
            float("inf") if intersection_voxels == 0 else union_voxels / intersection_voxels
        )
        votes = panel.sum(axis=0)
        disagreement = float(np.count_nonzero((votes > 0) & (votes < panel.shape[0])) / union_voxels)
    voxel_mm3 = float(np.prod(spacing_mm))
    volumes = tuple(float(np.count_nonzero(mask) * voxel_mm3) for mask in panel)
    positive = [volume for volume in volumes if volume > 0]
    if positive:
        ratio = float(max(positive) / np.median(positive))
    else:
        ratio = 1.0
    return CrossExpertFeatures(
        pair_keys=tuple(pair_keys),
        pair_dice=tuple(pair_dice),
        pair_iou=tuple(pair_iou),
        mean_pairwise_dice=float(np.mean(pair_dice)),
        mean_pairwise_iou=float(np.mean(pair_iou)),
        intersection_voxels=intersection_voxels,
        union_voxels=union_voxels,
        intersection_over_union=float(overlap_ratio),
        union_over_intersection=float(union_over_intersection),
        disagreement_fraction=disagreement,
        volume_mm3=volumes,
        volume_ratio_max_median=ratio,
    )
