"""Per-model optimizer, schedule, and segmentation loss."""

from __future__ import annotations

import math

import torch
from torch.nn import functional


def build_optimizer(
    name: str,
    parameters,
    learning_rate: float,
    weight_decay: float,
    momentum: float = 0.99,
) -> torch.optim.Optimizer:
    if name == "AdamW":
        return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    if name == "Adam":
        return torch.optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    if name == "SGD":
        return torch.optim.SGD(
            parameters,
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=False,
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def learning_rate_scale(
    epoch: int,
    epochs: int,
    schedule: str,
    power: float = 0.9,
    warmup_epochs: int = 0,
) -> float:
    """Return the multiplier for a 1-indexed epoch."""
    if schedule == "constant":
        return 1.0
    if schedule == "poly":
        return (1.0 - (epoch - 1) / max(epochs, 1)) ** power
    if schedule == "cosine":
        if warmup_epochs and epoch <= warmup_epochs:
            return epoch / warmup_epochs
        progress = (epoch - warmup_epochs) / max(epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    raise ValueError(f"Unsupported learning-rate schedule: {schedule}")


def apply_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probabilities = logits.softmax(dim=1)[:, 1]
    target_float = (target == 1).float()
    dimensions = tuple(range(1, target.ndim))
    intersection = (probabilities * target_float).sum(dim=dimensions)
    denominator = probabilities.sum(dim=dimensions) + target_float.sum(dim=dimensions)
    return 1.0 - ((2.0 * intersection + 1e-5) / (denominator + 1e-5)).mean()


def _ce_dice(
    logits: torch.Tensor,
    target: torch.Tensor,
    cross_entropy_weight: float,
    dice_weight: float,
) -> torch.Tensor:
    cross_entropy = functional.cross_entropy(logits.float(), target)
    dice = soft_dice_loss(logits.float(), target)
    return cross_entropy_weight * cross_entropy + dice_weight * dice


def segmentation_loss(
    logits: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    target: torch.Tensor,
    cross_entropy_weight: float,
    dice_weight: float,
) -> torch.Tensor:
    """Average CE+Dice. Deep-supervision outputs use weights 1, 1/2, 1/4, ..."""
    if not isinstance(logits, (list, tuple)):
        return _ce_dice(logits, target, cross_entropy_weight, dice_weight)
    terms = []
    weights = []
    for index, scale_logits in enumerate(logits):
        scaled_target = target
        if scale_logits.shape[2:] != target.shape[1:]:
            scaled_target = (
                functional.interpolate(target[:, None].float(), size=scale_logits.shape[2:], mode="nearest")
                .squeeze(1)
                .long()
            )
        terms.append(_ce_dice(scale_logits, scaled_target, cross_entropy_weight, dice_weight))
        weights.append(1.0 / (2**index))
    weight_tensor = torch.tensor(weights, device=terms[0].device, dtype=terms[0].dtype)
    stacked = torch.stack(terms)
    return (stacked * weight_tensor).sum() / weight_tensor.sum()
