import pytest
import torch

from segagent.training.recipe import learning_rate_scale, segmentation_loss


def test_poly_and_cosine_schedules() -> None:
    assert learning_rate_scale(1, 100, "poly", power=0.9) == 1.0
    assert learning_rate_scale(100, 100, "poly", power=1.0) == pytest.approx(0.01)
    assert learning_rate_scale(1, 10, "cosine", warmup_epochs=2) == 0.5
    assert learning_rate_scale(10, 10, "cosine", warmup_epochs=0) == 0.0


def test_deep_supervision_loss_is_finite() -> None:
    full = torch.zeros(2, 2, 8, 8, 8)
    coarse = torch.zeros(2, 2, 4, 4, 4)
    target = torch.zeros(2, 8, 8, 8, dtype=torch.long)
    target[:, 2:4, 2:4, 2:4] = 1
    loss = segmentation_loss((full, coarse), target, 0.5, 0.5)
    assert torch.isfinite(loss)
