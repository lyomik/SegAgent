"""SegResNet replaces MedNeXt in the active Stage 1 registry."""

from __future__ import annotations

import torch

from segagent.models.registry import create_adapter, get_baseline


def test_segresnet_emits_two_class_logits() -> None:
    model = create_adapter(get_baseline("segresnet")).build().eval()
    with torch.inference_mode():
        logits = model(torch.zeros(1, 1, 32, 32, 32))
    assert logits.shape == (1, 2, 32, 32, 32)
    assert torch.isfinite(logits).all()
