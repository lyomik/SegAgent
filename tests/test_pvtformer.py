"""PVTFormer replaces UNETR in the active Stage 1 registry."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from segagent.models.registry import create_adapter, get_baseline, load_baselines

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_active_baselines_use_pvtformer_instead_of_unetr() -> None:
    names = [spec.name for spec in load_baselines()]
    assert names == ["nnunet", "segresnet", "segformer", "swin_unetr", "pvtformer"]
    with pytest.raises(KeyError):
        get_baseline("unetr")


def test_pvtformer_emits_two_class_logits_at_the_input_size() -> None:
    checkpoint = PROJECT_ROOT / "checkpoints/pretrained/pvtformer/pvt_v2_b3.pth"
    if not checkpoint.is_file():
        pytest.skip("PVT v2 B3 encoder weights are not present")
    model = create_adapter(get_baseline("pvtformer")).build().eval()
    with torch.inference_mode():
        aligned = model(torch.zeros(1, 1, 64, 64))
        padded = model(torch.zeros(1, 1, 60, 70))
    assert aligned.shape == (1, 2, 64, 64)
    assert padded.shape == (1, 2, 60, 70)
    assert torch.isfinite(aligned).all()
    assert torch.isfinite(padded).all()
