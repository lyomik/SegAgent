"""PVTFormer adapter implementing the shared model boundary."""

from __future__ import annotations

from typing import Any

from segagent.models.base import ModelAdapter


class PVTFormerAdapter(ModelAdapter):
    def build(self) -> Any:
        try:
            import timm
            import torch
        except ImportError as error:
            raise RuntimeError("PVTFormer requires PyTorch and timm >= 1.0") from error

        from segagent.models.pvtformer.network import PVTFormer

        architecture = self.model_config["architecture"]
        variant = str(architecture["variant"])
        backbone = timm.create_model(variant, pretrained=False, num_classes=0)
        checkpoint = torch.load(self.require_checkpoint(), map_location="cpu", weights_only=True)
        missing, unexpected = backbone.load_state_dict(checkpoint, strict=False)
        unexpected = [name for name in unexpected if not name.startswith("head.")]
        if missing or unexpected:
            raise RuntimeError(
                f"PVT v2 encoder weights do not match {variant}: "
                f"missing={missing[:8]}, unexpected={unexpected[:8]}"
            )
        return PVTFormer(
            backbone,
            out_channels=int(self.model_config["out_channels"]),
            decoder_channels=int(architecture["decoder_channels"]),
        )


ADAPTER_CLASS = PVTFormerAdapter
