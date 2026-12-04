"""SegResNet adapter implementing the shared model boundary."""

from __future__ import annotations

from typing import Any

from segagent.models.base import ModelAdapter


class SegResNetAdapter(ModelAdapter):
    def build(self) -> Any:
        try:
            from monai.networks.nets import SegResNet
        except ImportError as error:
            raise RuntimeError("SegResNet requires MONAI >= 1.5.1") from error

        architecture = self.model_config["architecture"]
        dropout = architecture.get("dropout_prob")
        return SegResNet(
            spatial_dims=self.model_config["spatial_dims"],
            init_filters=architecture["init_filters"],
            in_channels=self.model_config["in_channels"],
            out_channels=self.model_config["out_channels"],
            dropout_prob=dropout,
            blocks_down=tuple(architecture["blocks_down"]),
            blocks_up=tuple(architecture["blocks_up"]),
        )


ADAPTER_CLASS = SegResNetAdapter
