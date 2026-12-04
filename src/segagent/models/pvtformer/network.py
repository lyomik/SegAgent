"""PVTFormer decoder around a PVT v2 encoder.

The blocks follow Jha et al., ISBI 2024: the first three PVT v2 stages are
reduced to a common width, fused by a hierarchical residual decoder, and
combined with parallel upsampled skips. The published head emits one logit;
this project emits two-class logits so the shared softmax evaluation applies.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional


class Conv2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        activation: bool = True,
    ) -> None:
        super().__init__()
        self.activation = activation
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=True),
            nn.BatchNorm2d(out_channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.conv(inputs)
        if self.activation:
            hidden = self.relu(hidden)
        return hidden


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0, bias=True),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(inputs) + self.shortcut(inputs))


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.residual = ResidualBlock(in_channels + skip_channels, skip_channels)

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        hidden = self.up(inputs)
        return self.residual(torch.cat([hidden, skip], dim=1))


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, scale: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=scale, mode="bilinear", align_corners=True)
        self.residual = ResidualBlock(in_channels, out_channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.residual(self.up(inputs))


class PVTFormer(nn.Module):
    """PVT v2 B3 encoder with the published three-stage residual decoder."""

    def __init__(self, backbone: Any, out_channels: int, decoder_channels: int = 64) -> None:
        super().__init__()
        self.backbone = backbone
        width = decoder_channels
        self.reduce1 = Conv2D(64, width, kernel_size=1, padding=0)
        self.reduce2 = Conv2D(128, width, kernel_size=1, padding=0)
        self.reduce3 = Conv2D(320, width, kernel_size=1, padding=0)
        self.decode1 = DecoderBlock(width, width)
        self.decode2 = DecoderBlock(width, width)
        self.decode3 = UpBlock(width, width, scale=4)
        self.up1 = UpBlock(width, width, scale=4)
        self.up2 = UpBlock(width, width, scale=8)
        self.up3 = UpBlock(width, width, scale=16)
        self.fuse = ResidualBlock(width * 4, width)
        self.classifier = nn.Conv2d(width, out_channels, kernel_size=1, padding=0)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError("PVTFormer expects an NCHW tensor")
        if image.shape[1] == 1:
            image = image.repeat(1, 3, 1, 1)
        elif image.shape[1] != 3:
            raise ValueError(f"PVTFormer expects 1 or 3 input channels, got {image.shape[1]}")

        height, width = image.shape[-2:]
        pad_h = (16 - height % 16) % 16
        pad_w = (16 - width % 16) % 16
        if pad_h or pad_w:
            image = functional.pad(image, (0, pad_w, 0, pad_h))

        _final, features = self.backbone.forward_intermediates(image)
        stage1, stage2, stage3 = features[:3]
        reduced1 = self.reduce1(stage1)
        reduced2 = self.reduce2(stage2)
        reduced3 = self.reduce3(stage3)
        decoded = self.decode2(self.decode1(reduced3, reduced2), reduced1)
        fused = torch.cat(
            [
                self.decode3(decoded),
                self.up1(reduced1),
                self.up2(reduced2),
                self.up3(reduced3),
            ],
            dim=1,
        )
        logits = self.classifier(self.fuse(fused))
        return logits[..., :height, :width]
