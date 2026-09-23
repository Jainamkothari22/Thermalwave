from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as functional


class ConvBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.layers(features)


class MFNet(nn.Module):
    """RGB-T semantic segmentation network with two encoders and skip fusion."""

    def __init__(self, class_count: int = 9) -> None:
        super().__init__()
        self.rgb_encoder = nn.ModuleList([
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
        ])
        self.thermal_encoder = nn.ModuleList([
            ConvBlock(1, 16),
            ConvBlock(16, 32),
            ConvBlock(32, 64),
        ])
        self.fusion = ConvBlock(192, 128)
        self.decoder = nn.Sequential(
            ConvBlock(128 + 192, 128),
            ConvBlock(128 + 96, 64),
            ConvBlock(64 + 48, 32),
            nn.Conv2d(32, class_count, kernel_size=1),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        rgb = inputs[:, :3]
        thermal = inputs[:, 3:4]
        rgb_skips: list[Tensor] = []
        thermal_skips: list[Tensor] = []
        for rgb_block, thermal_block in zip(self.rgb_encoder, self.thermal_encoder):
            rgb = rgb_block(rgb)
            thermal = thermal_block(thermal)
            rgb_skips.append(rgb)
            thermal_skips.append(thermal)
            rgb = functional.max_pool2d(rgb, 2)
            thermal = functional.max_pool2d(thermal, 2)
        fused = self.fusion(torch.cat((rgb, thermal), dim=1))
        decoded = functional.interpolate(fused, scale_factor=2, mode="bilinear", align_corners=False)
        decoded = self.decoder[0](torch.cat((decoded, rgb_skips[2], thermal_skips[2]), dim=1))
        decoded = functional.interpolate(decoded, scale_factor=2, mode="bilinear", align_corners=False)
        decoded = self.decoder[1](torch.cat((decoded, rgb_skips[1], thermal_skips[1]), dim=1))
        decoded = functional.interpolate(decoded, scale_factor=2, mode="bilinear", align_corners=False)
        decoded = self.decoder[2](torch.cat((decoded, rgb_skips[0], thermal_skips[0]), dim=1))
        return self.decoder[3](decoded)
