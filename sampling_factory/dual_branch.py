"""Dual-branch isotropic CNN (3x3 dense + 5x5 depthwise-separable) with AvgPool downsampling."""

import torch
from torch import nn


class DepthwiseSeparableConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=1, padding=padding, groups=in_channels, bias=False,
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=1, bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class IsotropicResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, *, depthwise_separable: bool = False, dropout: float = 0.0):
        super().__init__()
        padding = kernel_size // 2
        if depthwise_separable:
            self.conv1 = DepthwiseSeparableConv2d(channels, channels, kernel_size, padding)
            self.conv2 = DepthwiseSeparableConv2d(channels, channels, kernel_size, padding)
        else:
            self.conv1 = nn.Conv2d(channels, channels, kernel_size, stride=1, padding=padding, bias=False)
            self.conv2 = nn.Conv2d(channels, channels, kernel_size, stride=1, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + x)
        return self.dropout(out)


class IsotropicBranch(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        *,
        stages: int = 4,
        blocks_per_stage: int = 2,
        depthwise_separable: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        padding = kernel_size // 2
        stem_mid = channels // 2
        second_conv = (
            DepthwiseSeparableConv2d(stem_mid, channels, kernel_size, padding)
            if depthwise_separable
            else nn.Conv2d(stem_mid, channels, kernel_size, stride=1, padding=padding, bias=False)
        )
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_mid, kernel_size, stride=1, padding=padding, bias=False),
            nn.BatchNorm2d(stem_mid),
            nn.ReLU(inplace=True),
            second_conv,
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.ModuleList()
        for stage_idx in range(stages):
            layers = [
                IsotropicResidualBlock(
                    channels, kernel_size,
                    depthwise_separable=depthwise_separable, dropout=dropout,
                )
                for _ in range(blocks_per_stage)
            ]
            if stage_idx < stages - 1:
                layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
            self.stages.append(nn.Sequential(*layers))
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return self.pool(x).flatten(1)


class DualBranchIsotropicNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        channels: int = 128,
        stages: int = 4,
        blocks_per_stage: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.branch_3x3 = IsotropicBranch(
            channels, kernel_size=3, stages=stages, blocks_per_stage=blocks_per_stage,
            depthwise_separable=False, dropout=dropout,
        )
        self.branch_5x5 = IsotropicBranch(
            channels, kernel_size=5, stages=stages, blocks_per_stage=blocks_per_stage,
            depthwise_separable=True, dropout=dropout,
        )
        self.fc = nn.Linear(2 * channels, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_3x3 = self.branch_3x3(x)
        feat_5x5 = self.branch_5x5(x)
        return self.fc(torch.cat((feat_3x3, feat_5x5), dim=1))


def make_model_dual_isotropic(num_classes: int, seed: int, *, dropout: float = 0.0, channels: int = 128) -> nn.Module:
    torch.manual_seed(seed)
    return DualBranchIsotropicNet(
        num_classes=num_classes,
        channels=channels,
        stages=4,
        blocks_per_stage=2,
        dropout=dropout,
    )
