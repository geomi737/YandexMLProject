"""Explicit SE-DenseNet-121-112 with Multi-Scale (14x14 + 7x7) Spatial Attention Pooling.

Zero torchvision.models dependencies (fully explicit layers for LMS reproducibility):
- Stem (112 -> 56): Conv3x3(3->32, s=1) -> BN -> ReLU -> Conv3x3(32->64, s=2) -> BN -> ReLU
- 4 DenseBlocks [6, 12, 24, 16] (growth_rate=32) with Squeeze-and-Excitation after every block
- Transition layers with AvgPool2d(2) (56 -> 28 -> 14 -> 7)
- Multi-Scale Spatial Attention Pooling on transition3 pre-pool (14x14, 512ch) and block4 (7x7, 1024ch)
  without LayerNorm before fc so DenseNet's low-Loss calibration is preserved.
"""

import torch
from torch import nn
from torch.nn import functional as F


class SqueezeExcitation2d(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class SpatialAttnPool2d(nn.Module):
    def __init__(self, channels: int, hidden: int = 64):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )
        # Zero-init final conv so pooling starts identically to uniform GAP
        nn.init.zeros_(self.attn[-1].weight)
        nn.init.zeros_(self.attn[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        scores = self.attn(x).reshape(b, 1, h * w)
        weights = F.softmax(scores, dim=-1)
        feats = x.reshape(b, c, h * w)
        return (feats * weights).sum(dim=-1)


class DenseLayer(nn.Module):
    def __init__(self, in_channels: int, growth_rate: int = 32, bn_size: int = 4):
        super().__init__()
        mid = bn_size * growth_rate
        self.layer = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, mid, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, growth_rate, kernel_size=3, stride=1, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.layer(x)
        return torch.cat([x, out], dim=1)


class DenseBlock(nn.Module):
    def __init__(self, num_layers: int, in_channels: int, growth_rate: int = 32, bn_size: int = 4):
        super().__init__()
        layers = []
        ch = in_channels
        for _ in range(num_layers):
            layers.append(DenseLayer(ch, growth_rate=growth_rate, bn_size=bn_size))
            ch += growth_rate
        self.layers = nn.Sequential(*layers)
        self.out_channels = ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Transition(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.compress = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
        )
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor, return_pre_pool: bool = False):
        comp = self.compress(x)
        pooled = self.pool(comp)
        if return_pre_pool:
            return pooled, comp
        return pooled


class SEDenseNet121MSAttn(nn.Module):
    def __init__(
        self,
        num_classes: int = 30,
        block_config: tuple[int, ...] = (6, 12, 24, 16),
        growth_rate: int = 32,
        bn_size: int = 4,
    ):
        super().__init__()
        # 112 -> 56 stem matching our champion densenet121-112
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        ch = 64
        self.block1 = DenseBlock(block_config[0], ch, growth_rate=growth_rate, bn_size=bn_size)
        ch = self.block1.out_channels  # 256
        self.se1 = SqueezeExcitation2d(ch)
        self.trans1 = Transition(ch, ch // 2)  # 56 -> 28, 128ch
        ch = ch // 2

        self.block2 = DenseBlock(block_config[1], ch, growth_rate=growth_rate, bn_size=bn_size)
        ch = self.block2.out_channels  # 512
        self.se2 = SqueezeExcitation2d(ch)
        self.trans2 = Transition(ch, ch // 2)  # 28 -> 14, 256ch
        ch = ch // 2

        self.block3 = DenseBlock(block_config[2], ch, growth_rate=growth_rate, bn_size=bn_size)
        ch = self.block3.out_channels  # 1024
        self.se3 = SqueezeExcitation2d(ch)
        self.trans3 = Transition(ch, ch // 2)  # 14 -> 7, 512ch (pre-pool is 14x14, 512ch)
        ch3_ms = ch // 2  # 512
        ch = ch // 2

        self.block4 = DenseBlock(block_config[3], ch, growth_rate=growth_rate, bn_size=bn_size)
        ch = self.block4.out_channels  # 1024
        self.se4 = SqueezeExcitation2d(ch)
        self.norm5 = nn.BatchNorm2d(ch)

        # Multi-scale Spatial Attention Pooling (14x14 + 7x7)
        self.bn3_ms = nn.BatchNorm2d(ch3_ms)
        self.pool3 = SpatialAttnPool2d(ch3_ms, hidden=64)
        self.pool4 = SpatialAttnPool2d(ch, hidden=64)

        self.fc = nn.Linear(ch3_ms + ch, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)
        # Re-zero final conv of SpatialAttnPool2d so pooling starts identically to GAP
        for pool in (self.pool3, self.pool4):
            nn.init.zeros_(pool.attn[-1].weight)
            nn.init.zeros_(pool.attn[-1].bias)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.trans1(self.se1(self.block1(x)))
        x = self.trans2(self.se2(self.block2(x)))
        x, f3_14 = self.trans3(self.se3(self.block3(x)), return_pre_pool=True)
        f4_7 = F.relu(self.norm5(self.se4(self.block4(x))), inplace=True)

        p3 = self.pool3(F.relu(self.bn3_ms(f3_14), inplace=True))  # (B, 512)
        p4 = self.pool4(f4_7)                                      # (B, 1024)
        return torch.cat([p3, p4], dim=1)                          # (B, 1536)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.extract_features(x))


def make_se_densenet121_112(num_classes: int, seed: int) -> SEDenseNet121MSAttn:
    torch.manual_seed(seed)
    return SEDenseNet121MSAttn(num_classes=num_classes)
