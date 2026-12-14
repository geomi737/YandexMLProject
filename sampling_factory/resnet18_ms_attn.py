"""Modified ResNet-18 (3x3 stem + AvgPool) with Multi-Scale (14x14 + 7x7) Spatial Attention Pooling.

Pure ablation over our baseline `resnet18` (`make_model_pool_after_each_layer`):
- Exact same convolutional backbone and initialization
- Replaces blind GAP(7x7) with two Spatial Attention Pooling heads on layer3 (14x14) and layer4 (7x7)
- Zero-initialized attention logits so training starts identically to GAP and smoothly learns to
  focus on the target flower while suppressing border background / neighboring flowers.
"""

import torch
from torch import nn
from torch.nn import functional as F

from sampling_factory.no_maxpool import make_model_pool_after_each_layer


class SpatialAttnPool2d(nn.Module):
    def __init__(self, channels: int, hidden: int = 64):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )
        # Start identically to uniform GAP
        nn.init.zeros_(self.attn[-1].weight)
        nn.init.zeros_(self.attn[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        scores = self.attn(x).reshape(b, 1, h * w)
        weights = F.softmax(scores, dim=-1)
        feats = x.reshape(b, c, h * w)
        return (feats * weights).sum(dim=-1)


class ResNet18MSAttn(nn.Module):
    def __init__(self, num_classes: int = 30, seed: int = 42, dropout: float = 0.0):
        super().__init__()
        self.net = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
        # Replace unused original fc with Identity so no dead parameters remain
        self.net.fc = nn.Identity()

        self.pool3 = SpatialAttnPool2d(256, hidden=64)
        self.pool4 = SpatialAttnPool2d(512, hidden=64)
        self.norm3 = nn.LayerNorm(256)
        self.norm4 = nn.LayerNorm(512)
        self.fc = nn.Linear(256 + 512, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        m = self.net
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer1(x)
        x = m.layer2(x)
        f3 = m.layer3(x)   # (B, 256, 14, 14)
        f4 = m.layer4(f3)  # (B, 512,  7,  7)
        p3 = self.norm3(self.pool3(f3))
        p4 = self.norm4(self.pool4(f4))
        return torch.cat([p3, p4], dim=1)  # (B, 768)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.extract_features(x))


def make_resnet18_ms_attn(num_classes: int, seed: int, dropout: float = 0.0) -> ResNet18MSAttn:
    torch.manual_seed(seed)
    return ResNet18MSAttn(num_classes=num_classes, seed=seed, dropout=dropout)
