"""Round 2 DenseNet-121-112 with the parallel heads from e5d37d1a."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import densenet121

ATTR_SIZES = {"object_type": 6, "arrangement_type": 2, "difficulty": 3}


class DenseNet112(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        self.backbone = densenet121(weights=None, num_classes=30)

        # Construct both convolutions before resetting either to match the team's RNG.
        c1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        c2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False)
        for conv in (c1, c2):
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
        self.backbone.features.conv0 = nn.Sequential(
            c1, nn.BatchNorm2d(32), nn.ReLU(inplace=True), c2
        )
        self.backbone.features.pool0 = nn.Identity()

        dim = self.backbone.classifier.in_features
        self.aux_heads = nn.ModuleDict(
            {name: nn.Linear(dim, size) for name, size in ATTR_SIZES.items()}
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.backbone.features(x), inplace=True)
        return F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)

    def forward(self, x: torch.Tensor, *, return_aux: bool = False):
        features = self.extract_features(x)
        logits = self.backbone.classifier(features).float()
        if return_aux:
            return logits, {
                name: head(features).float() for name, head in self.aux_heads.items()
            }
        return logits


def build(seed: int = 43) -> DenseNet112:
    return DenseNet112(seed)
