import torch
from torch import nn
from torch.nn import functional as F


def center_view(images):
    margin = images.shape[-1] // 8
    return F.interpolate(images[..., margin:-margin, margin:-margin],
                         size=images.shape[-2:], mode="bilinear", align_corners=False)


class FlowerViews(nn.Module):
    def __init__(self, backbone, multiscale, intermediate):
        super().__init__()
        self.early = backbone[:10]
        self.late = backbone[10:-3]
        self.multiscale = multiscale
        self.intermediate = intermediate
        self.classifier = nn.Linear((256 + 128 * intermediate) * (1 + multiscale),
                                    backbone[-1].out_features)

    def features(self, images):
        early = self.early(images)
        late = self.late(early).mean((2, 3))
        return torch.cat((early.mean((2, 3)), late), 1) if self.intermediate else late

    def forward(self, images):
        features = self.features(images)
        if self.multiscale:
            features = torch.cat((features, self.features(center_view(images))), 1)
        return self.classifier(features)
