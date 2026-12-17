"""A single RGB encoder with cross-scale attention and local texture statistics."""

import torch
import torch.nn.functional as F
from torch import nn

MODELS = ("resnet18", "pyramid", "pyramid_box")


def conv(cin, cout, kernel=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


class Stage(nn.Module):
    """Keep the incoming map and all intermediate receptive fields until fusion."""

    def __init__(self, cin, width, cout, depth):
        super().__init__()
        self.layers = nn.ModuleList(
            conv(cin if i == 0 else width, width) for i in range(depth)
        )
        self.mix = conv(cin + depth * width, cout, 1)

    def forward(self, x):
        branches = [F.avg_pool2d(x, 2)]
        for layer in self.layers:
            branches.append(layer(branches[-1]))
        return self.mix(torch.cat(branches, dim=1))


class FlowerPyramid(nn.Module):
    def __init__(self, classes=30):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 32), conv(32, 48))
        self.edges = Stage(48, 48, 96, 2)
        self.petals = Stage(96, 96, 160, 3)
        self.parts = Stage(160, 160, 288, 4)
        self.shape = Stage(288, 256, 448, 3)

        self.fine = conv(160, 64, 1)
        self.middle = conv(288, 128, 1)
        self.coarse = conv(448, 128, 1)
        self.fuse = conv(64 + 128 + 128, 256, 1)
        self.score = nn.Conv2d(256, 1, 1, bias=False)
        nn.init.zeros_(self.score.weight)
        # Shape, local appearance and local contrast.
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(448 + 256 * 2), nn.Linear(448 + 256 * 2, classes)
        )

    def forward(self, rgb):
        fine = self.petals(self.edges(self.stem(rgb)))
        mid = self.parts(fine)
        coarse = self.shape(mid)
        detail = self.fine(F.avg_pool2d(fine, 2))
        context = F.interpolate(
            self.coarse(coarse),
            size=mid.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        local = self.fuse(torch.cat((detail, self.middle(mid), context), 1))
        logits = self.score(local).float()
        attention = logits.flatten(2).softmax(-1).view_as(logits)

        # Both moments are accumulated in fp32, including under autocast.
        features = local.float()
        mean = (attention * features).sum((2, 3))
        variance = (attention * (features - mean[:, :, None, None]).square()).sum(
            (2, 3)
        )
        descriptor = torch.cat(
            (coarse.float().mean((2, 3)), mean, (variance + 1e-5).sqrt()), 1
        )
        return self.classifier(descriptor), attention


class Control(nn.Module):
    """Only this optional reference uses code from the existing repository."""

    def __init__(self, seed):
        super().__init__()
        from sampling_factory.multitask_support import make_model_pool_after_each_layer

        self.model = make_model_pool_after_each_layer(30, seed, dropout=0.0)

    def forward(self, rgb):
        return self.model(rgb), None


def build(name, seed):
    if name not in MODELS:
        raise ValueError(f"Unknown architecture: {name}")
    torch.manual_seed(seed)
    return Control(seed) if name == "resnet18" else FlowerPyramid()


def outside_box(attention, box):
    """Soft penalty. All pixels of the target rectangle are equally eligible."""
    coverage = F.adaptive_avg_pool2d(box.float(), attention.shape[-2:])
    active = coverage.sum((1, 2, 3)) > 0
    mass = (attention * coverage).sum((1, 2, 3))
    return ((1 - mass) * active).sum() / active.sum().clamp_min(1)
