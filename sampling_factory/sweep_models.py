"""Alternative encoders and supervised metric objectives for the flower experiments."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.convnext import CNBlockConfig, ConvNeXt
from torchvision.models.resnet import BasicBlock


class Gate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c // 8, 1),
            nn.ReLU(),
            nn.Conv2d(c // 8, c, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x * (2 * self.net(x).sigmoid())


def spatial(m, x):
    x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    return m.layer4(m.layer3(m.layer2(m.layer1(x))))


class Detail(nn.Module):
    """Shared encoder. A learned spatial distribution centers a second, smaller field of view."""

    def __init__(self, backbone):
        super().__init__()
        self.encoder = backbone
        self.fc = backbone.fc
        backbone.fc = nn.Identity()
        self.attn = nn.Conv2d(512, 1, 1)
        nn.init.zeros_(self.attn.weight)
        nn.init.zeros_(self.attn.bias)
        self.mix = nn.Parameter(torch.tensor(-1.5))

    def forward(self, x):
        f = spatial(self.encoder, x)
        strength = f.float().square().mean(1, keepdim=True)
        saliency = self.attn(f).float() + strength / strength.mean(
            (2, 3), keepdim=True
        ).clamp_min(1e-5)
        weights = saliency.flatten(2).softmax(-1)
        grid = F.affine_grid(
            torch.eye(2, 3, device=x.device).expand(len(x), 2, 3),
            f.shape,
            align_corners=False,
        )
        center = (
            (weights.transpose(1, 2) * grid.flatten(1, 2)).sum(1).clamp(-0.32, 0.32)
        )
        theta = torch.cat(
            [
                0.68 * torch.eye(2, device=x.device).expand(len(x), 2, 2),
                center.unsqueeze(2),
            ],
            2,
        )
        patch = F.grid_sample(
            x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False
        )
        detail = spatial(self.encoder, patch).mean((2, 3))
        return self.fc(
            torch.lerp(f.mean((2, 3)).float(), detail.float(), self.mix.sigmoid())
        )


class Small(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind == "convnext":
            m = ConvNeXt(
                [
                    CNBlockConfig(48, 96, 2),
                    CNBlockConfig(96, 192, 2),
                    CNBlockConfig(192, 384, 4),
                    CNBlockConfig(384, None, 2),
                ],
                stochastic_depth_prob=0.08,
                num_classes=30,
            )
            self.features = nn.Sequential(
                m.features, m.avgpool, m.classifier[0], nn.Flatten()
            )
            self.fc = m.classifier[-1]
        else:
            layers = [
                nn.Conv2d(3, 48, 3, padding=1, bias=False),
                nn.BatchNorm2d(48),
                nn.ReLU(),
            ]
            c = 48
            for width in (96, 192, 384):
                shortcut = nn.Sequential(
                    nn.Conv2d(c, width, 1, 2, bias=False), nn.BatchNorm2d(width)
                )
                layers.extend(
                    [
                        BasicBlock(c, width, stride=2, downsample=shortcut),
                        BasicBlock(width, width),
                    ]
                )
                c = width
            self.features = nn.Sequential(
                *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten()
            )
            self.fc = nn.Linear(c, 30)

    def forward(self, x):
        return self.fc(self.features(x))


class Conditioned(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.encoder = backbone
        self.attrs = nn.ModuleList(nn.Linear(512, n) for n in (6, 2, 3))
        self.fc = nn.Linear(523, 30)
        with torch.no_grad():
            self.fc.weight[:, :512].copy_(backbone.fc.weight)
            self.fc.weight[:, 512:].zero_()
            self.fc.bias.copy_(backbone.fc.bias)
        backbone.fc = nn.Identity()

    def forward(self, x, return_attrs=False):
        f = self.encoder(x)
        attrs = [head(f) for head in self.attrs]
        logits = self.fc(torch.cat([f, *(z.softmax(1) for z in attrs)], 1))
        return (logits, attrs) if return_attrs else logits


def add_se(m):
    for i, c in enumerate((64, 128, 256, 512), 1):
        stage = getattr(m, f"layer{i}")
        for j in (0, 1):
            stage[j] = nn.Sequential(stage[j], Gate(c))
    return m


def build(kind, seed=137, warm=None):
    from .flower_sweep import base_model

    torch.manual_seed(seed)
    if kind in ("wide", "convnext"):
        if warm is not None:
            raise ValueError("Incompatible initialization")
        return Small(kind)
    m = base_model(seed)
    if warm is not None:
        m.load_state_dict(warm)
    if kind == "detail":
        return Detail(m)
    if kind == "linear":
        return Conditioned(m)
    if kind == "se":
        return add_se(m)
    elif kind != "base":
        raise ValueError(kind)
    return m


def metric_loss(kind, features, weights, y):
    z = F.normalize(features.float())
    if kind == "arc":
        cos = F.linear(z, F.normalize(weights.float())).clamp(-0.99999, 0.99999)
        mask = F.one_hot(y, 30).bool()
        return F.cross_entropy(
            24 * torch.where(mask, (cos.acos() + 0.18).cos(), cos), y
        )
    sim = z @ z.T
    other = ~torch.eye(len(y), dtype=torch.bool, device=y.device)
    pos = (y[:, None] == y[None, :]) & other
    neg = y[:, None] != y[None, :]
    ok = pos.any(1) & neg.any(1)
    if not ok.any():
        return z.sum() * 0
    if kind == "hard":
        return F.relu(
            0.12
            + sim.masked_fill(~neg, -2).max(1).values
            - sim.masked_fill(~pos, 2).min(1).values
        )[ok].mean()
    if kind != "supcon":
        raise ValueError(kind)
    logp = (sim / 0.10).masked_fill(~other, -1e5).log_softmax(1)
    return (-(logp * pos).sum(1) / pos.sum(1).clamp_min(1))[ok].mean()
