import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.ops import SqueezeExcitation

from compact import compact_model


def build_architecture(name, classes):
    if name == "se":
        layers = list(compact_model(classes).children())
        for index, width in reversed(list(zip((6, 8, 10, 12), (32, 64, 128, 256)))):
            layers.insert(index, SqueezeExcitation(width, width // 8))
        return nn.Sequential(*layers)
    builders = {
        "wide": models.wide_resnet50_2,
        "convnext": models.convnext_tiny,
        "efficientnet": models.efficientnet_b0,
        "densenet": models.densenet121,
    }
    return builders[name](weights=None, num_classes=classes)


def mix_batch(images, method, rng):
    permutation = torch.randperm(len(images), device=images.device)
    fraction = rng.betavariate(0.4 if method == "mixup" else 1, 0.4 if method == "mixup" else 1)
    if method == "mixup":
        return images.lerp(images[permutation], 1 - fraction), permutation, fraction
    height, width = images.shape[-2:]
    side = (1 - fraction) ** 0.5
    x, y = rng.randrange(width), rng.randrange(height)
    dx, dy = round(width * side / 2), round(height * side / 2)
    left, right = max(0, x-dx), min(width, x+dx)
    top, bottom = max(0, y-dy), min(height, y+dy)
    mixed = images.clone()
    mixed[:, :, top:bottom, left:right] = images[permutation, :, top:bottom, left:right]
    fraction = 1 - (right-left) * (bottom-top) / (width * height)
    return mixed, permutation, fraction


def contrastive_loss(embedding, labels):
    features = F.normalize(embedding.float(), dim=1)
    similarity = features @ features.T / 0.12
    diagonal = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    positives = labels[:, None].eq(labels[None, :]) & ~diagonal
    log_probs = similarity - similarity.masked_fill(diagonal, -torch.inf).logsumexp(1, keepdim=True)
    total = log_probs.masked_fill(~positives, 0).sum(1)
    counts = positives.sum(1)
    return -(total / counts.clamp_min(1)).sum() / counts.gt(0).sum().clamp_min(1)
