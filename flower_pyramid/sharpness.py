"""Training draws and an RGB-only detail filter shared with inference."""

import torch
import torch.nn.functional as F

SOFT, SHARP = 0.5, 1.75


def sharpness_factors(steps, batch, seed, probability):
    """Draw one factor per presentation, without shifting sampling or augmentation RNGs."""
    if not 0 <= probability <= 1:
        raise ValueError("Sharpness probability must be in [0, 1]")
    if probability == 0:
        return torch.ones(steps, batch)
    rng = torch.Generator().manual_seed(seed + 1)
    draw = torch.rand(steps, batch, generator=rng)
    t = draw * (2 / probability)
    # Equal probability of softening and sharpening, with different strengths.
    factors = torch.where(t < 1, SOFT + t * (1 - SOFT), 1 + (t - 1) * (SHARP - 1))
    return torch.where(draw < probability, factors, 1.0)


def adjust_sharpness(rgb, factors):
    """Scale high-frequency detail without adding dark borders to the RGB crop."""
    smooth = F.avg_pool2d(rgb, 3, stride=1, padding=1, count_include_pad=False)
    detail = rgb - smooth
    return (rgb + (factors[:, None, None, None] - 1) * detail).clamp(-1, 1)
