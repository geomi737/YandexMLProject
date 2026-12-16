"""Rotation-insensitive flower geometry from the pixels of a single JPEG."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter, map_coordinates
from threadpoolctl import threadpool_limits

from flower_pyramid.data import split

ROOT = Path("baseline_experiments/rethink_geometry")
DATA = Path("flower-atlas-train")
SIZE = 96
ANGLES = 128
RADII = np.arange(2, 46, 2, dtype=np.float32)
THETA = 2 * np.pi * np.arange(ANGLES, dtype=np.float32) / ANGLES


def frames():
    tr, va = split(DATA, 0)
    test = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    if not pd.Index(np.r_[tr.Id, va.Id, test.Id]).is_unique:
        raise ValueError("An ID belongs to multiple subsets")
    return tr, va, test


def candidates():
    """Precompute the local direction field around 13 possible flower centres."""
    shifts = (
        np.array(
            [(i, j) for i in range(-2, 3) for j in range(-2, 3) if i * i + j * j <= 4],
            dtype=np.float32,
        )
        * 7
    )
    axis = np.arange(1, SIZE, 3, dtype=np.float32) - (SIZE - 1) / 2
    dy = axis[None, :, None] - shifts[:, 0, None, None]
    dx = axis[None, None, :] - shifts[:, 1, None, None]
    radius = dx * dx + dy * dy
    weights = np.exp(-radius / 750) * (1 - np.exp(-radius / 20))
    return (
        shifts,
        weights,
        (dx * dx - dy * dy) / (radius + 1e-5),
        2 * dx * dy / (radius + 1e-5),
    )


CENTRES, WEIGHTS, COS2, SIN2 = candidates()


def centre(luminance):
    """Prefer a radial or concentric structure, gently favour the middle of the crop."""
    dy, dx = np.gradient(gaussian_filter(luminance, 1.1))
    dx, dy = dx[1::3, 1::3], dy[1::3, 1::3]
    # Dot product of doubled orientations, insensitive to gradient sign.
    alignment = (dx * dx - dy * dy) * COS2 + 2 * dx * dy * SIN2
    energy = WEIGHTS * (dx * dx + dy * dy + 1e-5)
    strength = (WEIGHTS * alignment).sum((1, 2)) / energy.sum((1, 2))
    score = np.abs(strength) - 0.0004 * (CENTRES**2).sum(1)
    w = np.exp(22 * (score - score.max()))
    return (SIZE - 1) / 2 + w @ CENTRES / w.sum()


def control(x):
    """A low-cost colour and local texture predictor without angular coordinates."""
    features = []
    for channel in x:
        for area in (channel, channel[24:-24, 24:-24]):
            features.extend(np.quantile(area, [0.05, 0.25, 0.5, 0.75, 0.95]))
            features.extend([area.mean(), area.std()])
            for d in (1, 3, 8):
                diff = np.abs(area[:, d:] - area[:, :-d])
                vert = np.abs(area[d:] - area[:-d])
                features.extend(
                    [(diff.mean() + vert.mean()) / 2, (diff.std() + vert.std()) / 2]
                )
    return np.asarray(features, np.float32)


def spectrum(x, origin):
    """Fourier amplitudes and cross-radius phase coherence on concentric rings."""
    coords = np.stack(
        [
            origin[0] + RADII[:, None] * np.sin(THETA),
            origin[1] + RADII[:, None] * np.cos(THETA),
        ]
    )
    ring = np.stack([map_coordinates(c, coords, order=1, mode="reflect") for c in x])
    fft = rfft(ring, axis=-1, workers=1)[:, :, 1:33] / ANGLES
    power = np.abs(fft) ** 2
    features = []
    for first, last in ((0, 6), (6, 14), (14, 22)):
        coeff = fft[:, first:last]
        strength = power[:, first:last].mean(1)
        # A regular ring of similarly spaced petals gives peaks at particular
        # angular frequencies. Coincident peaks across radii suggest spokes.
        signature = np.concatenate(
            [strength[:, :12], strength[:, 12:].reshape(3, 5, 4).sum(2)], 1
        )
        signature = np.sqrt(signature / (1e-5 + signature.sum(1, keepdims=True)))
        coherence = np.abs(coeff.mean(1)) ** 2
        for section in (slice(0, 3), slice(3, 9), slice(9, 17), slice(17, 32)):
            features.append(
                coherence[:, section].sum(1) / (1e-5 + strength[:, section].sum(1))
            )
        annulus = ring[:, first:last]
        variation = np.diff(annulus.mean(2), axis=1)
        features.extend(
            [
                signature.ravel(),
                annulus.mean((1, 2)) - ring.mean((1, 2)),
                annulus.std((1, 2)),
                np.abs(variation).mean(1),
                np.abs(np.diff(annulus, axis=1)).mean((1, 2)),
            ]
        )
    return np.concatenate(features).astype(np.float32)


def channels(rgb):
    rgb = rgb.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    r, g, b = np.asarray(rgb, np.float32).transpose(2, 0, 1) / 255
    return np.stack([0.3 * r + 0.6 * g + 0.1 * b, r - g, (r + g) / 2 - b])


def describe(rgb):
    x = channels(rgb)
    origin = centre(x[0])
    return control(x), spectrum(x, origin), origin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    tr, va, te = frames()
    args.out.mkdir(parents=True, exist_ok=False)
    ids, values = [], []
    for frame, folder in [(tr, "train"), (va, "train"), (te, "kaggle_test")]:
        for identifier in frame.Id:
            with Image.open(DATA / folder / f"{identifier}.jpg") as raw:
                values.append(describe(ImageOps.exif_transpose(raw)))
            ids.append(identifier)
            if len(ids) % 500 == 0:
                print("JPEG", len(ids), flush=True)
    low, rings, origins = [np.stack(items) for items in zip(*values, strict=True)]
    if not all(np.isfinite(a).all() for a in (low, rings, origins)):
        raise ValueError("Invalid features")
    np.savez_compressed(
        args.out / "rings.npz",
        ids=np.asarray(ids),
        low=low,
        rings=rings,
        origins=origins,
    )
    print("Control and angular features", low.shape, rings.shape)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
