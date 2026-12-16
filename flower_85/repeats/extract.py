"""Describe flower crops and non-overlapping proposals using only training bouquets."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from ..audit.run import DATA, split

ROOT = Path("baseline_experiments")
SIZE = 48
BOX = ["left", "top", "right", "bottom"]
Y, X = np.mgrid[:SIZE, :SIZE].astype("float32") + 0.5 - SIZE / 2
R = np.hypot(X, Y)
REGIONS = [np.ones_like(R), np.exp(-0.5 * (R / 10) ** 2)]


def sources():
    ids, _, _ = split()
    tr = pd.read_csv(DATA / "train.csv").set_index("Id").loc[ids].reset_index()
    tr = tr.merge(
        pd.read_csv(DATA / "train_crop_bouquets.csv"), validate="1:1", on="Id"
    )
    tr = tr.rename(
        columns=dict(zip(["x_min", "y_min", "x_max", "y_max"], BOX, strict=True))
    )
    catalogue = pd.read_csv(
        DATA / "train_bouquet_composition.csv", usecols=["bouquet_id", "image_path"]
    )
    tr = tr.merge(catalogue, on="bouquet_id", validate="m:1")
    fresh = pd.read_csv(ROOT / "rethink_harvest/rebuilt_from_bouquets.csv")
    if (
        not fresh.source.eq("fresh").all()
        or not fresh.Id.is_unique
        or not fresh.sha256.str.fullmatch("[a-f0-9]{64}").all()
    ):
        raise ValueError("Invalid proposal manifest")
    # Drop every member of duplicate sets, even across internal partitions.
    fresh = fresh[~fresh.sha256.duplicated(keep=False)].copy()
    fresh["Target"] = -1
    sources = tr[["bouquet_id", "image_path", "fold"]].drop_duplicates()
    ref = sources.set_index("bouquet_id", verify_integrity=True).loc[fresh.bouquet_id]
    for k in ["fold", "image_path"]:
        np.testing.assert_array_equal(ref[k], fresh[k])
    if not all(
        name.startswith("new_" + parent + "_")
        for name, parent in zip(fresh.Id, fresh.bouquet_id, strict=True)
    ):
        raise ValueError("Proposal parent mismatch")
    frame = pd.concat([tr, fresh], ignore_index=True)
    if (
        frame.groupby("image_path").fold.nunique().max() != 1
        or not frame.Id.is_unique
        or len(tr) != 2287
        or set(frame.fold) != {1, 2}
        or not ((frame.right > frame.left) & (frame.bottom > frame.top)).all()
    ):
        raise ValueError("Expected distinct crops from training groups only")
    return frame


def descriptor(rgb):
    a = rgb.astype("float32") / 255.0
    red, green, blue = a.transpose(2, 0, 1)
    hue_x = red - 0.5 * (green + blue)
    hue_y = 0.8660254 * (green - blue)
    sat = np.hypot(hue_x, hue_y)
    hue = np.arctan2(hue_y, hue_x)
    lum = 0.299 * red + 0.587 * green + 0.114 * blue
    dy, dx = np.gradient(lum)
    mag = np.hypot(dx, dy)
    align = np.abs(dx * X + dy * Y) / (R * mag + 1e-5)
    texture = np.abs(np.gradient(dx, axis=1) + np.gradient(dy, axis=0))
    colors = (red, green, blue, hue_x, hue_y, sat, lum, mag, texture)
    hist = {}
    stats = []
    for j, w in enumerate(REGIONS):
        indexes = [
            ("rgb", 216, ((rgb.astype("int32") * 6 // 256) * [36, 6, 1]).sum(2), w),
            (
                "hue",
                24,
                ((hue + np.pi) * (24 / (2 * np.pi))).astype(int) % 24,
                w * (0.01 + sat),
            ),
            ("radial", 8, (align * 8).astype(int).clip(0, 7), w * mag),
            ("brightness", 16, (lum * 16).astype(int).clip(0, 15), w),
            ("edges", 16, (mag * 50).astype(int).clip(0, 15), w),
        ]
        for name, n, k, weights in indexes:
            h = np.bincount(k.ravel(), weights=weights.ravel(), minlength=n)
            hist[f"{name}{j}"] = h / max(1e-8, h.sum())
        for c in colors:
            mean = (c * w).sum() / w.sum()
            std = np.sqrt((((c - mean) ** 2) * w).sum() / w.sum())
            stats.extend((mean, std))
    hist["stats"] = np.array(stats)
    return hist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = sources()
    args.out.mkdir(parents=True, exist_ok=False)
    desc = {}
    digests = []
    for i, row in enumerate(rows.itertuples()):
        folder = DATA / "train" if row.Target >= 0 else ROOT / "sweep_v2/pseudo_images"
        blob = (folder / (row.Id + ".jpg")).read_bytes()
        sha = hashlib.sha256(blob).hexdigest()
        if row.Target < 0 and sha != row.sha256:
            raise ValueError(f"Different proposal {row.Id}")
        digests.append(sha)
        with Image.open(io.BytesIO(blob)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            value = descriptor(
                np.asarray(rgb.resize((SIZE, SIZE), Image.Resampling.BILINEAR))
            )
        for name, x in value.items():
            if name not in desc:
                desc[name] = np.empty((len(rows), len(x)), dtype="float32")
            desc[name][i] = x
        if (i + 1) % 2000 == 0:
            print(i + 1, flush=True)
    rows["sha256"] = digests
    if rows.groupby("sha256").fold.nunique().max() != 1:
        raise ValueError("Duplicate crosses training folds")
    rows.to_csv(args.out / "sources.csv", index=False, mode="x")
    np.savez_compressed(args.out / "features.npz", ids=rows.Id.to_numpy(str), **desc)
    print(len(rows), rows.bouquet_id.nunique(), flush=True)


if __name__ == "__main__":
    main()
