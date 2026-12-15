"""Reproduce the 'fresh' windows of sampling_factory.sweep_pseudo from original bouquets."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .train import DATA, ROOT, frames


def windows(width, height, boxes, rng):
    typical = np.median(np.sqrt(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)))
    for j in range(14):
        side = int(
            np.clip(typical * rng.uniform(0.8, 1.35), 36, min(width, height) * 0.6)
        )
        origin = boxes[j % len(boxes)].reshape(2, 2).mean(0)
        center = origin + rng.normal(size=2) * typical * 0.95
        lo = np.clip(center - side / 2, 0, [width - side, height - side]).astype(int)
        hi = lo + side
        overlap = np.maximum(
            0, np.minimum(hi, boxes[:, 2:]) - np.maximum(lo, boxes[:, :2])
        ).prod(1)
        area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        if (overlap / (side**2 + area - overlap) > 0.45).any():
            continue
        yield j, (*lo, *hi)
        boxes = np.vstack([boxes, [*lo, *hi]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "sweep_v2")
    parser.add_argument(
        "--verify",
        type=Path,
        help="Check existing JPEGs and save a new manifest instead of writing new crops",
    )
    args = parser.parse_args()
    tr, va, _ = frames(0)
    if args.verify:
        if args.verify.exists():
            raise FileExistsError(args.verify)
        reference = (
            pd.read_csv(args.out / "candidates.csv")
            .query("source=='fresh'")
            .reset_index(drop=True)
        )
    else:
        args.out.mkdir(exist_ok=False, parents=True)
        (args.out / "pseudo_images").mkdir()
    # Preserve the box CSV order, which determines the RNG sequence.
    rows = pd.read_csv(DATA / "train_crop_bouquets.csv").merge(
        tr[["Id", "fold", "image_path"]], on="Id", validate="1:1"
    )
    if len(rows) != len(tr) or set(rows.image_path) & set(va.image_path):
        raise ValueError("Invalid training sources")
    rng = np.random.default_rng(832)
    records = []
    for bouquet, part in rows.groupby("bouquet_id"):
        row = part.iloc[0]
        boxes = part[["x_min", "y_min", "x_max", "y_max"]].to_numpy()
        seen = set()
        with Image.open(DATA / row.image_path) as source:
            for j, bounds in windows(*source.size, boxes, rng):
                ident = f"new_{bouquet}_{j}"
                rgb = source.crop(bounds).convert("RGB")
                tiny = np.array(rgb.resize((9, 8))).astype(int)
                key = (
                    np.packbits(tiny[:, 1:].mean(2) > tiny[:, :-1].mean(2)).tobytes(),
                    tuple(tiny.mean((0, 1)).astype(int) // 16),
                )
                if key in seen:
                    continue
                seen.add(key)
                rgb.thumbnail((256, 256))
                encoded = io.BytesIO()
                rgb.save(encoded, format="JPEG", quality=95)
                payload = encoded.getvalue()
                dest = args.out / "pseudo_images" / (ident + ".jpg")
                if args.verify:
                    if dest.read_bytes() != payload:
                        raise ValueError(f"Different source crop: {ident}")
                else:
                    with dest.open("xb") as f:
                        f.write(payload)
                records.append(
                    (
                        ident,
                        bouquet,
                        row.fold,
                        "fresh",
                        row.image_path,
                        *bounds,
                        hashlib.sha256(payload).hexdigest(),
                    )
                )
    table = pd.DataFrame(
        records,
        columns=[
            "Id",
            "bouquet_id",
            "fold",
            "source",
            "image_path",
            "left",
            "top",
            "right",
            "bottom",
            "sha256",
        ],
    )
    short = table[["Id", "bouquet_id", "fold", "source"]]
    if args.verify:
        pd.testing.assert_frame_equal(short, reference)
    else:
        short.to_csv(args.out / "candidates.csv", index=False, mode="x")
    table.to_csv(args.verify or args.out / "manifest.csv", index=False, mode="x")
    print(len(table), "crops from", table.bouquet_id.nunique(), "training bouquets")


if __name__ == "__main__":
    main()
