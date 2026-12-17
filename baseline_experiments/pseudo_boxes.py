"""Generate new candidate boxes from official training bouquets, independent of teachers."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

BOX = ["x_min", "y_min", "x_max", "y_max"]


def metadata(root):
    train = pd.read_csv(root / "train.csv").merge(
        pd.read_csv(root / "train_crop_bouquets.csv"), validate="1:1", how="left"
    )
    meta = pd.read_csv(root / "train_bouquet_composition.csv").set_index("bouquet_id")
    names = pd.read_csv(root / "classes.csv").sort_values("Target").label_id.tolist()
    if (
        train.isna().any().any()
        or train.groupby("bouquet_id").fold.nunique().max() != 1
    ):
        raise ValueError("Invalid bouquet split")
    return train, meta, names


def overlap(boxes, refs):
    lo = np.maximum(boxes[:, None, :2], refs[None, :, :2])
    hi = np.minimum(boxes[:, None, 2:], refs[None, :, 2:])
    area = lambda b: np.prod(b[:, 2:] - b[:, :2], axis=1)
    return np.maximum(hi - lo, 0).prod(2) / np.minimum(
        area(boxes)[:, None], area(refs)[None, :]
    )


def proposals(w, h, refs, rng):
    short = min(w, h)
    sizes = np.sqrt((refs[:, 2:] - refs[:, :2]).prod(1))
    candidates = []
    for side in sorted(
        set(
            np.rint(
                np.clip(
                    np.r_[
                        sizes[:, None].ravel() * 0.8,
                        sizes * 1.1,
                        short * np.array([0.09, 0.15, 0.23, 0.33]),
                    ],
                    40,
                    short * 0.65,
                )
            ).astype(int)
        )
    ):
        axes = [
            np.linspace(
                0, d - side, min(45, int(np.ceil((d - side) / (0.45 * side))) + 1)
            )
            .round()
            .astype(int)
            for d in (w, h)
        ]
        xy = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
        boxes = np.column_stack([xy, xy + side])
        boxes = boxes[overlap(boxes, refs).max(1) < 0.35]
        if len(boxes):
            candidates.append(
                boxes[rng.choice(len(boxes), min(85, len(boxes)), replace=False)]
            )
    return np.concatenate(candidates) if candidates else np.empty((0, 4), int)


def main(root, cache):
    cache.mkdir(parents=True, exist_ok=True)
    train, meta, _ = metadata(root)
    for i, (key, group) in enumerate(train.groupby("bouquet_id")):
        path = cache / (key + ".npz")
        if path.exists():
            continue
        row = meta.loc[key]
        with Image.open(root / row.image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        assert image.size == (row.width, row.height)
        boxes = proposals(
            *image.size, group[BOX].to_numpy(), np.random.default_rng(42 + i)
        )
        keep = []
        pixels = []
        for box in boxes:
            crop = np.asarray(
                image.crop(tuple(box)).resize((112, 112), Image.Resampling.BILINEAR)
            )
            center = crop[24:88, 24:88].astype(np.int16)
            if (
                center.std((0, 1)).mean() < 14
                or np.abs(np.diff(center, axis=0)).mean()
                + np.abs(np.diff(center, axis=1)).mean()
                < 9
            ):
                continue
            keep.append(box)
            pixels.append(crop)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            boxes=np.asarray(keep).reshape(-1, 4),
            pixels=np.asarray(pixels, dtype=np.uint8).reshape(-1, 112, 112, 3),
        )
        tmp.replace(path)
        if i % 100 == 0:
            print(i, key, len(keep), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    main(args.data, args.cache)
