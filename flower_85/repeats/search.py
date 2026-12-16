"""Scan each parent image for flowers similar to an annotated crop from that image."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..audit.run import DATA
from .extract import BOX, SIZE, descriptor, sources

OFFSETS = (np.arange(12) + 0.5) / 12


def intersection(a, b):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    corner = np.maximum(a[:, None, :2], b[None, :, :2])
    stop = np.minimum(a[:, None, 2:], b[None, :, 2:])
    return (stop - corner).clip(min=0).prod(2)


def iou(a, b):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    both = intersection(a, b)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return both / (area_a[:, None] + area_b[None, :] - both)


def grid(size, box):
    all_boxes = []
    for scale in (0.78, 1.02, 1.30):
        sides = np.maximum(28, np.rint((box[2:] - box[:2]) * scale)).astype(int)
        if (sides > size).any():
            continue
        x, y = np.meshgrid(
            *[
                np.arange(0, n - s + 1, max(s // 5, 6))
                for n, s in zip(size, sides, strict=True)
            ]
        )
        start = np.stack([x.ravel(), y.ravel()], 1)
        all_boxes.append(np.column_stack([start, start + sides]))
    if not all_boxes:
        return np.empty((0, 4), int)
    candidates = np.concatenate(all_boxes)
    return candidates[intersection(candidates, box)[:, 0] == 0]


def sample_hist(bins, boxes, ratio):
    """Approximate center-weighted overlap using a fixed 12x12 sampling lattice."""
    weight = 1 - (2 * OFFSETS - 1) ** 2
    mass = 0.3 + np.outer(weight, weight)
    mass = mass.ravel() / mass.sum()
    result = []
    for offset in range(0, len(boxes), 2048):
        block = boxes[offset : offset + 2048]
        left = (block[:, :2] * ratio)[:, :, None]
        wh = ((block[:, 2:] - block[:, :2]) * ratio)[:, :, None]
        xy = (left + wh * OFFSETS).astype(int)
        keys = bins[xy[:, 1, :, None], xy[:, 0, None, :]].reshape(len(block), -1)
        keys += np.arange(len(block))[:, None] * 64
        hist = np.bincount(
            keys.ravel(), np.tile(mass, len(block)), minlength=len(block) * 64
        )
        result.append(np.sqrt(hist.reshape(-1, 64)))
    return np.concatenate(result)


def best(score, boxes, limit):
    keep = []
    for i in np.argsort(-score, kind="stable"):
        if keep and iou(boxes[i], boxes[keep]).max() > 0.25:
            continue
        keep.append(i)
        if len(keep) == limit:
            break
    return np.asarray(keep, dtype=int)


def windows(im, annotations):
    boxes = annotations[BOX].to_numpy()
    preview = im.copy()
    preview.thumbnail((640, 640), Image.Resampling.BILINEAR)
    ratio = np.array(preview.size) / im.size
    bins = ((np.asarray(preview.convert("RGB"), dtype="int32") // 64) * [16, 4, 1]).sum(
        2
    )
    for index, box in zip(annotations.index, boxes, strict=True):
        coords = grid(im.size, box)
        if len(coords) == 0:
            continue
        hist = sample_hist(bins, np.vstack((box, coords)), ratio)
        score = hist[1:] @ hist[0]
        # Neither the target of the query nor the other boxes influence the ranking.
        top = best(score, coords, 12)
        for rank, i in enumerate(top):
            yield index, rank, coords[i], score[i], len(coords)


def run(out, limit):
    tr = sources().query("Target>=0")
    meta = pd.read_csv(DATA / "train_bouquet_composition.csv").set_index("bouquet_id")
    if tr.bouquet_id.nunique() != 892 or tr.image_path.nunique() != 892:
        raise ValueError("Missing or repeated source")
    out.mkdir(exist_ok=False, parents=True)
    fields = []
    desc = {}
    for j, (parent, group) in enumerate(tr.groupby("bouquet_id", sort=True)):
        if limit and j >= limit:
            break
        info = meta.loc[parent]
        with Image.open(DATA / info.image_path) as im:
            if im.size != (info.width, info.height):
                raise ValueError(f"Different size for {parent}")
            for idx, rank, box, score, count in windows(im, group):
                rgb = (
                    im.crop(tuple(box))
                    .convert("RGB")
                    .resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                )
                values = descriptor(np.asarray(rgb))
                for name, x in values.items():
                    desc.setdefault(name, []).append(x.astype("float32"))
                fields.append(
                    [
                        tr.at[idx, "Id"],
                        parent,
                        info.image_path,
                        tr.at[idx, "fold"],
                        rank,
                        *box,
                        score,
                        count,
                    ]
                )
        if (j + 1) % 100 == 0:
            print(j + 1, len(fields), flush=True)
    df = pd.DataFrame(
        fields,
        columns=[
            "template",
            "bouquet_id",
            "image_path",
            "fold",
            "rank",
            *BOX,
            "color",
            "windows",
        ],
    )
    df.insert(0, "Id", "repeat_" + df.template + "_" + df["rank"].astype(str))
    if not df.Id.is_unique:
        raise ValueError("Repeated proposal name")
    df.to_csv(out / "boxes.csv", mode="x", index=False)
    np.savez_compressed(out / "proposals.npz", ids=df.Id.to_numpy(str), **desc)
    print(
        "Selected",
        len(df),
        "examined",
        df.groupby("template").windows.first().sum(),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.out, args.limit)


if __name__ == "__main__":
    main()
