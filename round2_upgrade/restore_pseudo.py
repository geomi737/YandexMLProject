"""Rebuild Round 2 crops locally from committed hard labels and indexed proposals.

Run from the checkout with python -m round2_upgrade.restore_pseudo.
The surviving proposal generator writes p3, while the p2 manifests specify
their own seed and attempt counts. The original JPEGs have no reference hashes.
"""

import argparse
import hashlib
import io
import itertools
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from PIL import __version__ as pillow_version

REPO = Path(__file__).resolve().parents[1]
REVISION = "e5d37d1ae14566f34861134167b3609ba38d2ae1"
RUNS = "sampling_factory/self_training"
COUNTS = (2475, 2315, 2362)
PADDING = (124, 116, 104)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def blob(path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{REVISION}:{RUNS}/{path}"],
        cwd=REPO,
        env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL=""),
    )


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources(data):
    train = pd.read_csv(data / "train.csv").set_index("Id", verify_integrity=True)
    boxes = pd.read_csv(data / "train_crop_bouquets.csv").set_index(
        "Id", verify_integrity=True
    )
    labels = pd.read_csv(data / "classes.csv").sort_values("Target")
    require(labels.Target.tolist() == list(range(30)), "Invalid classes")
    members = (
        pd.read_csv(data / "train_bouquet_membership_onehot.csv")
        .set_index("Id", verify_integrity=True)
        .loc[train.index]
    )
    onehot = members.filter(regex="^bqt_")
    ids = boxes.loc[train.index, "bouquet_id"]
    require(
        onehot.isin([0, 1]).all().all() and onehot.sum(1).eq(1).all(), "Bad membership"
    )
    require(ids.equals(onehot.idxmax(1)), "Conflicting parent IDs")
    grouped = train.groupby(ids)
    require(grouped.fold.nunique().eq(1).all(), "Parent in multiple folds")
    allowed = members[["has_" + label for label in labels.label_id]]
    require(allowed.isin([0, 1]).all().all(), "Invalid membership flags")
    require(
        allowed.groupby(ids).nunique().eq(1).all().all(), "Inconsistent class flags"
    )
    src = (
        pd.read_csv(data / "train_bouquet_composition.csv")
        .set_index("bouquet_id", verify_integrity=True)
        .loc[grouped.fold.first().index, ["image_path", "width", "height"]]
    )
    src["source_fold"] = grouped.fold.first()
    root = (data / "bouquets" / "train").resolve(strict=True)
    paths = [(data / p).resolve(strict=True) for p in src.image_path]
    require(len(set(paths)) == len(src), "Shared source path")
    require(all(p.parent == root and p.is_file() for p in paths), "Invalid image path")
    src["source_sha256"] = [sha(p.read_bytes()) for p in paths]
    require(src.source_sha256.is_unique, "Duplicate source image")
    return src, allowed.groupby(ids).first()


def read_fold(data, fold, src, allowed):
    prefix = f"pseudo_round2/fold_{fold}"
    raw = blob(f"{prefix}/new_samples.csv")
    generation = blob(f"{prefix}/generation.json")
    meta = json.loads(generation)
    frame = pd.read_csv(io.BytesIO(raw))
    require(
        meta["val_fold"] == fold and meta["image_size"] == 112, "Incorrect fold or size"
    )
    require(len(frame) == meta["total_selected"] == COUNTS[fold], "Wrong sample count")
    require(
        frame.Id.is_unique and frame.fold.eq(3).all(),
        "Duplicate ID or wrong pseudo split",
    )
    require(frame.Target.isin(range(30)).all(), "Invalid pseudo class")
    counts = frame.Target.value_counts().to_dict()
    expected_counts = {int(k): v for k, v in meta["class_counts"].items()}
    require(counts == expected_counts, "Class counts changed")
    identifiers = frame.Id.str.extract(rf"^p2_f{fold}_(bqt_[0-9a-f]{{16}})_(\d+)$")
    require(not identifiers.isna().any().any(), "Invalid pseudo ID")
    frame["bouquet_id"] = identifiers[0]
    frame["attempt"] = identifiers[1].astype(int)
    require(
        frame.attempt.between(0, meta["attempts_per_bouquet"] - 1).all(),
        "Invalid attempt",
    )
    require(
        frame.bouquet_id.value_counts().max() <= meta["max_per_bouquet"],
        "Bouquet cap exceeded",
    )
    frame = frame.join(src, on="bouquet_id", validate="m:1")
    require(
        not frame.isna().any().any() and not frame.source_fold.eq(fold).any(),
        "Missing or held-out source",
    )
    flags = allowed.loc[frame.bouquet_id].to_numpy()
    require(
        flags[np.arange(len(frame)), frame.Target].all(),
        "Class absent from parent bouquet",
    )
    expected = {
        "validation_fold": fold,
        "pseudo_samples": len(frame),
        "pseudo_csv_sha256": sha(raw),
        "train_csv_sha256": sha((data / "train.csv").read_bytes()),
        "attributes_csv_sha256": sha((data / "train_attributes.csv").read_bytes()),
    }
    for model in ("ensemble_3fold_round2", "ensemble_3fold_densenet121_112_round2"):
        for seed in (42, 43):
            name = f"{model}/fold_{fold}_seed_{seed}/results.json"
            config = json.loads(blob(name))["config"]
            require(
                expected.items() <= config.items(),
                f"Input provenance mismatch in {name}",
            )
    return frame, raw, generation


def proposals(width, height, parent, meta):
    # Same draw order as sampling_factory/generate_fold_pseudo.py at REVISION.
    rng = random.Random(f"{meta['crop_seed']}:{meta['val_fold']}:{parent}")
    for _ in range(meta["attempts_per_bouquet"]):
        size = rng.uniform(0.07, 0.32) * min(width, height)
        aspect = rng.uniform(0.8, 1.25)
        w, h = max(1, round(size * aspect)), max(1, round(size / aspect))
        x, y = rng.randrange(width - w + 1), rng.randrange(height - h + 1)
        yield x, y, x + w, y + h


def iou(a, b):
    x, y, u, v = a
    left, top, right, bottom = b
    inter = max(0, min(u, right) - max(x, left)) * max(0, min(v, bottom) - max(y, top))
    return inter / ((u - x) * (v - y) + (right - left) * (bottom - top) - inter)


def restore(data, out, frame, raw, generation):
    meta = json.loads(generation)
    size = (meta["image_size"],) * 2
    images = out / "new_images"
    images.mkdir(parents=True)
    hashes = {}
    bounds = np.empty((len(frame), 4), dtype=int)
    pairs = 0
    for parent, rows in frame.groupby("bouquet_id"):
        first = rows.iloc[0]
        with Image.open(data / first.image_path) as source:
            rgb = ImageOps.exif_transpose(source).convert("RGB")
        require(
            rgb.size == (first.width, first.height), f"Invalid dimensions for {parent}"
        )
        boxes = list(proposals(*rgb.size, parent, meta))
        for a, b in itertools.combinations(rows.attempt, 2):
            require(
                iou(boxes[a], boxes[b]) <= meta["max_overlap_iou"],
                f"Overlap in {parent}",
            )
            pairs += 1
        for row in rows.itertuples():
            box = boxes[row.attempt]
            bounds[row.Index] = box
            tile = ImageOps.pad(
                rgb.crop(box), size, Image.Resampling.BILINEAR, color=PADDING
            )
            path = images / f"{row.Id}.jpg"
            with path.open("xb") as file:
                tile.save(file, format="JPEG", quality=95, subsampling=0)
            saved = path.read_bytes()
            with Image.open(io.BytesIO(saved)) as check:
                check.load()
                require(
                    check.format == "JPEG"
                    and check.mode == "RGB"
                    and check.size == size,
                    row.Id,
                )
            hashes[row.Id] = sha(saved)
    require(len(hashes) == len(frame), "Incomplete image bank")
    frame[["x_min", "y_min", "x_max", "y_max"]] = bounds
    frame["jpeg_sha256"] = frame.Id.map(hashes)
    frame.to_csv(out / "restored_boxes.csv", mode="x", index=False)
    for name, payload in (("generation.json", generation), ("new_samples.csv", raw)):
        with (out / name).open("xb") as file:
            file.write(payload)
    result = {
        "validation_fold": meta["val_fold"],
        "samples": len(frame),
        "seed": meta["crop_seed"],
        "parents": frame.bouquet_id.nunique(),
        "pairs_checked": pairs,
        "csv_sha256": sha(raw),
    }
    print(result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "flower-atlas-train")
    parser.add_argument(
        "--out", type=Path, default=REPO / "baseline_experiments/r2_pseudo_restored"
    )
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Choose an unused output directory: {args.out}")
    src, allowed = sources(args.data)
    folds = [read_fold(args.data, k, src, allowed) for k in range(3)]
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "revision": REVISION,
        "pillow": pillow_version,
        "padding": PADDING,
        "jpeg": {"quality": 95, "subsampling": 0},
        "limitation": (
            "Reconstructed proposals using the surviving p3 generator and p2 seed/IDs. "
            "Original JPEG hashes unavailable."
        ),
        "folds": [
            restore(args.data, args.out / f"fold_{k}", *fold)
            for k, fold in enumerate(folds)
        ],
    }
    with (args.out / "restoration.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)


if __name__ == "__main__":
    main()
