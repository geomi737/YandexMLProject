"""Read-only checks of the training instances. Other classifiers do not assign labels."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.run import DATA, split

ROOT = Path("baseline_experiments")


def other_votes(extra, path):
    with np.load(path) as pack:
        ix = pd.Index(pack["ids"])
        pos = ix.get_indexer(extra.Id)
        if (pos < 0).any() or not ix.is_unique:
            raise ValueError("Incomplete diagnostic predictions")
        prob = pack["p"][pos]
    np.testing.assert_allclose(prob.sum(2), 1, atol=1e-5)
    if prob.shape != (len(extra), 4, 30):
        raise ValueError("Invalid prediction shape")
    return prob.mean(1).argmax(1)


def check(folder):
    train, val, test = split()
    extra = pd.read_csv(folder / "selected.csv")
    tr = pd.read_csv(DATA / "train.csv").merge(
        pd.read_csv(DATA / "train_crop_bouquets.csv"), validate="1:1"
    )
    tr = tr.merge(pd.read_csv(DATA / "train_attributes.csv"), validate="1:1")
    tr = tr.set_index("Id").loc[train]
    for col in ["Target", "dataset_tag", "bouquet_id", "fold"]:
        np.testing.assert_array_equal(extra[col], tr.loc[extra.template, col])
    source = pd.read_csv(DATA / "train_bouquet_composition.csv").set_index(
        "bouquet_id", verify_integrity=True
    )
    meta = source.loc[extra.bouquet_id]
    np.testing.assert_array_equal(extra.image_path, meta.image_path)
    if set(extra.image_path) & set(source.loc[val.bouquet_id].image_path) or set(
        extra.bouquet_id
    ) & set(val.bouquet_id):
        raise ValueError("Holdout parent present")
    boxes = np.array([extra.left, extra.top, extra.right, extra.bottom]).T
    if (
        (boxes[:, :2] < 0).any()
        or (boxes[:, 2:] <= boxes[:, :2]).any()
        or (boxes[:, 2:] > meta[["width", "height"]].values).any()
    ):
        raise ValueError("Invalid crop bounds")
    if not extra.Id.is_unique or not extra.sha256.is_unique:
        raise ValueError("Duplicate crop")
    lookup = set(extra.sha256)
    for ids, sub in [(train, "train"), (val.Id, "train"), (test, "kaggle_test")]:
        for key in ids:
            if (
                hashlib.sha256((DATA / sub / (key + ".jpg")).read_bytes()).hexdigest()
                in lookup
            ):
                raise ValueError("Repeated JPEG")
    gt = {
        k: g[["x_min", "y_min", "x_max", "y_max"]].values.tolist()
        for k, g in tr.groupby("bouquet_id")
    }
    for r in extra.itertuples():
        if (
            hashlib.sha256(
                (ROOT / "sweep_v2/pseudo_images" / (r.Id + ".jpg")).read_bytes()
            ).hexdigest()
            != r.sha256
        ):
            raise ValueError("Incorrect hash")
        for x, y, u, v in gt[r.bouquet_id]:
            inter = max(0, min(r.right, u) - max(r.left, x)) * max(
                0, min(r.bottom, v) - max(r.top, y)
            )
            union = (u - x) * (v - y) + (r.right - r.left) * (r.bottom - r.top) - inter
            if 5 * inter > union or (
                2 * x <= r.left + r.right < 2 * u and 2 * y <= r.top + r.bottom < 2 * v
            ):
                raise ValueError("Excessive overlap")
        gt[r.bouquet_id].append([r.left, r.top, r.right, r.bottom])
    harvest = ROOT / "rethink_harvest"
    old = pd.read_csv(harvest / "selected.csv").set_index("Id", verify_integrity=True)
    extra["patch_agree"] = (
        other_votes(extra, harvest / "predictions.npz") == extra.Target
    )
    extra["previous"] = extra.Id.isin(old.index)
    extra["both_agree"] = extra.previous & (
        extra.Target.to_numpy() == old.Target.reindex(extra.Id).to_numpy()
    )
    stats = extra.groupby("dataset_tag").agg(
        crops=("Id", "size"),
        bouquets=("bouquet_id", "nunique"),
        species=("Target", "nunique"),
        patch_agree=("patch_agree", "sum"),
        previous=("previous", "sum"),
        same_target=("both_agree", "sum"),
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "f85_mine_all")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.folder)
    print(result.to_string())
    result.to_csv(args.out, mode="x")
