"""Use the crop's native pixel area conditional on the predicted object type."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from flower_rethink.train import ROOT, frames

from ..evaluate import baseline
from .score import report, source_gate
from .train import DIGEST

TYPES = ["bract", "bud", "flower", "foliage", "inflorescence", "other"]
GRID = (np.inf, 100, 30, 10, 3, 1)
BINS = 4


def normalize(x):
    return x / x.sum(-1, keepdims=True)


def shrink(counts, prior, strength):
    if np.isinf(strength):
        return np.broadcast_to(prior, counts.shape)
    return normalize(counts + strength * prior)


def fit(train, type_strength, size_strength):
    """Return two conditional distributions and their source-blind/class-blind nulls."""
    if not set(train.fold).issubset({1, 2}) or not train.object_type.isin(TYPES).all():
        raise ValueError("Unexpected fold or type")
    cid = train.Target.to_numpy()
    kind = pd.Categorical(train.object_type, categories=TYPES).codes
    std = train.dataset_tag.eq("standard").to_numpy()
    boundaries = np.quantile(train.area[std], np.arange(1, BINS) / BINS)
    bins = np.searchsorted(boundaries, train.area[std])
    total = np.zeros((30, len(TYPES)))
    counts = np.zeros((*total.shape, BINS))
    np.add.at(total, (cid, kind), 1)
    np.add.at(counts, (cid[std], kind[std], bins), 1)
    pooled_type = normalize(total + 0.5)
    pooled_size = normalize(counts.sum(0) + 1)
    by_type = shrink(counts.sum(2), pooled_type, type_strength)
    by_size = shrink(counts, pooled_size, size_strength)
    return boundaries, pooled_type, by_type, pooled_size, by_size


def select(train):
    """Choose pseudocounts by macro log loss on held-out training bouquets only."""
    if set(train.fold) != {1, 2}:
        raise ValueError("Selection requires folds 1 and 2 only")
    rows = []
    for k in (1, 2):
        base = train[train.fold != k]
        held = train[(train.fold == k) & (train.dataset_tag == "standard")]
        for key in ["Id", "bouquet_id", "image_path"]:
            if set(base[key]) & set(held[key]):
                raise ValueError("Training groups overlap")
        kind = pd.Categorical(held.object_type, categories=TYPES).codes
        if (kind < 0).any():
            raise ValueError("Missing type")
        for s in GRID:
            edges, _, types, _, sizes = fit(base, s, s)
            bins = np.searchsorted(edges, held.area)
            for name, prob in [
                ("type", types[held.Target, kind]),
                ("size", sizes[held.Target, kind, bins]),
            ]:
                loss = pd.Series(-np.log(prob), index=held.index)
                rows.append(
                    [name, s, k, len(held), loss.groupby(held.Target).mean().mean()]
                )
    scores = pd.DataFrame(rows, columns=["task", "strength", "fold", "n", "loss"])
    avg = scores.groupby(["task", "strength"], sort=False).loss.mean()
    return scores, {task: avg[task].idxmin() for task in ("type", "size")}


def adjust(ref, gate, aux, area, fitted):
    edges, pooled_type, by_type, pooled_size, by_size = fitted
    bins = np.searchsorted(edges, area)
    type_ratio = by_type / pooled_type
    size_ratio = (by_size / pooled_size).transpose(2, 0, 1)[bins]
    if len(aux) != len(ref) or aux.shape[1] != len(TYPES):
        raise ValueError("Invalid type scores")
    np.testing.assert_allclose(aux.sum(1), 1, atol=1e-6)

    def apply(ratio):
        factor = (aux[:, None, :] * ratio).sum(2)
        return normalize(ref * (1 + gate[:, None] * (factor - 1)))

    return {
        "reference": ref,
        "size_type": apply(size_ratio * type_ratio),
        "size_only": apply(size_ratio),
        "type_only": apply(type_ratio),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    tr, va, te = frames(0)
    ids = np.r_[va.Id, te.Id].astype(str)
    gate, _ = source_gate(tr, ids)
    with np.load(ROOT / "flower_domain5/descriptors.npz") as desc:
        area = pd.Series(desc["values"][:, 0], index=desc["ids"])
    tr = tr.assign(area=area.loc[tr.Id].to_numpy())
    scores, strengths = select(tr)
    print(scores.groupby(["task", "strength"]).loss.mean(), strengths, flush=True)
    fitted = fit(tr, strengths["type"], strengths["size"])
    with np.load(ROOT / "f85_dn_scores/logits.npz") as dn:
        np.testing.assert_array_equal(dn["ids"], ids)
        np.testing.assert_array_equal(dn["sha256"], DIGEST)
        aux = softmax(dn["z"][:, :, 30:].astype(float), axis=2).mean(1)
    ref = baseline(va, te)
    models = adjust(ref, gate, aux, area.loc[ids].to_numpy(), fitted)
    tag = f"R5Patch_DNaux_std_Q4_size{strengths['size']:g}_type{strengths['type']:g}"
    report(args.out, va, te, tag, models)
    scores.to_csv(args.out / "inner.csv", mode="x", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
