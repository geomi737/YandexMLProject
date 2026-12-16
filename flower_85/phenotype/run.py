"""Fit mixtures of spherical prototypes on training bouquets only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

ROOT = Path("baseline_experiments")
DATA = Path("flower-atlas-train")
MODES = ("single", "source", "form", "color", "latent")


def split():
    df = pd.read_csv(DATA / "train.csv")
    for file in ("train_attributes", "train_crop_bouquets"):
        df = df.merge(pd.read_csv(DATA / f"{file}.csv"), how="left", validate="1:1")
    paths = pd.read_csv(
        DATA / "train_bouquet_composition.csv", usecols=["bouquet_id", "image_path"]
    )
    df = df.merge(paths, on="bouquet_id", how="left", validate="m:1")
    tr, va = (df.loc[s].reset_index(drop=True) for s in (df.fold != 0, df.fold == 0))
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    if not pd.Index(np.r_[tr.Id, va.Id, te.Id]).is_unique or df.isna().any().any():
        raise ValueError("Incomplete or repeated crops")
    if (len(tr), len(va), len(te)) != (2287, 1144, 676) or set(tr.fold) != {1, 2}:
        raise ValueError("Unexpected fold")
    boxes = pd.read_csv(ROOT / "r2_maps/train_boxes.csv")
    for key in (
        "Id",
        "Target",
        "fold",
        "bouquet_id",
        "image_path",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
    ):
        np.testing.assert_array_equal(boxes[key], tr[key])
    for key in ("Id", "bouquet_id", "image_path"):
        if set(tr[key]) & set(va[key]) or tr.groupby(key).fold.nunique().max() != 1:
            raise ValueError(f"{key} crosses folds")
    return tr, va, te


def features_from_cache(folder, tr, query_ids):
    with np.load(ROOT / "flower_domain5/descriptors.npz") as pack:
        pos = pd.Index(pack["ids"]).get_indexer(tr.Id)
        if (pos < 0).any():
            raise ValueError("Missing color histograms")
        # Square roots of RGB-derived central HSV histograms in flower_domain5.
        color = pack["values"][pos, -28:]
    features = []
    for arch in ("parallel", "se800"):
        digest = None
        query = None
        for variant in ["plain", "base_query", "zoom_query", "small_query"]:
            with np.load(folder / f"{arch}_{variant}.npz") as pack:
                np.testing.assert_array_equal(pack["train_ids"], tr.Id)
                np.testing.assert_array_equal(pack["ids"], query_ids)
                x = pack["x"]
                if variant == "plain":
                    digest = pack["checkpoint"].item()
                    ordinary, expanded = np.split(x, 2)
                    continue
                if digest != pack["checkpoint"].item():
                    raise ValueError("Incompatible checkpoints")
                query = x if query is None else query + x
        features.append((ordinary, expanded, query / 3))
    return features, color


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def transform(features, fit, held):
    # held=None requests inference on single-crop descriptors from the query cache.
    raw, wide, query = [], [], []
    for original, expanded, test in features:
        for j, scale in enumerate((1.0, 0.8, 0.5)):
            a, b = original[fit, j], expanded[fit, j]
            mean = (a.mean(0) + b.mean(0)) / 2
            q = test[:, j] if held is None else expanded[held, j]
            for block, data in zip((raw, wide, query), (a, b, q), strict=True):
                block.append(unit(data - mean) * scale)
    return [unit(np.concatenate(block, axis=1)) for block in (raw, wide, query)]


def groups(frame, mode, colors, hidden):
    y = frame.Target.to_numpy()
    result = []
    for label in range(30):
        idx = np.flatnonzero(y == label)
        if not len(idx):
            raise ValueError("Missing species")
        part = frame.iloc[idx]
        if mode == "single":
            assignments = np.zeros(len(idx), dtype=int)
        elif mode in ("form", "source"):
            col = "object_type" if mode == "form" else "dataset_tag"
            assignments = pd.factorize(part[col], sort=True)[0]
        else:
            x = colors[idx] if mode == "color" else hidden[idx]
            count = min(5, max(2, int(np.sqrt(part.bouquet_id.nunique() / 5))))
            assignments = fcluster(
                linkage(x, method="ward"), count, criterion="maxclust"
            )
        result.append([idx[assignments == k] for k in np.unique(assignments)])
    return result


def similarities(frame, raw, wide, query, colors):
    # One unit of mass per species per bouquet, irrespective of how many boxes it has.
    mass = 1.0 / frame.groupby(["Target", "bouquet_id"]).Id.transform("size").to_numpy()
    partition = {m: groups(frame, m, colors, unit(raw + wide)) for m in MODES}
    for mix in (0.0, 0.5, 1.0):
        x = unit((1 - mix) * raw + mix * wide)
        for mode, classes in partition.items():
            vectors, weights, mapping = [], [], []
            for k, members in enumerate(classes):
                label = np.concatenate(members)
                parent = np.average(x[label], axis=0, weights=mass[label])
                w = mass[label].sum()
                for rows in members:
                    # Three pseudo-bouquets shrink small clusters to their species mean.
                    vectors.append(
                        np.sum(x[rows] * mass[rows, None], axis=0) + 3 * parent
                    )
                    weights.append(mass[rows].sum() / w)
                    mapping.append(k)
            center = unit(np.asarray(vectors, dtype=np.float32))
            yield (mode, mix), (query @ center.T, np.log(weights), np.asarray(mapping))


def logits(pack, scale):
    sim, prior, mapping = pack
    weighted = scale * sim + prior
    start = np.flatnonzero(np.r_[True, np.diff(mapping) != 0])
    # Numerically stable log-sum-exp within each class.
    return np.logaddexp.reduceat(weighted, start, axis=1)


def select(tr, features, colors):
    y = tr.Target.to_numpy()
    weights = 1.0 / (30 * np.bincount(y)[y])
    folds = []
    for valid in (1, 2):
        fit = np.flatnonzero(tr.fold.to_numpy() != valid)
        held = np.flatnonzero(tr.fold.to_numpy() == valid)
        if set(tr.bouquet_id.iloc[fit]) & set(tr.bouquet_id.iloc[held]):
            raise ValueError("Overlapping bouquets")
        x = transform(features, fit, held)
        folds.append((held, dict(similarities(tr.iloc[fit], *x, colors[fit]))))
    table = []
    for key in folds[0][1]:

        def score(scale, trial=key):
            result = np.empty((len(y), 30))
            for indices, store in folds:
                result[indices] = logits(store[trial], scale)
            return result

        def loss(scale):
            return -weights @ log_softmax(score(scale), axis=1)[np.arange(len(y)), y]

        fit = minimize_scalar(loss, bounds=(1, 100), method="bounded")
        if not fit.success:
            raise RuntimeError("Temperature fitting failed")
        table.append(
            (*key, fit.x, fit.fun, balanced_accuracy_score(y, score(fit.x).argmax(1)))
        )
    table = pd.DataFrame(
        table, columns=["mode", "expanded_share", "scale", "nll", "proxy_ba"]
    )
    table["selected"] = False
    winner = table.loc[table["mode"] != "single", "nll"].idxmin()
    share = table.loc[winner, "expanded_share"]
    table.loc[winner, "selected"] = True
    table.loc[
        (table["mode"] == "single") & table.expanded_share.eq(share), "selected"
    ] = True
    return table


def predict(tr, features, colors, table):
    fit = np.arange(len(tr))
    summary = table.loc[table.selected].set_index(["mode", "expanded_share"])
    scores = {}
    for key, pack in similarities(tr, *transform(features, fit, None), colors):
        if key in summary.index:
            value = logits(pack, summary.loc[key, "scale"])
            scores["single" if key[0] == "single" else "multi"] = log_softmax(
                value, axis=1
            )
    if set(scores) != {"single", "multi"}:
        raise ValueError("Incomplete comparison")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--features", type=Path, default=ROOT / "f85_phenotype_desc")
    args = parser.parse_args()
    tr, va, te = split()
    ids = np.r_[va.Id, te.Id].astype(str)
    features, colors = features_from_cache(args.features, tr, ids)
    table = select(tr, features, colors)
    print(table.sort_values("nll").round(5).to_string(index=False), flush=True)
    result = predict(tr, features, colors, table)
    args.out.mkdir(exist_ok=False, parents=True)
    table.to_csv(args.out / "inner.csv", index=False, mode="x")
    np.savez(
        args.out / "prototypes.npz", ids=ids, train_ids=tr.Id.to_numpy(str), **result
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
