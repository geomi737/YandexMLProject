"""Fit two calibrated kernel classifiers using folds 1 and 2 only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .extract import ROOT, frames

MIXTURES = (0.0, 0.25, 0.5, 0.75, 1.0)
PENALTIES = (0.03, 0.15, 0.6)


def gram(x, fit, query):
    """Kernel entries for training rows and requests against training examples only."""
    scale = StandardScaler().fit(x[fit])
    a = scale.transform(x[fit]).astype(float).clip(-4, 4)
    b = scale.transform(x[query]).astype(float).clip(-4, 4)
    stack = np.vstack([a, b])
    squared = np.square(stack).sum(1)
    dist = (squared[:, None] + squared[None, : len(a)] - 2 * stack @ a.T) / a.shape[1]
    return 0.5 * (np.exp(-dist) + np.exp(-0.25 * dist))


def ridge(matrix, y, penalty):
    count = np.bincount(y, minlength=30)
    if len(count) != 30 or not count.min():
        raise ValueError("Missing or invalid species")
    weight = (count[y] * 30 / len(y)) ** -0.5
    gram = matrix[: len(y)].copy()
    gram.flat[:: len(y) + 1] += penalty / weight
    alpha = solve(gram, np.eye(30)[y], assume_a="pos")
    return matrix[len(y) :] @ alpha


def calibrate(logits, y):
    """Minimize class-balanced log loss on held-out training bouquets."""
    rows = np.arange(len(y))
    weight = 1 / (30 * np.bincount(y)[y])

    def nll(scale):
        return -(weight @ log_softmax(scale * logits, axis=1)[rows, y])

    result = minimize_scalar(nll, bounds=(0, 80), method="bounded")
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x, result.fun


def select(tr, blocks):
    if set(tr.fold) != {1, 2} or any(len(block) != len(tr) for block in blocks):
        raise ValueError("Expected the two training folds and no query rows")
    y = tr.Target.to_numpy()
    candidates = {(w, p): np.empty((len(y), 30)) for w in MIXTURES for p in PENALTIES}
    for held in (1, 2):
        fit = np.flatnonzero(tr.fold.to_numpy() != held)
        q = np.flatnonzero(tr.fold.to_numpy() == held)
        for field in ("Id", "bouquet_id", "image_path"):
            if set(tr[field].iloc[fit]) & set(tr[field].iloc[q]):
                raise ValueError("Overlapping train bouquets")
        base, shape = (gram(block, fit, q) for block in blocks)
        for w in MIXTURES:
            k = (1 - w) * base + w * shape
            for p in PENALTIES:
                candidates[w, p][q] = ridge(k, y[fit], p)
    table = []
    for (mix, penalty), scores in candidates.items():
        scale, nll = calibrate(scores, y)
        table.append(
            {
                "ring_fraction": mix,
                "penalty": penalty,
                "scale": scale,
                "balanced_nll": nll,
                "inner_ba": balanced_accuracy_score(y, scores.argmax(1)),
            }
        )
    table = pd.DataFrame(table)
    table["selected"] = False
    # Equal-weight competition between regularization choices via the same metric.
    for use in (table.ring_fraction.eq(0), table.ring_fraction.gt(0)):
        table.loc[table.loc[use, "balanced_nll"].idxmin(), "selected"] = True
    return table


def fit_query(tr, blocks, table):
    n = len(tr)
    fit, q = np.arange(n), np.arange(n, len(blocks[0]))
    base, shape = (gram(block, fit, q) for block in blocks)
    out = {}
    for row in table.loc[table.selected].itertuples():
        w = row.ring_fraction
        scores = ridge((1 - w) * base + w * shape, tr.Target.to_numpy(), row.penalty)
        out["polar" if w else "local"] = log_softmax(row.scale * scores, axis=1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    tr, va, te = frames()
    ids = np.r_[tr.Id, va.Id, te.Id].astype(str)
    with np.load(args.root / "rings.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], ids)
        blocks = [pack[k] for k in ("low", "rings")]
    out = args.root / "fit"
    out.mkdir()
    table = select(tr, [x[: len(tr)] for x in blocks])
    print(table[table.selected].to_string(index=False), flush=True)
    table.to_csv(out / "inner.csv", mode="x", index=False, float_format="%.8f")
    pred = fit_query(tr, blocks, table)
    np.savez_compressed(
        out / "evidence.npz", ids=ids[len(tr) :], train_ids=ids[: len(tr)], **pred
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
