"""Penalize classifier directions that move when a training box is widened."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from threadpoolctl import threadpool_limits

from ..evaluate import baseline
from ..phenotype.run import ROOT, features_from_cache, split, transform, unit
from .score import report

GRID = (0, 0.01, 0.1, 1, 10)


def stable_weights(centers, delta, strengths):
    """Solve (I + alpha D.T D) W = centers.T via the smaller example Gram matrix."""
    d = np.array(delta, dtype=np.float64, copy=True)
    if not np.isfinite(d).all():
        raise ValueError("Invalid training differences")
    d *= np.sqrt(d.shape[1] / max((d * d).sum(), 1e-12))
    gram = d @ d.T
    cross = d @ centers.T
    for alpha in strengths:
        if alpha == 0:
            yield alpha, unit(centers)
            continue
        h = gram.copy()
        h.flat[:: len(h) + 1] += 1 / alpha
        coeff = solve(h, cross, assume_a="pos")
        yield alpha, unit(centers - coeff.T @ d)


def predict(frame, views, strengths):
    if not set(frame.fold).issubset({1, 2}) or frame.Target.nunique() != 30:
        raise ValueError("Expected 30 training species from folds 1 and 2")
    raw, wide, query = transform(views, np.arange(len(frame)), None)
    # Each bouquet gets one vote for each of its species.
    weight = 1 / frame.groupby(["bouquet_id", "Target"]).Id.transform("size").to_numpy()
    assignment = np.eye(30)[frame.Target] * weight[:, None]
    centers = assignment.T @ unit(raw + wide)
    delta = (wide - raw) * np.sqrt(weight[:, None])
    return {
        a: query.astype(float) @ w.T
        for a, w in stable_weights(centers, delta, strengths)
    }


def select(tr, features, stress):
    if set(tr.fold) != {1, 2}:
        raise ValueError("Use training rows only")
    target = tr.Target.to_numpy()
    std = tr.dataset_tag.eq("standard").to_numpy()
    scores = {a: np.full((len(tr), 30), np.nan) for a in GRID}
    for k in (1, 2):
        fit = np.flatnonzero(tr.fold.to_numpy() != k)
        held = np.flatnonzero((tr.fold.to_numpy() == k) & std)
        for col in ["bouquet_id", "image_path", "Id"]:
            if set(tr[col].iloc[fit]) & set(tr[col].iloc[held]):
                raise ValueError("Training overlap")
        views = [
            (x[fit], y[fit], extra[held + len(tr)])
            for (x, y, _), extra in zip(features, stress, strict=True)
        ]
        for a, prediction in predict(tr.iloc[fit], views, GRID).items():
            scores[a][held] = prediction
    y = target[std]
    weights = 1 / (30 * np.bincount(y)[y])
    rows = []
    for a, full in scores.items():
        z = full[std]
        if not np.isfinite(z).all() or len(np.unique(y)) != 30:
            raise ValueError("Missing validation class or score")

        def loss(temp, logits=z):
            return -weights @ log_softmax(temp * logits, axis=1)[np.arange(len(y)), y]

        opt = minimize_scalar(loss, method="bounded", bounds=(1, 100))
        if not opt.success:
            raise RuntimeError("Temperature fit failed")
        rows.append((a, opt.x, opt.fun, weights @ (z.argmax(1) == y)))
    table = pd.DataFrame(rows, columns=["alpha", "scale", "nll", "proxy_ba"])
    table["selected"] = False
    table.loc[table.loc[table.alpha > 0, "nll"].idxmin(), "selected"] = True
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    tr, va, te = split()
    ids = np.r_[va.Id, te.Id].astype(str)
    folder = ROOT / "f85_phenotype_desc"
    features, _ = features_from_cache(folder, tr, ids)
    extra = []
    for arch in ("parallel", "se800"):
        with (
            np.load(ROOT / "f85_phenotype_perturb" / f"{arch}_sharp.npz") as stress,
            np.load(folder / f"{arch}_plain.npz") as base,
        ):
            np.testing.assert_array_equal(stress["checkpoint"], base["checkpoint"])
            np.testing.assert_array_equal(stress["train_ids"], tr.Id)
            extra.append(stress["x"])
    table = select(tr, features, extra)
    print(table.to_string(index=False), flush=True)
    a = table.loc[table.selected, "alpha"].item()
    temp = table.set_index("alpha").scale
    scores = predict(tr, features, [0, a])
    original, stable = [log_softmax(temp[j] * scores[j], axis=1) for j in (0, a)]
    tag = f"parallel_SE800_context_a{a:g}_stdTrain"
    report(
        args.out, va, te, tag, {"cosine": np.exp(original), "stable": np.exp(stable)}
    )
    table.to_csv(args.out / "inner.csv", mode="x", index=False)
    # Use the same transfer rule as the earlier phenotype experiment.
    ref = baseline(va, te)
    change = (0.25 * (stable - original)).clip(-0.4, 0.4)
    report(
        args.out / "transfer",
        va,
        te,
        f"R5Patch_{tag}",
        {
            "reference": ref,
            "context_delta025": softmax(np.log(ref.clip(min=1e-12)) + change, axis=1),
            "cosine10": 0.9 * ref + 0.1 * np.exp(original),
            "stable10": 0.9 * ref + 0.1 * np.exp(stable),
        },
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
