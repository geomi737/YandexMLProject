"""Reweight a fixed classifier by crop geometry conditional on predicted source."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from flower_pyramid.data import split
from flower_pyramid.evaluate import evaluate

from ..duel.run import align, reference
from ..score import DATA, ROOT

STRENGTHS = {"scale30": 0.30, "scale15": 0.15, "scale60": 0.60}


def jpeg_geometry(path):
    with Image.open(path) as image:
        w, h = image.size
        if image.getexif().get(274) in (5, 6, 7, 8):
            w, h = h, w
    return np.log([w * h, w / h])


def moments(x, prior, count):
    """Pool first and second moments with count observations at prior moments."""
    m, s = prior
    return (x.sum(0) + count * m) / (len(x) + count), (x.T @ x + count * s) / (
        len(x) + count
    )


def log_density(x, params):
    """Two-dimensional Student density with df 6 and the specified covariance."""
    m, s = params
    scale = (s - np.outer(m, m) + 1e-4 * np.eye(2)) * (4 / 6)
    z = np.linalg.solve(np.linalg.cholesky(scale), (x - m).T)
    return -0.5 * np.linalg.slogdet(scale)[1] - 4 * np.log1p((z * z).sum(0) / 6)


def evidence(train, y, source, query):
    """No query labels, bouquet membership, or other query statistics enter a fit."""
    scaler = StandardScaler().fit(train)
    x = scaler.transform(train).clip(-4, 4)
    test = scaler.transform(query).clip(-4, 4)
    gate = LogisticRegression(C=0.08, max_iter=400).fit(x, source)
    weights = gate.predict_log_proba(test)
    geometry = x[:, :2]
    means = [geometry[source == s].mean(0) for s in gate.classes_]
    residuals = geometry.copy()
    for s, m in zip(gate.classes_, means, strict=True):
        residuals[source == s] -= m
    # Borrow information about typical species shape across sources.
    pool = moments(residuals, (np.zeros(2), np.eye(2)), 1)
    species = [moments(residuals[y == c], pool, 12) for c in range(30)]
    ratios = []
    for s, m in zip(gate.classes_, means, strict=True):
        keep = source == s
        z = test[:, :2] - m
        background = log_density(z, moments(residuals[keep], pool, 12))
        conditional = np.stack(
            [
                log_density(z, moments(residuals[keep & (y == c)], prior, 20))
                for c, prior in enumerate(species)
            ],
            axis=1,
        )
        ratios.append(conditional - background[:, None])
    return logsumexp(weights[:, :, None] + np.stack(ratios, axis=1), axis=1).clip(-2, 2)


def run_fold(fold, te, cache, out):
    tr, va = split(DATA, fold)
    ids = np.r_[tr.Id, va.Id, te.Id].astype(str)
    x = cache["values"][align(cache, ids)]
    base = reference(fold, tr, va, te)
    n = len(tr)
    correction = evidence(x[:n], tr.Target.to_numpy(), tr.dataset_tag.to_numpy(), x[n:])
    predictions = {"fixed": base}
    for name, strength in STRENGTHS.items():
        predictions[name] = softmax(
            np.log(base.clip(min=1e-12)) + strength * correction, axis=1
        )
    for name, p in predictions.items():
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
        va[name] = p[: len(va)].argmax(1)
    folder = out / f"fold{fold}"
    folder.mkdir()
    scores, pairs = evaluate(va, predictions, folder)
    np.savez_compressed(
        folder / "predictions.npz", ids=ids[n:], train_ids=ids[:n], **predictions
    )
    for name, p in predictions.items():
        if name != "fixed":
            path = (
                folder / f"submission_fixed_f{fold}_source_student_geometry_{name}.csv"
            )
            te.assign(Target=p[len(va) :].argmax(1)).to_csv(path, index=False, mode="x")
    return scores.merge(
        pairs, on=["fold", "model", "control", "subset", "n"], how="left"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "r2_scale_prior")
    args = parser.parse_args()
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    tr, va = split(DATA, 0)
    with (
        np.load(ROOT / "flower_domain5/descriptors.npz") as cache,
        threadpool_limits(2),
    ):
        # Verify the original descriptor convention against every local JPEG.
        sizes = np.stack(
            [
                jpeg_geometry(DATA / folder / f"{ident}.jpg")
                for frame, folder in [(tr, "train"), (va, "train"), (te, "kaggle_test")]
                for ident in frame.Id
            ]
        )
        pos = align(cache, np.r_[tr.Id, va.Id, te.Id])
        np.testing.assert_allclose(cache["values"][pos, :2], sizes, atol=1e-6)
        args.out.mkdir(parents=True, exist_ok=False)
        runs = [run_fold(fold, te, cache, args.out) for fold in (0, 1, 2)]
    results = pd.concat(runs, ignore_index=True)
    results.to_csv(
        args.out / "comparison.csv", mode="x", index=False, float_format="%.8f"
    )
    print(results.query("subset == 'all' or model == 'scale30'").to_string(index=False))


if __name__ == "__main__":
    main()
