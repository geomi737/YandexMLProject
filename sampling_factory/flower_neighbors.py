"""Use flower appearance kernels to classify held-out images and correct prediction errors."""

import argparse

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .flower_compare import ROOT, interval
from .flower_local import WORK
from .flower_repeat import SEEDS
from .flower_stacking import predictions
from .flower_sweep import D, frames
from .sweep_report import report


def similarity(x, n):
    # Centre with training statistics only, including for the final test fit.
    x = x - x[:n].mean(0)
    x = normalize(x / np.maximum(x[:n].std(0), 0.001) ** 0.5)
    return x @ x.T


def feature_kernels(fold, tr, v, t):
    ids = np.concatenate([tr.Id, v.Id, t.Id])
    models = ["parallel", "se800"] if fold == 0 else ["wide"]
    result = {}
    for arch in models:
        with np.load(WORK / f"{arch}_f{fold}.npz") as data:
            if not np.array_equal(ids, data["ids"]):
                raise ValueError("Feature row order changed")
            for level in ["early", "middle", "late"]:
                x = data[level]
                mean, centre, std, spread = np.split(x, 4, axis=1)
                for name, a, b in [("whole", mean, std), ("centre", centre, spread)]:
                    sim = 0.65 * similarity(a, len(tr)) + 0.35 * similarity(b, len(tr))
                    key = f"{level}_{name}"
                    result[key] = result.get(key, 0) + sim / len(models)
    for name in ["whole", "centre"]:
        result[name] = (
            0.12 * result["early_" + name]
            + 0.38 * result["middle_" + name]
            + 0.50 * result["late_" + name]
        )
    return result


def classify(k, target):
    n = len(target)
    weights = (np.bincount(target)[target] * 30 / n) ** -0.5
    gram = k[:n, :n].copy()
    gram.flat[:: n + 1] += 0.35 / weights
    y = np.eye(30, dtype="float32")[target]
    beta = solve(gram, y, assume_a="pos")
    return softmax(11 * (k[n:, :n] @ beta), axis=1)


def calibrate(kernel, anchor, v, groups):
    """Learn a smooth residual around the fixed model without using in-group errors."""
    y = v.Target.to_numpy()
    m = len(y)
    scores = np.log(anchor.clip(min=1e-8))
    correction = np.zeros_like(scores)
    labels = np.eye(30)[y]
    for seed in SEEDS:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        seen = np.zeros(m, dtype=int)
        for fit, q in cv.split(v, y, groups):
            assert set(groups[fit]).isdisjoint(groups[q])
            seen[q] += 1
            correction[q] += residual(kernel, labels, scores, fit, q) / len(SEEDS)
        assert (seen == 1).all()
    correction[m:] = residual(
        kernel, labels, scores, np.arange(m), np.arange(m, len(anchor))
    )
    return correction


def residual(kernel, labels, scores, fit, q):
    target = labels[fit]
    # The anchor estimates balanced class probabilities. Recover natural priors for the error model.
    prior = np.log(target.sum(0).clip(min=1))
    error = target - softmax(1.35 * scores[fit] + prior, axis=1)
    k = kernel[np.ix_(fit, fit)]
    k.flat[:: len(fit) + 1] += 0.7
    return kernel[np.ix_(q, fit)] @ solve(k, error, assume_a="pos")


def run(fold):
    tr, v, t = frames(fold)
    groups = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    assert set(groups.loc[tr.Id]).isdisjoint(groups.loc[v.Id])
    with predictions(ROOT / "flower_views3" / f"fold{fold}", v, t) as p:
        anchor = p["mix_zoom_0.75"]
    if fold == 0:
        with predictions(ROOT / "flower_round3" / "crossfit", v, t) as p:
            cross = p["extended_average_bilinear_0.25"]
    else:
        with predictions(ROOT / "flower_repeat" / f"extended_{fold}", v, t) as p:
            cross = p["average"]
    kernels = feature_kernels(fold, tr, v, t)
    fixed = {"control": anchor}
    extra = {"control": cross}
    n = len(tr)
    for name in ["whole", "centre", "middle_centre", "late_centre"]:
        sim = kernels[name]
        k = 0.60 * sim + 0.40 * np.exp(2 * (sim - 1))
        p = classify(k, tr.Target.to_numpy())
        fixed[name] = p
        fixed[name + "_blend"] = 0.7 * anchor + 0.3 * p
        fixed[name + "_product"] = softmax(
            np.log(anchor.clip(min=1e-8)) + 0.35 * np.log(p.clip(min=1e-8)), axis=1
        )
        delta = calibrate(k[n:, n:], anchor, v, groups.loc[v.Id].to_numpy())
        for weight in [2, 5]:
            extra[f"{name}_residual_{weight}"] = softmax(
                np.log(cross.clip(min=1e-8)) + weight * delta, axis=1
            )
    for protocol, values in [("fixed", fixed), ("crossfit", extra)]:
        folder = WORK / f"{protocol}_f{fold}"
        report(folder, fold, values)
        top = pd.read_csv(folder / "scores.csv").recipe.iloc[0]
        print(
            fold, protocol, top, interval(v, values[top], values["control"]), flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folds", type=int, nargs="+", choices=(0, 1, 2))
    with threadpool_limits(limits=3):
        for fold in parser.parse_args().folds:
            run(fold)
