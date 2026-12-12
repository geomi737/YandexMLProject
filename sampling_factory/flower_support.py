"""Class-conditional support adaptation with separate groups for fitting and evaluation."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .flower_stacking import make_folds, predictions
from .flower_sweep import OUT, D, frames
from .sweep_report import report

WORK = Path("baseline_experiments/flower_support")


def kernels(x, n):
    unit = normalize(x - x[:n].mean(0))
    sim = unit @ unit.T
    return 0.45 * sim + 0.55 * np.exp(2 * (np.minimum(sim, 1) - 1))


def ridge(kernel, labels, fit, q, obs_weight, strength):
    w = obs_weight**0.5
    k = kernel[np.ix_(fit, fit)] * w[:, None] * w[None, :]
    k.flat[:: len(k) + 1] += strength
    return kernel[np.ix_(q, fit)] @ (
        w[:, None] * solve(k, np.eye(30)[labels[fit]] * w[:, None], assume_a="pos")
    )


def run(fold):
    tr, v, t = frames(fold)
    n, m = len(tr), len(v)
    label = np.concatenate([tr.Target, v.Target])
    ids = np.concatenate([tr.Id, v.Id, t.Id])
    pattern = (
        "parallel_best_team_features1.npz"
        if fold == 0
        else f"wide_f{fold}_ema_*_features1.npz"
    )
    [file] = OUT.glob(pattern)
    with np.load(file) as data:
        if not np.array_equal(data["ids"], ids):
            raise ValueError("Embedding rows changed")
        K = kernels(data["features"], n)
    ref = OUT / ("final" if fold == 0 else f"wide_f{fold}_scales")
    with predictions(ref, v, t) as p:
        base = p["half_se800_prior_only" if fold == 0 else "control"]
    logp = np.log(np.maximum(base, 1e-8))
    # Unit-normalized probability profiles help nearby lookalike classes share evidence.
    score_kernel = normalize(logp - logp.mean(1, keepdims=True))
    locality = 0.5 * K[n:, n:] + 0.5 * np.exp(3 * (score_kernel @ score_kernel.T - 1))
    parents = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    groups = np.array([parents.get(i, i) for i in v.Id])
    recipes = {}
    for s, (support, q) in enumerate(
        [
            *make_folds(v.Target.to_numpy(), groups, 5),
            (np.arange(m), np.arange(m, m + len(t))),
        ]
    ):
        fit = np.r_[np.arange(n), n + support]
        weights = (np.bincount(label[fit])[label[fit]] / len(fit) * 30) ** -0.6
        weights[n:] *= 2
        logits = ridge(K, label, fit, n + q, weights, 0.7)
        distribution = softmax(12 * logits, axis=1)
        # Compare observed and predicted local frequencies with pseudo-count shrinkage.
        affinity = np.maximum(locality[np.ix_(q, support)], 0) ** 6
        weights = affinity / np.maximum(affinity.sum(1, keepdims=True), 1e-8) * 60
        observed = weights @ np.eye(30)[v.Target.to_numpy()[support]]
        expected = weights @ base[support]
        ratio = np.log((observed + 2) / (expected + 2))
        adjusted = softmax(logp[q] + 0.65 * ratio, axis=1)
        variants = {
            "support_ridge": distribution,
            "neighbor_bias": adjusted,
            "support_blend": 0.65 * adjusted + 0.35 * distribution,
        }
        for key, p in variants.items():
            recipes.setdefault(key, np.zeros_like(base))[q] = p
        print(fold, s, flush=True)
    report(WORK / f"fold{fold}", fold, dict(control=base, **recipes))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fold", type=int)
    with threadpool_limits(limits=2):
        run(p.parse_args().fold)
