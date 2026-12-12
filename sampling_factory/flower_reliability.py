"""Cross-fit a shared logit calibrator incorporating view agreement and image features."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.nn import functional as F

from .flower_repeat import SEEDS, prepare
from .sweep_report import report

WORK = Path("baseline_experiments/flower_reliability")


def fit_predict(z, context, labels, fit, q, kind):
    # Each flower class uses the same coefficients for differences between models.
    n_channels = z.size(1)
    n_classes = z.size(2)
    centered = (context - context[fit].mean(0)) / context[fit].std(0).clamp_min(0.05)
    side = centered.clamp(-4, 4)
    center = z.mean(1)
    spread = z.std(1)
    top = torch.topk(z, 2, dim=-1).values
    confidence = top[:, :, 0] - top[:, :, 1]
    uncertainty = (confidence - confidence[fit].mean(0)) / confidence[fit].std(
        0
    ).clamp_min(0.15)
    uncertainty = uncertainty.clamp(-2, 2)
    responses = torch.stack(
        [spread, center.abs(), (z == top[:, :, :1]).float().mean(1)], 1
    )
    features = torch.cat(
        [z, (z - center[:, None]) * uncertainty[:, :, None], responses], 1
    )
    if kind == "linear":
        features = z
    a = torch.zeros(features.shape[1], requires_grad=True)
    b = torch.zeros(n_classes, requires_grad=True)
    class_terms = torch.zeros(n_classes, n_classes, requires_grad=True)
    correction = torch.zeros(side.shape[1], n_classes, requires_grad=True)
    prior = torch.zeros(n_classes, requires_grad=True)
    parameters = [a, b, class_terms, correction, prior]

    def forward(idx):
        raw = z[idx, 0] + torch.einsum("nkc,k->nc", features[idx], a)
        return (
            raw
            + center[idx] @ class_terms
            + side[idx] @ correction
            + b
            + center[idx] * prior
        )

    opt = torch.optim.LBFGS(parameters, line_search_fn="strong_wolfe", max_iter=45)
    y = labels[fit]
    weights = torch.bincount(y, minlength=n_classes)[y].float().reciprocal()
    weights = weights / weights.sum()

    def closure():
        opt.zero_grad()
        loss = (F.cross_entropy(forward(fit), y, reduction="none") * weights).sum()
        penalty = (
            0.025 * a[:n_channels].square().sum() + 0.12 * a[n_channels:].square().sum()
        )
        penalty = (
            penalty
            + 0.08 * class_terms.square().sum()
            + 0.055 * correction.square().sum()
            + 0.02 * b.square().sum()
            + 0.1 * prior.square().sum()
        )
        objective = loss + penalty
        objective.backward()
        return objective

    opt.step(closure)
    with torch.no_grad():
        return forward(q).softmax(1).numpy()


def run(fold):
    torch.set_num_threads(2)
    z, ctx, groups, v, _t, base = prepare(fold, False)
    y = torch.tensor(v.Target.to_numpy())
    rows = []
    scores = {"control": base}
    for mode in ("linear", "agreement"):
        parts = []
        for seed in SEEDS:
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            p = np.zeros_like(base[: len(v)])
            for fit, q in cv.split(v, y.numpy(), groups):
                assert set(groups[fit]).isdisjoint(groups[q])
                p[q] = fit_predict(z, ctx, y, fit, q, mode)
            parts.append(p)
            rows.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "ba": v.Target.eq(p.argmax(1)).groupby(v.Target).mean().mean(),
                }
            )
        test = fit_predict(
            z, ctx, y, np.arange(len(y)), np.arange(len(v), len(base)), mode
        )
        scores[mode] = np.concatenate([np.mean(parts, 0), test])
        print(fold, mode, flush=True)
    folder = WORK / f"fold{fold}"
    report(folder, fold, scores)
    pd.DataFrame(rows).to_csv(folder / "variation.csv", index=False)


if __name__ == "__main__":
    for fold in [1, 2, 0]:
        run(fold)
