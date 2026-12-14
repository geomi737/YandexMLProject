"""Check whether rare appearances are better explained by visually diverse classes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from flower_pyramid.data import split
from round2_upgrade.duel.residual import evaluate_group
from round2_upgrade.duel.run import reference
from round2_upgrade.score import DATA, ROOT

from .score import similarities


def diversity(sim, y):
    """Compare nearest same-species cosine to typical leave-bouquet-out values."""
    nearest = np.stack([sim[:, y == cls].max(1) for cls in range(30)], 1)
    if not np.isfinite(nearest).all():
        raise ValueError("A species lacks a second training bouquet")
    positive = nearest[np.arange(len(y)), y].astype(float)
    # Shrink means and second moments with 20 pseudo-observations per species.
    n = np.bincount(y)
    center = (np.bincount(y, positive) + 20 * positive.mean()) / (n + 20)
    m2 = (np.bincount(y, positive**2) + 20 * (positive**2).mean()) / (n + 20)
    scale = np.sqrt((m2 - center**2).clip(min=1e-5))
    query = nearest[len(y) :]
    distance = ((center - query) / scale).clip(0, 4)
    # Subtract the pooled penalty to isolate the effect of class diversity.
    pooled = ((positive.mean() - query) / max(positive.std(), 1e-3)).clip(0, 4)
    return pooled - distance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "r2_style_diversity")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    rows = []
    for fold in (0, 1, 2):
        tr, va = split(DATA, fold)
        p = reference(fold, tr, va, te)
        delta = diversity(similarities(tr, va, te, fold), tr.Target.to_numpy())
        scores = {"control": p}
        for weight in (0.30, 0.15, 0.60):
            scores[f"diversity{round(weight * 100)}"] = softmax(
                np.log(p.clip(min=1e-12)) + weight * delta, axis=1
            )
        name = f"fixed_f{fold}_class_cosine"
        evaluate_group(name, va, te, scores, args.out)
        folder = args.out / name
        rows.append(
            pd.read_csv(folder / "scores.csv").merge(
                pd.read_csv(folder / "paired.csv"), how="left", validate="1:1"
            )
        )
    pd.concat(rows, ignore_index=True).to_csv(
        args.out / "diversity.csv", mode="x", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
