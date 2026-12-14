"""Select one global weight between two already corrected probability tables.

python -m round2_upgrade.blend r18.npz dn121.npz --out results/weight_trial

Each NPZ needs Unicode ids and test_ids, and float probs and test_probs with
30 columns in Target order. Use only a model's held-out predictions for each
train ID. Average seeds/views and apply fixed corrections before this step.
The test matrix must already combine all folds. Final hard labels alone do
not carry the information required by this experiment.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = 30
FOLDS = (0, 1, 2)
GRID = range(0, 101, 5)
CAVEAT = (
    "Only weight selection is cross-fitted. Base models for the other folds "
    "may have seen the held fold during training. This does not estimate "
    "fully nested CV or the public score. The final test weight uses all OOF "
    "labels. Input model provenance and column order must be verified upstream."
)


def read_data(root):
    train = pd.read_csv(
        root / "train.csv", usecols=["Id", "Target", "fold"], dtype={"Id": str}
    )
    groups = pd.read_csv(
        root / "train_crop_bouquets.csv", usecols=["Id", "bouquet_id"], dtype=str
    )
    template = root / "kaggle_test/sample_submission.csv"
    test = pd.read_csv(
        template if template.exists() else root / "test.csv", usecols=["Id"], dtype=str
    )
    for frame in (train, groups, test):
        if frame.empty or frame.isna().any().any() or frame.Id.duplicated().any():
            raise ValueError("Missing or repeated ID, label or group in a manifest")
    if set(train.Id) != set(groups.Id) or set(train.Id) & set(test.Id):
        raise ValueError("Train, group and test ID sets are inconsistent")
    if set(train.fold) != set(FOLDS) or not train.Target.isin(range(CLASSES)).all():
        raise ValueError("Expected folds 0,1,2 and integer Target values in [0,29]")
    train = train.merge(groups, on="Id", validate="1:1", sort=False)
    if train.groupby("bouquet_id").fold.nunique().gt(1).any():
        raise ValueError("Shared bouquet across folds")
    return train, test


def aligned(archive, reference, prefix="", key="probs", width=CLASSES):
    ids, values = archive[prefix + "ids"], archive[prefix + key]
    if ids.dtype.kind != "U" or ids.shape != (len(reference),):
        raise ValueError(f"{prefix}ids must be a complete vector of Unicode IDs")
    index = pd.Index(ids)
    if not index.is_unique or not reference.Id.isin(index).all():
        raise ValueError(f"Duplicate or mismatched {prefix}ids")
    if values.dtype.kind != "f" or values.shape != (len(ids), width):
        raise ValueError(f"{prefix}{key} must have {width} floating-point columns")
    values = values.astype(np.float64, copy=False)
    if (
        not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 1
        or not np.allclose(values.sum(axis=1), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError(f"Unnormalized or invalid {prefix}{key}")
    order = index.get_indexer(reference.Id)
    if not prefix and "fold" in archive:
        folds = archive["fold"]
        if folds.shape != ids.shape or not np.array_equal(folds[order], reference.fold):
            raise ValueError("OOF fold metadata conflicts with train.csv")
    return values[order]


def load(path, train, test):
    with np.load(path, allow_pickle=False) as archive:
        return aligned(archive, train), aligned(archive, test, "test_")


def ba(y, pred):
    support = np.bincount(y, minlength=CLASSES)
    hits = np.bincount(y[y == pred], minlength=CLASSES)
    active = support > 0
    return float((hits[active] / support[active]).mean())


def mix(a, b, percent):
    return (a * percent + b * (100 - percent)).argmax(axis=1)


def experiment(train, a, b):
    return select(train, {p: mix(a, b, p) for p in GRID})


def select(train, predictions):
    """Select on pooled OOF rows outside each held fold, then refit for test."""
    y = train.Target.to_numpy(dtype=int)
    folds = train.fold.to_numpy()
    grid = []
    cross = np.empty_like(y)
    chosen = np.empty_like(y)
    for hold in (*FOLDS, "test"):
        fit = np.ones(len(y), dtype=bool) if hold == "test" else folds != hold
        scores = {p: ba(y[fit], pred[fit]) for p, pred in predictions.items()}
        # Ties prefer the historical weight. For equal distances choose smaller A.
        best = min(GRID, key=lambda p: (-round(scores[p], 12), abs(p - 60), p))
        grid.extend(
            {
                "held_out": hold,
                "a_pct": p,
                "fit_n": int(fit.sum()),
                "fit_ba": score,
                "selected": p == best,
            }
            for p, score in scores.items()
        )
        if hold == "test":
            test_weight = best
        else:
            chosen[~fit] = best
            cross[~fit] = predictions[best][~fit]

    rows = []
    variants = {
        "fixed60": predictions[60],
        "equal50": predictions[50],
        "crossfit": cross,
    }
    control_hit = predictions[60] == y
    for fold in (*FOLDS, "pooled"):
        use = np.ones(len(y), dtype=bool) if fold == "pooled" else folds == fold
        for method, pred in variants.items():
            hit = pred == y
            rows.append(
                {
                    "fold": fold,
                    "method": method,
                    "n": int(use.sum()),
                    "classes": len(np.unique(y[use])),
                    "ba": ba(y[use], pred[use]),
                    "fixed": int((use & hit & ~control_hit).sum()),
                    "lost": int((use & ~hit & control_hit).sum()),
                }
            )
    details = train.assign(**variants, crossfit_a_pct=chosen)
    return pd.DataFrame(rows), pd.DataFrame(grid), details, test_weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--names", nargs=2)
    parser.add_argument("--data", type=Path, default=Path("flower-atlas-train"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train, test = read_data(args.data)
    a, ta = load(args.a, train, test)
    b, tb = load(args.b, train, test)
    scores, grid, details, pct = experiment(train, a, b)
    target = mix(ta, tb, pct)
    names = args.names or [args.a.stem, args.b.stem]
    first, second = [re.sub(r"[^a-zA-Z0-9_-]+", "_", name)[:40] for name in names]
    filename = f"submission_oof_weight_A_{first}_{pct}_B_{second}_{100 - pct}.csv"
    summary = {
        "names": names,
        "inputs": [str(args.a), str(args.b)],
        "test_a_pct": pct,
        "test_changed_vs_fixed60": int((target != mix(ta, tb, 60)).sum()),
        "submission": filename,
        "caveat": CAVEAT,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in (
        ("scores.csv", scores),
        ("weight_grid.csv", grid),
        ("oof.csv", details),
        (filename, test.assign(Target=target)),
    ):
        table.to_csv(args.out / name, index=False, mode="x")
    with (args.out / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(scores.to_string(index=False))
    print(grid[grid.selected].to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
