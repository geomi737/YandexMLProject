"""Cross-fit one architecture weight *before* object type priority and logit adjustment.

The formulas follow finetune_object_type.py from e5d37d1a. To check whether
preprocessing matches the historical submission, supply --reference.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..blend import CAVEAT, FOLDS, GRID, aligned, read_data, select


def membership(frame):
    counts = np.zeros((30, 6))
    np.add.at(
        counts, (frame.Target.to_numpy(dtype=int), frame.type_id.to_numpy(dtype=int)), 1
    )
    prior = counts.sum(axis=1).clip(min=1)
    return counts / prior[:, None] >= 0.05, prior


def correct(probs, aux, stats, alpha=0.5, s=3.5, soft=False):
    """Object-type membership with either top-1 confidence or the full distribution."""
    mask, counts = stats
    if soft:
        evidence = aux @ mask.T
    else:
        evidence = mask[:, aux.argmax(1)].T * aux.max(1, keepdims=True)
    scores = probs * (1 + alpha * evidence) * counts ** (-0.25 * s)
    return scores / scores.sum(axis=1, keepdims=True)


def attach_types(frame, root):
    attrs = pd.read_csv(root / "train_attributes.csv", usecols=["Id", "object_type"])
    names = ["bract", "bud", "flower", "foliage", "inflorescence", "other"]
    attrs["type_id"] = attrs.object_type.map({name: i for i, name in enumerate(names)})
    joined = frame.merge(attrs, on="Id", validate="1:1", how="left", sort=False)
    if joined.type_id.isna().any() or not joined.Id.equals(frame.Id):
        raise ValueError("Unknown or missing object type")
    return joined


def read_predictions(path, train, test):
    with np.load(path, allow_pickle=False) as data:
        if "fold" not in data:
            raise ValueError("Export must record OOF folds")
        return [
            (aligned(data, frame, prefix), aligned(data, frame, prefix, "aux", 6))
            for frame, prefix in ((train, ""), (test, "test_"))
        ]


def combine(left, right, pct):
    return [(a * pct + b * (100 - pct)) / 100 for a, b in zip(left, right, strict=True)]


def run(train, test, left, right, reference, out):
    splits = [
        (train.fold.eq(k).to_numpy(), membership(train[train.fold != k])) for k in FOLDS
    ]
    preds = {}
    for pct in GRID:
        pc, pa = combine(left[0], right[0], pct)
        pred = np.empty(len(train), dtype=int)
        for mask, stats in splits:
            pred[mask] = correct(pc[mask], pa[mask], stats).argmax(1)
        preds[pct] = pred
    scores, grid, details, best = select(train, preds)
    test_stats = membership(train)

    def predict(pct):
        return correct(*combine(left[1], right[1], pct), test_stats).argmax(1)

    baseline = predict(60)
    final = predict(best)
    diff = None
    if reference:
        ref = pd.read_csv(reference)
        if (
            list(ref.columns) != ["Id", "Target"]
            or not ref.Id.equals(test.Id)
            or not ref.Target.isin(range(30)).all()
        ):
            raise ValueError("Invalid reference CSV")
        diff = int((ref.Target != baseline).sum())
    filename = f"submission_R2_R18_{best}_DN121_{100 - best}_6tta_priority05_la35_OOFweight.csv"
    summary = {
        "R18_percent": best,
        "reference_disagreements_60_40": diff,
        "test_changes": int((final != baseline).sum()),
        "caveat": CAVEAT,
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in [
        ("scores.csv", scores),
        ("oof.csv", details),
        ("grid.csv", grid),
        ("control_60_40.csv", test.assign(Target=baseline)),
        (filename, test.assign(Target=final)),
    ]:
        frame.to_csv(out / name, index=False, mode="x")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(scores.to_string(index=False))
    print(grid[grid.selected].to_string(index=False))
    print(summary)
    if diff:
        print(
            "WARNING: 60/40 predictions differ from historical CSV. Treat as a separate recipe."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("flower-atlas-train"))
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train, test = read_data(args.data)
    train = attach_types(train, args.data)
    run(
        train,
        test,
        read_predictions(args.exports / "r18.npz", train, test),
        read_predictions(args.exports / "dn121.npz", train, test),
        args.reference,
        args.out,
    )


if __name__ == "__main__":
    main()
