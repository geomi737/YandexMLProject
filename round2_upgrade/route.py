"""Exploratory low-detail routing. The hypothesis was selected after subgroup analysis."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .score import DATA, ROOT, _interval, ba, compare, low_detail, split


def route(base, sharp, low, weight):
    if (
        base.shape != sharp.shape
        or low.shape != (len(base),)
        or low.dtype != bool
        or not 0 <= weight <= 1
    ):
        raise ValueError("Invalid routing inputs")
    mix = (1 - weight) * base + weight * sharp
    return np.where(low[:, None], mix, base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--r18", type=Path, default=ROOT / "r2_score_r18/r18.npz")
    parser.add_argument(
        "--details", type=Path, default=ROOT / "r2_detail/predictions.csv"
    )
    args = parser.parse_args()
    tr, va = split(DATA, 0)
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    low = low_detail(tr, va, te)
    args.out.mkdir(parents=True, exist_ok=False)
    with np.load(args.r18) as prob:
        np.testing.assert_array_equal(prob["ids"], np.r_[va.Id, te.Id])
        sharp = prob["sharp_6tta"]
        for key in ["fixed", "plain_6tta"]:
            control = prob[key]
            scores = {key: control}
            for pct in [25, 50, 100]:
                scores[f"low_sharp_{pct}"] = route(control, sharp, low, pct / 100)
            compare(va, scores, args.out / key)
            for name, p in list(scores.items())[1:]:
                pred = p[len(va) :].argmax(1)
                changes = pred != control[len(va) :].argmax(1)
                if (changes & ~low[len(va) :]).any():
                    raise ValueError("Routed outside low-detail group")
                if changes.any():
                    te.assign(Target=pred).to_csv(
                        args.out
                        / key
                        / f"submission_local_f0_{key}_low_detail_R18x2_augsharp_6tta_{name}.csv",
                        index=False,
                        mode="x",
                    )
    table = pd.read_csv(args.details)
    wide = table[table.model.eq("wide")].copy()
    if wide.Id.duplicated().any() or set(wide.Id) != set(
        pd.read_csv(DATA / "train.csv").Id
    ):
        raise ValueError("Invalid Wide rows")
    wide["routed"] = np.where(wide.low_detail, wide.sharp_6tta, wide.plain_6tta)
    records = []
    for fold in [0, 1, 2, "all"]:
        frame = wide if fold == "all" else wide[wide.fold == fold]
        y = frame.Target.to_numpy()
        pred = frame.plain_6tta.to_numpy()
        out = frame.routed.to_numpy()
        group, ids = pd.factorize(frame.bouquet_id, sort=True)
        delta = (out == y).astype(int) - (pred == y).astype(int)
        lo, hi = _interval(group, len(ids), y, delta)
        records.append(
            [
                fold,
                len(y),
                len(ids),
                ba(y, pred),
                ba(y, out),
                ba(y, out) - ba(y, pred),
                sum(delta == 1),
                sum(delta == -1),
                lo,
                hi,
            ]
        )
    results = pd.DataFrame(
        records,
        columns=[
            "fold",
            "n",
            "groups",
            "plain",
            "routed",
            "gain",
            "fixed",
            "lost",
            "lo",
            "hi",
        ],
    )
    results.to_csv(args.out / "wide.csv", index=False, mode="x")
    print(results.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
