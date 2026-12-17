"""Describe shared mistakes of three existing predictors. No fitting or test rows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ...audit.run import split

ROOT = Path("baseline_experiments")


def load(folder, model, va):
    frame = pd.read_csv(folder / "validation.csv")
    pd.testing.assert_frame_equal(frame[va.columns], va)
    with np.load(folder / "predictions.npz") as pack:
        np.testing.assert_array_equal(pack["ids"][: len(va)], va.Id)
        np.testing.assert_array_equal(pack[model][: len(va)].argmax(1), frame[model])
    return frame[model]


def summarize(frame):
    y = frame.Target
    mass = 100 / (y.nunique() * frame.groupby("Target").Id.transform("size"))
    missed = frame.anchor != y
    dn, rn = frame.dense == y, frame.resnet == y
    alternatives = frame.dense.eq(frame.resnet) & frame.dense.ne(frame.anchor)
    rows = []
    for label, mask in {
        "anchor_misses": missed,
        "only_dense_correct": missed & dn & ~rn,
        "only_resnet_correct": missed & ~dn & rn,
        "both_correct": missed & dn & rn,
        "all_three_wrong": missed & ~dn & ~rn,
        "both_disagree_with_correct_anchor_same_proposal": ~missed & alternatives,
    }.items():
        rows.append(
            (label, mask.sum(), frame.bouquet_id[mask].nunique(), mass[mask].sum())
        )
    if rows[0][1] != sum(r[1] for r in rows[1:5]):
        raise ValueError("Incomplete partition")
    return pd.DataFrame(rows, columns=["case", "n", "bouquets", "ba_mass_pp"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, default=ROOT / "f85_std_score")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _, va, _ = split()
    frame = va.assign(
        anchor=load(args.pair / "transfer", "reference", va),
        dense=load(args.pair, "before", va),
        resnet=load(ROOT / "f85_repadapt_scores/original", "pair50_repeat50", va),
    )
    table = pd.concat(
        [
            summarize(group).assign(subset=name)
            for name, group in [("all", frame), *frame.groupby("dataset_tag")]
        ],
        ignore_index=True,
    )
    print(table.to_string(index=False))
    table.to_csv(args.out, index=False, mode="x", float_format="%.8f")


if __name__ == "__main__":
    main()
