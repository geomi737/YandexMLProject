"""Check if an apparent class preference comes from repeated crops of training bouquets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..blend import ba, read_data
from ..score import DATA, ROOT


def predictions(e, tr):
    count = tr.groupby("Target").size().reindex(range(30)).to_numpy()
    groups = tr.groupby("Target").bouquet_id.nunique().reindex(range(30)).to_numpy()
    if not np.all((count >= groups) & (groups > 0)):
        raise ValueError("Missing classes")
    a, b = e["first"].to_numpy(), e.second.to_numpy()
    gap = e.base_log_odds.to_numpy()
    expert = e.soft_log_odds.to_numpy()
    svm = e.svm_for_second.to_numpy()
    out = {"round5": a}
    # A positive correction discounts classes with more exposure.
    for name, p in [
        ("bouquets", groups),
        ("crops", count),
        ("repeated", count / groups),
    ]:
        bias = np.log(p[a] / p[b])
        for power in (0.125, 0.25, 0.5):
            adjustment = power * bias
            variants = {
                "only": adjustment > gap,
                "svm": adjustment + svm > gap,
                "expert": adjustment - 0.25 * expert > gap,
                "confirm": (adjustment > gap) & ((svm > 0) | (expert < 0)),
            }
            for rule, flip in variants.items():
                out[f"{name}_{power}_{rule}"] = np.where(flip, b, a)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "r2_duel")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train, test = read_data(DATA)
    train = train.merge(
        pd.read_csv(DATA / "train_attributes.csv", usecols=["Id", "dataset_tag"]),
        validate="1:1",
        on="Id",
        how="left",
    )
    rows = []
    for fold in (0, 1, 2):
        va = train[train.fold == fold].reset_index(drop=True)
        tr = train[train.fold != fold]
        review = pd.read_csv(args.root / f"fold{fold}/evidence.csv")
        np.testing.assert_array_equal(review.Id, np.r_[va.Id, test.Id])
        pred = predictions(review, tr)
        if fold == 0:
            all_pred = pd.DataFrame(pred)
            all_pred.insert(0, "Id", review.Id)
        y = va.Target.to_numpy()
        original = pred["round5"][: len(y)]
        mask = va.dataset_tag.eq("standard").to_numpy()
        for name, p in pred.items():
            q = p[: len(y)]
            rows.append(
                {
                    "fold": fold,
                    "model": name,
                    "ba": ba(y, q),
                    "delta": ba(y, q) - ba(y, original),
                    "standard": ba(y[mask], q[mask]),
                    "fixed": sum((q == y) & (original != y)),
                    "lost": sum((q != y) & (original == y)),
                }
            )
    report = pd.DataFrame(rows)
    args.out.mkdir(exist_ok=False, parents=True)
    report.to_csv(args.out / "scores.csv", index=False, mode="x")
    all_pred.to_csv(args.out / "fold0.csv", index=False, mode="x")
    print(
        report.pivot(index="model", columns="fold", values="delta")
        .sort_values(0, ascending=False)
        .mul(100)
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
