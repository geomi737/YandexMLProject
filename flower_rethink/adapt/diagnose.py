"""Verify the stored scores and count shared errors without fitting on them."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .run import DATA, ROOT, SEEDS, inputs, read_prediction, splits, valid_probability


def verify(folder):
    _, va, te, parts = inputs()
    pd.testing.assert_frame_equal(pd.read_csv(folder / "partitions.csv"), parts)
    for seed in SEEDS:
        for fit, q in splits(va.bouquet_id.to_numpy(), parts[seed].to_numpy()):
            if set(va.image_path.iloc[fit]) & set(va.image_path.iloc[q]):
                raise ValueError(f"{seed} shares a frame")
    pred = {}
    with np.load(folder / "scores.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, te.Id])
        for control, name in [("grouped", "crossfit"), ("fixed", "fixed")]:
            expected = read_prediction("flower_round5/" + name, va, te)
            np.testing.assert_array_equal(pack[control], expected)
        for key in pack.files:
            if key != "ids":
                p = valid_probability(pack[key], len(va) + len(te))
                pred[key] = p[: len(va)].argmax(1)
                if key.startswith("mix20_"):
                    raw = pack[key.removeprefix("mix20_")]
                    np.testing.assert_allclose(p, 0.8 * pack["grouped"] + 0.2 * raw)
    scores = pd.read_csv(folder / "comparison.csv")
    y = va.Target.to_numpy()
    for row in scores.itertuples():
        use = (
            np.ones(len(y), bool)
            if row.subset == "all"
            else va.dataset_tag.eq(row.subset).to_numpy()
        )
        observed = balanced_accuracy_score(y[use], pred[row.model][use])
        np.testing.assert_allclose(row.ba, observed, atol=1e-8)
        good = pred[row.model][use] == y[use]
        if good.sum() != row.correct or use.sum() != row.n:
            raise ValueError("Counts differ")
        if row.control != row.model:
            old = pred[row.control][use] == y[use]
            if (good & ~old).sum() != row.fixed or (old & ~good).sum() != row.lost:
                raise ValueError("Paired changes differ")
    names = pd.read_csv(DATA / "classes.csv").set_index("Target").label_id
    details = va[["Id", "Target", "dataset_tag", "bouquet_id"]].copy()
    details["species"] = details.Target.map(names)
    details["grouped_error"] = pred["grouped"] != y
    details["fixed_error"] = pred["fixed"] != y
    new = [
        k for k in pred if k not in ("grouped", "fixed") and not k.startswith("mix20_")
    ]
    details["correct_adapters"] = np.stack([pred[k] == y for k in new]).sum(0)
    details["shared_error"] = (
        details.grouped_error & details.fixed_error & details.correct_adapters.eq(0)
    )
    details["rescued_by_any"] = details.grouped_error & details.correct_adapters.gt(0)
    print(f"Verified {len(scores)} score rows, {len(new)} adapters")
    summary = details.groupby("dataset_tag").agg(
        count=("Id", "size"),
        grouped=("grouped_error", "sum"),
        fixed=("fixed_error", "sum"),
        all_wrong=("shared_error", "sum"),
        any_correct=("rescued_by_any", "sum"),
    )
    print(summary.to_string())
    classes = details.groupby(["Target", "species"]).agg(
        count=("Id", "size"),
        grouped=("grouped_error", "sum"),
        fixed=("fixed_error", "sum"),
        all_wrong=("shared_error", "sum"),
        any_correct=("rescued_by_any", "sum"),
    )
    print(classes.nlargest(10, "all_wrong").to_string())
    out = folder / "diagnostics"
    out.mkdir()
    classes.to_csv(out / "species.csv", mode="x")
    summary.to_csv(out / "overlap.csv", mode="x")
    details.to_csv(out / "all_ids.csv", mode="x", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rethink_adapt")
    verify(parser.parse_args().out)
