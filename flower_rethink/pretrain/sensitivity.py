"""Verify the frozen 90/10 blend and its two neighbouring weights."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..train import DATA, ROOT, frames
from .compare import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=ROOT / "rethink_ssl_paired")
    args = parser.parse_args()
    _, va, te = frames(0)
    ids = np.r_[va.Id, te.Id]
    with np.load(args.input / "Round5_fixed_f0/predictions.npz") as reference:
        np.testing.assert_array_equal(reference["ids"], ids)
        p = reference["control"]
        first = reference["Patch80_3models_24views_w010"]
        second = reference["Patch80_4models_24views_w010"]
    with np.load(args.input / "Patch80_24views_origins_f0/predictions.npz") as compact:
        np.testing.assert_array_equal(compact["ids"], ids)
        three = compact["three"]
        four = compact["flat12288_bags_deep_ssl6144"]
    va["control"] = p[: len(va)].argmax(1)
    tables = [], [], []
    counts = []
    for label, small, ref in [("three", three, first), ("four", four, second)]:
        columns = ["control"]
        for pct in (5, 10, 15):
            w = pct / 100
            z = (1 - w) * p + w * small
            if pct == 10:
                np.testing.assert_allclose(z, ref, rtol=0, atol=1e-12)
            col = f"patch{pct:02}"
            columns.append(col)
            va[col] = z[: len(va)].argmax(1)
            diff = z.argmax(1) != p.argmax(1)
            counts.append((label, col, diff[: len(va)].sum(), diff[len(va) :].sum()))
        report(va, label, columns, *tables)
    scores, changes, _ = tables
    data = pd.DataFrame(
        scores,
        columns=[
            "experiment",
            "model",
            "control",
            "subset",
            "n",
            "groups",
            "ba",
            "errors",
            "fixed",
            "lost",
            "gain",
            "lo",
            "hi",
        ],
    )
    counts = pd.DataFrame(
        counts, columns=["experiment", "model", "changed_validation", "changed_test"]
    )
    data = data.merge(counts, on=["experiment", "model"], how="left", validate="m:1")
    changed = pd.concat(changes, ignore_index=True)
    names = pd.read_csv(DATA / "classes.csv").set_index("Target").label_ru
    for key in ["Target", "before", "after"]:
        changed[key + "_ru"] = changed[key].map(names)
    args.out.mkdir(exist_ok=False, parents=True)
    data.to_csv(
        args.out / "sensitivity.csv", mode="x", index=False, float_format="%.8f"
    )
    changed.to_csv(args.out / "sensitivity_ids.csv", mode="x", index=False)
    print(data.query("subset == 'all'").round(5).to_string(index=False))
    print(
        changed.query("experiment == 'three' and model == 'patch10'").to_string(
            index=False
        )
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
