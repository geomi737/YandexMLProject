"""Check the frozen prototypes on held-out training bouquets with variable sharpness."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from .run import ROOT, features_from_cache, predict, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--features", type=Path, default=ROOT / "f85_phenotype_desc")
    parser.add_argument("--stress", type=Path, default=ROOT / "f85_phenotype_perturb")
    parser.add_argument("--input", type=Path, default=ROOT / "f85_phenotype_train")
    args = parser.parse_args()
    tr, va, te = split()
    ids = np.r_[va.Id, te.Id]
    blocks, colors = features_from_cache(args.features, tr, ids)
    extra = []
    for arch in ("parallel", "se800"):
        with (
            np.load(args.stress / f"{arch}_sharp.npz") as pack,
            np.load(args.features / f"{arch}_plain.npz") as raw,
        ):
            np.testing.assert_array_equal(pack["checkpoint"], raw["checkpoint"])
            np.testing.assert_array_equal(pack["train_ids"], tr.Id)
            extra.append(pack["x"])
    table = pd.read_csv(args.input / "inner.csv")
    records = []
    for name in ["standard_crop", "expanded"]:
        pred = {key: np.full((len(tr), 30), np.nan) for key in ("single", "multi")}
        for held in (1, 2):
            valid = np.flatnonzero(tr.fold.to_numpy() == held)
            fit = np.flatnonzero(tr.fold.to_numpy() != held)
            pos = valid + (len(tr) if name == "expanded" else 0)
            views = [
                (a[fit], b[fit], sharp[pos])
                for (a, b, _), sharp in zip(blocks, extra, strict=True)
            ]
            out = predict(tr.iloc[fit], views, colors[fit], table)
            for key, value in out.items():
                pred[key][valid] = value
        y = tr.Target.to_numpy()
        weight = 1 / (30 * np.bincount(y)[y])
        correct = pred["single"].argmax(1) == y
        for key, z in pred.items():
            if not np.isfinite(z).all():
                raise ValueError("Incomplete fit")
            hit = z.argmax(1) == y
            records.append(
                [
                    name,
                    key,
                    balanced_accuracy_score(y, z.argmax(1)),
                    -weight @ z[np.arange(len(y)), y],
                    (hit & ~correct).sum(),
                    (~hit & correct).sum(),
                ]
            )
    summary = pd.DataFrame(
        records, columns=["perturbation", "model", "proxy_ba", "nll", "fixed", "lost"]
    )
    print(summary.to_string(index=False))
    args.out.mkdir(exist_ok=False, parents=True)
    summary.to_csv(args.out / "stress.csv", mode="x", index=False, float_format="%.8f")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
