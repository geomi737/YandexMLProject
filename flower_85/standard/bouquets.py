"""Screen a correction for repeated examples of a species on the same photo."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from threadpoolctl import threadpool_limits

from ..evaluate import baseline
from ..phenotype.run import ROOT, split
from .score import report, source_gate

GRID = (0, 0.125, -0.125, 0.25, -0.25, 0.5, -0.5, 1, -1)


def repeats(frame):
    if not set(frame.fold).issubset({1, 2}):
        raise ValueError("Unexpected fold")
    counts = frame.groupby("Target").bouquet_id.agg(["size", "nunique"])
    if len(counts) != 30:
        raise ValueError("Missing classes")
    return np.log(counts["size"].to_numpy() / counts["nunique"].to_numpy())


def read_inner(fit, held, k):
    if set(held.fold) != {k} or set(fit.fold) != {3 - k}:
        raise ValueError("Wrong training fold")
    for key in ["Id", "bouquet_id", "image_path"]:
        if set(fit[key]) & set(held[key]):
            raise ValueError("Internal group overlap")
    prior = 0.25 * np.log(np.bincount(fit.Target, minlength=30))
    logits = []
    for model in [
        f"fixed_train{3 - k}_bouquet_compact",
        f"se_fixed_train{3 - k}_bouquet",
    ]:
        prefix = ROOT / f"{model}_rgb_112_fold{k}_60ep"
        predictions = pd.read_csv(prefix.with_suffix(".predictions.csv"))
        with np.load(prefix.with_suffix(".logits.npz")) as pack:
            for name, col in [("ids", "Id"), ("targets", "Target")]:
                np.testing.assert_array_equal(pack[name], held[col])
                np.testing.assert_array_equal(predictions[col], held[col])
            np.testing.assert_allclose(pack["adjustment"], prior, atol=1e-6)
            z = pack["logits"] - prior
            np.testing.assert_array_equal(z.argmax(1), predictions.prediction)
            logits.append(z)
    return np.mean(logits, axis=0)


def screen(tr):
    if set(tr.fold) != {1, 2}:
        raise ValueError("Expected folds 1 and 2")
    rows = []
    for k in (1, 2):
        fit, held = tr[tr.fold != k], tr[tr.fold == k]
        std = held.dataset_tag.eq("standard").to_numpy()
        logits = read_inner(fit, held, k)[std]
        y = held.Target.to_numpy()[std]
        w = 1 / (len(np.unique(y)) * np.bincount(y)[y])

        def loss(temp, z=logits, weight=w, target=y):
            return (
                -weight @ log_softmax(temp * z, axis=1)[np.arange(len(target)), target]
            )

        result = minimize_scalar(loss, bounds=(0.1, 10), method="bounded")
        if not result.success:
            raise ValueError("Temperature fit failed")
        for source, data in [("all", fit), ("std", fit[fit.dataset_tag == "standard"])]:
            bias = repeats(data)
            for beta in GRID:
                z = result.x * logits + beta * bias
                rows.append(
                    [
                        k,
                        source,
                        beta,
                        result.x,
                        len(y),
                        loss(1, z),
                        w @ (z.argmax(1) == y),
                    ]
                )
    return pd.DataFrame(
        rows,
        columns=["fold", "source", "beta", "temperature_inverse", "n", "loss", "ba"],
    )


def choose(scores):
    # Both validation directions must improve in macro log loss. Also require
    # a positive average change in the actual competition metric.
    by = scores.set_index(["source", "beta", "fold"])
    controls = scores.query("source == 'all' and beta == 0").set_index("fold")
    loss = by.loss.unstack() - controls.loss
    ba = by.ba.unstack() - controls.ba
    ok = (loss < 0).all(axis=1) & (ba.mean(axis=1) > 0)
    return loss[ok].mean(axis=1).idxmin() if ok.any() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tr, va, te = split()
    table = screen(tr)
    selected = choose(table)
    args.out.mkdir(exist_ok=False, parents=True)
    table.to_csv(args.out / "inner.csv", mode="x", index=False)
    print(table.groupby(["source", "beta"])[["loss", "ba"]].mean(), flush=True)
    print("Selected:", selected, flush=True)
    if selected is None:
        return
    source, beta = selected
    data = tr if source == "all" else tr[tr.dataset_tag == "standard"]
    gate, _ = source_gate(tr, np.r_[va.Id, te.Id].astype(str))
    delta = gate[:, None] * beta * repeats(data)
    ref = baseline(va, te)
    report(
        args.out / "transfer",
        va,
        te,
        f"R5Patch_std_repeatRatio_{source}_beta{beta:g}",
        {
            "reference": ref,
            "bouquet_prior": softmax(np.log(ref.clip(min=1e-12)) + delta, axis=1),
        },
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
