"""Use the predeclared geometric evidence increment without tuning on fold 0."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from flower_pyramid.evaluate import evaluate

from .extract import ROOT, frames

PRIOR = Path("baseline_experiments")


def round5(va, te):
    root = PRIOR / "flower_round5/fixed"
    v = pd.read_csv(root / "validation.csv")
    t = pd.read_csv(root / "submission_local.csv")
    np.testing.assert_array_equal(v.Id, va.Id)
    np.testing.assert_array_equal(v.Target, va.Target)
    np.testing.assert_array_equal(t.Id, te.Id)
    with np.load(root / "winner.npz") as pack:
        p = np.concatenate([pack["validation"], pack["test"]])
    np.testing.assert_array_equal(p.argmax(1), np.r_[v.prediction, t.Target])
    return p


def patch80(va, te):
    root = PRIOR / "rethink_scores_x2/patch80_f0_s431_12288steps_6views_prior075"
    name = "mean4_with_short_flat_bags_consensus"
    v = pd.read_csv(root / "validation.csv")
    t = pd.read_csv(root / f"submission_{root.name}_{name}.csv")
    np.testing.assert_array_equal(v.Id, va.Id)
    np.testing.assert_array_equal(v.Target, va.Target)
    np.testing.assert_array_equal(t.Id, te.Id)
    with np.load(root / "predictions.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, te.Id])
        p = pack[name]
    np.testing.assert_array_equal(p.argmax(1), np.r_[v[name], t.Target])
    return p


def adjust(base, local, polar):
    delta = 0.1 * (polar - local).clip(-2, 2)
    return softmax(np.log(base.clip(min=1e-12)) + delta, axis=1)


def assess(va, te, p, q, experiment, out):
    for data in (p, q):
        if data.shape != (len(va) + len(te), 30) or data.min() < 0:
            raise ValueError("Invalid prediction")
        np.testing.assert_allclose(data.sum(1), 1.0, atol=1e-6)
    n = len(va)
    folder = out / experiment
    folder.mkdir()
    frame = va.assign(control=p[:n].argmax(1), polar=q[:n].argmax(1))
    scores, pairs = evaluate(frame, ["control", "polar"], folder)
    table = scores.merge(pairs, how="left", validate="1:1").assign(
        experiment=experiment
    )
    for row in table.itertuples():
        part = frame if row.subset == "all" else frame[frame.dataset_tag == row.subset]
        np.testing.assert_allclose(
            balanced_accuracy_score(part.Target, part[row.model]), row.ba
        )
    np.savez_compressed(
        folder / "predictions.npz",
        ids=np.r_[va.Id, te.Id].astype(str),
        control=p,
        polar=q,
    )
    if (
        experiment != "texture"
        and table.query("model == 'polar' and subset == 'all'").gain.item() > 0
    ):
        ba = balanced_accuracy_score(frame.Target, frame.polar)
        name = f"submission_{experiment}_fixed_f0_angular_FFT_delta010_BA{100 * ba:.2f}.csv"
        te.assign(Target=q[n:].argmax(1)).to_csv(folder / name, index=False, mode="x")
        submitted = pd.read_csv(folder / name)
        np.testing.assert_array_equal(submitted.Id, te.Id)
        np.testing.assert_array_equal(submitted.Target, q[n:].argmax(1))
    print(
        table[table.subset != "new_bouquet"].round(6).to_string(index=False), flush=True
    )
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    tr, va, te = frames()
    with np.load(args.root / "fit/evidence.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, te.Id])
        np.testing.assert_array_equal(pack["train_ids"], tr.Id)
        local, polar = pack["local"], pack["polar"]
    out = args.root / "eval"
    out.mkdir()
    rows = []
    for key, base in [("round5", round5(va, te)), ("patch80", patch80(va, te))]:
        rows.append(assess(va, te, base, adjust(base, local, polar), key, out))
    rows.append(assess(va, te, np.exp(local), np.exp(polar), "texture", out))
    pd.concat(rows, ignore_index=True).to_csv(
        out / "comparison.csv", mode="x", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
