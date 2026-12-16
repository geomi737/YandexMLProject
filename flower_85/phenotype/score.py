"""Compare fixed predictions after all prototype choices have been frozen."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from flower_85.evaluate import paired_reports

from .run import ROOT, split


def baseline(va, te):
    source = ROOT / "flower_round5/fixed"
    v = pd.read_csv(source / "validation.csv")
    t = pd.read_csv(source / "submission_local.csv")
    np.testing.assert_array_equal(v.Id, va.Id)
    np.testing.assert_array_equal(v.Target, va.Target)
    np.testing.assert_array_equal(t.Id, te.Id)
    with np.load(source / "winner.npz") as pack:
        p = np.concatenate([pack["validation"], pack["test"]])
    np.testing.assert_array_equal(p.argmax(1), np.r_[v.prediction, t.Target])
    return p


def patch_mix(p, ids):
    key = "patch80_mean_flat12288_bags6144_deep6144_f0_prior075_6views"
    with np.load(ROOT / "rethink_origins_complete" / key / "predictions.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], ids)
        patch = pack["four_origins"]
    return 0.9 * p + 0.1 * patch


def apply(p, one, many):
    # All coefficients are fixed before loading the outer labels.
    delta = (0.25 * (many - one)).clip(-0.4, 0.4)
    return {
        "control": p,
        "multi_delta025": softmax(np.log(p.clip(min=1e-12)) + delta, axis=1),
        "single_blend010": 0.9 * p + 0.1 * np.exp(one),
        "multi_blend010": 0.9 * p + 0.1 * np.exp(many),
    }


def assess(va, te, scores, name, out):
    target = out / name
    target.mkdir()
    frame = va.copy()
    for key, p in scores.items():
        if p.shape != (len(va) + len(te), 30) or p.min() < 0:
            raise ValueError("Invalid prediction")
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
        frame[key] = p[: len(va)].argmax(1)
    summary, pairs = paired_reports(frame, list(scores), target)
    table = summary.merge(pairs, how="left", validate="1:1").assign(experiment=name)
    for row in table.itertuples():
        sub = frame if row.subset == "all" else frame[frame.dataset_tag == row.subset]
        np.testing.assert_allclose(
            balanced_accuracy_score(sub.Target, sub[row.model]), row.ba
        )
    np.savez(target / "predictions.npz", ids=np.r_[va.Id, te.Id].astype(str), **scores)
    frame[["Id", "Target", "bouquet_id", "dataset_tag", *scores]].to_csv(
        target / "validation.csv", index=False, mode="x"
    )
    print(table.query("subset == 'all'").round(6).to_string(index=False), flush=True)
    if name != "prototype":
        for key in table.query("subset == 'all' and gain > 0").model:
            path = target / f"submission_f0_{name}_phenotype_{key}.csv"
            te.assign(Target=scores[key][len(va) :].argmax(1)).to_csv(
                path, index=False, mode="x"
            )
            saved = pd.read_csv(path)
            np.testing.assert_array_equal(saved.Id, te.Id)
            np.testing.assert_array_equal(
                saved.Target, scores[key][len(va) :].argmax(1)
            )
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=ROOT / "f85_phenotype_train")
    args = parser.parse_args()
    tr, va, te = split()
    ids = np.r_[va.Id, te.Id]
    with np.load(args.input / "prototypes.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], ids)
        np.testing.assert_array_equal(pack["train_ids"], tr.Id)
        one, many = pack["single"], pack["multi"]
    p = baseline(va, te)
    q = patch_mix(p, ids)
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for name, scores in [
        ("prototype", {"single": np.exp(one), "multi": np.exp(many)}),
        ("round5", apply(p, one, many)),
        ("round5_patch10", apply(q, one, many)),
    ]:
        results.append(assess(va, te, scores, name, args.out))
    pd.concat(results, ignore_index=True).to_csv(
        args.out / "comparison.csv", index=False, mode="x", float_format="%.8f"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
