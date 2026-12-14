"""Verify fixed outputs and check transfer to previously grouped models separately."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score

from flower_pyramid.data import split
from flower_pyramid.evaluate import _interval

from ..duel.residual import evaluate_group
from ..duel.run import align
from ..score import DATA, ROOT
from .run import STRENGTHS


def verify_fold(fold, te, root, out):
    tr, va = split(DATA, fold)
    folder = root / f"fold{fold}"
    ids = np.r_[va.Id, te.Id]
    with np.load(folder / "predictions.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], ids)
        np.testing.assert_array_equal(pack["train_ids"], tr.Id)
        scores = pd.read_csv(folder / "scores.csv")
        for name in ["fixed", *STRENGTHS]:
            p = pack[name]
            va[name] = p[: len(va)].argmax(1)
            for row in scores.loc[scores.model == name].itertuples():
                part = va if row.subset == "all" else va[va.dataset_tag == row.subset]
                score = balanced_accuracy_score(part.Target, part[name])
                np.testing.assert_allclose(score, row.ba, atol=1e-10)
            if name != "fixed":
                csv = pd.read_csv(
                    folder
                    / f"submission_fixed_f{fold}_source_student_geometry_{name}.csv"
                )
                np.testing.assert_array_equal(csv.Id, te.Id)
                np.testing.assert_array_equal(csv.Target, p[len(va) :].argmax(1))
        # Row normalization cancels after softmax, leaving the same 0.30 correction.
        ratio = pack["scale30"] / pack["fixed"].clip(min=1e-12)
    base = "mix25" if fold else "control"
    previous = ROOT / f"r2_duel_grouped/grouped_f{fold}/predictions.npz"
    with np.load(previous) as pack:
        grouped = pack[base][align(pack, ids)]
    updated = softmax(np.log(grouped.clip(min=1e-12)) + np.log(ratio), axis=1)
    evaluate_group(
        f"grouped_{base}_f{fold}",
        va,
        te,
        {"control": grouped, "source_student_geometry_scale30": updated},
        out,
    )
    va["grouped"] = grouped[: len(va)].argmax(1)
    va["grouped_scale30"] = updated[: len(va)].argmax(1)
    return va


def pooled(rows, control, model, subset):
    part = rows if subset == "all" else rows.loc[rows.dataset_tag == subset]
    group, ids = pd.factorize(part.bouquet_id, sort=True)
    y = part.Target.to_numpy()
    a, b = [part[key].to_numpy() for key in (control, model)]
    delta = (b == y).astype(int) - (a == y).astype(int)
    lo, hi = _interval(group, len(ids), y, delta)
    before = balanced_accuracy_score(y, a)
    after = balanced_accuracy_score(y, b)
    return {
        "control": control,
        "model": model,
        "subset": subset,
        "n": len(y),
        "groups": len(ids),
        "before": before,
        "after": after,
        "gain": after - before,
        "lo": lo,
        "hi": hi,
        "fixed": sum(delta == 1),
        "lost": sum(delta == -1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "r2_scale_prior")
    root = parser.parse_args().root
    out = root / "transfer"
    out.mkdir()
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    data = [verify_fold(fold, te, root, out) for fold in (0, 1, 2)]
    wide = pd.concat(data[1:], ignore_index=True)
    checks = [("fixed", name) for name in STRENGTHS] + [("grouped", "grouped_scale30")]
    summary = pd.DataFrame(
        [
            pooled(wide, control, model, subset)
            for control, model in checks
            for subset in ["all", "standard", "new_bouquet"]
        ]
    )
    summary.to_csv(out / "wide.csv", index=False, mode="x", float_format="%.8f")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
