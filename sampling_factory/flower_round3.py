"""Summarize fixed-holdout experiments and group-out-of-fold refits with extra labels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .flower_stacking import predictions
from .flower_sweep import OUT, frames
from .sweep_report import report

ROOT = Path("baseline_experiments")


def load(folder, v, t):
    with predictions(folder, v, t) as p:
        return {k: p[k] for k in p.files}


def recipes(fold, extra):
    _, v, t = frames(fold)
    ref = load(OUT / ("final" if fold == 0 else f"wide_f{fold}_scales"), v, t)
    base = ref["half_se800_prior_only" if fold == 0 else "control"]
    scores = {"control": base}
    for topic, directory in [
        ("texture", "flower_covariance"),
        ("geometry", "flower_geometry"),
        ("norm", "flower_norm"),
    ]:
        data = load(ROOT / directory / f"fold{fold}", v, t)
        scores.update({topic + "_" + k: p for k, p in data.items() if k != "control"})
    names = ("parallel", "se800") if fold == 0 else [f"wide_f{fold}"]
    bilinear = [load(ROOT / "flower_bilinear" / name, v, t) for name in names]
    for key in bilinear[0]:
        if key != "control":
            scores["bilinear_" + key] = np.mean([p[key] for p in bilinear], axis=0)
            if fold == 0:
                for name, result in zip(names, bilinear):
                    scores[name + "_" + key] = result[key]
    refit_names = ["parallel", "se800"] if fold == 0 else ["wide"]
    fixed = []
    for name in refit_names:
        with np.load(ROOT / "flower_refit" / f"{name}_f{fold}" / "fixed.npz") as data:
            assert np.array_equal(data["ids"], np.concatenate([v.Id, t.Id]))
            fixed.append(data["p"])
    scores["fixed_context"] = np.mean(fixed, axis=0)
    scores["context_blend"] = (base + scores["fixed_context"]) / 2
    # A priori averages across distinct mechanisms, with fixed anchor proportions.
    diverse = np.mean(
        [
            scores["texture_all_0.1"],
            scores["geometry_whole_2_0.25"],
            scores["norm_half_gated"],
            scores["bilinear_e12_0.25"],
        ],
        axis=0,
    )
    scores["diverse_blend"] = 0.65 * base + 0.35 * diverse
    if extra:
        for topic in ["base", "full"]:
            scores["stack_" + topic] = load(
                ROOT / "flower_stacking" / f"{topic}_fold{fold}", v, t
            )["nested_stack"]
        support = load(ROOT / "flower_support" / f"fold{fold}", v, t)
        for k in ["support_blend", "neighbor_bias", "support_ridge"]:
            scores[k] = support[k]
        names = refit_names
        refit = np.mean(
            [
                load(ROOT / "flower_refit" / f"{name}_f{fold}", v, t)["adapted"]
                for name in names
            ],
            axis=0,
        )
        scores["refit"] = refit
        scores["stack_blend"] = 0.65 * scores["stack_full"] + 0.35 * refit
        scores["stack_bilinear"] = (
            0.65 * scores["stack_full"] + 0.35 * scores["bilinear_e24_0.75"]
        )
        scores["joint"] = (
            0.5 * scores["stack_full"] + 0.3 * refit + 0.2 * scores["bilinear_e24_0.75"]
        )
        for weight in (0.35, 0.60, 0.85):
            scores[f"refit_{weight:.2f}"] = weight * refit + (1 - weight) * base
        scores["refit_stack"] = 0.6 * refit + 0.25 * scores["stack_full"] + 0.15 * base
        scores["refit_texture"] = (
            0.6 * refit + 0.25 * base + 0.15 * scores["texture_all_0.1"]
        )
    return v, t, scores


def ba(y, p):
    return (
        pd.Series(y.to_numpy() == p.argmax(1))
        .groupby(y.reset_index(drop=True))
        .mean()
        .mean()
    )


def analyze(mode):
    extra = mode == "extra_labels"
    # Strong fold-0 models are excluded from method ranking on the transfer folds.
    rows = []
    for f in [1, 2]:
        v, _, scores = recipes(f, extra)
        control = ba(v.Target, scores["control"][: len(v)])
        for k, p in scores.items():
            value = ba(v.Target, p[: len(v)])
            rows.append({"fold": f, "recipe": k, "ba": value, "gain": value - control})
    table = pd.DataFrame(rows)
    locked = table.groupby("recipe").gain.mean().idxmax()
    v, t, scores = recipes(0, extra)
    folder = ROOT / "flower_round3" / mode
    report(folder, 0, scores)
    table.to_csv(folder / "transfer.csv", index=False)
    t.assign(Target=scores[locked][len(v) :].argmax(1)).to_csv(
        folder / "transfer_selected.csv", index=False
    )
    (folder / "transfer_selected.json").write_text(
        json.dumps(
            {"recipe": locked, "fold0_ba": ba(v.Target, scores[locked][: len(v)])},
            indent=2,
        )
    )
    print(
        mode,
        "transfer selection",
        locked,
        "fold0",
        ba(v.Target, scores[locked][: len(v)]),
        flush=True,
    )


if __name__ == "__main__":
    for mode in ("fixed_holdout", "extra_labels"):
        analyze(mode)
