"""Summarize all fourth-round runs and audit blends of out-of-bouquet predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .flower_compare import ROOT, interval, validate_groups
from .flower_fusion4 import texture_scores
from .flower_local import WORK
from .flower_pool import views
from .flower_stacking import predictions
from .flower_sweep import OUT, ba, frames
from .sweep_report import report


def blends(v, t):
    with predictions(WORK / "crossfit", v, t) as p:
        control, pair = p["control"], p["pair_0.2"]
    with predictions(WORK / "crossfit_f0", v, t) as p:
        residual = p["whole_residual_5"]
    with predictions(WORK / "pool_f0", v, t) as p:
        median = p["zoom_median_0.75"]
    with predictions(WORK / "correction_f0", v, t) as p:
        correction = p["joint_0.03"]
    with predictions(ROOT / "flower_round3" / "crossfit", v, t) as p:
        refit = p["both_refitted"]
        np.testing.assert_allclose(control, p["extended_average_bilinear_0.25"])
    for name in ["parallel", "se800"]:
        groups = pd.read_csv(
            ROOT / "flower_refit" / f"bilinear_{name}_f0" / "outer_splits.csv"
        )
        validate_groups(v, groups, ["split"])
    partition = pd.read_csv(ROOT / "flower_repeat" / "extended_0" / "partitions.csv")
    validate_groups(v, partition, partition.columns[2:])
    log_pair = np.log(pair.clip(min=1e-8))
    log_residual = np.log(residual.clip(min=1e-8))
    delta = log_residual - np.log(control.clip(min=1e-8))
    scores = {
        "control": control,
        "pair_residual": (pair + residual) / 2,
        "three": (control + pair + residual) / 3,
        "with_median": 0.8 * pair + 0.2 * median,
        "with_refit": 0.75 * pair + 0.25 * refit,
        "with_correction": 0.75 * pair + 0.25 * correction,
        "with_baseline": (pair + control) / 2,
        "balanced": 0.5 * pair + 0.25 * residual + 0.25 * refit,
        "four": 0.4 * pair + 0.2 * (residual + median + refit),
        "geometric": softmax(0.5 * (log_pair + log_residual), axis=1),
        "delta": softmax(log_pair + delta, axis=1),
        "half_delta": softmax(log_pair + 0.5 * delta, axis=1),
    }
    # Check nearby weights to see whether the gain holds away from the selected point.
    for fraction in (0.15, 0.2, 0.3, 0.35):
        scores[f"refit_{fraction}"] = (1 - fraction) * pair + fraction * refit
    return scores


def replay():
    """Rebuild the two selected recipes directly from model outputs and audit partition sensitivity."""
    tr, v, t = frames(0)
    m = len(v)
    ids = np.concatenate([v.Id, t.Id])
    z = views(0, ids)[:, :, :, [0, 1, 6, 7]]
    z = z - z.mean(-1, keepdims=True)
    logits = np.median(z.reshape(len(ids), 2, -1, 30), axis=2)
    prior = np.log(np.bincount(tr.Target))
    with predictions(OUT / "final", v, t) as p:
        fixed = 0.5 * p["half_se800_prior_only"] + 0.5 * softmax(
            logits - 0.75 * prior, axis=2
        ).mean(1)
    attributes = texture_scores(tr, v, t)["pair"]
    adapted = np.zeros_like(fixed)
    for name in ["parallel", "se800"]:
        folder = ROOT / "flower_refit" / f"bilinear_{name}_f0"
        partition = pd.read_csv(folder / "outer_splits.csv")
        validate_groups(v, partition, ["split"])
        for split in range(6):
            target_ids = (
                t.Id if split == 5 else partition.loc[partition.split == split, "Id"]
            )
            with np.load(folder / f"split_{split}.npz") as raw:
                assert np.array_equal(raw["ids"], target_ids)
                idx = pd.Index(ids).get_indexer(target_ids)
                assert (idx >= 0).all()
                adapted[idx] += raw["p"] / 2
    folder = ROOT / "flower_repeat" / "extended_0"
    partition = pd.read_csv(folder / "partitions.csv")
    validate_groups(v, partition, partition.columns[2:])
    assert np.array_equal(partition.Id, v.Id)
    with np.load(folder / "repeats.npz") as data:
        repeats = (data["matrix"] + data["visual"]) / 2
    with predictions(folder, v, t) as p:
        stack = (p["matrix"] + p["visual"]) / 2
    np.testing.assert_allclose(repeats.mean(0), stack[:m], atol=1e-6)
    combined = 0.51 * stack + 0.32 * adapted + 0.17 * attributes
    rows = []
    for seed, calibration in zip(partition.columns[2:], repeats, strict=True):
        old = 0.75 * calibration + 0.25 * adapted[:m]
        new = 0.51 * calibration + 0.32 * adapted[:m] + 0.17 * attributes[:m]
        b = ba(v.Target, old.argmax(1))
        a = ba(v.Target, new.argmax(1))
        rows.append({"seed": seed, "previous": b, "updated": a, "gain": a - b})
    pd.DataFrame(rows).to_csv(WORK / "sensitivity.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    for kind, prob in [("fixed", fixed), ("crossfit", combined)]:
        assert len(t) == 676 and t.Id.is_unique and np.isfinite(prob).all()
        assert (prob >= 0).all() and np.allclose(prob.sum(1), 1)
        submission = t[["Id"]].assign(Target=prob[m:].argmax(1))
        submission.to_csv(WORK / f"replay_{kind}.csv", index=False)
        print(
            kind,
            ba(v.Target, prob[:m].argmax(1)),
            int((prob[:m].argmax(1) == v.Target).sum()),
        )


def main():
    _, v, t = frames(0)
    scores = blends(v, t)
    report(WORK / "blend", 0, scores)
    tables = []
    for fold in (0, 1, 2):
        folders = [
            (f"pool_f{fold}", "fixed"),
            (f"fixed_f{fold}", "fixed"),
            (f"crossfit_f{fold}", "crossfit"),
            (f"correction_f{fold}", "crossfit"),
        ]
        if fold == 0:
            folders += [
                ("same_split", "fixed"),
                ("crossfit", "crossfit"),
                ("blend", "crossfit"),
            ]
        for folder, protocol in folders:
            tab = pd.read_csv(WORK / folder / "scores.csv")
            base = tab.loc[tab.recipe == "control", "ba"].item()
            tables.append(
                tab.assign(
                    fold=fold, protocol=protocol, source=folder, gain=tab.ba - base
                )
            )
    results = pd.concat(tables, ignore_index=True)
    results.to_csv(WORK / "comparison.csv", index=False)
    paired = []
    for protocol in ("fixed", "crossfit"):
        subset = results[(results.fold == 0) & (results.protocol == protocol)]
        top = subset.loc[subset.ba.idxmax()]
        with predictions(WORK / top.source, v, t) as data:
            prob = data[top.recipe]
            control = data["control"]
        assert len(t) == 676 and t.Id.is_unique and np.isfinite(prob).all()
        assert (prob >= 0).all() and np.allclose(prob.sum(1), 1)
        submission = t[["Id"]].assign(Target=prob[len(v) :].argmax(1))
        prev = pd.read_csv(
            Path("sampling_factory/round3_results")
            / f"submission_{'same_split' if protocol == 'fixed' else protocol}.csv"
        )
        assert prev.Id.equals(t.Id) and np.array_equal(
            prev.Target, control[len(v) :].argmax(1)
        )
        submission.to_csv(WORK / f"submission_{protocol}.csv", index=False)
        details = dict(
            protocol=protocol,
            recipe=top.recipe,
            ba=top.ba,
            standard=top.standard,
            gain=top.gain,
            changed_test=int((prev.Target != submission.Target).sum()),
            **interval(v, prob, control),
        )
        print(details, flush=True)
        paired.append(details)
    pd.DataFrame(paired).to_csv(WORK / "paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    with threadpool_limits(limits=2):
        if parser.parse_args().replay:
            replay()
        else:
            main()
