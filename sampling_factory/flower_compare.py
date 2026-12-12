"""Audit out-of-fold predictions, fixed holdout and separate transfer controls."""

from pathlib import Path

import numpy as np
import pandas as pd

from .flower_round3 import ba, load, recipes
from .flower_sweep import D
from .sweep_report import report

ROOT = Path("baseline_experiments")
DEST = ROOT / "flower_round3"


def validate_groups(v, frame, cols):
    ids = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    indexed = frame.set_index("Id", verify_integrity=True)
    assert len(indexed) == len(v)
    checked = indexed.loc[v.Id].copy()
    checked["bouquet"] = ids.loc[v.Id]
    for col in cols:
        assert checked[col].notna().all()
        assert checked.groupby("bouquet")[col].nunique().eq(1).all()
        assert checked[col].nunique() == 5


def evaluate(fold):
    v, t, all_scores = recipes(fold, True)
    base = all_scores["control"]
    views = load(ROOT / "flower_views3" / f"fold{fold}", v, t)
    hold = {
        k: p
        for k, p in all_scores.items()
        if k.startswith(
            (
                "geometry_",
                "texture_",
                "bilinear_",
                "norm_",
                "parallel_",
                "se800_",
                "context_",
                "fixed_",
                "diverse_",
            )
        )
    }
    hold.update(
        {
            "control": base,
            **{"views_" + k: p for k, p in views.items() if k != "control"},
        }
    )
    for k in ("rotations_0.75", "small_angles_0.25", "zoom_0.25", "zoom_0.75"):
        hold["weighted_" + k] = (
            0.4 * base + 0.4 * views[k] + 0.2 * all_scores["texture_texture_0.1"]
        )
    scores = {
        "control": base,
        "nested": all_scores["stack_full"],
        "original_refit": all_scores["refit"],
    }
    reliability = load(ROOT / "flower_reliability" / f"fold{fold}", v, t)
    for mode in ("linear", "agreement"):
        scores[mode] = reliability[mode]
    for version in ("original", "extended"):
        folder = ROOT / "flower_repeat" / f"{version}_{fold}"
        data = load(folder, v, t)
        partition = pd.read_csv(folder / "partitions.csv")
        validate_groups(v, partition, partition.columns[2:])
        for mode in ("matrix", "visual", "average"):
            scores[version + "_" + mode] = data[mode]
    for arch in ["se800", "parallel"] if fold == 0 else ["wide"]:
        sub = ROOT / "flower_refit" / f"{arch}_f{fold}"
        validate_groups(v, pd.read_csv(sub / "outer_splits.csv"), ["split"])
    validate_groups(
        v,
        pd.read_csv(ROOT / "flower_stacking" / f"full_fold{fold}" / "outer_splits.csv"),
        ["outer_split"],
    )
    scores["calibrated_mean"] = np.mean(
        [scores["extended_visual"], scores["original_visual"], scores["agreement"]],
        axis=0,
    )
    for k in ("extended_average", "nested", "calibrated_mean"):
        scores[k + "_with_zoom"] = 0.65 * scores[k] + 0.35 * views["mix_zoom_0.75"]
        scores[k + "_with_refit"] = 0.65 * scores[k] + 0.35 * scores["original_refit"]
        scores[k + "_with_views"] = 0.65 * scores[k] + 0.35 * views["rotations_0.75"]
    if fold == 0:
        refitted = []
        for arch in ["se800", "parallel"]:
            sub = ROOT / "flower_refit" / f"bilinear_{arch}_f0"
            groups = pd.read_csv(sub / "outer_splits.csv")
            validate_groups(v, groups, ["split"])
            p = load(sub, v, t)["adapted"]
            for i in range(6):
                with np.load(sub / f"split_{i}.npz") as raw:
                    names = t.Id if i == 5 else groups.loc[groups.split == i, "Id"]
                    assert np.array_equal(raw["ids"], names)
                    indices = (
                        len(v) + np.arange(len(t))
                        if i == 5
                        else pd.Index(v.Id).get_indexer(names)
                    )
                    assert np.allclose(p[indices], raw["p"])
            refitted.append(p)
            scores["refitted_" + arch] = p
            with np.load(sub / "fixed.npz") as data:
                assert np.array_equal(data["ids"], np.concatenate([v.Id, t.Id]))
                hold["context_" + arch] = data["p"]
                hold["context_mix_" + arch] = 0.5 * (base + data["p"])
        scores["both_refitted"] = np.mean(refitted, axis=0)
        for k in ("nested", "extended_average", "original_average"):
            for w in (0.25, 0.5):
                scores[f"{k}_bilinear_{w}"] = (1 - w) * scores[k] + w * scores[
                    "both_refitted"
                ]
    return v, hold, scores


def interval(v, p, control):
    y = v.Target.to_numpy()
    g = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id.loc[v.Id]
    codes, unique = pd.factorize(g)
    correct = p[: len(v)].argmax(1) == y
    baseline = control[: len(v)].argmax(1) == y
    delta = correct.astype(float) - baseline.astype(float)
    hist = np.zeros((len(unique), 30))
    gain = np.zeros_like(hist)
    np.add.at(hist, (codes, y), 1.0)
    np.add.at(gain, (codes, y), delta)
    rng = np.random.default_rng(202612)
    samples = []
    for _ in range(50):
        counts = rng.multinomial(
            len(unique), np.full(len(unique), 1 / len(unique)), size=100
        )
        support = counts @ hist
        valid = (support > 0).all(1)
        samples.extend(((counts[valid] @ gain) / support[valid]).mean(1))
    return {
        "correct": int(correct.sum()),
        "fixed": int((delta == 1).sum()),
        "lost": int((delta == -1).sum()),
        "groups": len(unique),
        "lo": np.quantile(samples, 0.025),
        "hi": np.quantile(samples, 0.975),
    }


def main():
    rows = []
    for f in (1, 2, 0):
        v, hold, extra = evaluate(f)
        for kind, scores in [("same_split", hold), ("crossfit", extra)]:
            control = ba(v.Target, scores["control"][: len(v)])
            for name, p in scores.items():
                value = ba(v.Target, p[: len(v)])
                rows.append(
                    {
                        "fold": f,
                        "kind": kind,
                        "recipe": name,
                        "ba": value,
                        "gain": value - control,
                    }
                )
            if f:
                continue
            folder = DEST / kind
            report(folder, f, scores)
            table = pd.read_csv(folder / "scores.csv")
            top = table.recipe.iloc[0]
            print(kind, top, interval(v, scores[top], scores["control"]))
            metrics = [
                dict(recipe=name, **interval(v, scores[name], scores["control"]))
                for name in dict.fromkeys(
                    [top, "control"]
                    + (["nested", "extended_average"] if kind == "crossfit" else [])
                )
            ]
            pd.DataFrame(metrics).to_csv(folder / "paired.csv", index=False)
    pd.DataFrame(rows).to_csv(DEST / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
