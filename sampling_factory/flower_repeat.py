"""Repeat group cross-fitting to quantify split variance and stabilize calibration."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from .flower_stacking import (
    channels,
    fit_predict,
    predictions,
    visual_context,
)
from .flower_sweep import D, frames
from .sweep_report import report

ROOT = Path("baseline_experiments")
SEEDS = (217, 1933, 8821, 5587, 401, 61, 7927)


def prepare(fold, extra):
    tr, v, t = frames(fold)
    raw = channels(fold, v, t, "full")
    if extra:
        new = []
        with predictions(ROOT / "flower_views3" / f"fold{fold}", v, t) as p:
            new.extend(
                [p[k] for k in ("rotations_0.25", "small_angles_0.75", "zoom_0.25")]
            )
        with predictions(ROOT / "flower_norm" / f"fold{fold}", v, t) as p:
            new.extend([p[k] for k in ("gated", "original")])
        with predictions(ROOT / "flower_geometry" / f"fold{fold}", v, t) as p:
            new.extend([p[k] for k in ("crop_2_0.25", "whole_2_0.25")])
        for name in ["parallel", "se800"] if fold == 0 else ["wide"]:
            with np.load(
                ROOT / "flower_refit" / f"{name}_f{fold}" / "fixed.npz"
            ) as data:
                assert np.array_equal(data["ids"], np.concatenate([v.Id, t.Id]))
                new.append(data["p"])
        raw = np.concatenate([raw, np.stack(new, axis=1)], axis=1)
    ctx = torch.tensor(
        [
            visual_context(D / folder / (i + ".jpg"))
            for frame, folder in [(v, "train"), (t, "kaggle_test")]
            for i in frame.Id
        ],
        dtype=torch.float32,
    )
    source = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    groups = source.loc[v.Id].to_numpy()
    assert set(groups).isdisjoint(source.loc[tr.Id])
    z = torch.tensor(np.log(raw.clip(min=1e-8)), dtype=torch.float32)
    return z - z.mean(2, keepdim=True), ctx, groups, v, t, raw[:, 0]


def run(fold, extra):
    torch.set_num_threads(2)
    folder = ROOT / "flower_repeat" / f"{'extended' if extra else 'original'}_{fold}"
    folder.mkdir(exist_ok=True, parents=True)
    z, ctx, groups, v, t, base = prepare(fold, extra)
    y = torch.tensor(v.Target.to_numpy())
    rows = []
    partitions = v[["Id"]].assign(source=groups)
    modes = ["matrix", "visual"]
    all_predictions = {k: [] for k in modes}
    {k: [] for k in modes}
    for seed in SEEDS:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        split = np.full(len(v), -1)
        outputs = {k: np.zeros((len(v), 30)) for k in modes}
        for j, (fit, q) in enumerate(
            splitter.split(np.zeros(len(y)), y.numpy(), groups)
        ):
            assert set(groups[fit]).isdisjoint(groups[q]) and (split[q] == -1).all()
            split[q] = j
            for mode in modes:
                outputs[mode][q] = fit_predict(z, ctx, y, fit, q, mode)
        assert np.all(split >= 0)
        partitions[str(seed)] = split
        for mode, p in outputs.items():
            all_predictions[mode].append(p)
            rows.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "ba": v.Target.eq(p.argmax(1)).groupby(v.Target).mean().mean(),
                }
            )
        print(fold, seed, rows[-1]["ba"], flush=True)
    scores = {"control": base}
    for mode in modes:
        test = fit_predict(
            z, ctx, y, np.arange(len(y)), np.arange(len(v), len(v) + len(t)), mode
        )
        scores[mode] = np.concatenate([np.mean(all_predictions[mode], axis=0), test])
    scores["average"] = (scores["matrix"] + scores["visual"]) / 2
    report(folder, fold, scores)
    np.savez_compressed(folder / "repeats.npz", **all_predictions)
    partitions.to_csv(folder / "partitions.csv", index=False)
    pd.DataFrame(rows).to_csv(folder / "variation.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    for f in [1, 2, 0]:
        run(f, args.extra)
