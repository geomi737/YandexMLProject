"""Nested, bouquet-grouped calibration and stacking. Fits the test predictor on all OOF labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from torch.nn import functional as F

from .flower_sweep import OUT, D, frames
from .sweep_report import report

WORK = Path("baseline_experiments/flower_stacking")
GEOMETRY = Path("baseline_experiments/flower_geometry")
TEXTURE = Path("baseline_experiments/flower_covariance")
BILINEAR = Path("baseline_experiments/flower_bilinear")


def predictions(folder, v, t):
    assert np.array_equal(pd.read_csv(folder / "validation.csv").Id, v.Id)
    assert np.array_equal(pd.read_csv(folder / "submission_local.csv").Id, t.Id)
    return np.load(folder / "predictions.npz")


def channels(fold, v, t, stage):
    if fold == 0:
        with predictions(OUT / "final", v, t) as p:
            cover = [
                "half_se800_prior_only",
                "median_0.75",
                "se800_control",
                "linear800_control",
                "supcon_scales_prior_only",
                "warm_mean_soft1_best+soft2_best",
                "warm_mean_se_best+detail_best+linear_best",
            ]
            data = [p[k] for k in cover]
    else:
        with predictions(OUT / f"wide_f{fold}_scales", v, t) as p:
            data = [p["control"], p["locked"]]
        with predictions(OUT / f"fold{fold}", v, t) as p:
            data.extend(
                [p[f"wide_f{fold}_ema_experts"], p[f"wide_f{fold}_ema_with_knn"]]
            )
    if stage != "base":
        with predictions(TEXTURE / f"fold{fold}", v, t) as p:
            data.extend([p["all_0.1"], p["texture_0.1"]])
    if stage == "full":
        with predictions(GEOMETRY / f"fold{fold}", v, t) as p:
            data.extend([p["all_8_0.25"], p["reflect_2_0.75"], p["square_8_0.75"]])
        for name in ["parallel", "se800"] if fold == 0 else [f"wide_f{fold}"]:
            with predictions(BILINEAR / name, v, t) as p:
                data.extend([p["e6_0.25"], p["e24_0.25"]])
    return np.stack(data, axis=1)


def visual_context(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        a = np.asarray(im.resize((32, 32))).astype(float) / 255
        hsv = np.asarray(im.resize((32, 32)).convert("HSV")).astype(float) / 255
    context = [
        np.log(w / h),
        np.log(w * h),
        a.std(),
        np.abs(np.diff(a, axis=0)).mean(),
        np.abs(np.diff(a, axis=1)).mean(),
    ]
    for region in [hsv, hsv[8:-8, 8:-8]]:
        for ch, bins in [(0, 12), (1, 5), (2, 5)]:
            hist = np.histogram(region[:, :, ch], bins=bins, range=(0, 1))[0]
            context.extend(np.sqrt(hist / hist.sum()))
    return context


def make_folds(y, groups, n):
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=217)
    parts = list(splitter.split(np.zeros(len(y)), y, groups))
    seen = np.zeros(len(y), dtype=int)
    for fit, valid in parts:
        assert set(groups[fit]).isdisjoint(groups[valid])
        assert len(np.unique(y[fit])) == 30
        seen[valid] += 1
    assert (seen == 1).all()
    return parts


def fit_predict(logits, context, labels, fit, query, mode):
    if mode == "identity":
        return logits[query, 0].softmax(1).numpy()
    z = logits[fit]
    # The reference model is the offset. Penalize all departures from its scores.
    _n, k, c = z.shape
    scale = context[fit].std(0).clamp_min(0.05)
    side = ((context - context[fit].mean(0)) / scale).clamp(-4, 4)
    coeff = torch.zeros(k, requires_grad=True)
    bias = torch.zeros(c, requires_grad=True)
    adjustment = torch.zeros(c, c, requires_grad=True)
    side_weight = torch.zeros(side.shape[1], c, requires_grad=True)

    def forward(index):
        a = logits[index]
        s = a[:, 0] + torch.einsum("nkc,k->nc", a, coeff) + bias
        if mode in ("matrix", "visual"):
            s = s + a[:, 0] @ adjustment
        if mode == "visual":
            s = s + side[index] @ side_weight
        return s

    opt = torch.optim.LBFGS(
        [coeff, bias, adjustment, side_weight],
        lr=1,
        max_iter=55,
        tolerance_grad=2e-6,
        line_search_fn="strong_wolfe",
    )
    y = labels[fit]
    w = 1 / torch.bincount(y, minlength=c)[y].float()
    w = w / w.sum()

    def step():
        opt.zero_grad()
        loss = (F.cross_entropy(forward(fit), y, reduction="none") * w).sum()
        loss = (
            loss
            + 0.035 * coeff.square().sum()
            + 0.12 * bias.square().mean()
            + 0.06 * adjustment.square().sum()
            + 0.035 * side_weight.square().sum()
        )
        loss.backward()
        return loss

    opt.step(step)
    with torch.no_grad():
        return forward(query).softmax(1).numpy()


def balanced_nll(p, y):
    losses = -np.log(np.clip(p[np.arange(len(y)), y], 1e-8, 1))
    return np.mean(np.bincount(y, weights=losses) / np.bincount(y))


def choose(logits, context, y, groups, indices, modes):
    inner = make_folds(y[indices], groups[indices], 3)
    losses = {}
    for mode in modes:
        pred = np.zeros((len(indices), 30))
        for train, val in inner:
            pred[val] = fit_predict(
                logits, context, torch.as_tensor(y), indices[train], indices[val], mode
            )
        losses[mode] = balanced_nll(pred, y[indices])
    return min(losses, key=losses.get), losses


def run(fold, stage):
    torch.set_num_threads(2)
    _, v, t = frames(fold)
    p = channels(fold, v, t, stage)
    assert np.isfinite(p).all() and np.allclose(p.sum(2), 1, atol=1e-5)
    logits = torch.from_numpy(np.log(np.maximum(p, 1e-8)).astype("float32"))
    logits = logits - logits.mean(2, keepdim=True)
    y = v.Target.to_numpy()
    source = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    groups = np.array([source.get(i, i) for i in v.Id])
    ctx = torch.tensor(
        [
            visual_context(D / folder / (i + ".jpg"))
            for frame, folder in [(v, "train"), (t, "kaggle_test")]
            for i in frame.Id
        ],
        dtype=torch.float32,
    )
    modes = ["identity", "weights", "matrix", "visual"]
    oof = np.zeros((len(v), 30))
    splits = []
    choices = []
    individual = {m: np.zeros_like(oof) for m in modes}
    for split, (fit, q) in enumerate(make_folds(y, groups, 5)):
        mode, loss = choose(logits, ctx, y, groups, fit, modes)
        for m in modes:
            individual[m][q] = fit_predict(logits, ctx, torch.as_tensor(y), fit, q, m)
        oof[q] = individual[mode][q]
        splits.extend((v.Id[i], groups[i], split) for i in q)
        choices.append({"split": split, "mode": mode, "inner_loss": loss})
    fit = np.arange(len(v))
    q = np.arange(len(v), len(v) + len(t))
    mode, loss = choose(logits, ctx, y, groups, fit, modes)
    final = {m: fit_predict(logits, ctx, torch.as_tensor(y), fit, q, m) for m in modes}
    scores = {"control": p[:, 0], "nested_stack": np.concatenate([oof, final[mode]])}
    folder = WORK / f"{stage}_fold{fold}"
    report(folder, fold, scores)
    np.savez_compressed(folder / "diagnostic_modes.npz", **individual)
    np.savez_compressed(
        folder / "stack.npz",
        ids=v.Id.to_numpy(dtype=str),
        test_ids=t.Id.to_numpy(dtype=str),
        val=oof,
        test=final[mode],
    )
    t.assign(Target=final[mode].argmax(1)).to_csv(
        folder / "stack_submission.csv", index=False
    )
    pd.DataFrame(splits, columns=["Id", "source_group", "outer_split"]).to_csv(
        folder / "outer_splits.csv", index=False
    )
    (folder / "selection.json").write_text(
        json.dumps({"outer": choices, "final": mode, "inner_loss": loss}, indent=2)
    )
    print("nested choices", [item["mode"] for item in choices], mode, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["base", "texture", "full"])
    parser.add_argument("fold", type=int)
    args = parser.parse_args()
    run(args.fold, args.stage)
