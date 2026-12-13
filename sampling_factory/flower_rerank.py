"""Rerank close species with pairwise logistic loss on other bouquets' fixed predictions."""

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from .flower_compare import ROOT, interval, validate_groups
from .flower_fusion4 import texture_scores
from .flower_local import WORK as LOCAL
from .flower_pool import views
from .flower_repeat import prepare
from .flower_stacking import predictions
from .flower_sweep import D, ba, frames
from .sweep_report import report

WORK = ROOT / "flower_rerank"
K = 5


def edge_features(path):
    """Describe the distribution and alignment of petal edges relative to the centre."""
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    features = []
    for size in (32, 80):
        a = (
            np.asarray(rgb.resize((size, size), Image.Resampling.BILINEAR), dtype=float)
            / 255
        )
        coords = np.linspace(-1, 1, size)
        radius = np.hypot(coords[:, None], coords)
        angle = np.arctan2(coords[:, None], coords)
        grey = a.mean(2)
        dy, dx = np.gradient(grey)
        mag = np.hypot(dx, dy)
        direction = np.arctan2(dy, dx)
        for mask in (radius < 0.6, radius >= 0.6):
            w = mag[mask]
            features.extend([w.mean(), w.std(), grey[mask].mean(), grey[mask].std()])
            w = w / (w.sum() + 1e-8)
            for theta in (direction, direction - angle):
                for freq in (2, 4):
                    phase = theta[mask] * freq
                    features.extend([w @ np.cos(phase), w @ np.sin(phase)])
    return features


def inputs():
    tr, v, t = frames(0)
    z, context, groups, val, test, _ = prepare(0, True)
    assert v.Id.equals(val.Id) and t.Id.equals(test.Id)
    partition = pd.read_csv(ROOT / "flower_repeat/extended_0/partitions.csv")
    validate_groups(v, partition, partition.columns[2:])
    assert partition.Id.equals(v.Id) and np.array_equal(partition.source, groups)
    with predictions(LOCAL / "pool_f0", v, t) as p:
        fixed = p["zoom_median_0.75"]
    attrs = texture_scores(tr, v, t)
    extra = [fixed, attrs["residual"], attrs["linear800"]]
    with predictions(LOCAL / "fixed_f0", v, t) as p:
        extra.extend([p["whole"], p["centre"]])
    raw = torch.as_tensor(
        np.log(np.stack(extra, 1).clip(min=1e-8)), dtype=torch.float32
    )
    evidence = torch.cat([z, raw - raw.mean(2, keepdim=True)], 1)
    # Characterize the spread of each candidate's evidence and its stability under rotations.
    raw = views(0, np.concatenate([v.Id, t.Id])).reshape(len(fixed), -1, 30)
    raw = torch.as_tensor(raw, dtype=torch.float32)
    centered = raw - raw.mean(2, keepdim=True)
    stats = torch.stack(
        [
            evidence.std(1),
            centered.std(1),
            (evidence == evidence.amax(2, keepdim=True)).float().mean(1),
            (raw == raw.amax(2, keepdim=True)).float().mean(1),
            centered.quantile(0.1, dim=1),
            centered.quantile(0.9, dim=1),
        ],
        1,
    )
    z = torch.cat([evidence, stats], 1)
    anchor = torch.as_tensor(np.log(fixed.clip(min=1e-8)), dtype=torch.float32)
    candidates = anchor.topk(K, dim=1).indices
    prior = torch.as_tensor(np.log(np.bincount(tr.Target)), dtype=torch.float32)
    edges = torch.tensor(
        [
            edge_features(D / folder / f"{i}.jpg")
            for frame, folder in [(v, "train"), (t, "kaggle_test")]
            for i in frame.Id
        ],
        dtype=torch.float32,
    )
    return (anchor, candidates, z, context, edges, prior), partition, v, t


def fit_predict(data, y, train, query, mode):
    anchor, candidates, z, context, edges, prior = data
    # Compare the true label with the other top-K candidates. A rare missing true
    # label cannot be recovered by reordering and contributes no training pairs.
    hits = candidates[train] == y[train, None]
    fit = train[hits.any(1).numpy()]
    classes = candidates[fit]
    positive = y[fit]
    negative = classes[classes != positive[:, None]].view(-1, K - 1)
    features = z[:, 0]
    if mode in ("visual", "petals", "shape"):
        visual = (
            (context - context[fit].mean(0)) / context[fit].std(0).clamp_min(0.05)
        ).clamp(-3, 3)
        if mode in ("petals", "shape"):
            shape = (
                (edges - edges[fit].mean(0)) / edges[fit].std(0).clamp_min(0.01)
            ).clamp(-3, 3)
            visual = torch.cat([visual, 0.65 * shape], 1) if mode == "petals" else shape
        features = torch.cat([features, visual], 1)
    coeff = torch.zeros(z.size(1), requires_grad=True)
    bias = torch.zeros(30, requires_grad=True)
    matrix = torch.zeros(features.size(1), 30, requires_grad=True)
    interactions = torch.zeros(30, 30, requires_grad=True)
    params = [coeff, bias, matrix, interactions]
    opt = torch.optim.LBFGS(params, max_iter=40, line_search_fn="strong_wolfe")
    # Prior offset models natural training pairs while inference targets mean recall.
    offset = prior[positive, None] - prior[negative]
    if mode == "balanced":
        offset = torch.zeros_like(offset)
        weights = (-prior[positive]).exp()
        weights = weights / weights.mean()
    else:
        weights = torch.ones(len(fit))

    def logits(indices):
        return (
            anchor[indices]
            + torch.einsum("nkc,k->nc", z[indices], coeff)
            + bias
            + features[indices] @ matrix
        )

    def closure():
        opt.zero_grad()
        score = logits(fit)
        relative = score.gather(1, positive[:, None]) - score.gather(1, negative)
        pair = interactions - interactions.T
        relative = relative + pair[positive[:, None], negative]
        # Closer alternatives have more weight than the last few candidates.
        cost = F.softplus(-relative - offset)
        loss = (cost * weights[:, None] / torch.arange(1, K)).sum(1).mean()
        loss = loss + 0.02 * coeff.square().sum() + 0.005 * bias.square().sum()
        loss = loss + 0.05 * matrix.square().sum() + 0.01 * interactions.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        cls = candidates[query]
        score = logits(query).gather(1, cls)
        pair = interactions - interactions.T
        # The average comparison is the least-squares projection of pair preferences
        # onto a consistent ordering of the five candidate classes.
        score += pair[cls[:, :, None], cls[:, None, :]].mean(2)
        original = anchor[query].softmax(1)
        mass = original.gather(1, cls).sum(1, keepdim=True)
        return original.scatter(1, cls, mass * score.softmax(1)).numpy()


def run():
    data, partition, v, t = inputs()
    y = torch.tensor(v.Target.to_numpy())
    rows = []
    reranked = {}
    m = len(v)
    for mode in ("prior", "balanced", "visual", "petals", "shape"):
        trials = []
        for seed in partition.columns[2:]:
            outputs = np.zeros((m, 30))
            split = partition[seed].to_numpy()
            for group in np.unique(split):
                train = np.flatnonzero(split != group)
                query = np.flatnonzero(split == group)
                outputs[query] = fit_predict(data, y, train, query, mode)
            trials.append(outputs)
            rows.append(
                {"mode": mode, "seed": seed, "ba": ba(v.Target, outputs.argmax(1))}
            )
            print(mode, seed, round(rows[-1]["ba"], 5), flush=True)
        test = fit_predict(data, y, np.arange(m), np.arange(m, m + len(t)), mode)
        reranked[mode] = np.concatenate([np.mean(trials, 0), test])
    reranked["average"] = np.mean(
        [reranked[k] for k in ("prior", "balanced", "visual")], 0
    )
    # Previous out-of-fold predictions enter only after training.
    with predictions(LOCAL / "blend", v, t) as p:
        control = p["refit_0.15"]
    with predictions(ROOT / "flower_round3/crossfit", v, t) as p:
        refit = p["both_refitted"]
    scores = {"control": control}
    for mode, p in reranked.items():
        scores[mode] = p
        for weight in (0.25, 0.5):
            scores[f"{mode}_mix_{weight}"] = (1 - weight) * control + weight * p
        scores[f"{mode}_refit"] = 0.5 * (refit + p)
        scores[f"{mode}_geometric"] = softmax(
            0.7 * np.log(control.clip(min=1e-8)) + 0.3 * np.log(p.clip(min=1e-8)),
            axis=1,
        )
    report(WORK, 0, scores)
    recipes = pd.read_csv(WORK / "scores.csv").recipe
    top = recipes[recipes != "control"].iloc[0]
    paired = interval(v, scores[top], control)
    print(top, paired, flush=True)
    pd.DataFrame([dict(recipe=top, **paired)]).to_csv(WORK / "paired.csv", index=False)
    pd.DataFrame(rows).to_csv(WORK / "variation.csv", index=False)
    partition.to_csv(WORK / "partitions.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
