"""Compare texture models with attribute heads, using fixed and grouped evaluation."""

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from .flower_compare import ROOT, interval, validate_groups
from .flower_local import WORK
from .flower_repeat import SEEDS, prepare
from .flower_stacking import fit_predict, predictions
from .flower_sweep import frames
from .sweep_report import report


def texture_scores(tr, v, t):
    z = []
    for name in ["residual", "linear800"]:
        with np.load(WORK / f"{name}_texture.npz") as data:
            if not np.array_equal(data["ids"], np.concatenate([v.Id, t.Id])):
                raise ValueError("Mismatched texture IDs")
            z.append(data["logits"])
    logits = np.stack(z, axis=1)
    prior = np.log(np.bincount(tr.Target))
    whole = logits.reshape(len(logits), 2, 3, 2, 2, 30)[:, :, :, 0].mean((2, 3))
    return {
        "residual": softmax(logits[:, 0].mean(1) - 0.5 * prior, axis=1),
        "linear800": softmax(logits[:, 1].mean(1) - 0.5 * prior, axis=1),
        "pair": softmax(logits.mean(2) - 0.5 * prior, axis=2).mean(1),
        "pair_whole": softmax(whole - 0.5 * prior, axis=2).mean(1),
        "pair_strong_prior": softmax(logits.mean(2) - 0.75 * prior, axis=2).mean(1),
    }


def fit_profile(z, ctx, labels, fit, query, mode):
    """Learn the typical wrong alternatives for each species from other bouquets."""
    if mode in ("matrix", "visual"):
        return fit_predict(z, ctx, labels, fit, query, mode)
    consensus = z.mean(1)
    # Normalized scores retain information about unlikely classes even for confident images.
    pattern = F.normalize(consensus) * 5
    alternatives = consensus.softmax(1).sqrt() * 4
    features = [pattern, alternatives]
    if mode == "appearance":
        color = ((ctx - ctx[fit].mean(0)) / ctx[fit].std(0).clamp_min(0.05)).clamp(
            -3, 3
        )
        features.append(color)
    x = torch.cat(features, 1)
    weights = torch.zeros(z.size(1), requires_grad=True)
    shifts = torch.zeros(x.size(1), 30, requires_grad=True)
    bias = torch.zeros(30, requires_grad=True)
    opt = torch.optim.LBFGS(
        [weights, shifts, bias], max_iter=50, line_search_fn="strong_wolfe"
    )
    y = labels[fit]
    # Fit natural posterior probabilities with an explicit sampling offset.
    prior = torch.bincount(y, minlength=30).float().clamp_min(1).log()

    def logits(idx):
        return (
            z[idx, 0]
            + torch.einsum("nkc,k->nc", z[idx], weights)
            + x[idx] @ shifts
            + bias
        )

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits(fit) + prior, y)
        loss = (
            loss
            + 0.025 * weights.square().sum()
            + 0.022 * shifts.square().sum()
            + 0.008 * bias.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return logits(query).softmax(1).numpy()


def stack(extra):
    z, ctx, groups, v, t, _ = prepare(0, True)
    add = torch.tensor(np.log(np.stack(extra, 1).clip(min=1e-8)), dtype=torch.float32)
    z = torch.cat([z, add - add.mean(2, keepdim=True)], 1)
    y = torch.tensor(v.Target.to_numpy())
    partitions = v[["Id"]].assign(source=groups)
    scores = {}
    for mode in ("matrix", "visual", "profile", "appearance"):
        result = np.zeros((len(v) + len(t), 30))
        for seed in SEEDS:
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            seen = np.full(len(v), -1)
            for i, (fit, q) in enumerate(cv.split(v, y.numpy(), groups)):
                assert set(groups[fit]).isdisjoint(groups[q]) and (seen[q] == -1).all()
                seen[q] = i
                result[q] += fit_profile(z, ctx, y, fit, q, mode) / len(SEEDS)
            assert (seen >= 0).all()
            partitions[str(seed)] = seen
        result[len(v) :] = fit_profile(
            z, ctx, y, np.arange(len(v)), np.arange(len(v), len(result)), mode
        )
        scores[mode] = result
        print("Calibrated", mode, flush=True)
    validate_groups(v, partitions, partitions.columns[2:])
    partitions.to_csv(WORK / "partitions.csv", index=False)
    scores["average"] = (scores["matrix"] + scores["visual"]) / 2
    scores["combined"] = (
        scores["average"] + scores["profile"] / 2 + scores["appearance"] / 2
    ) / 2
    return scores


def compare(protocol, v, scores):
    out = WORK / protocol
    report(out, 0, scores)
    table = pd.read_csv(out / "scores.csv")
    best = table.recipe.iloc[0]
    paired = interval(v, scores[best], scores["control"])
    print(protocol, best, paired, flush=True)
    pd.DataFrame([dict(recipe=best, **paired)]).to_csv(out / "paired.csv", index=False)


def main():
    torch.set_num_threads(2)
    tr, v, t = frames(0)
    with predictions(ROOT / "flower_round3" / "same_split", v, t) as p:
        fixed = p["views_mix_zoom_0.75"]
    with predictions(ROOT / "flower_round3" / "crossfit", v, t) as p:
        previous = p["extended_average_bilinear_0.25"]
        refit = p["both_refitted"]
    with predictions(WORK / "fixed_f0", v, t) as p:
        neighbours = [p[k] for k in ["whole", "centre", "middle_centre", "late_centre"]]
    scores = texture_scores(tr, v, t)
    hold = {"control": fixed, **scores}
    cross = {"control": previous}
    for key, p in scores.items():
        for w in [0.2, 0.4]:
            hold[f"{key}_{w}"] = (1 - w) * fixed + w * p
            cross[f"{key}_{w}"] = (1 - w) * previous + w * p
    compare("same_split", v, hold)
    calibrated = stack(
        [
            fixed,
            scores["residual"],
            scores["linear800"],
            scores["pair_whole"],
            *neighbours,
        ]
    )
    for key, p in calibrated.items():
        cross[key] = p
        for w in [0.25, 0.5]:
            cross[f"{key}_adapted_{w}"] = (1 - w) * p + w * refit
    compare("crossfit", v, cross)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
