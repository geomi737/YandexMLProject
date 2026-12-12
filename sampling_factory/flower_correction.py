"""Train a regularized classifier around the fixed ensemble on other bouquets."""

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from .flower_compare import ROOT, interval, validate_groups
from .flower_local import WORK
from .flower_neighbors import feature_kernels
from .flower_repeat import SEEDS
from .flower_stacking import predictions
from .flower_sweep import D, frames
from .sweep_report import report


def predict(kernel, scores, target, train, query):
    # Factor only the training block. Project each held-out crop into this basis.
    gram = kernel[train][:, train]
    gram.diagonal().add_(1e-4)
    factor = torch.linalg.cholesky(gram)
    new = torch.linalg.solve_triangular(factor, kernel[train][:, query], upper=False).T
    y = target[train]
    prior = torch.bincount(y, minlength=30).clamp_min(1).float().log()
    offset = scores[train] + prior
    responses = {}
    for penalty in (0.03, 0.12, 0.5):
        weights = torch.zeros(len(train), 30, requires_grad=True)
        opt = torch.optim.LBFGS([weights], max_iter=35, line_search_fn="strong_wolfe")

        def closure(opt=opt, weights=weights, penalty=penalty):
            opt.zero_grad()
            loss = (
                F.cross_entropy(offset + factor @ weights, y, reduction="sum")
                + penalty * weights.square().sum()
            )
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            responses[str(penalty)] = (scores[query] + new @ weights).softmax(1).numpy()
    return responses


def run(fold):
    tr, v, t = frames(fold)
    with predictions(WORK / f"fixed_f{fold}", v, t) as p:
        anchor = p["control"]
    with predictions(WORK / f"crossfit_f{fold}", v, t) as p:
        previous = p["control"]
    if fold == 0:
        with predictions(ROOT / "flower_round3" / "crossfit", v, t) as p:
            refit = p["both_refitted"]
    else:
        with predictions(ROOT / "flower_refit" / f"wide_f{fold}", v, t) as p:
            refit = p["adapted"]
    groups = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    assert set(groups.loc[tr.Id]).isdisjoint(groups.loc[v.Id])
    source = groups.loc[v.Id].to_numpy()
    n, m = len(tr), len(v)
    features = feature_kernels(fold, tr, v, t)
    # Middle blocks carry texture. The late blocks and classification scores encode species.
    affinity = 0.5 * (features["middle_centre"][n:, n:] + features["whole"][n:, n:])
    del features
    scores = torch.tensor(np.log(anchor.clip(min=1e-8)), dtype=torch.float32)
    scores = 1.4 * (scores - scores.mean(1, keepdim=True))
    encoded = F.normalize(scores)
    profile = encoded @ encoded.T
    affinity = torch.tensor(affinity, dtype=torch.float32)
    kernels = {
        "texture": affinity,
        "joint": 0.5 * affinity + 0.25 * profile + 0.25 * (2 * (profile - 1)).exp(),
    }
    target = torch.tensor(v.Target.to_numpy())
    partitions = v[["Id"]].assign(source=source)
    fitted = {}
    for seed in SEEDS:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        seen = np.full(m, -1)
        for split, (fit, q) in enumerate(cv.split(v, target.numpy(), source)):
            assert set(source[fit]).isdisjoint(source[q]) and (seen[q] == -1).all()
            seen[q] = split
            for name, kernel in kernels.items():
                for strength, p in predict(kernel, scores, target, fit, q).items():
                    fitted.setdefault(name + "_" + strength, np.zeros_like(anchor))[
                        q
                    ] += p / len(SEEDS)
        assert (seen >= 0).all()
        partitions[str(seed)] = seen
        print(fold, seed, flush=True)
    for name, kernel in kernels.items():
        for strength, p in predict(
            kernel, scores, target, np.arange(m), np.arange(m, len(anchor))
        ).items():
            fitted[name + "_" + strength][m:] = p
    validate_groups(v, partitions, partitions.columns[2:])
    candidates = {"control": previous}
    for key, p in fitted.items():
        candidates[key] = p
        candidates[key + "_blend"] = (previous + p) / 2
        candidates[key + "_adapted"] = (p + refit) / 2
        candidates[key + "_joint"] = 0.5 * previous + 0.25 * p + 0.25 * refit
    folder = WORK / f"correction_f{fold}"
    report(folder, fold, candidates)
    partitions.to_csv(folder / "partitions.csv", index=False)
    top = pd.read_csv(folder / "scores.csv").recipe.iloc[0]
    paired = interval(v, candidates[top], previous)
    pd.DataFrame([dict(recipe=top, **paired)]).to_csv(
        folder / "paired.csv", index=False
    )
    print(fold, top, paired, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folds", type=int, nargs="+", choices=(0, 1, 2))
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        for fold in parser.parse_args().folds:
            run(fold)
