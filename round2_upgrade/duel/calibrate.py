"""Cross-fit a shared reliability model with fixed class scores and held-out bouquets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from .run import DATA, ROOT, ba, checked, evaluate, read_data


def features(outputs, prior):
    # Shared coefficients across all classes: margin, shape, evidence from distinct models.
    p, centre, ridge, vote = outputs
    z = np.log(p.clip(1e-5, 1))
    conf = p.max(1, keepdims=True)
    margin = z - z.max(1, keepdims=True)
    features = [
        margin,
        p,
        np.sqrt(p),
        p * conf,
        margin * conf,
        np.broadcast_to(prior - prior.mean(), z.shape),
    ]
    for q in (centre, ridge, vote):
        gap = np.log(q.clip(1e-5, 1)) - z
        features.extend(
            [
                q - p,
                (q - p) * conf,
                np.clip(gap, -3, 3),
                (q == q.max(1, keepdims=True)).astype(float),
            ]
        )
    return np.stack(features, axis=2)


def predict(x, base, fit, query, labels, prior):
    # Fit natural posteriors with a training frequency offset, remove it for BA.
    dim = x.shape[2]
    targets = np.eye(30)[labels[fit]]
    mat = x[fit].reshape(-1, dim)
    offset = base[fit] + prior

    def objective(w):
        logits = offset + (mat @ w[:dim]).reshape(-1, 30) + w[dim:]
        loss = (logsumexp(logits, axis=1) - (logits * targets).sum(1)).sum()
        diff = softmax(logits, axis=1) - targets
        grad = np.r_[mat.T @ diff.ravel(), diff.sum(0)]
        penalty = np.r_[np.full(dim, 10.0), np.full(30, 8.0)]
        return loss + 0.5 * np.sum(w * w * penalty), grad + w * penalty

    result = minimize(
        objective,
        np.zeros(dim + 30),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 100, "ftol": 1.0e-10},
    )
    if not result.success:
        raise ValueError(result.message)
    w = result.x
    offset = base[query] + x[query] @ w[:dim]
    return np.stack([softmax(offset, axis=1), softmax(offset + w[dim:], axis=1)])


def run(fold, train, test, args):
    va = train[train.fold == fold].reset_index(drop=True)
    tr = train[train.fold != fold]
    if set(va.bouquet_id) & set(tr.bouquet_id):
        raise ValueError("Shared training bouquet")
    ids = np.r_[va.Id, test.Id]
    with np.load(args.multi / f"fold{fold}/predictions.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], ids)
        p, ridge, vote = pack["round5"], pack["ridge_only"], pack["pair_vote"]
    centre = checked(ROOT / f"flower_local/fixed_f{fold}", va, test, "centre_blend")
    prior = np.log(np.bincount(tr.Target, minlength=30))
    x = features([p, centre, ridge, vote], prior)
    base = np.log(p.clip(1.0e-5, 1))
    # No earlier cross-fitted model enters the fit. Previously published partitions only.
    groups = pd.read_csv(ROOT / f"flower_repeat/extended_{fold}/partitions.csv")
    if not groups.Id.equals(va.Id) or not groups.source.equals(va.bouquet_id):
        raise ValueError("Bad partition metadata")
    n = len(va)
    y = va.Target.to_numpy()
    predictions = []
    for seed in groups.columns[2:]:
        if groups.groupby("source")[seed].nunique().max() != 1 or set(
            groups[seed]
        ) != set(range(5)):
            raise ValueError("Bouquet crossed a calibration split")
        part = np.full((2, n, 30), np.nan)
        for k in range(5):
            fit = np.flatnonzero(groups[seed].to_numpy() != k)
            q = np.flatnonzero(groups[seed].to_numpy() == k)
            if set(groups.source[fit]) & set(groups.source[q]):
                raise ValueError("Paired source leakage")
            part[:, q] = predict(x, base, fit, q, y, prior)
        predictions.append(part)
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete OOF")
    v = np.mean(predictions, axis=0)
    t = predict(x, base, np.arange(n), np.arange(n, len(ids)), y, prior)
    shared, biased = np.concatenate([v, t], axis=1)
    scores = {
        "round5": p,
        "shared": shared,
        "class_offsets": biased,
        "shared_half": 0.5 * (p + shared),
        "offsets_half": 0.5 * (p + biased),
    }
    out = args.out / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=False)
    for name, q in scores.items():
        va[name] = q[:n].argmax(1)
    summary, paired = evaluate(va, list(scores), out)
    print(
        fold,
        summary.pivot(index="model", columns="subset", values="ba")
        .round(6)
        .to_string(),
        sep="\n",
        flush=True,
    )
    print(
        paired.query("subset=='all'")[["model", "fixed", "lost", "gain", "lo", "hi"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    np.savez(out / "predictions.npz", ids=ids.astype(str), **scores)
    pd.DataFrame(
        [
            {
                "seed": s,
                "shared": ba(y, a[0].argmax(1)),
                "class_offsets": ba(y, a[1].argmax(1)),
            }
            for s, a in zip(groups.columns[2:], predictions, strict=True)
        ]
    ).to_csv(out / "by_seed.csv", index=False, mode="x")
    if not fold:
        for name, q in scores.items():
            score = ba(y, va[name].to_numpy())
            if score > ba(y, va.round5.to_numpy()):
                test.assign(Target=q[n:].argmax(1)).to_csv(
                    out
                    / f"submission_local_R5_pairwise_group_crossfit_{name}_f0_BA{100 * score:.2f}.csv",
                    index=False,
                    mode="x",
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--multi", type=Path, default=ROOT / "r2_duel_all")
    args = parser.parse_args()
    train, test = read_data(DATA)
    train = train.merge(
        pd.read_csv(DATA / "train_attributes.csv", usecols=["Id", "dataset_tag"]),
        validate="1:1",
        on="Id",
        how="left",
    )
    with threadpool_limits(limits=2):
        for fold in (0, 1, 2):
            run(fold, train, test, args)


if __name__ == "__main__":
    main()
