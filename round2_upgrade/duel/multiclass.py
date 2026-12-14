"""Evaluate all pairwise decisions against a fixed holdout control."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .run import DATA, ROOT, ba, evaluate, feature_kernel, read_data, reference


def evidence(gram, tr, anchor):
    n = len(tr)
    labels = tr.Target.to_numpy()
    dup = tr.groupby(["Target", "bouquet_id"]).Id.transform("count").to_numpy()
    weights = dup ** (-0.5)
    counts = np.bincount(labels, weights=weights)
    weights = weights * (n / 30) / counts[labels]
    # One shared SVC. Each pair gets the same total class weight across all duels.
    svc = SVC(C=4, kernel="precomputed", decision_function_shape="ovo")
    svc.fit(gram[:n], labels, sample_weight=weights)
    np.testing.assert_array_equal(svc.classes_, np.arange(30))
    scores = svc.decision_function(gram[n:])
    a, b = np.triu_indices(30, 1)
    votes = np.zeros((len(anchor), 30, 30))
    votes[:, a, b] = scores
    votes[:, b, a] = -scores
    # Positive margins favor the class indexed by the row.
    vote = np.einsum("nij,nj->ni", votes, anchor)
    average = votes.sum(2) / 29
    # Independent one-vs-rest kernel ridge baseline.
    factors = np.sqrt(weights)
    k = gram[:n] * factors[:, None] * factors
    k.flat[:: n + 1] += 0.7
    dual = solve(k, np.eye(30)[labels] * factors[:, None], assume_a="pos")
    ridge = gram[n:] @ (factors[:, None] * dual)
    return vote, average, ridge


def compare(fold, train, test, folder, out):
    va = train[train.fold == fold].reset_index(drop=True)
    tr = train[train.fold != fold].reset_index(drop=True)
    p = reference(fold, tr, va, test)
    gram, _ = feature_kernel(fold, tr, va, test, folder)
    vote, average, ridge = evidence(gram, tr, p)
    z = np.log(p.clip(min=1e-8))
    # For confident predictions, retain the original response.
    uncertainty = 1 - p.max(1, keepdims=True)
    scores = {
        "round5": p,
        "pair_vote": softmax(z + vote, axis=1),
        "pair_mean": softmax(z + average, axis=1),
        "ridge": softmax(z + 3 * ridge, axis=1),
        "vote_ridge": softmax(z + uncertainty * (vote + 3 * ridge), axis=1),
        "ridge_only": softmax(12 * ridge, axis=1),
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, q in scores.items():
        va[name] = q[: len(va)].argmax(1)
    np.savez(out / "predictions.npz", ids=np.r_[va.Id, test.Id].astype(str), **scores)
    summary, paired = evaluate(va, list(scores), out)
    print(
        fold,
        summary.pivot(index="model", columns="subset", values="ba")
        .round(5)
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
    if fold == 0:
        for name, q in scores.items():
            score = ba(va.Target.to_numpy(), va[name].to_numpy())
            if score > ba(va.Target.to_numpy(), va.round5.to_numpy()):
                test.assign(Target=q[len(va) :].argmax(1)).to_csv(
                    out
                    / f"submission_local_R5_all_pairs_{name}_f0_BA{100 * score:.2f}.csv",
                    index=False,
                    mode="x",
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, default=ROOT / "r2_duel_vectors")
    parser.add_argument(
        "--wide-vectors", type=Path, default=ROOT / "r2_duel_vectors_wide"
    )
    args = parser.parse_args()
    train, test = read_data(DATA)
    train = train.merge(
        pd.read_csv(DATA / "train_attributes.csv", usecols=["Id", "dataset_tag"]),
        validate="1:1",
        on="Id",
        how="left",
    )
    with threadpool_limits(limits=3):
        for fold in (0, 1, 2):
            compare(
                fold,
                train,
                test,
                args.wide_vectors if fold else args.vectors,
                args.out / f"fold{fold}",
            )


if __name__ == "__main__":
    main()
