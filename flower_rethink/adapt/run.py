"""Bouquet-held-out adaptation with a ReLU tangent kernel and a shared evidence head."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from flower_pyramid.data import split
from flower_pyramid.evaluate import evaluate

ROOT = Path("baseline_experiments")
DATA = Path("flower-atlas-train")
SEEDS = ["217", "1933", "8821", "5587", "401", "61", "7927"]
CLASSES = 30


def valid_probability(p, rows):
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (rows, CLASSES) or not np.isfinite(p).all() or p.min() < 0:
        raise ValueError("Invalid probability matrix")
    np.testing.assert_allclose(p.sum(1), 1.0, atol=2e-6)
    return p


def read_prediction(folder, va, te, key=None):
    folder = ROOT / folder
    valid = pd.read_csv(folder / "validation.csv")
    test = pd.read_csv(folder / "submission_local.csv")
    np.testing.assert_array_equal(valid.Id, va.Id)
    np.testing.assert_array_equal(valid.Target, va.Target)
    np.testing.assert_array_equal(test.Id, te.Id)
    if key is not None:
        with np.load(folder / "predictions.npz") as pack:
            p = pack[key]
    else:
        with np.load(folder / "winner.npz") as pack:
            p = np.concatenate([pack["validation"], pack["test"]])
        np.testing.assert_array_equal(p.argmax(1), np.r_[valid.prediction, test.Target])
    return valid_probability(p, len(va) + len(te))


def inputs():
    tr, va = split(DATA, 0)
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    if not pd.Index(np.r_[tr.Id, va.Id, te.Id]).is_unique:
        raise ValueError("Duplicate crop")
    parts = pd.read_csv(ROOT / "flower_repeat/extended_0/partitions.csv")
    np.testing.assert_array_equal(parts.Id, va.Id)
    np.testing.assert_array_equal(parts.source, va.bouquet_id)
    if list(parts.columns[2:]) != SEEDS:
        raise ValueError("Different calibration seeds")
    return tr, va, te, parts


def splits(groups, folds):
    if not np.array_equal(np.unique(folds), np.arange(5)):
        raise ValueError("Need five complete partitions")
    for k in range(5):
        fit, query = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        if set(groups[fit]) & set(groups[query]):
            raise ValueError("A bouquet appears on both sides")
        yield fit, query


def tangent(cosine):
    """Analytic, diagonal-normalized two-layer ReLU neural tangent kernel."""
    c = np.clip(cosine, -1.0, 1.0)
    return (np.sqrt(1 - c * c) + 2 * c * (np.pi - np.arccos(c))) / (2 * np.pi)


def image_gram(tr, va, te):
    ids = np.r_[tr.Id, va.Id, te.Id]
    n = len(tr)
    gram = np.zeros((len(ids) - n,) * 2, np.float32)
    for arch in ("se800", "parallel"):
        with np.load(ROOT / f"flower_local/{arch}_f0.npz") as data:
            np.testing.assert_array_equal(data["ids"], ids)
            for level, weight in (("early", 0.1), ("middle", 0.45), ("late", 0.45)):
                x = data[level]
                # Centre and scale from the original training folds 1+2 only.
                x = normalize((x[n:] - x[:n].mean(0)) / np.sqrt(x[:n].std(0) + 0.001))
                gram += 0.5 * weight * tangent(x @ x.T)
    return gram


def evidence(tr, va, te, fixed):
    """Class-aligned measurements. No predictor fitted on extra labels is read."""
    channels = [fixed]
    for folder, keys in [
        (
            "sweep_v2/final",
            ["half_se800_prior_only", "linear800_control", "se800_control"],
        ),
        ("flower_geometry/fold0", ["reflect_2_0.75", "square_8_0.75"]),
        ("flower_views3/fold0", ["zoom_0.75", "rotations_0.25", "small_angles_0.75"]),
        ("flower_color/fixed", ["all"]),
    ]:
        channels.extend(read_prediction(folder, va, te, k) for k in keys)
    for arch in ("residual", "linear800"):
        with np.load(ROOT / f"flower_local/{arch}_texture.npz") as data:
            np.testing.assert_array_equal(data["ids"], np.r_[va.Id, te.Id])
            logits = data["logits"].mean(1)
            channels.append(
                softmax(logits - 0.5 * np.log(np.bincount(tr.Target)), axis=1)
            )
    z = np.log(np.stack(channels, 2).clip(min=1e-5))
    gap = (z - z.max(1, keepdims=True)).clip(min=-7)
    delta = (gap[:, :, 1:] - gap[:, :, :1]).clip(-2.5, 2.5)
    high = fixed.max(1, keepdims=True)
    common = np.concatenate(
        [
            gap[:, :, :1],
            delta,
            delta * (high - 0.6)[:, :, None],
            gap.std(2, keepdims=True),
        ],
        2,
    )
    signature = normalize((z - z.mean(1, keepdims=True)).reshape(len(z), -1))
    # Diagonal preconditioning for L-BFGS. Scale the corresponding L2 penalties
    # in solve as well so this change leaves the fitted objective unchanged.
    common[:, :, 0] /= 16
    common[:, :, 1:] /= 8
    return common, tangent(signature @ signature.T)


def solve(gram, common, labels, fit, query, anchor, ridge, shared, power=0.0):
    """Primal kernel softmax with regularized shared effects and optional logit offset."""
    train = gram[np.ix_(fit, fit)]
    train.flat[:: len(train) + 1] += 1e-5
    phi = cholesky(train, lower=True, check_finite=False)
    test = solve_triangular(
        phi, gram[np.ix_(fit, query)], lower=True, check_finite=False
    ).T
    target = labels[fit]
    count = np.bincount(target, minlength=CLASSES)
    if count.min() == 0:
        raise ValueError("Missing classes in support")
    # Natural prior while fitting. Remove the offset for mean per-class recall.
    offset = anchor[fit] if power else anchor[fit] + np.log(count)
    balance = len(fit) / (CLASSES * count[target])
    features = common[fit].reshape(len(fit) * CLASSES, -1)
    features = features[:, :shared]
    ii = np.arange(len(fit))
    width = len(fit) * CLASSES
    penalty = np.full(shared, 35.0 / 8**2)
    if shared:
        penalty[0] = 3.0 / 16**2

    def objective(flat):
        a = flat[:width].reshape(len(fit), CLASSES)
        w = flat[width:]
        raw = offset + phi @ a + (features @ w).reshape(offset.shape)
        p = softmax(raw, axis=1)
        if power:
            # At q=1 this maximizes the mean per-class chance of a correct
            # draw under the fitted model, a smooth surrogate for macro recall.
            score = p[ii, target] ** power
            loss = balance @ ((1 - score) / power)
        else:
            loss = -np.log(p[ii, target].clip(min=1e-50)).sum()
        p[ii, target] -= 1
        if power:
            p *= (balance * score)[:, None]
        loss += 0.5 * (ridge * np.sum(a * a) + penalty @ (w * w))
        grad = np.r_[
            (phi.T @ p + ridge * a).ravel(), features.T @ p.ravel() + penalty * w
        ]
        return loss, grad

    result = minimize(
        objective,
        np.zeros(width + shared),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 140, "ftol": 1e-6},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    weights = result.x[:width].reshape(len(fit), CLASSES)
    logits = (
        anchor[query] + test @ weights + common[query, :, :shared] @ result.x[width:]
    )
    return softmax(logits, axis=1)


def crossfit(tr, va, te, parts, fixed):
    common, score_gram = evidence(tr, va, te, fixed)
    # Exchange the implicit NTK intercept for a more strongly regularized bias.
    kernel = 0.6 * image_gram(tr, va, te) + 0.4 * score_gram - 1 / (2 * np.pi) + 0.03
    y = va.Target.to_numpy()
    groups = va.bouquet_id.to_numpy()
    n = len(va)
    anchor = np.log(fixed.clip(min=1e-6))
    trials = {
        "tangent": (0.0, 0.18, common.shape[2], 0.0),
        "offset": (1.0, 0.35, common.shape[2], 0.0),
        "memory": (1.35, 0.35, 0, 0.0),
        "macro": (2.0, 1.2, common.shape[2], 1.0),
        "macro_root": (2.0, 1.2, common.shape[2], 0.5),
        "macro_memory": (2.0, 1.2, 0, 1.0),
    }
    results = {}
    for key, (scale, ridge, shared, power) in trials.items():
        scores = np.zeros_like(fixed)
        seeds = []
        for seed in SEEDS:
            pred = np.zeros_like(scores[:n])
            for fit, q in splits(groups, parts[seed].to_numpy()):
                pred[q] = solve(
                    kernel, common, y, fit, q, scale * anchor, ridge, shared, power
                )
            ba = balanced_accuracy_score(y, pred.argmax(1))
            print(key, seed, round(ba, 6), flush=True)
            seeds.append(pred)
        scores[:n] = np.mean(seeds, axis=0)
        q = np.arange(n, len(scores))
        scores[n:] = solve(
            kernel, common, y, np.arange(n), q, scale * anchor, ridge, shared, power
        )
        results[key] = (valid_probability(scores, len(scores)), np.stack(seeds))
    return results


def report(va, te, fixed, trials, out):
    refs = {
        "grouped": read_prediction("flower_round5/crossfit", va, te),
        "fixed": fixed,
    }
    pred = {key: pair[0] for key, pair in trials.items()}
    for key in trials:
        pred["mix20_" + key] = 0.8 * refs["grouped"] + 0.2 * pred[key]
    n = len(va)
    rows = []
    for k, (_, seeds) in trials.items():
        for seed, probs in zip(SEEDS, seeds, strict=True):
            rows.append(
                {
                    "model": k,
                    "seed": seed,
                    "ba": balanced_accuracy_score(va.Target, probs.argmax(1)),
                }
            )
    pd.DataFrame(rows).to_csv(out / "by_seed.csv", mode="x", index=False)
    np.savez_compressed(
        out / "scores.npz", ids=np.r_[va.Id, te.Id].astype(str), **refs, **pred
    )
    for name, p in {**refs, **pred}.items():
        va[name] = p[:n].argmax(1)
    tables = []
    for control in refs:
        folder = out / control
        folder.mkdir()
        scores, pairs = evaluate(va, [control, *pred], folder)
        tables.append(scores.merge(pairs, how="left", validate="1:1"))
    comparison = pd.concat(tables, ignore_index=True)
    print(
        comparison.query("subset == 'all'").round(5).to_string(index=False), flush=True
    )
    comparison.to_csv(
        out / "comparison.csv", mode="x", index=False, float_format="%.8f"
    )
    for key in pred:
        score = balanced_accuracy_score(va.Target, va[key])
        if score > balanced_accuracy_score(va.Target, va.grouped):
            te.assign(Target=pred[key][n:].argmax(1)).to_csv(
                out
                / f"submission_R18_ReLU_NTK_grouped_f0_{key}_BA{score * 100:.2f}.csv",
                mode="x",
                index=False,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rethink_adapt")
    args = parser.parse_args()
    tr, va, te, parts = inputs()
    fixed = read_prediction("flower_round5/fixed", va, te)
    args.out.mkdir(parents=True, exist_ok=False)
    parts.to_csv(args.out / "partitions.csv", mode="x", index=False)
    trials = crossfit(tr, va, te, parts, fixed)
    report(va, te, fixed, trials, args.out)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
