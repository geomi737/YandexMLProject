"""Learn to trust a second encoder on other bouquets, never fit on grouped scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from flower_pyramid.evaluate import evaluate

from ..run import ROOT, SEEDS, inputs, read_prediction, splits, valid_probability


def patch_predictions(tr, va, te):
    ids = np.r_[va.Id, te.Id]
    prior = 0.75 * np.log(np.bincount(tr.Target))

    def read(folder, mode, steps):
        config = json.loads((folder / "config.json").read_text())
        if (config["fold"], config["seed"], config["steps"]) != (0, 431, steps):
            raise ValueError(f"Different experiment: {folder}")
        with np.load(folder / f"{mode}.npz") as pack:
            np.testing.assert_array_equal(pack["sampling"], config["sampling"])
            np.testing.assert_array_equal(pack["train_ids"], tr.Id)
            np.testing.assert_array_equal(pack["ids"], ids)
            logits = pack["logits"]
            if logits.shape != (len(ids), 6, 30) or not np.isfinite(logits).all():
                raise ValueError("Invalid cached logits")
            return valid_probability(softmax(logits.mean(1) - prior, axis=1), len(ids))

    bags = pd.read_csv(ROOT / "rethink_long_bags_f0/candidate_ids.csv")
    pseudo = pd.read_csv(ROOT / "rethink_long_consensus_f0/selected.csv")
    train_groups = tr.drop_duplicates("bouquet_id").set_index("bouquet_id").fold
    for frame in [bags, pseudo]:
        if not frame.Id.is_unique or not frame.source.eq("fresh").all():
            raise ValueError("Unexpected extra crops")
        np.testing.assert_array_equal(frame.fold, train_groups.loc[frame.bouquet_id])
    np.testing.assert_array_equal(
        pseudo.bouquet_id, bags.set_index("Id").loc[pseudo.Id, "bouquet_id"]
    )
    short = []
    for mode in ("flat", "joint", "neighbors"):
        folder = ROOT / (
            "rethink_patch_neighbors_f0" if mode == "neighbors" else "rethink_patch_f0"
        )
        p = read(folder, mode, 1536)
        with np.load(ROOT / f"rethink_oof/oof_{mode}.npz") as oof:
            index = pd.Index(oof["ids"])
            if not index.is_unique or set(index) != set(np.r_[tr.Id, va.Id]):
                raise ValueError("Unexpected OOF index")
            np.testing.assert_array_equal(oof["test_ids"], te.Id)
            np.testing.assert_allclose(
                p[: len(va)], oof["probs"][index.get_indexer(va.Id)]
            )
        # Use the same fold-0 network for val and test, never a 3-fold test average.
        short.append(p)
    modes = ("flat", "bags", "consensus")
    long = [read(ROOT / f"rethink_long_{m}_f0", m, 6144) for m in modes]
    long.append(read(ROOT / "rethink_x2_f0", "flat", 12288))
    for tag, steps, pred in [
        ("long", 6144, dict(zip(modes, long[:3], strict=True))),
        (
            "x2",
            12288,
            {
                "flat": long[-1],
                "mean4_with_short_flat_bags_consensus": np.mean(long, 0),
            },
        ),
    ]:
        folder = (
            ROOT / f"rethink_scores_{tag}/patch80_f0_s431_{steps}steps_6views_prior075"
        )
        with np.load(folder / "predictions.npz") as pack:
            np.testing.assert_array_equal(pack["ids"], ids)
            for name, p in pred.items():
                np.testing.assert_allclose(p, pack[name])
    return np.stack(long, 1), np.stack(short, 1)


def log_gap(p):
    z = np.log(p.clip(min=1e-6))
    return (z - z.max(-1, keepdims=True)).clip(min=-7)


def features(base, patch):
    p = patch.mean(1)
    n = len(p)
    a = base.argmax(1)
    b = p.argmax(1)
    r = np.arange(n)
    votes = patch.argmax(2)
    high = p[r, b]
    gap = log_gap(p)
    # All gate inputs come from this crop alone.
    gate = np.stack(
        [
            np.ones(n),
            high,
            base[r, a],
            (a != b),
            (votes == b[:, None]).mean(1),
            (votes == a[:, None]).mean(1),
            high - p[r, a],
            base[r, a] - base[r, b],
            high * (1 - base[r, a]),
            p[r, a],
            base[r, b],
        ],
        1,
    )
    return gate, gap, (p.argmax(1) != a).astype(float)


def fit_gate(gate, gap, target, base, fit, query, prior, disagreement):
    """Regularized logistic trust on the additive log-odds of the four Patch80 nets."""
    offset = 1.3 * log_gap(base[fit]) + prior
    y = target[fit]
    rows = np.arange(len(y))
    x = gate[fit]
    extra = gap[fit] * disagreement[fit, None]

    def objective(w):
        weight = 0.6 * expit(x @ w - 1.6)
        p = softmax(offset + weight[:, None] * extra, 1)
        loss = -np.log(p[rows, y]).sum() + 0.5 * (w @ w)
        p[rows, y] -= 1
        grad = x.T @ ((p * extra).sum(1) * weight * (1 - weight / 0.6))
        return loss, grad + w

    result = minimize(objective, np.zeros(gate.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ArithmeticError(result.message)
    weight = 0.6 * expit(gate[query] @ result.x - 1.6) * disagreement[query]
    return weight[:, None] * gap[query]


def fit_ratio(base, patch, target, fit, query, prior):
    """Measure incremental evidence over a matched classifier without Patch80."""
    z = log_gap(base)
    high = base.max(1, keepdims=True)
    x = np.stack([z, base, np.sqrt(base), z * high], 2)
    p = patch.mean(1)
    votes = (patch == patch.max(2, keepdims=True)).mean(1)
    gap = log_gap(p)
    new = np.stack([gap, p, votes, gap * high, votes * high, patch.std(1)], 2)
    y = target[fit]
    rows = np.arange(len(y))

    def estimate(design):
        cols = design.shape[2]
        mat = design[fit].reshape(-1, cols)
        offset = 1.3 * z[fit] + prior

        def loss(w):
            p = softmax(offset + (mat @ w).reshape(offset.shape), 1)
            value = -np.log(p[rows, y]).sum() + 10 * (w @ w)
            p[rows, y] -= 1
            return value, mat.T @ p.ravel() + 20 * w

        result = minimize(loss, np.zeros(cols), jac=True, method="L-BFGS-B")
        if not result.success:
            raise ArithmeticError(result.message)
        return design[query] @ result.x

    return estimate(np.concatenate([x, new], 2)) - estimate(x)


def crossfit(tr, va, te, parts, fixed, long, short):
    prior = np.log(np.bincount(tr.Target))
    y = va.Target.to_numpy()
    gate, gap, diff = features(fixed, long)
    n = len(va)
    groups = va.bouquet_id.to_numpy()

    def predict(fit, query):
        return {
            "disagree": fit_gate(gate, gap, y, fixed, fit, query, prior, diff),
            "gate": fit_gate(
                gate, gap, y, fixed, fit, query, prior, np.ones_like(diff)
            ),
            "ratio": fit_ratio(fixed, long, y, fit, query, prior),
            "short_ratio": fit_ratio(fixed, short, y, fit, query, prior),
        }

    results = {}
    for seed in SEEDS:
        for fit, q in splits(groups, parts[seed].to_numpy()):
            if set(va.image_path.iloc[fit]) & set(va.image_path.iloc[q]):
                raise ValueError("A source frame crossed the split")
            for name, shift in predict(fit, q).items():
                results.setdefault(name, np.zeros_like(fixed))[q] += shift / len(SEEDS)
        print("completed", seed, flush=True)
    for name, shift in predict(np.arange(n), np.arange(n, len(fixed))).items():
        results[name][n:] = shift
    return results


def report(va, te, fixed, patch, shifts, out):
    # This is the first point at which the previous grouped scores are read.
    grouped = read_prediction("flower_round5/crossfit", va, te)
    rows = []
    for label, control in [("grouped", grouped), ("fixed", fixed)]:
        pred = {"control": control, "linear10": 0.9 * control + 0.1 * patch.mean(1)}
        for name, shift in shifts.items():
            pred[name] = softmax(np.log(control.clip(min=1e-12)) + shift, 1)
        sub = out / label
        sub.mkdir()
        names = list(pred)
        frame = va.copy()
        for name, p in pred.items():
            valid_probability(p, len(va) + len(te))
            frame[name] = p[: len(va)].argmax(1)
        scores, paired = evaluate(frame, names, sub)
        table = scores.merge(paired, how="left", validate="1:1").assign(protocol=label)
        for row in table.itertuples():
            part = (
                frame if row.subset == "all" else frame[frame.dataset_tag == row.subset]
            )
            np.testing.assert_allclose(
                balanced_accuracy_score(part.Target, part[row.model]), row.ba
            )
        print(
            label,
            table.query("subset == 'all'").round(6).to_string(index=False),
            sep="\n",
            flush=True,
        )
        np.savez_compressed(
            sub / "predictions.npz", ids=np.r_[va.Id, te.Id].astype(str), **pred
        )
        for row in table.query("subset == 'all' and gain > 0").itertuples():
            csv = (
                sub
                / f"submission_R18_{label}_plus_Patch80_7x5_f0_{row.model}_BA{row.ba * 100:.2f}.csv"
            )
            te.assign(Target=pred[row.model][len(va) :].argmax(1)).to_csv(
                csv, index=False, mode="x"
            )
        rows.append(table)
    pd.concat(rows, ignore_index=True).to_csv(
        out / "comparison.csv", mode="x", index=False, float_format="%.8f"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rethink_extended")
    args = parser.parse_args()
    tr, va, te, parts = inputs()
    fixed = read_prediction("flower_round5/fixed", va, te)
    long, short = patch_predictions(tr, va, te)
    args.out.mkdir(parents=True, exist_ok=False)
    shifts = crossfit(tr, va, te, parts, fixed, long, short)
    np.savez_compressed(
        args.out / "shift.npz", ids=np.r_[va.Id, te.Id].astype(str), **shifts
    )
    report(va, te, fixed, long, shifts, args.out)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
