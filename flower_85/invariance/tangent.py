"""Use the paired response to a mild blur as a descriptor or a nuisance direction."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .run import ROOT, anchors, load, summarize

PENALTIES = (0.25, 1.0, 4.0)


def paired(tr, va, te):
    ids = np.r_[tr.Id, va.Id, te.Id]
    ps = pd.read_csv(ROOT / "r2_pseudo_restored/fold_0/restored_boxes.csv")
    sources = (
        tr.drop_duplicates("bouquet_id").set_index("bouquet_id").loc[ps.bouquet_id]
    )
    np.testing.assert_array_equal(sources.image_path, ps.image_path)
    np.testing.assert_array_equal(sources.fold, ps.source_fold)
    if not ps.Id.is_unique or ps.bouquet_id.isin(va.bouquet_id).any():
        raise ValueError("Invalid pseudo sources")
    rows = []
    for model in ("parallel_f0", "se800_f0"):
        with (
            np.load(ROOT / "r2_duel_vectors" / f"{model}.npz") as pack,
            np.load(ROOT / f"r2_tune/{model}/sharp.npz") as parent,
        ):
            np.testing.assert_array_equal(pack["parent"], parent["checkpoint"])
            np.testing.assert_array_equal(pack["ids"], ids)
            np.testing.assert_array_equal(parent["train_ids"], tr.Id)
            np.testing.assert_array_equal(parent["pseudo_ids"], ps.Id)
            np.testing.assert_array_equal(parent["ids"], ids[len(tr) :])
            rows.append(np.stack([pack["raw"], pack["soft"]], axis=1))
    data = np.stack(rows, axis=2)
    if data.shape != (len(ids), 2, 2, 512) or not np.isfinite(data).all():
        raise ValueError("Bad features")
    return data


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-8)


def block(x):
    return unit(x).reshape(len(x), -1) / np.sqrt(np.float32(2))


def orientation(x):
    axis = unit(x[:, 0])
    delta = x[:, 1] - x[:, 0]
    return delta - axis * (delta * axis).sum(-1, keepdims=True)


def build(data, n):
    mean = data[:n, 0].mean(0)
    clean = block(data[:, 0] - mean)
    soft = block(data[:, 1] - mean)
    grad = orientation(data)
    direction = block(grad - grad[:n].mean(0))
    return clean, soft, direction


def classify(a, b, u, y, penalty):
    n = len(y)
    if len(a) != n or len(b) != n or np.unique(y).size != 30:
        raise ValueError("Incomplete train features")
    w = n / (30 * np.bincount(y)[y].astype(np.float32))
    z = np.eye(30, dtype=np.float32)[y]
    gram = (a.T * w) @ a
    gram.flat[:: gram.shape[0] + 1] += np.float32(0.75)
    if penalty:
        d = a - b
        # Scale the difference penalty relative to the energy of the training features.
        strength = penalty * np.square(a).sum() / np.square(d).sum().clip(min=1e-7)
        gram += ((d.T * w) @ d) * np.float32(strength)
    rhs = (a.T * w) @ z
    return u @ solve(gram, rhs, assume_a="pos")


def tune(data, tr):
    y = tr.Target.to_numpy()
    if len(y) != len(data) or set(tr.fold) != {1, 2}:
        raise ValueError("Inner split only")
    results = []
    for f in (1, 2):
        test = tr.fold.to_numpy() == f
        idx = np.r_[np.flatnonzero(~test), np.flatnonzero(test)]
        n = (~test).sum()
        a, b, _ = build(data[idx], n)
        truth = y[test]
        w = 1 / np.bincount(truth)[truth]
        for penalty in (0.0, *PENALTIES):
            z = classify(a[:n], b[:n], b[n:], y[~test], penalty)
            loss = -np.log(
                softmax(10 * z, axis=1)[np.arange(len(truth)), truth].clip(min=1e-12)
            )
            results.append(
                [
                    f,
                    penalty,
                    np.average(z.argmax(1) == truth, weights=w),
                    np.average(loss, weights=w),
                ]
            )
    table = pd.DataFrame(
        results, columns=["probe_fold", "penalty", "ba_soft", "balanced_logloss"]
    )
    choice = (
        table[table.penalty > 0].groupby("penalty").balanced_logloss.mean().idxmin()
    )
    return table, choice


def estimate(tr, data, penalty):
    n = len(tr)
    a, b, u = build(data, n)
    y = tr.Target.to_numpy()
    result = {}
    for name, first, second, c in [
        ("clean", a, b, 0.0),
        ("invariant", a, b, penalty),
        ("response", u, u, 0.0),
    ]:
        z = classify(first[:n], second[:n], first[n:], y, c)
        result[name] = softmax(10 * z, axis=1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tr, va, te, _, _ = load()
    data = paired(tr, va, te)
    table, c = tune(data[: len(tr)], tr)
    print(table.to_string(index=False), flush=True)
    print("Selected", c, flush=True)
    probabilities = estimate(tr, data, c)
    args.out.mkdir(exist_ok=False, parents=True)
    table.to_csv(args.out / "inner.csv", index=False, mode="x")
    scores = [summarize(va, "standalone", probabilities, "invariant", args.out)]
    for name, base in anchors(va, te).items():
        models = {"control": base}
        for k, p in probabilities.items():
            models[k] = 0.90 * base + 0.10 * p
        table = summarize(va, name, models, "invariant", args.out)
        scores.append(table)
        np.savez_compressed(
            args.out / name / "predictions.npz",
            ids=np.r_[va.Id, te.Id].astype(str),
            **models,
        )
        for mode in ("invariant", "response"):
            measured = table[(table.model == mode) & (table.subset == "all")]
            if measured.gain.item() > 0:
                te.assign(Target=models[mode][len(va) :].argmax(1)).to_csv(
                    args.out / f"submission_{name}_f0_blur_{mode}_w010.csv",
                    index=False,
                    mode="x",
                )
    pd.concat(scores, ignore_index=True).to_csv(
        args.out / "comparison.csv", index=False, mode="x", float_format="%.8f"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
