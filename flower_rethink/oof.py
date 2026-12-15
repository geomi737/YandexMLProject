"""Reproduce the 3-fold predictions. Each validation crop is counted exactly once."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score

from .train import DATA, frames

MODES = ("flat", "joint", "neighbors")


def collect(folder, fold):
    tr, va, test = frames(fold)
    modes = {}
    configs = []
    for mode in MODES:
        # A partial training run can have its own directory if the draws match.
        dirs = [
            folder / f"rethink_patch_f{fold}",
            folder / f"rethink_patch_{mode}_f{fold}",
        ]
        dirs = [d for d in dirs if (d / f"{mode}.npz").is_file()]
        if len(dirs) != 1:
            raise ValueError(f"Expected one cache per mode and fold: {mode}, {fold}")
        source = dirs[0]
        config = json.loads((source / "config.json").read_text())
        if config["fold"] != fold:
            raise ValueError("Wrong checkpoint fold")
        configs.append(config)
        with np.load(source / f"{mode}.npz") as pack:
            np.testing.assert_array_equal(pack["sampling"], config["sampling"])
            np.testing.assert_array_equal(pack["train_ids"], tr.Id)
            np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, test.Id])
            z = pack["logits"]
            if z.shape != (len(va) + len(test), 6, 30) or not np.isfinite(z).all():
                raise ValueError("Invalid crop scores")
        prior = 0.75 * np.log(np.bincount(tr.Target))
        modes[mode] = softmax(z.mean(1) - prior, axis=1)
    if any(c != configs[0] for c in configs):
        raise ValueError("Unpaired draws")
    modes["mean3"] = np.mean(list(modes.values()), axis=0)
    return va, test, modes, (config["seed"], config["steps"])


def export(out, train, test, mode, probs, test_probs, seed, steps):
    for p, frame in ((probs, train), (test_probs, test)):
        if p.shape != (len(frame), 30) or not np.isfinite(p).all() or p.min() < 0:
            raise ValueError("Invalid probabilities")
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
    np.savez_compressed(
        out / f"oof_{mode}.npz",
        ids=train.Id.to_numpy(str),
        probs=probs,
        test_ids=test.Id.to_numpy(str),
        test_probs=test_probs,
    )
    train[mode] = probs.argmax(1)
    ba = balanced_accuracy_score(train.Target, train[mode])
    csv = (
        out
        / f"submission_patch80_{mode}_3fold_s{seed}_{steps}steps_6views_prior075_OOF{100 * ba:.2f}.csv"
    )
    test.assign(Target=test_probs.argmax(1)).to_csv(csv, index=False, mode="x")
    check = pd.read_csv(csv)
    np.testing.assert_array_equal(check.Id, test.Id)
    np.testing.assert_array_equal(check.Target, test_probs.argmax(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("baseline_experiments"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folds = [collect(args.root, f) for f in (0, 1, 2)]
    train = pd.concat([va for va, _, _, _ in folds], ignore_index=True)
    if not train.Id.is_unique or train.groupby("bouquet_id").fold.nunique().max() != 1:
        raise ValueError("Duplicate crop or bouquet split")
    real = pd.read_csv(DATA / "train.csv")
    order = pd.Index(train.Id).get_indexer(real.Id)
    if (
        len(train) != len(real)
        or len(np.unique(order)) != len(real)
        or (order < 0).any()
    ):
        raise ValueError("Invalid validation coverage")
    train = train.iloc[order].reset_index(drop=True)
    np.testing.assert_array_equal(
        train[["Id", "Target", "fold"]], real[["Id", "Target", "fold"]]
    )
    _, te, models, budget = folds[0]
    for _, test, _, pair in folds:
        np.testing.assert_array_equal(te.Id, test.Id)
        if budget != pair:
            raise ValueError("Inconsistent training budget")
    args.out.mkdir(parents=True, exist_ok=False)
    for mode in models:
        p = np.concatenate([m[mode][: len(va)] for va, _, m, _ in folds])[order]
        t = np.mean([m[mode][len(va) :] for va, _, m, _ in folds], axis=0)
        export(args.out, train, te, mode, p, t, *budget)
    rows = []
    for subset in ("all", "standard", "new_bouquet"):
        part = train if subset == "all" else train[train.dataset_tag == subset]
        for mode in models:
            y, z = part.Target, part[mode]
            rows.append(
                [
                    subset,
                    mode,
                    len(y),
                    part.bouquet_id.nunique(),
                    (y != z).sum(),
                    balanced_accuracy_score(y, z),
                ]
            )
    table = pd.DataFrame(
        rows, columns=["subset", "model", "n", "groups", "errors", "ba"]
    )
    table.to_csv(args.out / "oof.csv", index=False, float_format="%.8f")
    train[["Id", "Target", "fold", "dataset_tag", "bouquet_id", *models]].to_csv(
        args.out / "held_out.csv", index=False
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
