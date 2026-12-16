"""Check one-pixel shift stability and accuracy of overlapping patch responses."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ..harvest import restore
from ..train import DATA, ROOT, SEED, frames, pixels, predict
from .compare import report


def evaluate(fold, out):
    tr, va, te = frames(fold)
    prior = 0.75 * np.log(np.bincount(tr.Target))
    query = tuple(
        torch.cat([a, b])
        for a, b in zip(
            pixels(va.Id, "train"), pixels(te.Id, "kaggle_test"), strict=True
        )
    )
    ids = np.r_[va.Id, te.Id].astype(str)
    expected = None
    for mode, directory in [("flat", "patch"), ("dense", "dense")]:
        stem = ROOT / f"rethink_{directory}_f{fold}" / mode
        net, cfg = restore(stem.with_suffix(".pt"))
        if (cfg["mode"], cfg["fold"], cfg["steps"], cfg["seed"]) != (
            mode,
            fold,
            1536,
            SEED,
        ):
            raise ValueError(f"Unexpected checkpoint {stem}")
        signature = cfg["sampling"], cfg["params"], cfg["forms"]
        if expected is not None and signature != expected:
            raise ValueError("Unpaired trials")
        expected = signature
        with np.load(stem.with_suffix(".npz")) as pack:
            np.testing.assert_array_equal(pack["ids"], ids)
            np.testing.assert_array_equal(pack["train_ids"], tr.Id)
            np.testing.assert_array_equal(pack["sampling"], cfg["sampling"])
            original = pack["logits"]
        z = np.stack(
            [
                predict(net, query, False, offset)
                for offset in ((0, 0), (0, 1), (1, 0), (1, 1))
            ]
        )
        np.testing.assert_allclose(z[0], original, rtol=0, atol=1e-5)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite logits")
        np.savez_compressed(out / f"{mode}_f{fold}.npz", ids=ids, logits=z)
        z = z[:, : len(va)]
        labels = (z.mean(2) - prior).argmax(-1)
        va[mode] = labels[0]
        va[mode + "_24"] = (z.mean(0).mean(1) - prior).argmax(-1)
        va[mode + "_changed"] = (labels[0] != labels[1:]).sum(0)
        print(fold, mode, "changed", int(va[mode + "_changed"].sum()), flush=True)
    return va


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    data = pd.concat([evaluate(f, args.out) for f in (0, 1, 2)], ignore_index=True)
    source = pd.read_csv(DATA / "train.csv")
    if (
        not data.Id.is_unique
        or len(data) != len(source)
        or data.groupby("bouquet_id").fold.nunique().max() != 1
    ):
        raise ValueError("Invalid OOF coverage")
    np.testing.assert_array_equal(
        data.set_index("Id").loc[source.Id, ["Target", "fold"]],
        source[["Target", "fold"]],
    )
    data[
        [
            "fold",
            "Id",
            "Target",
            "dataset_tag",
            "bouquet_id",
            "flat",
            "dense",
            "flat_24",
            "dense_24",
            "flat_changed",
            "dense_changed",
        ]
    ].to_csv(args.out / "validation.csv", index=False, mode="x")
    tables = [], [], []
    shifts = []
    for label, frame in [
        ("oof", data),
        *[(f"fold{f}", v) for f, v in data.groupby("fold")],
    ]:
        report(frame, label, ["flat", "dense", "flat_24", "dense_24"], *tables)
        for mode in ("flat", "dense"):
            changes = frame[mode + "_changed"]
            shifts.append(
                [
                    label,
                    mode,
                    len(frame),
                    int((changes > 0).sum()),
                    changes.sum(),
                    changes.mean() / 3,
                ]
            )
    rows, changes, classes = tables
    scores = pd.DataFrame(
        rows,
        columns=[
            "experiment",
            "model",
            "control",
            "subset",
            "n",
            "groups",
            "ba",
            "errors",
            "fixed",
            "lost",
            "gain",
            "lo",
            "hi",
        ],
    )
    scores.to_csv(args.out / "grid.csv", index=False, mode="x", float_format="%.8f")
    pd.concat(changes, ignore_index=True).to_csv(
        args.out / "changes.csv", index=False, mode="x"
    )
    pd.DataFrame(
        classes,
        columns=[
            "experiment",
            "model",
            "subset",
            "Target",
            "support",
            "correct",
            "recall",
        ],
    ).to_csv(args.out / "per_class.csv", index=False, mode="x")
    stability = pd.DataFrame(
        shifts,
        columns=["split", "model", "n", "any_change", "changed_answers", "fraction"],
    )
    stability.to_csv(
        args.out / "stability.csv", index=False, mode="x", float_format="%.8f"
    )
    print(stability.to_string(index=False))
    print(scores.query("experiment == 'oof'").round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
