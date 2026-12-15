"""Ablate stride-2 patch aliasing by evaluating every possible patch origin."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax

from .harvest import restore
from .score import check_group
from .train import frames, pixels, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Skip bootstrap tables requiring local legacy tools",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    tr, va, te = frames(0)
    prior = 0.75 * np.log(np.bincount(tr.Target))
    query = tuple(
        torch.cat([a, b])
        for a, b in zip(
            pixels(va.Id, "train"), pixels(te.Id, "kaggle_test"), strict=True
        )
    )
    args.out.mkdir(parents=True, exist_ok=False)
    runs = []
    records = {}
    for path in args.weights:
        start = monotonic()
        net, cfg = restore(path)
        if cfg["fold"] != 0:
            raise ValueError("Expected fold 0")
        name = f"patch80_{cfg['mode']}_{cfg['steps']}steps"
        if name in records:
            raise ValueError("Repeated model")
        with np.load(path.with_suffix(".npz")) as cache:
            np.testing.assert_array_equal(cache["ids"], np.r_[va.Id, te.Id])
            np.testing.assert_array_equal(cache["train_ids"], tr.Id)
            np.testing.assert_array_equal(cache["sampling"], cfg["sampling"])
            z = cache["logits"]
        logits = [
            predict(net, query, cfg["mode"] == "joint", d)
            for d in ((0, 0), (0, 1), (1, 0), (1, 1))
        ]
        np.testing.assert_allclose(z, logits[0], rtol=0, atol=1e-5)
        records[name] = {
            "base": softmax(z.mean(1) - prior, axis=1),
            "four_origins": softmax(np.mean(logits, axis=0).mean(1) - prior, axis=1),
        }
        print(name, round(monotonic() - start, 1), "seconds", flush=True)
    if len(records) > 1:
        suffix = "_".join(
            f"{n.split('_')[1]}{n.split('_')[2].removesuffix('steps')}" for n in records
        )
        records["patch80_mean_" + suffix] = {
            key: np.mean([p[key] for p in records.values()], axis=0)
            for key in ("base", "four_origins")
        }
    for name, p in records.items():
        exp = name + "_f0_prior075_6views"
        runs.append(check_group(args.out, va, te, exp, p, standalone=args.standalone))
    pd.concat(runs, ignore_index=True).to_csv(
        args.out / "origins.csv", mode="x", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    main()
