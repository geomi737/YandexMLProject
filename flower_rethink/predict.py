"""Reproduce the test CSV with trained PatchNet checkpoints and ordinary test crops."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax

from .harvest import restore
from .train import ROOT, form_map, frames, pixels, predict


def round5_mix(te, p, source):
    """Test only. Check the original test ID order and cached class predictions."""
    ref = pd.read_csv(source / "submission_local.csv")
    np.testing.assert_array_equal(ref.Id, te.Id)
    with np.load(source / "winner.npz") as pack:
        base = pack["test"]
    if base.shape != (len(te), 30) or p.shape != base.shape:
        raise ValueError("Invalid prediction shape")
    np.testing.assert_allclose(base.sum(1), 1, atol=1e-6)
    np.testing.assert_array_equal(base.argmax(1), ref.Target)
    return 0.90 * base + 0.10 * p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--round5",
        action="store_true",
        help="Blend 90% cached Round 5 fixed and 10% Patch80",
    )
    parser.add_argument(
        "--origins",
        action="store_true",
        help="Average all four origins of the patch grid",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check all logits against original validation and test caches",
    )
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if len(set(args.weights)) != len(args.weights):
        raise ValueError("Repeated checkpoint")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    probs = []
    test = None
    for path in args.weights:
        net, config = restore(path)
        if args.round5 and config["fold"] != 0:
            raise ValueError("Round 5 fixed requires fold 0")
        tr, va, te = frames(config["fold"])
        if config["forms"] != form_map(tr)[2]:
            raise ValueError("Incompatible checkpoint")
        if test is None:
            test = pixels(te.Id, "kaggle_test")
        if args.verify:
            query = tuple(
                torch.cat([a, b])
                for a, b in zip(pixels(va.Id, "train"), test, strict=True)
            )
            z = predict(net, query, config["mode"] == "joint")
            with np.load(path.with_suffix(".npz")) as cache:
                np.testing.assert_array_equal(cache["ids"], np.r_[va.Id, te.Id])
                np.testing.assert_array_equal(cache["train_ids"], tr.Id)
                np.testing.assert_array_equal(cache["sampling"], config["sampling"])
                np.testing.assert_allclose(z, cache["logits"], rtol=0, atol=1e-5)
                print("Verified", path, len(z), "crops", flush=True)
            z = z[len(va) :]
        else:
            z = predict(net, test, config["mode"] == "joint")
        if args.origins:
            more = [
                predict(net, test, config["mode"] == "joint", d)
                for d in [(0, 1), (1, 0), (1, 1)]
            ]
            z = np.mean([z, *more], axis=0)
        prior = 0.75 * np.log(np.bincount(tr.Target))
        probs.append(softmax(z.mean(1) - prior, axis=1))
    p = np.mean(probs, axis=0)
    if not np.isfinite(p).all() or p.shape != (len(te), 30):
        raise ValueError("Invalid output")
    if args.round5:
        p = round5_mix(te, p, ROOT / "flower_round5/fixed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    te.assign(Target=p.argmax(1)).to_csv(args.out, index=False, mode="x")


if __name__ == "__main__":
    main()
