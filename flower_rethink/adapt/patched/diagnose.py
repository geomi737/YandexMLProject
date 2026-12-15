"""How many misses can any Patch80 checkpoint rescue? Labels used only for diagnosis."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..run import ROOT, inputs, read_prediction
from .run import patch_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rethink_extended")
    args = parser.parse_args()
    tr, va, te, _ = inputs()
    long, _ = patch_predictions(tr, va, te)
    labels = va.Target.to_numpy()
    targets = long[: len(va)].argmax(2)
    candidate = long[: len(va)].mean(1).argmax(1)
    any_correct = (targets == labels[:, None]).any(1)
    votes = (targets == candidate[:, None]).sum(1)
    ballots = pd.read_csv(args.out / "consensus/ballots.csv")
    np.testing.assert_array_equal(ballots.Id, np.r_[va.Id, te.Id])
    np.testing.assert_array_equal(candidate, ballots.patch[: len(va)])
    rows = []
    for label, name in [("grouped", "crossfit"), ("fixed", "fixed")]:
        pred = read_prediction("flower_round5/" + name, va, te).argmax(1)
        np.testing.assert_array_equal(ballots[label], pred)
        old = pred[: len(va)]
        for key in ["all", "standard", "new_bouquet"]:
            active = (
                np.ones(len(va), bool)
                if key == "all"
                else va.dataset_tag.eq(key).to_numpy()
            )
            miss = active & (old != labels)
            for minimum in [1, 3, 4]:
                change = active & (votes >= minimum) & (candidate != old)
                rows.append(
                    {
                        "control": label,
                        "subset": key,
                        "min_votes": minimum,
                        "errors": miss.sum(),
                        "any_model_correct_on_error": (any_correct & miss).sum(),
                        "disagreements": change.sum(),
                        "would_fix": (change & (candidate == labels)).sum(),
                        "would_lose": (change & ~miss).sum(),
                        "both_wrong": (change & miss & (candidate != labels)).sum(),
                    }
                )
    results = pd.DataFrame(rows)
    print(results.query("subset == 'all'").to_string(index=False))
    results.to_csv(args.out / "disagreements.csv", mode="x", index=False)


if __name__ == "__main__":
    main()
