"""Paired comparison of the new calibrator to previous group-calibrated models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .residual import evaluate_group
from .run import DATA, ROOT, read_data, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cal", type=Path, default=ROOT / "r2_duel_cal")
    args = parser.parse_args()
    train, test = read_data(DATA)
    train = train.merge(
        pd.read_csv(DATA / "train_attributes.csv", usecols=["Id", "dataset_tag"]),
        validate="1:1",
        on="Id",
        how="left",
    )
    for fold in (0, 1, 2):
        va = train[train.fold == fold].reset_index(drop=True)
        reference = (
            "flower_round5/crossfit"
            if fold == 0
            else f"flower_local/correction_f{fold}"
        )
        previous = saved(reference, va, test)
        with np.load(args.cal / f"fold{fold}/predictions.npz") as pack:
            np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, test.Id])
            new = pack["class_offsets"]
        evaluate_group(
            f"grouped_f{fold}",
            va,
            test,
            {
                "control": previous,
                "calibrated": new,
                "mix25": 0.75 * previous + 0.25 * new,
                "mix50": 0.5 * (previous + new),
            },
            args.out,
        )


if __name__ == "__main__":
    main()
