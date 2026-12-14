"""Compare ensembles with four members each, using identical 6-view inference."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from flower_pyramid.data import split
from round2_upgrade.duel.residual import evaluate_group
from round2_upgrade.finetune import RUNS
from round2_upgrade.score import DATA, ROOT, read_trial

from .train import ARCHS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "r2_style_eval")
    parser.add_argument("--out", type=Path, default=ROOT / "r2_style_equal")
    args = parser.parse_args()
    tr, va = split(DATA, 0)
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    prior = [read_trial(RUNS, a, 0, tr, va, te) for a in ARCHS]
    with np.load(args.input / "R18_f0_pair_sharp6/predictions.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, te.Id])
        sharp = np.mean([trial["sharp_6tta"] for trial in prior], axis=0)
        plain = np.mean([trial["plain_6tta"] for trial in prior], axis=0)
        np.testing.assert_allclose(pack["control"], sharp, atol=1e-8)
        np.testing.assert_allclose(pack["both"], (pack["style"] + pack["focus"]) / 2)
        scores = {
            "control": (plain + sharp) / 2,
            "cross_source_style35_plus_hard_sampling": pack["both"],
        }
    args.out.mkdir(parents=True, exist_ok=False)
    evaluate_group("R18x4_f0_sharp6", va, te, scores, args.out)


if __name__ == "__main__":
    main()
