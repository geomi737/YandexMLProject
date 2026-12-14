"""Report whether low-detail flowers benefit from sharpness augmentation."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .score import DATA, ROOT, _interval, ba, low_detail, read_trial, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT / "r2_tune")
    args = parser.parse_args()
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    trials = []
    for fold in (0, 1, 2):
        tr, va = split(DATA, fold)
        va["low_detail"] = low_detail(tr, va, te)[: len(va)]
        for family in ["wide", "R18"] if fold == 0 else ["wide"]:
            archs = ["parallel", "se800"] if family == "R18" else ["wide"]
            models = [read_trial(args.root, arch, fold, tr, va, te) for arch in archs]
            names = archs + ["R18_pair"] if family == "R18" else archs
            if len(models) > 1:
                models.append(
                    {key: (models[0][key] + models[1][key]) / 2 for key in models[0]}
                )
            for name, p in zip(names, models, strict=True):
                preds = {k: q[: len(va)].argmax(1) for k, q in p.items()}
                trials.append(
                    va[
                        [
                            "Id",
                            "Target",
                            "fold",
                            "dataset_tag",
                            "bouquet_id",
                            "low_detail",
                        ]
                    ].assign(model=name, **preds)
                )
    table = pd.concat(trials, ignore_index=True)
    rows = []
    for model, frame in table.groupby("model"):
        for subset, part in [
            ("low", frame[frame.low_detail]),
            ("other", frame[~frame.low_detail]),
            ("all", frame),
        ]:
            group, ids = pd.factorize(part.bouquet_id, sort=True)
            y = part.Target.to_numpy()
            a = part.plain_6tta.to_numpy()
            b = part.sharp_6tta.to_numpy()
            change = (b == y).astype(int) - (a == y).astype(int)
            lo, hi = _interval(group, len(ids), y, change)
            rows.append(
                [
                    model,
                    subset,
                    len(y),
                    len(ids),
                    len(np.unique(y)),
                    ba(y, a),
                    ba(y, b),
                    ba(y, b) - ba(y, a),
                    sum(change == 1),
                    sum(change == -1),
                    lo,
                    hi,
                ]
            )
    scores = pd.DataFrame(
        rows,
        columns=[
            "model",
            "detail",
            "n",
            "groups",
            "classes",
            "plain",
            "sharp",
            "gain",
            "fixed",
            "lost",
            "lo",
            "hi",
        ],
    )
    args.out.mkdir(parents=True, exist_ok=False)
    scores.to_csv(args.out / "detail.csv", index=False, mode="x")
    table.to_csv(args.out / "predictions.csv", index=False, mode="x")
    print(scores.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
