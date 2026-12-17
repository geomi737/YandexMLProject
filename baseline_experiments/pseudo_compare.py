"""Compare paired out-of-fold predictions, keeping all crops of each bouquet together."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def read_predictions(folder, mode, prefix, truth):
    cols = [f"{prefix}{i}" for i in range(30)]
    parts = []
    for fold in range(3):
        part = pd.read_csv(folder / f"{mode}_{fold}.csv")
        if not part.fold.eq(fold).all():
            raise ValueError("Unexpected validation fold")
        parts.append(part)
    aligned = truth.merge(
        pd.concat(parts), on=["Id", "Target", "fold", "bouquet_id"], validate="1:1"
    )
    if len(aligned) != len(truth) or not aligned.Id.equals(truth.Id):
        raise ValueError("Incomplete or misaligned predictions")
    p = aligned[cols].to_numpy()
    if not np.allclose(p.sum(1), 1) or not np.array_equal(
        p.argmax(1), aligned.prediction
    ):
        raise ValueError("Invalid probabilities")
    return p


def bootstrap(truth, delta):
    groups = pd.factorize(truth.bouquet_id)[0]
    strata = [np.unique(groups[truth.fold == f]) for f in range(3)]
    y = truth.Target.to_numpy()
    rng = np.random.default_rng(42)
    values = []
    for _ in range(5000):
        sampled = np.concatenate([rng.choice(s, len(s)) for s in strata])
        w = np.bincount(sampled, minlength=groups.max() + 1)[groups]
        counts = np.bincount(y, weights=w, minlength=30)
        if counts.min() > 0:
            values.append((w / counts[y]) @ delta / 30)
    return np.percentile(values, [2.5, 97.5], axis=0)


def compare(root, out):
    truth = (
        pd.read_csv(root / "train.csv")
        .merge(
            pd.read_csv(root / "train_crop_bouquets.csv")[["Id", "bouquet_id"]],
            validate="1:1",
        )
        .merge(
            pd.read_csv(root / "train_attributes.csv")[["Id", "dataset_tag"]],
            validate="1:1",
        )
    )
    if len(truth) != 3431 or truth.groupby("bouquet_id").fold.nunique().max() != 1:
        raise ValueError("Unexpected validation data")
    base = read_predictions(HERE / "team_fusion", "control", "species_", truth)
    fusion = read_predictions(HERE / "team_fusion", "fusion", "species_", truth)
    control = read_predictions(out, "control", "p_", truth)
    pseudo = read_predictions(out, "pseudo", "p_", truth)
    variants = {
        "original": base,
        "control": control,
        "pseudo": pseudo,
        "original_fusion": base + fusion,
        "control_fusion": control + fusion,
        "pseudo_fusion": pseudo + fusion,
    }
    correct = pd.DataFrame(
        {key: p.argmax(1) == truth.Target for key, p in variants.items()}
    )
    slices = {f"fold_{f}": truth.fold == f for f in range(3)}
    slices.update(all=truth.fold >= 0, standard=truth.dataset_tag == "standard")
    scores = pd.DataFrame(
        {
            name: correct[mask].groupby(truth.Target).mean().mean()
            for name, mask in slices.items()
        }
    )
    scores.to_csv(out / "scores.csv")
    print((scores * 100).round(3))
    delta = correct[["pseudo", "pseudo_fusion"]].to_numpy(dtype=float) - correct[
        ["control", "control_fusion"]
    ].to_numpy(dtype=float)
    print("Fixed", (delta > 0).sum(0), "lost", (delta < 0).sum(0))
    print(
        "Paired bootstrap intervals (percentage points)", bootstrap(truth, delta) * 100
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    compare(args.data, args.out)
