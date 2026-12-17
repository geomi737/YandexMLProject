"""Equal-weight Compact and ResNet ensembles. Evaluate within folds, then average test probabilities."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fusion import predict, read
from pseudo_compare import read_predictions
from residual_fusion import infer, load_images

HERE = Path(__file__).parent
TEAM = HERE / "team_fusion"
COMPACT = HERE / "residual_runs"
FOLDS = range(3)


def evaluate(root, out):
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
    fusion = read_predictions(TEAM, "fusion", "species_", truth)
    parts = []
    for f in FOLDS:
        with np.load(COMPACT / f"prob_{f}.npz") as z:
            if set(z["ids"]) != set(truth.loc[truth.fold == f, "Id"]):
                raise ValueError("Compact fold mismatch")
            parts.append(pd.DataFrame(z["ensemble"], index=z["ids"]))
    compact = pd.concat(parts, verify_integrity=True).loc[truth.Id].to_numpy()
    scores = {"compact": compact}
    for mode in ("control", "pseudo"):
        team = (fusion + read_predictions(out, mode, "p_", truth)) / 2
        scores[mode + "_team"] = team
        scores[mode + "_mixed"] = (team + compact) / 2
    correct = pd.DataFrame({k: p.argmax(1) == truth.Target for k, p in scores.items()})
    slices = {f"fold_{f}": truth.fold == f for f in FOLDS}
    slices.update(all=truth.fold >= 0, standard=truth.dataset_tag == "standard")
    table = pd.DataFrame(
        {k: correct[m].groupby(truth.Target).mean().mean() for k, m in slices.items()}
    )
    table.to_csv(out / "mixed_scores.csv")
    print(table, flush=True)
    for name, probabilities in scores.items():
        truth[name] = probabilities.argmax(1)
    truth.to_csv(out / "mixed_validation.csv", index=False)


def submit(root, out):
    folder = root / "kaggle_test"
    sample = pd.read_csv(folder / "sample_submission.csv")
    if len(sample) != 676 or not sample.Id.is_unique:
        raise ValueError("Invalid template")
    images = [read(folder / (i + ".jpg")) for i in sample.Id]
    pixels = load_images(folder, sample.Id)
    team = []
    control = []
    compact = []
    for f in FOLDS:
        saved = torch.load(
            COMPACT / f"pair_{f}.pt", map_location="cpu", weights_only=True
        )
        if saved["fold"] != f:
            raise ValueError("Wrong Compact checkpoint")
        compact.append(infer(saved, pixels)["ensemble"])
        a = predict(TEAM / f"fusion_{f}.pt", images)[:, :30]
        b = predict(out / f"pseudo_{f}.pt", images)[:, :30]
        team.append((a + b) / 2)
        control.append((a + predict(out / f"control_{f}.pt", images)[:, :30]) / 2)
        print("Predicted fold", f, flush=True)
    team = np.mean(team, axis=0)
    compact = np.mean(compact, axis=0)
    control = np.mean(control, axis=0)
    for name, p in [
        ("team", team),
        ("mixed", (team + compact) / 2),
        ("control_mixed", (control + compact) / 2),
    ]:
        if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1):
            raise ValueError("Invalid probabilities")
        sample["Target"] = p.argmax(1)
        sample[["Id", "Target"]].to_csv(out / f"{name}_local.csv", index=False)
    np.savez_compressed(
        out / "test_probabilities.npz",
        ids=sample.Id.to_numpy(dtype=str),
        team=team,
        control=control,
        compact=compact,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.data, args.out)
    submit(args.data, args.out)
