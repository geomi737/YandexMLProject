"""Compare an augmented checkpoint against the same seed, data and training budget."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import META, evaluate
from .sharpness import sharpness_factors


def compare(base, augmented, name, out):
    ref, trial = [
        json.loads((path / "run.json").read_text())["models"][name]
        for path in (base, augmented)
    ]
    if ref.get("sharpness", 0) or not trial.get("sharpness") or trial["smoke"]:
        raise ValueError("Expected unmodified control and full sharpness experiment")
    for key in (
        "fold",
        "model",
        "seed",
        "size",
        "batch",
        "steps",
        "lr",
        "initial_sha256",
        "smoke",
    ):
        np.testing.assert_equal(ref[key], trial[key], err_msg=key)

    pd.testing.assert_frame_equal(
        pd.read_csv(base / "train_sources.csv"),
        pd.read_csv(augmented / "train_sources.csv"),
    )
    np.testing.assert_array_equal(
        np.load(base / "indices.npy"), np.load(augmented / "indices.npy")
    )
    factors = np.load(augmented / "sharpness.npy")
    expected = sharpness_factors(
        trial["steps"], trial["batch"], trial["seed"], trial["sharpness"]
    )
    np.testing.assert_array_equal(factors, expected.numpy())
    frame = pd.read_csv(base / "validation.csv")[META + [name]]
    candidate = pd.read_csv(augmented / "validation.csv")
    pd.testing.assert_frame_equal(frame[META], candidate[META])
    new_name = f"{name}_sharpness_p{trial['sharpness']:g}"
    frame[new_name] = candidate[name]
    for folder, column in [(base, name), (augmented, new_name)]:
        with np.load(folder / "logits.npz") as logits:
            np.testing.assert_array_equal(frame.Id, logits["validation_ids"])
            np.testing.assert_array_equal(
                frame[column], logits["val_" + name].argmax(1)
            )
    out.mkdir(parents=True, exist_ok=False)
    scores, pairs = evaluate(frame, [name, new_name], out)
    print(
        "Softer, unchanged, sharper:",
        *(int(mask.sum()) for mask in [factors < 1, factors == 1, factors > 1]),
    )
    print(scores.to_string(index=False))
    print(pairs.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("augmented", type=Path)
    parser.add_argument("--model", default="pyramid_box")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare(args.control, args.augmented, args.model, args.out)
