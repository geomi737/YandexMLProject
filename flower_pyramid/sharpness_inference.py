"""Compare ordinary and fixed-sharpness RGB on the saved validation fold only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import ordinary, split
from .evaluate import META, evaluate
from .model import MODELS
from .predict import infer, load

FACTOR = 1.375


def replay(run, data, device):
    specs = json.loads((run / "run.json").read_text(encoding="utf-8"))["models"]
    if not specs or any(spec["smoke"] for spec in specs.values()):
        raise ValueError("Select a completed non-smoke run")
    settings = {(spec["fold"], spec["size"]) for spec in specs.values()}
    if len(settings) != 1:
        raise ValueError("Expected one shared fold and RGB size")
    fold, size = settings.pop()
    _, valid = split(data, fold)
    frame = valid[META].copy()
    saved = pd.read_csv(run / "validation.csv")
    pd.testing.assert_frame_equal(frame, saved[META])
    pixels = ordinary(data, frame.Id, "train", size)
    comparisons = {}
    with np.load(run / "logits.npz") as logits:
        np.testing.assert_array_equal(frame.Id, logits["validation_ids"])
        for name, spec in specs.items():
            architecture = name.removesuffix("_sharpness")
            if architecture not in MODELS or architecture != spec["model"]:
                raise ValueError(f"Unknown checkpoint: {name}")
            net, checkpoint = load(run / f"{name}.pt", device)
            if checkpoint != spec:
                raise ValueError(f"Checkpoint differs from run.json: {name}")
            expected = logits["val_" + name]
            if expected.shape != (len(frame), 30) or not np.isfinite(expected).all():
                raise ValueError(f"Invalid saved validation logits: {name}")
            np.testing.assert_array_equal(expected.argmax(1), saved[name])
            batch = spec["batch"]
            original = infer(net, pixels, batch, device).argmax(1)
            np.testing.assert_array_equal(
                original, saved[name], err_msg=f"Replay: {name}"
            )
            fixed = f"{name}_fixed{FACTOR:g}"
            frame[name] = original
            frame[fixed] = infer(net, pixels, batch, device, sharpness=FACTOR).argmax(1)
            comparisons[name] = [name, fixed]
            del net
    return frame, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("flower-atlas-train"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(3)
    frame, comparisons = replay(args.run_folder, args.data, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(args.out / "validation.csv", index=False, mode="x")
    summaries, pairs = [], []
    for name, columns in comparisons.items():
        folder = args.out / name
        folder.mkdir()
        part = frame[META + columns]
        part.to_csv(folder / "validation.csv", index=False, mode="x")
        scores, paired = evaluate(part, columns, folder)
        summaries.append(scores)
        pairs.append(paired)
    for name, tables in [("scores", summaries), ("paired", pairs)]:
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(args.out / f"{name}.csv", index=False, mode="x")
        print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
