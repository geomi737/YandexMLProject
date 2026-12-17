"""Run a saved classifier using only RGB crops and the test template."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import crop_pixels, ordinary
from .model import build
from .sharpness import adjust_sharpness


def load(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    spec = checkpoint["spec"]
    model = build(spec["model"], spec["seed"])
    model.load_state_dict(checkpoint["state"])
    return model.to(device, memory_format=torch.channels_last).eval(), spec


@torch.inference_mode()
def infer(model, pixels, batch, device, *, sharpness=1.0):
    outputs = []
    for images in torch.from_numpy(pixels).split(batch):
        x = images.to(device).permute(0, 3, 1, 2).float() / 127.5 - 1
        if sharpness != 1.0:
            x = adjust_sharpness(x, x.new_full((len(x),), sharpness))
        with torch.autocast(
            device,
            dtype=torch.bfloat16,
            enabled=device == "cuda" and torch.cuda.is_bf16_supported(),
        ):
            scores, _ = model(x)
        outputs.append(scores.float().cpu())
    result = torch.cat(outputs).numpy()
    if result.shape != (len(pixels), 30) or not np.isfinite(result).all():
        raise ValueError("Invalid output")
    return result


def test_frame(root):
    frame = pd.read_csv(root / "kaggle_test/sample_submission.csv")
    if (
        list(frame.columns) != ["Id", "Target"]
        or frame.Id.duplicated().any()
        or frame.Id.isna().any()
    ):
        raise ValueError("Expected unique test IDs and a Target column")
    return frame


def csv_name(spec, sharpness=1.0):
    name = "test_{model}_rgb{size}_fold{fold}_seed{seed}_{steps}steps".format(**spec)
    if spec.get("sharpness"):
        name += f"_sharpness_p{spec['sharpness']:g}"
    if sharpness != 1.0:
        name += f"_fixed{sharpness:g}"
    return name + ".csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("flower-atlas-train"))
    parser.add_argument(
        "--fixed-sharpness",
        type=float,
        default=1.0,
        help="Set a constant inference factor, default 1 leaves the crop unchanged",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, help="New CSV path")
    output.add_argument(
        "--image", type=Path, help="Print top five classes for one crop"
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if not np.isfinite(args.fixed_sharpness) or args.fixed_sharpness < 0:
        parser.error("--fixed-sharpness must be finite and non-negative")
    torch.set_num_threads(3)
    model, spec = load(args.checkpoint, args.device)
    if spec["smoke"]:
        parser.error(
            "Smoke weights are for pipeline checks only. Select a trained checkpoint."
        )
    if args.image:
        image = np.stack([crop_pixels(args.image, spec["size"])])
        logits = infer(model, image, 1, args.device, sharpness=args.fixed_sharpness)[0]
        probs = torch.from_numpy(logits).softmax(0)
        classes = args.data / "classes.csv"
        names = (
            pd.read_csv(classes).set_index("Target").label_ru
            if classes.exists()
            else {}
        )
        for i in probs.topk(5).indices.tolist():
            print(f"{i:2d}  {probs[i]:.2%}  {names.get(i, '')}")
        return
    dest = args.out or args.checkpoint.with_name(
        "replay_" + csv_name(spec, args.fixed_sharpness)
    )
    if dest.exists():
        raise FileExistsError(dest)
    test = test_frame(args.data)
    pixels = ordinary(args.data, test.Id, "kaggle_test", spec["size"])
    scores = infer(
        model, pixels, spec["batch"], args.device, sharpness=args.fixed_sharpness
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    test.assign(Target=scores.argmax(1)).to_csv(dest, index=False, mode="x")
    print(dest, len(test))


if __name__ == "__main__":
    main()
