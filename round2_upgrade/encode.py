"""Extract frozen feature maps of two local R18 checkpoints, with fold 0 held out."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from flower_pyramid.data import ordinary, split, training_bank
from flower_pyramid.sharpness import adjust_sharpness, sharpness_factors
from sampling_factory.flower_bilinear import WORK
from sampling_factory.flower_refit import starting_model
from sampling_factory.flower_sweep import D

CACHE = Path("baseline_experiments/r2_maps")
SEED = 137
ARCHS = ("parallel", "se800")


def frames():
    tr, va = split(D, 0)
    te = pd.read_csv(D / "kaggle_test/sample_submission.csv")
    if te.Id.duplicated().any() or set(te.Id) & (set(tr.Id) | set(va.Id)):
        raise ValueError("Invalid test IDs")
    return tr, va, te


def digest(arch):
    with (WORK / arch / "epoch_24.pt").open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def batch_view(x, view, sharp):
    x = x.permute(0, 3, 1, 2).float() / 127.5 - 1
    if sharp is not None:
        x = adjust_sharpness(x, sharp)
    if view.startswith("zoom"):
        # Central 106 pixels of the square input, zoom 112/106.
        x = F.interpolate(
            x[:, :, 3:-3, 3:-3], size=112, mode="bilinear", align_corners=False
        )
    if view.endswith("flip"):
        x = x.flip(-1)
    return x.contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def extract(net, pixels, view, sharp=None):
    maps = []
    scores = []

    def capture(_, args, features):
        maps.append(features.flatten(2).transpose(1, 2).contiguous().half().cpu())

    hook = net.backbone.layer4.register_forward_hook(capture)
    try:
        for i in range(0, len(pixels), 48):
            x = torch.as_tensor(pixels[i : i + 48], device="cuda")
            f = None if sharp is None else sharp[i : i + 48].cuda()
            with torch.autocast("cuda", torch.bfloat16):
                scores.append(net(batch_view(x, view, f)).float().cpu())
    finally:
        hook.remove()
    return torch.cat(maps), torch.cat(scores)


def save_maps(out, arch, bank, inputs, train_ids, ids):
    net = (
        starting_model(0, arch, bilinear=True)
        .to("cuda", memory_format=torch.channels_last)
        .eval()
    )
    w = net.backbone.fc.weight.detach().float().cpu()
    header = {
        "checkpoint": digest(arch),
        "train_ids": train_ids,
        "ids": ids,
        "weight": w,
    }
    for name in ("plain", "sharp"):
        factors = (
            None if name == "plain" else sharpness_factors(1, len(bank), SEED, 1.0)[0]
        )
        maps, z = extract(net, bank[..., :3], name, factors)
        side = round(maps.size(1) ** 0.5)
        mask = F.adaptive_avg_pool2d(
            torch.from_numpy(bank[..., 3]).float()[:, None] / 255, side
        ).flatten(1)
        if side * side != maps.size(1) or not torch.isfinite(z).all():
            raise ValueError("Invalid features")
        torch.save(dict(**header, maps=maps, z=z, mask=mask), out / f"{arch}_{name}.pt")
        print(arch, name, tuple(maps.shape), flush=True)
    for name in ("base", "zoom", "small", "sharp"):
        pixels = inputs[96 if name == "small" else 112]
        f = torch.full((len(ids),), 1.75) if name == "sharp" else None
        pair = [extract(net, pixels, name + flip, f) for flip in ("", "_flip")]
        torch.save(
            dict(
                **header,
                maps=torch.stack([m for m, _ in pair]),
                z=torch.stack([z for _, z in pair]),
            ),
            out / f"{arch}_{name}_query.pt",
        )
        print(arch, name, tuple(pair[0][0].shape), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    tr, va, te = frames()
    if args.smoke:
        tr, va, te = tr.iloc[:8], va.iloc[:4], te.iloc[:4]
    args.out.mkdir(parents=True, exist_ok=False)
    print("Training, validation, test", len(tr), len(va), len(te), flush=True)
    bank, manifest = training_bank(D, tr, va, 112, SEED)
    manifest.to_csv(args.out / "train_boxes.csv", index=False)
    inputs = {
        s: np.concatenate(
            [ordinary(D, va.Id, "train", s), ordinary(D, te.Id, "kaggle_test", s)]
        )
        for s in (112, 96)
    }
    for arch in ARCHS:
        save_maps(
            args.out,
            arch,
            bank,
            inputs,
            tr.Id.tolist(),
            va.Id.tolist() + te.Id.tolist(),
        )
    print("Peak MB", round(torch.cuda.max_memory_allocated() / 1e6))


if __name__ == "__main__":
    main()
