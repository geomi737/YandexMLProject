"""Reproduce the 12 views of the Round 5 zoom branch on new checkpoints."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from round2_upgrade.finetune import RUNS, checkpoint
from round2_upgrade.score import ROOT
from sampling_factory.flower_bilinear import Crops
from sampling_factory.flower_sweep import frames

from .train import ARCHS, OUT, SEED, STEPS

ZOOM = ROOT / "r2_style_zoom"
MODES = ("sharp", "style", "focus")
SIZES = (96, 112, 128)


@torch.inference_mode()
def logits(net, x):
    zoom = TF.affine(
        x, 0, [0, 0], 1.2, [0.0, 0.0], interpolation=InterpolationMode.BILINEAR
    )
    with torch.autocast("cuda", torch.bfloat16):
        return torch.stack(
            [
                net(v.contiguous(memory_format=torch.channels_last)).float()
                for v in (x, x.flip(3), zoom, zoom.flip(3))
            ],
            1,
        )


def models(folder):
    loaded = {}
    for arch in ARCHS:
        for mode in MODES:
            path = (
                RUNS / f"{arch}_f0/sharp.pt"
                if mode == "sharp"
                else folder / f"{arch}_{mode}.pt"
            )
            state = torch.load(path, weights_only=True, map_location="cpu")
            model, digest = checkpoint(0, arch)
            for key, value in {
                "arch": arch,
                "fold": 0,
                "mode": mode,
                "steps": STEPS,
                "seed": SEED,
                "parent": digest,
            }.items():
                if state[key] != value:
                    raise ValueError(f"{key} mismatch in {path}")
            model.load_state_dict(state["model"])
            loaded[f"{arch}_{mode}"] = model.eval()
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ZOOM)
    parser.add_argument("--input", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic = True
    _, va, te = frames()
    ids = np.r_[va.Id, te.Id].astype(str)
    nets = models(args.input)
    parents = {arch: checkpoint(0, arch)[0].eval() for arch in ARCHS}
    datasets = [Crops(va, "train", False), Crops(te, "kaggle_test", False)]
    args.out.mkdir(parents=True, exist_ok=False)
    for size in SIZES:
        start = monotonic()
        output = {name: [] for name in nets}
        for ds in datasets:
            ds.size = size
            for x, _ in DataLoader(ds, batch_size=24):
                x = x.cuda()
                if not output["parallel_sharp"]:
                    for arch, parent in parents.items():
                        with np.load(ROOT / f"flower_views3/{arch}_{size}.npz") as pack:
                            np.testing.assert_array_equal(pack["ids"], ids)
                            ref = pack["z"][: len(x)][:, [0, 1, 6, 7]]
                        diff = np.abs(logits(parent, x).cpu().numpy() - ref)
                        print(
                            size,
                            arch,
                            "parent mean/max drift",
                            diff.mean(),
                            diff.max(),
                            flush=True,
                        )
                        if diff.mean() > 0.002 or diff.max() > 0.1:
                            raise ValueError("Original views do not reproduce")
                for name, net in nets.items():
                    output[name].append(logits(net, x).cpu())
        z = {name: torch.cat(parts).numpy() for name, parts in output.items()}
        if any(
            a.shape != (len(ids), 4, 30) or not np.isfinite(a).all() for a in z.values()
        ):
            raise ValueError("Invalid prediction")
        np.savez_compressed(args.out / f"size{size}.npz", ids=ids, **z)
        print(
            size,
            round(monotonic() - start, 1),
            "seconds, peak MB",
            round(torch.cuda.max_memory_allocated() / 1e6),
            flush=True,
        )


if __name__ == "__main__":
    main()
