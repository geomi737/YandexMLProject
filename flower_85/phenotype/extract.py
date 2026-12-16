"""Convert the frozen feature map cache to small CPU descriptors."""

import argparse
import gc
import hashlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path("baseline_experiments")


def describe(x):
    n, patches, channels = x.shape
    side = round(patches**0.5)
    if side * side != patches or channels != 512:
        raise ValueError(f"Unexpected map shape {x.shape}")
    u = torch.linspace(-1, 1, side)
    weights = (-3 * (u[:, None].square() + u.square())).flatten().softmax(0)
    dst = np.empty((n, 3, channels), dtype=np.float32)
    for i in range(0, n, 48):
        z = x[i : i + 48].float()
        dst[i : i + len(z)] = torch.stack(
            [z.mean(1), weights @ z, z.std(1, unbiased=False)], dim=1
        ).numpy()
    if not np.isfinite(dst).all():
        raise ValueError("Nonfinite descriptor")
    return dst


def convert(arch, out, stress):
    ckpt = ROOT / "flower_bilinear" / arch / "epoch_24.pt"
    with ckpt.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    ids, train_ids = None, None
    variants = (
        ["sharp"] if stress else ["plain", "base_query", "zoom_query", "small_query"]
    )
    for variant in variants:
        pack = torch.load(
            ROOT / "r2_maps" / f"{arch}_{variant}.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        if pack["checkpoint"] != sha:
            raise ValueError(f"Wrong network {arch}")
        if ids is None:
            ids = np.asarray(pack["ids"], dtype=str)
            train_ids = np.asarray(pack["train_ids"], dtype=str)
        np.testing.assert_array_equal(ids, pack["ids"])
        np.testing.assert_array_equal(train_ids, pack["train_ids"])
        if variant in ("plain", "sharp"):
            desc = describe(pack["maps"])
            if len(desc) != 2 * len(train_ids):
                raise ValueError("Missing extended crops")
            logits = pack["z"].numpy().copy()
        else:
            left = describe(pack["maps"][0])
            desc = (left + describe(pack["maps"][1])) * 0.5
            logits = pack["z"].numpy().mean(0)
            del left
            if len(desc) != len(ids):
                raise ValueError("Missing query crops")
        del pack
        gc.collect()
        np.savez(
            out / f"{arch}_{variant}.npz",
            x=desc,
            z=logits,
            ids=ids,
            train_ids=train_ids,
            checkpoint=sha,
        )
        print(arch, variant, desc.shape, flush=True)
        del desc, logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--stress", action="store_true", help="Extract only the perturbed training maps"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=False, parents=True)
    for arch in ("parallel", "se800"):
        convert(arch, args.out, args.stress)


if __name__ == "__main__":
    main()
