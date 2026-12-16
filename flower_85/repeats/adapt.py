"""Paired fine-tunes. Replace repeated training templates with verified new instances."""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from flower_rethink.train import ROOT, frames
from sampling_factory.flower_bilinear import Bilinear, Crops

from ..region_eval import expected, restore
from ..regions import RegionNet
from .curate import MANIFEST, validate

SEED = 7251
BUDGET = 768
EXAMPLES = ROOT / "f85_repeat_retained"


def verify_images():
    extra = pd.read_csv(MANIFEST)
    validate(extra)
    pd.testing.assert_frame_equal(pd.read_csv(EXAMPLES / "retained.csv"), extra)
    for r in extra.itertuples():
        path = EXAMPLES / "new_images" / (r.Id + ".jpg")
        if hashlib.sha256(path.read_bytes()).hexdigest() != r.sha256:
            raise ValueError(f"Different repeat {r.Id}")
    return extra


def draws(tr, extra, steps, smoke=False):
    """Same labels and parent photographs at every position of the two training runs."""
    g = torch.Generator().manual_seed(SEED)
    y = tr.Target.to_numpy()
    n = tr.groupby(["Target", "dataset_tag"]).Id.transform("count").to_numpy()
    w = torch.tensor(np.bincount(y)[y] ** -0.45 * n**-0.45)
    main = torch.multinomial(w, steps * (3 if smoke else 20), True, generator=g).view(
        steps, -1
    )
    slots = steps * (1 if smoke else 4)
    j = torch.cat(
        [
            torch.randperm(len(extra), generator=g)
            for _ in range((slots + len(extra) - 1) // len(extra))
        ]
    )[:slots].view(steps, -1)
    ix = tr.reset_index().set_index("Id").loc[extra.template, "index"].to_numpy()
    for k in ["Target", "bouquet_id", "fold"]:
        np.testing.assert_array_equal(tr[k].to_numpy()[ix], extra[k])
    return torch.cat([main, torch.tensor(ix)[j]], 1), torch.cat([main, j + len(tr)], 1)


def run_steps(net, ds, ix, smoke):
    device = "cpu" if smoke else "cuda"
    torch.manual_seed(SEED)
    model = (
        Bilinear(net.encoder, False)
        .to(device, memory_format=torch.channels_last)
        .train()
    )
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 0.000045},
            {"params": model.projections.parameters(), "lr": 0.0004},
            {"params": model.readout.parameters(), "lr": 0.0008},
        ],
        weight_decay=0.04,
        fused=not smoke,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, BUDGET)
    start = time.monotonic()
    costs = []
    for step, ids in enumerate(ix.tolist(), 1):
        x, y = zip(*(ds[k] for k in ids), strict=True)
        x = torch.stack(x).to(device, memory_format=torch.channels_last)
        y = torch.tensor(y, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, torch.bfloat16, enabled=not smoke):
            loss = F.cross_entropy(model(x), y, label_smoothing=0.08)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(avg.parameters()), list(model.parameters()), 0.025
            )
            for a, b in zip(avg.buffers(), model.buffers(), strict=True):
                if a.is_floating_point():
                    a.lerp_(b, 0.025)
                else:
                    a.copy_(b)
        costs.append(loss.item())
        if step % 128 == 0 or step == len(ix):
            print(
                step,
                round(np.mean(costs[-128:]), 5),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    return avg.state_dict(), costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--variant", choices=["global", "region"], required=True)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Small CPU-only training run, no validation",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    tr, _, _ = frames(0)
    extra = verify_images()
    if args.smoke:
        extra = extra.iloc[:4].reset_index(drop=True)
        tr = tr[tr.Id.isin(extra.template) | (tr.index < 32)].reset_index(drop=True)
    shared = {} if args.smoke else expected(tr)
    steps = 2 if args.smoke else BUDGET
    a, b = draws(tr, extra, steps, args.smoke)
    args.out.mkdir(exist_ok=False, parents=True)
    ix = pd.concat(
        [tr[["Id", "Target", "bouquet_id"]], extra[["Id", "Target", "bouquet_id"]]],
        ignore_index=True,
    )
    np.savez_compressed(
        args.out / "plan.npz",
        ids=ix.Id.to_numpy(str),
        template=a.numpy(),
        repeat=b.numpy(),
    )
    size = 48 if args.smoke else 112
    ds = Crops(tr, "train", True, size) + Crops(
        extra, (EXAMPLES / "new_images").resolve(), True, size
    )
    for name, indices in (("template", a), ("repeat", b)):
        if args.smoke:
            net, digest = RegionNet(), "smoke"
        else:
            net, digest = restore(args.source, args.variant, tr, shared)
        print("Starting", name, digest, flush=True)
        weights, costs = run_steps(net, ds, indices, args.smoke)
        cfg = {
            "steps": steps,
            "variant": args.variant,
            "seed": SEED,
            "source": digest,
            "arm": name,
            "smoke": args.smoke,
        }
        (args.out / (name + ".json")).write_text(json.dumps({**cfg, "loss": costs}))
        torch.save({"weights": weights, "config": cfg}, args.out / (name + ".pt"))
        del weights, net


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
