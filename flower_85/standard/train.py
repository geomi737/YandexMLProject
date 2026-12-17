"""Paired adaptation on original crops. Only the within-species source weights change."""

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
from torch import nn

from flower_rethink.train import ROOT
from sampling_factory.multitask_support import PADDING

from ..dneval import restore
from ..dntrain import validate
from ..regions import load_images, transform

SEED = 817
STEPS = 384
BATCH = 24
MASS = 0.8
PARENT = ROOT / "f85_dn121_s43/epoch_800.pt"
DIGEST = "e777064db40368847f1ee64c2759dc63a6560e5ae2d4422017fe3eb8b722ebc4"


def weights(tr, mass=MASS):
    source = tr.dataset_tag.eq("standard").to_numpy()
    labels = tr.Target.to_numpy()
    counts = np.bincount(labels, minlength=30)
    tagged = np.bincount(labels[source], minlength=30)
    if not (
        0 < mass < 1
        and (tagged > 0).all()
        and (tagged < counts).all()
        and set(tr.dataset_tag) == {"standard", "new_bouquet"}
    ):
        raise ValueError("Both sources must be represented in each class")
    share = (tagged / counts)[labels]
    return np.where(source, mass / share, (1 - mass) / (1 - share))


def schedule(tr, steps):
    g = torch.Generator().manual_seed(SEED)
    y = torch.tensor(tr.Target.to_numpy())
    w = torch.bincount(y)[y].double().pow(-0.75)
    ix = torch.multinomial(w, steps * BATCH, True, generator=g).view(steps, BATCH)
    params = torch.rand(steps, BATCH, 12, generator=g) * 2 - 1
    return ix, params


class Head(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.features = parent.backbone.features[-2:]
        self.species = parent.backbone.classifier
        self.kind = parent.aux_heads["object_type"]

    def forward(self, x):
        h = F.adaptive_avg_pool2d(F.relu(self.features(x)), 1).flatten(1)
        return torch.cat([self.species(h), self.kind(h)], dim=1).float()


def network():
    with PARENT.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected source checkpoint")
    model = restore(PARENT)
    if list(model.backbone.features._modules)[-2:] != ["denseblock4", "norm5"]:
        raise ValueError("Unexpected backbone")
    trunk = model.backbone.features[:-2].eval().requires_grad_(False)
    return trunk, Head(model).eval()


def run(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    tr, _, va, _ = validate()
    if (
        len(tr) != 2287
        or tr.bouquet_id.nunique() != 892
        or len(va) != 1144
        or va.bouquet_id.nunique() != 439
    ):
        raise ValueError("Wrong split")
    n = 3 if args.smoke else STEPS
    ix, params = schedule(tr, n)
    source_weights = torch.tensor(weights(tr), dtype=torch.float32)
    standard = torch.tensor(tr.dataset_tag.eq("standard").to_numpy())[ix]
    actual = source_weights[ix]
    cfg = {
        "seed": SEED,
        "steps": n,
        "batch": BATCH,
        "mass": MASS,
        "smoke": args.smoke,
        "parent": DIGEST,
        "schedule": hashlib.sha256(
            ix.numpy().tobytes() + params.numpy().tobytes()
        ).hexdigest(),
        "share_a": standard.float().mean().item(),
        "share_b": (actual[standard].sum() / actual.sum()).item(),
    }
    args.out.mkdir(exist_ok=False, parents=True)
    tr[["Id", "Target", "fold", "dataset_tag", "bouquet_id", "image_path"]].assign(
        weight=source_weights.numpy()
    ).to_csv(args.out / "sources.csv", index=False, mode="x")
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(cfg, flush=True)
    trunk, a = network()
    b = copy.deepcopy(a)
    for key, value in a.state_dict().items():
        torch.testing.assert_close(value, b.state_dict()[key], atol=0, rtol=0)
    heads = [a.train(), b.train()]
    opts = [
        torch.optim.AdamW(h.parameters(), lr=0.00006, weight_decay=0.05, fused=True)
        for h in heads
    ]
    schedulers = [
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.000003)
        for opt in opts
    ]
    unique, reindexed = torch.unique(ix, return_inverse=True)
    raw = load_images(tr.iloc[unique.tolist()]).cuda()
    reindexed = reindexed.to("cuda")
    labels = torch.tensor(tr.Target.to_numpy())[ix].cuda()
    kinds = torch.tensor(pd.factorize(tr.object_type, sort=True)[0])[ix].cuda()
    both = torch.stack([torch.ones_like(actual), actual], 1).cuda()
    params = params.cuda()
    pad = torch.tensor([*PADDING, 0], device="cuda").view(1, 4, 1, 1) / 255.0
    start = time.monotonic()
    history = []
    for i in range(n):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            x, _ = transform(raw[reindexed[i]], params[i], pad)
            shared = trunk(x.contiguous(memory_format=torch.channels_last))
        outputs = []
        costs = []
        for j, (head, opt, scheduler) in enumerate(
            zip(heads, opts, schedulers, strict=True)
        ):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                out = head(shared)
                ce = F.cross_entropy(
                    out[:, :30], labels[i], label_smoothing=0.1, reduction="none"
                )
                aux = F.cross_entropy(out[:, 30:], kinds[i], reduction="none")
                loss = ((ce + 0.1 * aux) * both[i, j]).mean()
            loss.backward()
            opt.step()
            scheduler.step()
            costs.append(loss.item())
            outputs.append(out.detach())
        if i == 0:
            torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
        if not np.isfinite(costs).all():
            raise ValueError("Training diverged")
        history.append([i + 1, *costs, round(time.monotonic() - start, 2)])
        if i == 0 or (i + 1) % 64 == 0 or i + 1 == n:
            print(
                history[-1],
                round(torch.cuda.max_memory_allocated() / 1e6),
                "MB",
                flush=True,
            )
    pd.DataFrame(history, columns=["step", "common", "specialized", "seconds"]).to_csv(
        args.out / "history.csv", index=False, mode="x"
    )
    torch.save(
        {"config": cfg, "common": a.state_dict(), "specialized": b.state_dict()},
        args.out / "heads.pt",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
