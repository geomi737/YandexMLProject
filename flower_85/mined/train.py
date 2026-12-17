"""Pair a second flower with a labelled crop of the same species on another photo."""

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

from flower_rethink.train import ROOT, frames
from sampling_factory.multitask_support import PADDING

from ..regions import transform
from .mine import digest, pixels, select, sources, teacher

SEED = 167
STEPS = 512
COUNT = 4
MINED = ROOT / "f85_mine_all"
REVIEW = Path(__file__).with_name("review.csv")


def verify(tr, folder):
    rows = sources(tr)
    with np.load(folder / "votes.npz") as pack:
        np.testing.assert_array_equal(pack["train_ids"], tr.Id)
        np.testing.assert_array_equal(pack["ids"], rows.Id)
        for arch, key in zip(("global", "region"), pack["teachers"], strict=True):
            if digest(ROOT / f"f85_{arch}_s81/epoch_800.pt") != key:
                raise ValueError("Unexpected teacher weights")
        extra = select(tr, rows, pack["z"])
    pd.testing.assert_frame_equal(extra, pd.read_csv(folder / "selected.csv"))
    if extra.empty or not extra.sha256.is_unique:
        raise ValueError("No unique crops")
    return extra


def sample(tr, extra, steps):
    """Keep classes, source photos and augmentations matched between arms."""
    rng = np.random.default_rng(SEED)
    y = tr.Target.to_numpy()
    weight = np.bincount(y)[y] ** -0.75
    main = rng.choice(len(tr), (steps, 12), p=weight / weight.sum())
    match = tr.reset_index().set_index("Id", verify_integrity=True).loc[extra.template]
    for key in ["Target", "dataset_tag", "bouquet_id", "image_path", "fold"]:
        np.testing.assert_array_equal(match[key], extra[key])
    n = extra.groupby(["Target", "dataset_tag"]).Id.transform("size").to_numpy()
    # One complete pass first, then sample uniformly over available type/source pairs.
    initial = rng.permutation(len(extra))[: steps * COUNT]
    w = 1 / n
    later = rng.choice(len(extra), steps * COUNT - len(initial), p=w / w.sum())
    j = np.r_[initial, later].reshape(steps, COUNT)
    template = match["index"].to_numpy()[j]
    alt = {}
    for label, group in (
        extra[["Target", "bouquet_id"]].drop_duplicates().itertuples(index=False)
    ):
        alt[label, group] = np.flatnonzero(
            (y == label) & (tr.bouquet_id.to_numpy() != group)
        )
    other = np.array(
        [rng.choice(alt[y[i], tr.bouquet_id.iat[i]]) for i in template.flat]
    ).reshape(template.shape)
    a = np.column_stack((main, other, template, template))
    b = np.column_stack((main, other, template, len(tr) + j))
    params = rng.uniform(-1, 1, (*a.shape, 12)).astype("float32")
    return a, b, params


def signature(plan):
    return hashlib.sha256(b"".join(x.tobytes() for x in plan)).hexdigest()


def reviewed(plan, extra, n_train, path=REVIEW):
    review = pd.read_csv(path).set_index("Id", verify_integrity=True)
    if (
        set(review.index) != set(extra.Id)
        or not review.decision.isin(["keep", "skip"]).all()
    ):
        raise ValueError("Incomplete review")
    review = review.loc[extra.Id]
    for key in ["Target", "template", "sha256", "dataset_tag"]:
        np.testing.assert_array_equal(review[key], extra[key])
    a, b, p = plan
    j = b[:, -COUNT:] - n_train
    if j.min() < 0 or j.max() >= len(extra):
        raise ValueError("Invalid auxiliary indices")
    use = review.decision.eq("keep").to_numpy()[j]
    clean = b.copy()
    clean[:, -COUNT:] = np.where(use, b[:, -COUNT:], a[:, -COUNT:])
    config = {
        "review": digest(path),
        "retained": int(review.decision.eq("keep").sum()),
        "augmented_slots": int(use.sum()),
    }
    return (a, clean, p), config


def stem(net):
    m = net.encoder
    return (
        nn.Sequential(m.conv1, m.bn1, m.relu, m.layer1, m.layer2, m.layer3)
        .requires_grad_(False)
        .eval()
    )


class CrossScale(nn.Module):
    """Center features at each level, then learn correlations across levels."""

    def __init__(self, net):
        super().__init__()
        self.last = net.encoder.layer4
        self.fc = net.encoder.fc
        self.lower = nn.Conv2d(256, 48, 1, bias=False)
        self.upper = nn.Conv2d(512, 48, 1, bias=False)
        self.readout = nn.Linear(48 * 48, 30, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, h):
        final = self.last(h)
        coarse = final.mean((2, 3))
        ordinary = self.fc(coarse).float()
        lo = self.lower(F.avg_pool2d(h, 2)).flatten(2).float()
        hi = self.upper(final).flatten(2).float()
        with torch.autocast("cuda", enabled=False):
            corr = (lo - lo.mean(2, keepdim=True)) @ (
                hi - hi.mean(2, keepdim=True)
            ).transpose(1, 2)
            corr = corr.flatten(1) / hi.shape[-1]
            descriptor = F.normalize(corr / torch.sqrt(corr.abs() + 1e-4))
        return ordinary + self.readout(12 * descriptor).float(), descriptor


def paired_loss(z, features, labels):
    # Four anchors from unrelated bouquets and four positives, with all other
    # species in the minibatch as negatives. Exclude same-species false negatives.
    i = torch.arange(COUNT, device=z.device)
    targets = i + len(z) - 3 * COUNT
    logits = (features[-COUNT:] @ features.T) / 0.12
    same = labels[-COUNT:, None] == labels[None, :]
    ok = ~same | (torch.arange(len(z), device=z.device)[None, :] == targets[:, None])
    align = F.cross_entropy(logits.masked_fill(~ok, -1e4), targets)
    ce = F.cross_entropy(z, labels, label_smoothing=0.075, reduction="none")
    return (ce[:-COUNT].sum() + 0.5 * ce[-COUNT:].sum()) / (
        len(z) - COUNT / 2
    ) + 0.15 * align


def optimize(h):
    opt = torch.optim.AdamW(
        [
            {"params": h.last.parameters(), "lr": 0.00005},
            {"params": h.fc.parameters(), "lr": 0.00005},
            {
                "params": [
                    *h.lower.parameters(),
                    *h.upper.parameters(),
                    *h.readout.parameters(),
                ],
                "lr": 0.0008,
            },
        ],
        weight_decay=0.04,
        fused=True,
    )
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    tr, va, _ = frames(0)
    extra = verify(tr, args.mined)
    if set(va.bouquet_id) & set(extra.bouquet_id) or set(va.image_path) & set(
        extra.image_path
    ):
        raise ValueError("Leakage across photo groups")
    plan = sample(tr, extra, STEPS)
    updates = {}
    if args.reviewed:
        plan, updates = reviewed(plan, extra, len(tr))
        print("Review", updates, flush=True)
    print("Instances", len(extra), "steps", STEPS, "seed", SEED, flush=True)
    net, sha = teacher(tr, "region")
    backbone = stem(net)
    torch.manual_seed(SEED)
    a = CrossScale(net).to("cuda", memory_format=torch.channels_last)
    b = copy.deepcopy(a)
    n = 3 if args.smoke else STEPS
    p, q = (torch.tensor(x[:n], device="cuda") for x in plan[:2])
    aug = torch.tensor(plan[2][:n], device="cuda")
    labels = torch.tensor(np.r_[tr.Target, extra.Target], device="cuda")
    torch.testing.assert_close(labels[p], labels[q])
    torch.testing.assert_close(labels[p[:, 12:16]], labels[q[:, -4:]])
    print("Loading training pixels", flush=True)
    original = pixels(tr)
    fingerprint = hashlib.sha256(
        memoryview(original.permute(0, 2, 3, 1).cpu().numpy())
    ).hexdigest()
    region = json.loads((ROOT / "f85_region_s81/config.json").read_text())
    if region["pixels_sha"] != fingerprint:
        raise ValueError("Original training pixels changed")
    raw = torch.cat([original, pixels(extra)])
    del original
    pad = torch.tensor([*PADDING, 0], device="cuda").view(1, 4, 1, 1) / 255.0
    cfg = {
        "seed": SEED,
        "steps": n,
        "smoke": args.smoke,
        "teacher": sha,
        "schedule": signature(plan),
        "selected": digest(args.mined / "selected.csv"),
        **updates,
    }
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    heads = [a, b]
    with torch.no_grad():
        example = raw[p[0], :3].float() / 127.5 - 1
        plain = net(example)
        mid = backbone(example)
        for h in heads:
            torch.testing.assert_close(h.eval()(mid)[0], plain, rtol=0, atol=1e-5)
        for key, v in a.state_dict().items():
            torch.testing.assert_close(v, b.state_dict()[key], rtol=0, atol=0)
    options = [optimize(h.train()) for h in heads]
    history = []
    start = time.monotonic()
    for i in range(n):
        y = labels[p[i]]
        ix = torch.cat([p[i], q[i, -COUNT:]])
        params = torch.cat([aug[i], aug[i, -COUNT:]])
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            x, _ = transform(raw[ix], params, pad)
            shared = backbone(x.contiguous(memory_format=torch.channels_last))
        inputs = [shared[:-COUNT], torch.cat((shared[: -2 * COUNT], shared[-COUNT:]))]
        losses = []
        for h, hs, (opt, scheduler) in zip(heads, inputs, options, strict=True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                pred, features = h(hs)
            loss = paired_loss(pred, features, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(), 3, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            losses.append(loss.item())
        history.append([i + 1, *losses, round(time.monotonic() - start, 2)])
        if i in (0, 2, n - 1) or (i + 1) % 64 == 0:
            print(
                history[-1],
                int(torch.cuda.max_memory_allocated() / 1e6),
                "MB",
                flush=True,
            )
    pd.DataFrame(history, columns=["step", "template", "mined", "seconds"]).to_csv(
        args.out / "history.csv", mode="x", index=False
    )
    if not args.smoke:
        torch.save(
            {"config": cfg, "template": a.state_dict(), "mined": b.state_dict()},
            args.out / "heads.pt",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mined", type=Path, default=MINED)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--reviewed", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
