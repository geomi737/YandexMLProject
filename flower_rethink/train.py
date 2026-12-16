"""Fit patch-based flower classifiers from scratch on a bouquet holdout."""

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn

from .bags import bag_loss, load_bags, load_selected

DATA = Path("flower-atlas-train")
ROOT = Path("baseline_experiments")
SEED = 431
SIZE = 80
BATCH = 32


def frames(fold):
    data = pd.read_csv(DATA / "train.csv")
    for table in ("train_attributes", "train_crop_bouquets"):
        data = data.merge(
            pd.read_csv(DATA / f"{table}.csv"), how="left", validate="1:1", on="Id"
        )
    src = pd.read_csv(
        DATA / "train_bouquet_composition.csv", usecols=["bouquet_id", "image_path"]
    )
    data = data.merge(src, how="left", on="bouquet_id", validate="m:1")
    test = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    if data.isna().any().any() or not data.Target.isin(range(30)).all():
        raise ValueError("Incomplete metadata")
    if not test.Id.is_unique or set(test.Id) & set(data.Id):
        raise ValueError("Test index")
    tr, va = (
        data.loc[subset].reset_index(drop=True)
        for subset in (data.fold != fold, data.fold == fold)
    )
    for key in ("Id", "bouquet_id", "image_path"):
        if set(tr[key]) & set(va[key]):
            raise ValueError(f"{key} crosses fold boundary")
    if tr.Target.nunique() != 30 or va.empty:
        raise ValueError("Empty split or training class")
    return tr, va, test


def pixels(ids, folder):
    # Keep aspect ratios separately so the sampler can vary the amount of padding.
    rgb = np.empty((len(ids), 104, 104, 3), dtype=np.uint8)
    ratio = np.empty((len(ids), 2), dtype=np.float32)
    for i, ident in enumerate(ids):
        with Image.open(DATA / folder / f"{ident}.jpg") as source:
            im = ImageOps.exif_transpose(source).convert("RGB")
            ratio[i] = np.array(im.size) / max(im.size)
            rgb[i] = im.resize((104, 104), Image.Resampling.BILINEAR)
    return torch.from_numpy(rgb).cuda(), torch.from_numpy(ratio).cuda()


def whitening(rgb):
    """Regularised PCA filters and their opposite polarities, 2x2 RGB, train only."""
    cov = torch.zeros(12, 12, device=rgb.device)
    n = 0
    for block in rgb.split(128):
        x = block[:, ::2, ::2].permute(0, 3, 1, 2).float() / 127.5 - 1
        x = F.pixel_unshuffle(x, 2).movedim(1, -1).reshape(-1, 12)
        cov += x.T @ x
        n += len(x)
    eig, basis = torch.linalg.eigh(cov.cpu().double() / n)
    filters = (basis.T / (eig[:, None] + 0.008).sqrt()).float()
    return torch.cat([filters, -filters]).view(24, 3, 2, 2)


def stage(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(cout),
        nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.GELU(),
    )


def form_map(tr):
    """Only strong morphology groups split. Pool scarce examples of a species."""
    keys = tr[["Target", "object_type"]].copy()
    groups = tr.groupby(["Target", "object_type"]).bouquet_id.transform("nunique")
    keys.loc[groups < 5, "object_type"] = "other_forms"
    idx, lut = pd.factorize(pd.MultiIndex.from_frame(keys), sort=True)
    return torch.tensor(idx), torch.tensor([int(a) for a, _ in lut]), lut.tolist()


class Residual(nn.Module):
    """Keep the original patch response until a deeper feature becomes useful."""

    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, x):
        return x + self.net(x)


class PatchNet(nn.Module):
    def __init__(self, filters, parent, deep=False, dense=False):
        super().__init__()
        self.register_buffer("filters", filters)
        self.dense = dense
        activation = nn.GELU()
        if dense:
            # Combine the four overlapping patch grids before the first learned layer.
            activation = nn.Sequential(activation, nn.AvgPool2d(2))
        self.body = nn.Sequential(
            activation, stage(24, 64), stage(64, 128), stage(128, 256)
        )
        self.species = nn.Linear(512, 30)
        self.form = nn.Linear(512, len(parent))
        self.register_buffer("membership", F.one_hot(parent, 30).float())
        # Construct residual blocks last so the base parameters stay paired.
        if deep:
            self.body = nn.Sequential(
                self.body[0],
                self.body[1],
                Residual(64),
                self.body[2],
                Residual(128),
                self.body[3],
                Residual(256),
                Residual(256),
            )

    def forward(self, x, joint, *, features=False):
        if self.dense:
            x = F.pad(x, (0, 1, 0, 1), mode="reflect")
        h = self.body(F.conv2d(x, self.filters, stride=1 if self.dense else 2))
        # A patch family can be distributed (inflorescence) or concentrated (bud).
        h = h.float().flatten(2)
        h = torch.cat((h.mean(-1), h.amax(-1)), dim=1)
        coarse = self.species(h).float()
        if not joint:
            return coarse, h if features else None
        logits = self.form(h).float()
        with torch.autocast(x.device.type, enabled=False):
            marginal = logits.softmax(1) @ self.membership
        return (coarse + marginal.clamp_min(1e-12).log()) * 0.5, (coarse, logits)


def sample(rgb, ratio, r=None, size=SIZE, zoom=1.0):
    if r is None:
        r = torch.zeros((len(rgb), 10), device=rgb.device)
    a = 0.55 * r[:, 0]
    sign = torch.where(r[:, 1] < 0, -1, 1)
    stretch = ratio.clamp_min(0.25).pow(-0.45 - 0.4 * r[:, 2:3])
    sx, sy = (stretch * ((1 + 0.20 * r[:, 3:4]) / zoom)).unbind(1)
    tx, ty = r[:, 4] * 0.13, r[:, 5] * 0.13
    rot = torch.stack(
        (sign * sx * a.cos(), -sx * a.sin(), tx, sign * sy * a.sin(), sy * a.cos(), ty),
        1,
    )
    grid = F.affine_grid(
        rot.view(-1, 2, 3), (len(rgb), 3, size, size), align_corners=False
    )
    x = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    x = (x * (1 + 0.22 * r[:, 6:9, None, None]) + 0.12 * r[:, 9:, None, None]).clamp(
        -1, 1
    )
    return x.contiguous(memory_format=torch.channels_last)


def plan(tr, steps, seed):
    g = torch.Generator().manual_seed(seed)
    runs = []
    while len(runs) * len(tr) < steps * BATCH:
        runs.append(torch.randperm(len(tr), generator=g))
    ids = torch.cat(runs)[: steps * BATCH].view(steps, BATCH)
    r = torch.rand(steps, BATCH, 10, generator=g) * 2 - 1
    beta = np.random.default_rng(seed).beta(0.4, 0.4, steps)
    lam = torch.tensor(np.maximum(beta, 1 - beta), dtype=torch.float32)
    lam[int(steps * 0.85) :] = 1
    return ids, r, lam


def competing_labels(tr):
    """A positive and all *annotated* species from its original training bouquet."""
    labels = pd.get_dummies(tr.Target).reindex(columns=range(30), fill_value=False)
    return torch.as_tensor(
        labels.groupby(tr.bouquet_id).transform("max").to_numpy(), dtype=torch.bool
    )


def local_ce(score, target, classes, other):
    # Don't force the flower mixed into this sample to become a negative.
    keep = classes & ~(other.bool() & ~target.bool())
    return F.cross_entropy(score.masked_fill(~keep, -1e4), target, reduction="none")


def fit(base, tr, bank, draws, sub, mode, bags=None, *, metric=None):
    if metric is not None and (mode == "joint" or bags is not None):
        raise ValueError("Metric losses require a single supervised crop batch")
    joint = mode == "joint"
    local = competing_labels(tr).cuda() if mode == "neighbors" else None
    net = copy.deepcopy(base).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.003, weight_decay=0.055, fused=True
    )
    idx, rnd, lam = draws
    total = len(idx)
    y = torch.tensor(tr.Target.to_numpy(), device="cuda")
    ys = F.one_hot(y, 30).float()
    yf = F.one_hot(sub.cuda(), len(net.membership)).float()
    start = time.monotonic()
    for i in range(total):
        progress = (i + 1) / total
        scale = (
            min(1.0, 0.1 + progress * 10)
            if progress < 0.1
            else 0.01 + 0.99 * (1 + math.cos(math.pi * (progress - 0.1) / 0.9)) / 2
        )
        optimizer.param_groups[0]["lr"] = scale * 0.003
        pick = idx[i]
        x = sample(bank[0][pick], bank[1][pick], rnd[i])

        def mix(a, weight=lam[i]):
            return torch.lerp(a.roll(1, 0), a, weight)

        labels = mix(ys[pick])
        view = mix(x)
        include_bag = bags is not None and i % 3 == 0 and 0.1 < progress < 0.85
        if include_bag:
            rgb, ratio, candidates, noise, targets = bags
            k = i // 3
            selected = candidates[k]
            context = sample(rgb[selected], ratio[selected], noise[k])
            view = torch.cat((view, context))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            species, aux = net(view, joint, features=metric is not None)
            if include_bag:
                species, bag_scores = species.split(BATCH)
            loss = F.cross_entropy(species, labels, label_smoothing=0.05)
            if metric is not None and metric.active[i]:
                with torch.autocast("cuda", enabled=False):
                    loss = loss + metric(aux, pick)
            if include_bag:
                extra = (
                    bag_loss(bag_scores, targets[k])
                    if mode == "bags"
                    else F.cross_entropy(bag_scores, targets[k])
                )
                loss = loss + 0.35 * extra
            if joint:
                loss = (
                    0.5 * loss
                    + 0.25 * F.cross_entropy(aux[0], labels, label_smoothing=0.05)
                    + 0.25
                    * F.cross_entropy(aux[1], mix(yf[pick]), label_smoothing=0.05)
                )
            if local is not None:
                one = ys[pick]
                other = one.roll(1, 0)
                keep = local[pick]
                primary = local_ce(species, one, keep, other * (1 - lam[i]))
                secondary = local_ce(species, other, keep.roll(1, 0), one)
                loss = loss + 0.25 * torch.lerp(secondary, primary, lam[i]).mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            rate = max(0.035, 1 / (i + 1))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), rate)
            for a, b in zip(ema.body.buffers(), net.body.buffers(), strict=True):
                if a.is_floating_point():
                    a.lerp_(b, rate)
                else:
                    a.copy_(b)
        if (i + 1) % 384 == 0 or i + 1 == total:
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            print(
                mode,
                i + 1,
                "loss",
                round(loss.item(), 3),
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    return ema


def shift(x, offset):
    """Keep the original pixel grid while changing the origin of 2x2 patches."""
    dy, dx = offset
    if dy not in (0, 1) or dx not in (0, 1):
        raise ValueError("Invalid patch origin")
    if not dy and not dx:
        return x
    return F.pad(x, (0, dx, 0, dy), mode="reflect")[:, :, dy:, dx:].contiguous(
        memory_format=torch.channels_last
    )


@torch.inference_mode()
def predict(model, query, joint, offset=(0, 0)):
    parts = []
    for rgb, ratio in zip(query[0].split(64), query[1].split(64), strict=True):
        scores = []
        with torch.autocast("cuda", torch.bfloat16):
            for size, zoom in ((80, 1), (80, 1.18), (96, 1)):
                view = shift(sample(rgb, ratio, size=size, zoom=zoom), offset)
                both, _ = model(torch.cat([view, view.flip(3)]), joint)
                scores.extend(both.chunk(2))
        parts.append(torch.stack(scores, 1).cpu().numpy())
    return np.concatenate(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0, choices=range(3))
    parser.add_argument("--steps", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--modes",
        choices=("flat", "joint", "neighbors", "bags", "consensus", "deep", "dense"),
        nargs="+",
        default=("flat", "joint", "neighbors"),
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--selected", type=Path, default=ROOT / "rethink_harvest")
    args = parser.parse_args()
    if {"deep", "dense"}.intersection(args.modes) and len(args.modes) != 1:
        parser.error("Use a separate run for each architecture")
    if {"bags", "consensus"}.intersection(args.modes) and (
        args.fold != 0 or args.smoke
    ):
        parser.error(
            "The cached candidate pool is scoped to the complete fold-0 training set"
        )
    if args.steps < 1:
        parser.error("Positive step count required")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    tr, va, te = frames(args.fold)
    if args.smoke:
        args.steps = 3
        tr = tr.groupby("Target", sort=False).head(6).reset_index(drop=True)
        va, te = va.head(8), te.head(5)
    args.out.mkdir(parents=True, exist_ok=False)
    bank = pixels(tr.Id, "train")
    sub, parent, keys = form_map(tr)
    model = PatchNet(
        whitening(bank[0]),
        parent,
        deep="deep" in args.modes,
        dense="dense" in args.modes,
    ).to("cuda", memory_format=torch.channels_last)
    draws = plan(tr, args.steps, args.seed)
    sig = hashlib.sha256(b"".join(v.numpy().tobytes() for v in draws)).hexdigest()
    draws = tuple(x.cuda() for x in draws)
    params = sum(p.numel() for p in model.parameters())
    print(
        "train/valid/test",
        len(tr),
        len(va),
        len(te),
        "forms",
        len(keys),
        "parameters",
        params,
        flush=True,
    )
    manifest = {
        "seed": args.seed,
        "fold": args.fold,
        "steps": args.steps,
        "forms": keys,
        "sampling": sig,
        "params": params,
    }
    (args.out / "config.json").write_text(json.dumps(manifest), encoding="utf-8")
    query = None
    for mode in dict.fromkeys(args.modes):
        bags = (
            load_bags(tr, DATA, ROOT, pixels, args.seed, args.steps, args.out)
            if mode == "bags"
            else None
        )
        if mode == "consensus":
            bags = load_selected(tr, ROOT, pixels, args.seed, args.steps, args.selected)
            (args.out / "selected.csv").write_bytes(
                (args.selected / "selected.csv").read_bytes()
            )
        net = fit(model, tr, bank, draws, sub, mode, bags)
        # No validation-dependent stopping or updates. Only predict after the final step.
        if query is None:
            query = tuple(
                torch.cat([a, b])
                for a, b in zip(
                    pixels(va.Id, "train"), pixels(te.Id, "kaggle_test"), strict=True
                )
            )
        z = predict(net, query, mode == "joint")
        if not np.isfinite(z).all() or z.shape != (len(va) + len(te), 6, 30):
            raise ValueError("Prediction failure")
        torch.save(
            {"model": net.state_dict(), "mode": mode, **manifest},
            args.out / f"{mode}.pt",
        )
        np.savez_compressed(
            args.out / f"{mode}.npz",
            ids=np.r_[va.Id, te.Id].astype(str),
            train_ids=tr.Id.to_numpy(str),
            logits=z,
            sampling=sig,
        )
        print(
            "saved",
            mode,
            "peak MB",
            round(torch.cuda.max_memory_allocated() / 1e6),
            flush=True,
        )


if __name__ == "__main__":
    main()
