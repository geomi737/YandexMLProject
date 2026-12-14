"""Short, paired interventions on the two local fold-0 bilinear networks."""

import argparse
import copy
import hashlib
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch import nn

from flower_pyramid.sharpness import sharpness_factors
from round2_upgrade.encode import SEED, batch_view
from round2_upgrade.finetune import RUNS, checkpoint, draws, inputs, train
from round2_upgrade.score import DATA, ROOT

OUT = ROOT / "r2_style"
ARCHS = ("se800", "parallel")
STEPS = 256
REAL = 24


def plan(tr, indices, extra_focus):
    """Keep classes, sources and all pseudo draws fixed. Pair only real examples."""
    rng = np.random.default_rng(SEED)
    real = indices[:, :REAL].numpy().copy()
    tags = tr.dataset_tag.to_numpy()
    y = tr.Target.to_numpy()
    groups = tr.bouquet_id.to_numpy()
    focus = (tr.object_type.eq("bud") | tr.difficulty.ne("easy")).to_numpy()
    donors = np.full_like(real, -1)
    for (cls, tag), rows in tr.groupby(["Target", "dataset_tag"]).indices.items():
        take = (tags[real] == tag) & (y[real] == cls)
        if extra_focus:
            # Increase the odds for buds and non-easy examples within a stratum.
            change = take & ~focus[real] & (rng.random(real.shape) < 0.5)
            pool = rows[focus[rows]]
            if len(pool):
                real[change] = rng.choice(pool, change.sum())
        other = np.flatnonzero((tags != tag) & (y == cls))
        if not len(other) and take.any():
            raise ValueError(f"No opposite-source donor for {cls} / {tag}")
        if take.any():
            donors[take] = rng.choice(other, take.sum())
    if (
        (donors < 0).any()
        or (groups[real] == groups[donors]).any()
        or (tags[real] == tags[donors]).any()
        or (y[real] != y[donors]).any()
    ):
        raise ValueError("Invalid train-only style pair")
    answer = indices.clone()
    answer[:, :REAL] = torch.from_numpy(real)
    return answer, torch.from_numpy(donors)


def moments(x):
    var, mean = torch.var_mean(x.detach().float(), (2, 3), correction=0, keepdim=True)
    return mean, (var + 1e-5).sqrt()


@torch.no_grad()
def donor_stats(model, crops):
    """Frozen statistics computed on the true train crops before any updates."""
    m = model.eval().backbone
    stats = []
    with torch.autocast("cuda", torch.bfloat16):
        for batch in crops.split(32):
            x = batch_view(batch, "base", None)
            stats.append(moments(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))))
    return tuple(torch.cat(s) for s in zip(*stats, strict=True))


class SwapStyle(nn.Module):
    """Mix channel statistics toward one other flower, on training batches only."""

    def __init__(self, statistics, donors):
        super().__init__()
        self.statistics = statistics
        self.donors = donors
        self.step = 0

    def forward(self, x):
        if not self.training:
            return x
        donor = self.donors[self.step]
        self.step += 1
        z = x[:REAL].float()
        mean, std = moments(z)
        target_mean, target_std = (s[donor] for s in self.statistics)
        # Bound scaling for inactive or almost constant channels.
        ratio = (target_std / std).clamp(0.5, 2)
        changed = (z - mean) * ratio + target_mean
        return torch.cat((torch.lerp(z, changed, 0.35).to(x.dtype), x[REAL:]))


def signature(indices, random):
    return hashlib.sha256(
        indices.numpy().tobytes() + random.numpy().tobytes()
    ).hexdigest()


def verify_control(arch, tr, ps, va, te, digest, sample_hash):
    with np.load(RUNS / f"{arch}_f0/sharp.npz") as pack:
        for key, value in {
            "ids": np.r_[va.Id, te.Id],
            "train_ids": tr.Id,
            "pseudo_ids": ps.Id,
            "checkpoint": digest,
            "sample_hash": sample_hash,
            "steps": STEPS,
            "seed": SEED,
        }.items():
            np.testing.assert_array_equal(pack[key], value, err_msg=key)


@torch.inference_mode()
def six(net, query):
    values = []
    with torch.autocast("cuda", torch.bfloat16):
        for view in ("base", "zoom", "small"):
            pixels = query[96 if view == "small" else 112]
            for flip in ("", "_flip"):
                z = [
                    net(batch_view(x, view + flip, None)).float()
                    for x in pixels.split(48)
                ]
                values.append(torch.cat(z))
    result = torch.stack(values, 1).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite logits")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--models", nargs="+", choices=ARCHS, default=ARCHS)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("style", "focus", "replay"),
        default=["style", "focus"],
    )
    args = parser.parse_args()
    if args.smoke and args.out == OUT:
        parser.error("Use a fresh smoke directory")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    # Keep every train flower even for smoke so rare species have donors.
    tr, ps, va, te, bank, query = inputs(0, False)
    attrs = pd.read_csv(
        DATA / "train_attributes.csv", usecols=["Id", "object_type", "difficulty"]
    )
    tr = tr.merge(attrs, how="left", validate="1:1", on="Id")
    if tr.isna().any().any():
        raise ValueError("Incomplete train attributes")
    steps = 2 if args.smoke else STEPS
    if args.smoke:
        va, te = va.head(8), te.head(0)
        query = {s: q[:8] for s, q in query.items()}
    ix, random = draws(tr, ps, steps)
    original = signature(ix, random)
    factors = sharpness_factors(steps, 28, SEED, 0.7).cuda()
    labels = torch.tensor(np.r_[tr.Target, ps.Target], device="cuda")
    print("train/pseudo/val/test", *map(len, (tr, ps, va, te)), flush=True)
    for mode in args.modes:
        indices, donors = plan(tr, ix, mode == "focus")
        for arch in args.models:
            start = monotonic()
            net, digest = checkpoint(0, arch)
            if not args.smoke:
                verify_control(arch, tr, ps, va, te, digest, original)
            if mode == "style":
                stats = donor_stats(net, bank[: len(tr)])
                net.backbone.layer1 = nn.Sequential(
                    net.backbone.layer1, SwapStyle(stats, donors.cuda())
                )
            print(arch, mode, "replaced", int((indices != ix).sum()), flush=True)
            fitted = train(
                net, arch, bank, labels, indices.cuda(), random.cuda(), factors
            )
            if mode == "style":
                fitted.backbone.layer1 = fitted.backbone.layer1[0]
            # A normal bilinear model must be able to reload with strict=True.
            clean, _ = checkpoint(0, arch)
            clean.load_state_dict(fitted.state_dict())
            logits = six(clean.eval(), query)
            name = args.out / f"{arch}_{mode}"
            if not args.smoke:
                torch.save(
                    {
                        "model": copy.deepcopy(clean.cpu().state_dict()),
                        "arch": arch,
                        "mode": mode,
                        "fold": 0,
                        "seed": SEED,
                        "steps": steps,
                        "parent": digest,
                    },
                    name.with_suffix(".pt"),
                )
            np.savez_compressed(
                name.with_suffix(".npz"),
                ids=np.r_[va.Id, te.Id].astype(str),
                train_ids=tr.Id.to_numpy(str),
                pseudo_ids=ps.Id.to_numpy(str),
                indices=indices.numpy(),
                donors=donors.numpy() if mode == "style" else [],
                checkpoint=digest,
                steps=steps,
                seed=SEED,
                logits=logits,
                sample_hash=signature(indices, random),
                original_hash=original,
            )
            print(
                arch,
                mode,
                round(monotonic() - start, 1),
                "seconds, peak MB",
                round(torch.cuda.max_memory_allocated() / 1e6),
                flush=True,
            )
            del net, fitted, clean


if __name__ == "__main__":
    main()
