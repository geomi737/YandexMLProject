"""Short paired sharpness experiment on local checkpoints and recovered Round 2 crops."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from flower_pyramid.data import crop_pixels, ordinary, split
from flower_pyramid.sharpness import adjust_sharpness, sharpness_factors
from sampling_factory.flower_bilinear import WORK
from sampling_factory.flower_refit import starting_model
from sampling_factory.flower_sweep import OUT, D, build

from .encode import SEED, batch_view

PSEUDO = Path("baseline_experiments/r2_pseudo_restored")
RUNS = Path("baseline_experiments/r2_tune")
MODES = ("parent", "plain", "sharp")


def inputs(fold, smoke):
    tr, va = split(D, fold)
    te = pd.read_csv(D / "kaggle_test/sample_submission.csv")
    if set(te.Id) & (set(tr.Id) | set(va.Id)) or not te.Id.is_unique:
        raise ValueError("Invalid test IDs")
    folder = PSEUDO / f"fold_{fold}"
    ps = pd.read_csv(folder / "restored_boxes.csv")
    meta = json.loads((folder / "generation.json").read_text())
    groups = tr.set_index("bouquet_id")
    if (
        meta["val_fold"] != fold
        or not ps.Id.is_unique
        or len(ps) != meta["total_selected"]
        or not ps.Target.isin(range(30)).all()
        or not ps.bouquet_id.isin(groups.index).all()
        or not ps.Id.eq(
            "p2_f" + str(fold) + "_" + ps.bouquet_id + "_" + ps.attempt.astype(str)
        ).all()
    ):
        raise ValueError("Pseudo split mismatch")
    sources = (
        tr.drop_duplicates("bouquet_id").set_index("bouquet_id").loc[ps.bouquet_id]
    )
    if not (
        np.array_equal(sources.image_path, ps.image_path)
        and np.array_equal(sources.fold, ps.source_fold)
    ):
        raise ValueError("Pseudo crop outside training")
    if smoke:
        tr, ps, va, te = tr.head(128), ps.head(12), va.head(6), te.head(6)
    pixels = ordinary(D, tr.Id, "train", 112)
    extra = []
    for row in ps.itertuples():
        path = folder / "new_images" / (row.Id + ".jpg")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.jpeg_sha256:
            raise ValueError(row.Id)
        extra.append(crop_pixels(path, 112))
    bank = torch.as_tensor(np.concatenate([pixels, np.stack(extra)]), device="cuda")
    query = {
        s: torch.as_tensor(
            np.concatenate(
                [ordinary(D, va.Id, "train", s), ordinary(D, te.Id, "kaggle_test", s)]
            ),
            device="cuda",
        )
        for s in (112, 96)
    }
    return tr, ps, va, te, bank, query


def checkpoint(fold, arch):
    if arch == "wide":
        path = OUT / ("wide" if not fold else f"wide_f{fold}") / "ema.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state["config"]["fold"] != fold
            or state["config"]["arch"] != "wide"
            or state["epoch"] != 60
            or state["config"]["pseudo"]
        ):
            raise ValueError("Wrong wide checkpoint")
        net = build("wide")
        net.load_state_dict(state["model"])
    else:
        if fold != 0:
            raise ValueError("R18 only available on fold 0")
        path = WORK / arch / "epoch_24.pt"
        net = starting_model(0, arch, bilinear=True)
    return net.to("cuda", memory_format=torch.channels_last), hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def draws(tr, ps, steps):
    rng = torch.Generator().manual_seed(SEED)
    y = torch.tensor(tr.Target.to_numpy())
    groups = torch.tensor(
        tr.groupby(["Target", "dataset_tag"]).Id.transform("count").to_numpy()
    )
    weights = (torch.bincount(y)[y].float() * groups) ** (-0.45)
    ids = torch.multinomial(weights, steps * 24, replacement=True, generator=rng).view(
        steps, 24
    )
    pids = torch.randint(len(ps), (steps, 4), generator=rng) + len(tr)
    indices = torch.cat((ids, pids), 1)
    random = torch.rand(steps, 28, 8, generator=rng) * 2 - 1
    return indices, random


def augment(x, r, factor):
    x = x.permute(0, 3, 1, 2).float() / 127.5 - 1
    angle = r[:, 0] * 0.38
    sign = r[:, 1].sign()
    scale = 1 + 0.15 * r[:, 2]
    c, s = scale * angle.cos(), scale * angle.sin()
    theta = torch.stack(
        [sign * c, -s, r[:, 3] * 0.10, sign * s, c, r[:, 4] * 0.10], 1
    ).view(-1, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    x = (x * (1 + 0.12 * r[:, 5:8, None, None])).clamp(-1, 1)
    return adjust_sharpness(x, factor).contiguous(memory_format=torch.channels_last)


def train(model, arch, bank, y, indices, random, factors):
    torch.manual_seed(SEED)
    net = copy.deepcopy(model).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.0003 if arch == "wide" else 0.00004,
        weight_decay=0.04,
        fused=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(indices))
    for i in range(len(indices)):
        ix = indices[i]
        x = augment(bank[ix], random[i], factors[i])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(
                net(x), y[ix], label_smoothing=0.08, reduction="none"
            )
            loss = loss[:24].mean() + 0.2 * loss[24:].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.025)
            for a, b in zip(ema.buffers(), net.buffers(), strict=True):
                if a.is_floating_point():
                    a.lerp_(b, 0.025)
                else:
                    a.copy_(b)
        if (i + 1) % 128 == 0:
            print("step", i + 1, "loss", round(loss.item(), 4), flush=True)
    return ema


@torch.inference_mode()
def predict(net, query):
    net.eval()
    out = []
    with torch.autocast("cuda", torch.bfloat16):
        for view in ("base", "zoom", "small", "sharp"):
            pixels = query[96 if view == "small" else 112]
            for flip in ("", "_flip"):
                logits = []
                for x in pixels.split(48):
                    factors = (
                        torch.full((len(x),), 1.75, device="cuda")
                        if view == "sharp"
                        else None
                    )
                    logits.append(net(batch_view(x, view + flip, factors)).float())
                out.append(torch.cat(logits).cpu())
    z = torch.stack(out, 1).numpy()
    if not np.isfinite(z).all():
        raise ValueError("Non-finite predictions")
    return z


def cached_parent(folder, arch, ids, digest):
    results = []
    for view in ("base", "zoom", "small", "sharp"):
        cache = torch.load(
            folder / f"{arch}_{view}_query.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        if cache["checkpoint"] != digest or cache["ids"] != ids:
            raise ValueError("Mismatched cache")
        results.append(cache["z"].numpy())
    return np.concatenate(results).transpose(1, 0, 2)


def run(args, fold, arch, data):
    tr, ps, va, te, bank, query = data
    indices, random = draws(tr, ps, args.steps)
    sample_hash = hashlib.sha256(
        indices.numpy().tobytes() + random.numpy().tobytes()
    ).hexdigest()
    indices, random = indices.cuda(), random.cuda()
    labels = torch.tensor(np.r_[tr.Target, ps.Target], device="cuda")
    net, digest = checkpoint(fold, arch)
    out = args.out / f"{arch}_f{fold}"
    out.mkdir()
    prior = np.log(np.bincount(tr.Target, minlength=30).clip(min=1))
    for mode in MODES:
        start = monotonic()
        if mode == "parent":
            fitted = net
        else:
            factors = sharpness_factors(
                args.steps, 28, SEED, 0.7 if mode == "sharp" else 0
            ).cuda()
            fitted = train(net, arch, bank, labels, indices, random, factors)
            torch.save(
                {
                    "model": fitted.state_dict(),
                    "fold": fold,
                    "arch": arch,
                    "mode": mode,
                    "seed": SEED,
                    "steps": args.steps,
                    "parent": digest,
                },
                out / f"{mode}.pt",
            )
        if mode == "parent" and arch != "wide" and args.parent_cache:
            z = cached_parent(
                args.parent_cache, arch, va.Id.tolist() + te.Id.tolist(), digest
            )
        else:
            z = predict(fitted, query)
        np.savez(
            out / f"{mode}.npz",
            ids=np.array(va.Id.tolist() + te.Id.tolist()),
            logits=z,
            log_counts=prior,
            train_ids=np.array(tr.Id.tolist()),
            pseudo_ids=np.array(ps.Id.tolist()),
            sample_hash=sample_hash,
            checkpoint=digest,
            steps=args.steps,
            seed=SEED,
        )
        print(
            arch,
            fold,
            mode,
            "seconds",
            round(monotonic() - start, 1),
            "peak MB",
            round(torch.cuda.max_memory_allocated() / 1e6),
            flush=True,
        )
        del fitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--parent-cache", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["se800", "parallel", "wide"],
        choices=["se800", "parallel", "wide"],
    )
    args = parser.parse_args()
    if args.smoke:
        args.steps = 2
    if args.steps < 1 or args.smoke and args.out == RUNS:
        parser.error("Use positive steps and a separate output directory for smoke")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    for fold in (0, 1, 2):
        targets = [a for a in args.models if fold == 0 or a == "wide"]
        if not targets or fold and args.smoke:
            break
        data = inputs(fold, args.smoke)
        print(
            "fold",
            fold,
            "real, pseudo, valid, test",
            *[len(a) for a in data[:4]],
            flush=True,
        )
        for arch in targets:
            run(args, fold, arch, data)
        del data


if __name__ == "__main__":
    main()
