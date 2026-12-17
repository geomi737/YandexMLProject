"""Compare models with shared sampling, augmentations, optimizer and final step."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import ordinary, split, training_bank
from .evaluate import evaluate
from .model import MODELS, build, outside_box
from .predict import csv_name, infer, load, test_frame
from .sharpness import SHARP, SOFT, adjust_sharpness, sharpness_factors

DEFAULT_ROOT = Path(__file__).parent / "runs"


def augment(batch, factors=None):
    """Warp all four channels together, then change colour and sharpness on RGB only."""
    r = torch.rand(8, len(batch), device=batch.device)
    angle = (r[0] - 0.5) * math.radians(42)
    scale = 0.84 + 0.35 * r[1]
    flip = torch.where(r[2] > 0.5, 1.0, -1.0)
    c, s = angle.cos() * scale, angle.sin() * scale
    theta = torch.stack(
        [c * flip, -s, (r[3] - 0.5) * 0.12, s * flip, c, (r[4] - 0.5) * 0.12], 1
    ).view(-1, 2, 3)
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    view = F.grid_sample(
        batch.float() / 255, grid, padding_mode="reflection", align_corners=False
    )
    rgb = view[:, :3] * 2 - 1
    grey = rgb.mean(1, keepdim=True)
    sat, gain, shift = r[5:, :, None, None, None]
    rgb = grey + (rgb - grey) * (0.8 + 0.4 * sat)
    rgb = rgb * (0.85 + 0.30 * gain) + (shift - 0.5) * 0.2
    rgb = rgb.clamp(-1, 1)
    if factors is not None:
        rgb = adjust_sharpness(rgb, factors)
    return rgb.contiguous(memory_format=torch.channels_last), view[:, 3:]


def initialize(args):
    networks = {}
    fingerprints = {}
    for name in args.models:
        net = build(name.removesuffix("_sharpness"), args.seed)
        digest = hashlib.sha256()
        for value in net.state_dict().values():
            digest.update(value.numpy().tobytes())
        fingerprints[name] = digest.hexdigest()
        networks[name] = net.to("cuda", memory_format=torch.channels_last)
    if len({v for k, v in fingerprints.items() if k.startswith("pyramid")}) > 1:
        raise ValueError("Pyramid initializations diverged")
    return networks, fingerprints


def save_models(args, nets, digests, out, step):
    specs = {}
    for name, net in nets.items():
        spec = {
            "model": name.removesuffix("_sharpness"),
            "seed": args.seed,
            "size": args.size,
            "fold": args.fold,
            "steps": step,
            "schedule_steps": args.steps,
            "batch": args.batch,
            "lr": args.lr,
            "sharpness": args.sharpness if uses_sharpness(args, name) else 0.0,
            "sharpness_range": [SOFT, SHARP],
            "smoke": args.smoke,
            "initial_sha256": digests[name],
            "parameters": sum(p.numel() for p in net.parameters()),
        }
        specs[name] = spec
        with (out / f"{name}.pt").open("xb") as file:
            torch.save({"state": net.state_dict(), "spec": spec}, file)
    return specs


def uses_sharpness(args, name):
    return bool(args.sharpness) and (
        not args.pair_sharpness or name.endswith("_sharpness")
    )


def fit(args, train, valid, out):
    inputs, manifest = training_bank(args.data, train, valid, args.size, args.seed)
    manifest.to_csv(out / "train_sources.csv", index=False)
    bank = torch.from_numpy(inputs).cuda().permute(0, 3, 1, 2)
    del inputs
    nets, digests = initialize(args)
    optimizers = {}
    schedules = {}
    for name, net in nets.items():
        opt = torch.optim.AdamW(
            net.parameters(), lr=args.lr, weight_decay=0.08, fused=True
        )
        optimizers[name] = opt
        schedules[name] = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            args.lr,
            total_steps=args.steps,
            pct_start=0.1,
            cycle_momentum=False,
            div_factor=5,
            final_div_factor=10,
        )
    y = torch.tensor(train.Target.to_numpy(), device="cuda", dtype=torch.long)
    weights = torch.bincount(y)[y].float().pow(-0.75)
    torch.manual_seed(args.seed)
    indices = torch.multinomial(
        weights.repeat(2), args.steps * args.batch, replacement=True
    ).view(args.steps, args.batch)
    np.save(out / "indices.npy", indices.cpu().numpy())
    factors = None
    if args.sharpness:
        factors = sharpness_factors(args.steps, args.batch, args.seed, args.sharpness)
        np.save(out / "sharpness.npy", factors.numpy())
        factors = factors.cuda()
    total = torch.zeros(len(nets), device="cuda")
    log = []
    t0 = time.perf_counter()
    for step, ix in enumerate(indices.unbind(), 1):
        rgb, box = augment(bank[ix])
        varied = (
            adjust_sharpness(rgb, factors[step - 1]) if factors is not None else rgb
        )
        target = y[ix % len(train)]
        for k, (name, model) in enumerate(nets.items()):
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                logits, attn = model(varied if uses_sharpness(args, name) else rgb)
                ce = F.cross_entropy(logits, target, label_smoothing=0.06)
                loss = (
                    ce + 0.15 * outside_box(attn, box)
                    if name.removesuffix("_sharpness") == "pyramid_box"
                    else ce
                )
            loss.backward()
            opt.step()
            schedules[name].step()
            total[k] += ce.detach()
        snapshot = args.save_every and step % args.save_every == 0 and step < args.steps
        if step == 1 or step % 128 == 0 or step == args.steps or snapshot:
            ce_values = (total / step).tolist()
            if not np.isfinite(ce_values).all():
                raise FloatingPointError(f"Unstable loss at step {step}")
            elapsed = time.perf_counter() - t0
            log.append(
                {
                    "step": step,
                    "seconds": elapsed,
                    **dict(zip(nets, ce_values, strict=True)),
                }
            )
            print(
                f"{step}/{args.steps} {elapsed:.1f}s cumulative CE",
                *[round(x, 4) for x in ce_values],
                flush=True,
            )
        if snapshot:
            folder = out / f"step_{step}"
            folder.mkdir()
            save_models(args, nets, digests, folder, step)
            pd.DataFrame(log).to_csv(folder / "train_ce.csv", index=False)

    pd.DataFrame(log).to_csv(out / "train_ce.csv", index=False)
    if any(schedule.last_epoch != args.steps for schedule in schedules.values()):
        raise RuntimeError("Step count mismatch")
    return save_models(args, nets, digests, out, args.steps), elapsed


def validate(args, valid, out):
    frame = valid[["Id", "Target", "fold", "dataset_tag", "bouquet_id"]].copy()
    pixels = ordinary(args.data, frame.Id, "train", args.size)
    test = test_frame(args.data)
    if args.smoke:
        test = test.iloc[:8].copy()
    test_pixels = ordinary(args.data, test.Id, "kaggle_test", args.size)
    results = {
        "validation_ids": frame.Id.to_numpy(dtype=str),
        "test_ids": test.Id.to_numpy(dtype=str),
    }
    for name in args.models:
        net, spec = load(out / f"{name}.pt", "cuda")
        val_logits = infer(net, pixels, args.batch, "cuda")
        test_logits = infer(net, test_pixels, args.batch, "cuda")
        frame[name] = val_logits.argmax(1)
        results["val_" + name] = val_logits
        results["test_" + name] = test_logits
        if not args.smoke:
            test.assign(Target=test_logits.argmax(1)).to_csv(
                out / csv_name(spec), index=False, mode="x"
            )
    np.savez_compressed(out / "logits.npz", **results)
    frame.to_csv(out / "validation.csv", index=False)
    scores, pairs = evaluate(frame, args.models, out)
    if {"pyramid", "pyramid_box"}.issubset(args.models) and args.models[0] != "pyramid":
        sub = out / "box_ablation"
        sub.mkdir()
        evaluate(frame, ["pyramid", "pyramid_box"], sub)
    print(scores.to_string(index=False), flush=True)
    print(pairs.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("flower-atlas-train"))
    parser.add_argument("--out", type=Path, help="Fresh directory for a single fold")
    parser.add_argument("--fold", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--steps", type=int, default=1536)
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Also save intermediate weights every N steps",
    )
    parser.add_argument(
        "--pair-sharpness",
        action="store_true",
        help="Train an identical control on the same RGB batches without sharpness changes",
    )
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument(
        "--sharpness",
        nargs="?",
        type=float,
        const=0.5,
        default=None,
        metavar="P",
        help="Vary sharpness per training image with probability P (flag alone: 0.5, omitted: off)",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Small internal run with both data sources"
    )
    args = parser.parse_args()
    if args.sharpness is None:
        args.sharpness = 0.5 if args.pair_sharpness else 0.0
    if args.save_every < 0:
        parser.error("--save-every must be non-negative")
    if not 0 <= args.sharpness <= 1:
        parser.error("--sharpness must be a probability in [0, 1]")
    if args.pair_sharpness:
        if len(args.models) != 1 or not args.sharpness:
            parser.error(
                "--pair-sharpness requires one --models choice and nonzero probability"
            )
        args.models.append(args.models[0] + "_sharpness")
    if args.smoke:
        args.fold = 2
        args.steps = 8
    elif args.steps < 16:
        parser.error(
            "Use --smoke for a short plumbing check, otherwise specify at least 16 steps"
        )
    if (
        args.batch < 2
        or args.size < 32
        or args.lr <= 0
        or len(set(args.models)) != len(args.models)
    ):
        parser.error("Check batch (>=2), size (>=32), LR and distinct models")
    root = DEFAULT_ROOT
    if args.pair_sharpness:
        root = root / "paired"
    if args.sharpness:
        root = root / f"sharpness_p{args.sharpness:g}"
    out = args.out or root / ("smoke" if args.smoke else f"fold{args.fold}")
    if out.exists():
        raise FileExistsError(f"Choose a fresh --out directory: {out}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires CUDA bfloat16 support")
    torch.set_num_threads(3)
    torch.cuda.reset_peak_memory_stats()
    tr, va = split(args.data, args.fold)
    if args.smoke:
        tr = tr[tr.fold == 1].groupby("dataset_tag").head(48)
        va = va.groupby("dataset_tag").head(32)
    out.mkdir(parents=True, exist_ok=False)
    print(out, args.models, len(tr), len(va), flush=True)
    t0 = time.perf_counter()
    specs, elapsed = fit(args, tr, va, out)
    validate(args, va, out)
    result = {
        "models": specs,
        "train": len(tr),
        "valid": len(va),
        "train_groups": tr.bouquet_id.nunique(),
        "validation_groups": va.bouquet_id.nunique(),
        "training_seconds": elapsed,
        "seconds": time.perf_counter() - t0,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
    }
    (out / "run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        "Completed",
        out,
        round(result["seconds"], 1),
        "s",
        result["peak_reserved_mib"],
        "MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
