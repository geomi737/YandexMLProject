"""Run from the repository root with python -m sampling_factory.flower_sweep."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms as T

from .multitask_support import write_json
from .sweep_models import build, metric_loss
from .train_multitask import PADDING, Flowers, MultiTaskResNet18

D = Path("flower-atlas-train")
BASE = Path("baseline_experiments/team_800")
OUT = Path("baseline_experiments/sweep_v2")
DEVICE = "cuda"


def frames(fold=0):
    t = pd.read_csv(D / "train.csv").merge(
        pd.read_csv(D / "train_attributes.csv"), on="Id", validate="1:1"
    )
    return (
        t[t.fold != fold].reset_index(drop=True),
        t[t.fold == fold].reset_index(drop=True),
        pd.read_csv(D / "kaggle_test/sample_submission.csv"),
    )


def base_model(seed=42):
    return MultiTaskResNet18(
        30,
        {"object_type": 6, "arrangement_type": 2, "difficulty": 3},
        seed,
        head_mode="parallel",
    ).backbone


def initial():
    s = torch.load(
        BASE / "parallel/seed_42.pt", map_location="cpu", weights_only=False
    )["best"]["model_state_dict"]
    return {
        k.removeprefix("backbone."): v
        for k, v in s.items()
        if k.startswith("backbone.")
    }


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def ba(y, p):
    y = np.asarray(y)
    n = np.bincount(y, minlength=30)
    return (np.bincount(y[y == p], minlength=30)[n > 0] / n[n > 0]).mean()


def aug(angle):
    return T.Compose(
        [
            T.RandomHorizontalFlip(),
            T.RandomAffine(
                angle,
                translate=(0.07, 0.07),
                scale=(0.87, 1.14),
                interpolation=T.InterpolationMode.BILINEAR,
                fill=PADDING,
            ),
            T.ColorJitter(0.19, 0.17, 0.21, 0.015),
        ]
    )


def sampler(y, n):
    counts = np.bincount(y)
    return WeightedRandomSampler(counts[np.asarray(y)] ** (-0.75), n)


def cuda(x):
    return x.to(DEVICE, memory_format=torch.channels_last)


@torch.inference_mode()
def validate(model, loader):
    model.eval()
    with torch.autocast(DEVICE, torch.bfloat16):
        return (
            torch.cat([model(cuda(x)).float().cpu() for x, _ in loader])
            .argmax(1)
            .numpy()
        )


def train(a):
    torch.set_num_threads(3)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    config = vars(a).copy()
    tr, va, _ = frames(a.fold)
    transform = aug(a.angle)
    ds = Flowers(tr, D / "train", transform, image_size=a.size)
    vl = DataLoader(Flowers(va, D / "train", image_size=a.size), batch_size=a.batch)
    warm = None
    if a.start == "team":
        if a.fold:
            raise ValueError("Fold 0 only for team weights")
        warm = initial()
    model = build(a.arch, a.seed, warm)
    if a.start not in ("team", "scratch"):
        src = torch.load(
            OUT / a.start / "best.pt", map_location="cpu", weights_only=True
        )
        if src["config"]["fold"] != a.fold:
            raise ValueError("Cross-fold initialization")
        model.load_state_dict(src["model"])
    model = model.to(DEVICE, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.08, fused=True)
    steps = a.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        a.lr,
        epochs=a.epochs,
        steps_per_epoch=steps,
        pct_start=0.1,
        cycle_momentum=False,
        div_factor=5,
        final_div_factor=10,
    )
    loader = DataLoader(
        ds, batch_size=a.batch, sampler=sampler(ds.targets, steps * a.batch)
    )
    if a.arch == "linear":
        if a.mix:
            raise ValueError("Attribute targets require unmixed images")
        attrs = torch.tensor(
            np.stack(
                [
                    pd.Categorical(tr[col]).codes
                    for col in ("object_type", "arrangement_type", "difficulty")
                ],
                axis=1,
            ),
            dtype=torch.long,
        )
        ds.targets = list(range(len(tr)))
        labels = torch.tensor(tr.Target.to_numpy())
    extra = None
    if a.pseudo:
        if a.fold:
            raise ValueError("Pseudo labels are for fold 0 only")
        table = pd.read_csv(OUT / a.pseudo)
        if not table.fold.isin([1, 2]).all():
            raise ValueError("Invalid pseudo split")
        soft = torch.tensor(
            table[[f"p{i}" for i in range(30)]].values, dtype=torch.float32
        )
        if not torch.allclose(soft.sum(1), torch.ones(len(soft)), atol=1e-5):
            raise ValueError("Invalid targets")
        table["Target"] = range(len(table))
        extra_ds = Flowers(table, OUT / "pseudo_images", transform, image_size=a.size)
        extra = DataLoader(
            extra_ds, batch_size=6, sampler=sampler(soft.argmax(1).numpy(), steps * 6)
        )
    feats = []
    if a.metric:
        model.fc.register_forward_pre_hook(
            lambda module, args: feats.append(args[0]) if module.training else None
        )
    history = []
    best = -1.0
    if (out / "resume.pt").exists():
        s = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
        defaults = {"arch": "base", "metric": "", "pseudo": "", "mix": False}
        if {**defaults, **s["config"]} != config:
            raise ValueError("Different run configuration")
        model.load_state_dict(s["model"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        history, best = s["history"], s["best"]
        torch.set_rng_state(s["rng"])
        torch.cuda.set_rng_state(s["gpu_rng"])
        del s
    write_json(out / "config.json", config)
    print(config, flush=True)
    for epoch in range(len(history) + 1, a.epochs + 1):
        tic = time.monotonic()
        model.train()
        extras = iter(extra) if extra is not None else None
        for x, y in loader:
            if a.arch == "linear":
                attr_targets, y = attrs[y].cuda(), labels[y]
            x, y = cuda(x), y.cuda()
            target = F.one_hot(y, 30).float()
            if a.mix and epoch <= 0.85 * a.epochs and torch.rand(()) < 0.65:
                alpha = float(torch.distributions.Beta(0.4, 0.4).sample())
                perm = torch.randperm(len(y), device=y.device)
                x = x.lerp(x[perm], alpha)
                target = target.lerp(target[perm], alpha)
            if extras is not None:
                px, idx = next(extras)
                x = torch.cat([x, cuda(px)])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, torch.bfloat16):
                if a.arch == "linear":
                    logits, aux = model(x, return_attrs=True)
                else:
                    logits = model(x)
                loss = F.cross_entropy(
                    logits[: len(y)].float(), target, label_smoothing=0.08
                )
                if a.arch == "linear":
                    for j, weight in enumerate((0.1, 0.03, 0.03)):
                        loss = loss + weight * F.cross_entropy(
                            aux[j][: len(y)].float(), attr_targets[:, j]
                        )
                if extras is not None:
                    loss = loss + 0.30 * F.cross_entropy(
                        logits[len(y) :].float(), soft[idx].cuda()
                    )
            if a.metric:
                loss = loss + 0.18 * metric_loss(
                    a.metric, feats.pop()[: len(y)], model.fc.weight, y
                )
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), list(model.parameters()), 0.035
                )
                for b, c in zip(ema.buffers(), model.buffers()):
                    if b.is_floating_point():
                        b.lerp_(c, 0.035)
                    else:
                        b.copy_(c)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        row = {"epoch": epoch}
        if epoch == 1 or epoch % 5 == 0 or epoch == a.epochs:
            for name, m in [("raw", model), ("ema", ema)]:
                score = float(ba(va.Target, validate(m, vl)))
                row[name] = score
                state = {
                    "model": m.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "kind": name,
                    "score": score,
                }
                if score > best:
                    best = score
                    save(state, out / "best.pt")
                if epoch == a.epochs:
                    save(state, out / (name + ".pt"))
        row["seconds"] = round(time.monotonic() - tic, 2)
        history.append(row)
        print(a.name, row, "best", round(best, 5), flush=True)
        if epoch % 5 == 0 or epoch == a.epochs:
            save(
                {
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "history": history,
                    "best": best,
                    "config": config,
                    "rng": torch.get_rng_state(),
                    "gpu_rng": torch.cuda.get_rng_state(),
                },
                out / "resume.pt",
            )
            write_json(out / "history.json", history)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--start", default="team")
    p.add_argument(
        "--arch",
        choices=["base", "se", "detail", "wide", "convnext", "linear"],
        default="base",
    )
    p.add_argument("--metric", choices=["arc", "hard", "supcon"], default="")
    p.add_argument("--pseudo", default="")
    p.add_argument("--mix", action="store_true")
    for k, v in {
        "size": 112,
        "epochs": 40,
        "batch": 16,
        "steps": 48,
        "seed": 137,
        "angle": 18,
        "fold": 0,
        "lr": 0.00008,
    }.items():
        p.add_argument("--" + k, type=type(v), default=v)
    train(p.parse_args())
