"""Paired fine-tuning from identical, fixed-epoch team ResNet checkpoints."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fusion import DEVICE, Species, augment, predict, read, seed, tensor
from pseudo_boxes import metadata
from torch.nn import functional as F

HERE = Path(__file__).parent
PROBS = [f"p_{i}" for i in range(30)]


def pseudo_rows(path, fit, fold):
    rows = pd.read_csv(path)
    allowed = fit.set_index("Id")
    refs = allowed.loc[rows.reference_id]
    p = rows[PROBS].to_numpy()
    if not (
        len(rows)
        and rows.Id.is_unique
        and rows.held_out.eq(fold).all()
        and rows.fold.ne(fold).all()
        and rows.source.eq("fresh").all()
        and rows.tier.eq("selected").all()
        and rows.strict.all()
        and rows.weight.between(0.2, 0.6).all()
        and np.array_equal(
            refs[["bouquet_id", "fold", "Target"]].values,
            rows[["bouquet_id", "fold", "Target"]].values,
        )
        and np.isfinite(p).all()
        and (p >= 0).all()
        and np.allclose(p.sum(1), 1)
        and np.array_equal(p.argmax(1), rows.Target)
    ):
        raise ValueError(f"Bad pseudo labels or split in {path}")
    return rows


def sample(y, size, rng):
    counts = np.bincount(y)
    weights = counts[y].astype(float) ** (-0.75)
    return rng.choice(len(y), size=size, p=weights / weights.sum())


def fit_model(saved, fit, originals, extra, root, steps):
    seed(42)
    model = Species(saved["arch"], 0, saved["hidden"])
    model.load_state_dict(saved["b"])
    model.to(DEVICE, memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-6)
    images = [originals[i] for i in fit.Id]
    labels = F.one_hot(
        torch.tensor(fit.Target.to_numpy(), dtype=torch.long), 30
    ).float()
    labels = 0.95 * labels + 0.05 / 30
    weights = torch.ones(len(images))
    rng = np.random.default_rng(42)
    indices = sample(fit.Target.to_numpy(), (steps, 16), rng)
    if extra is not None:
        indices[:, -4:] = len(images) + sample(extra.Target.to_numpy(), (steps, 4), rng)
        images.extend(read(root / p) for p in extra.image_path)
        labels = torch.cat(
            [labels, torch.tensor(extra[PROBS].to_numpy(), dtype=torch.float32)]
        )
        weights = torch.cat(
            [weights, torch.tensor(extra.weight.to_numpy(), dtype=torch.float32)]
        )
    labels, weights = labels.to(DEVICE), weights.to(DEVICE)
    for step, idx in enumerate(indices, 1):
        x = tensor([augment(images[i]) for i in idx])
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), labels[idx], reduction="none")
        loss = (loss * weights[idx]).sum() / weights[idx].sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 96 == 0 or step == steps:
            print(step, round(loss.item(), 4), flush=True)
    return model.cpu().state_dict()


def run(args):
    tr, _, _ = metadata(args.data)
    originals = {i: read(args.data / "train" / (i + ".jpg")) for i in tr.Id}
    args.out.mkdir(exist_ok=True, parents=True)
    for fold in range(3):
        fit = tr[tr.fold != fold]
        val = tr[tr.fold == fold]
        base = HERE / "team_fusion" / f"control_{fold}.pt"
        manifest = args.data / "pseudo_v2" / f"exclude_{fold}_selected.csv"
        for mode in args.modes:
            extra = pseudo_rows(manifest, fit, fold) if mode == "pseudo" else None
            path = args.out / f"{mode}_{fold}.pt"
            cfg = {
                "mode": mode,
                "steps": args.steps,
                "seed": 42,
                "base": hashlib.sha256(base.read_bytes()).hexdigest(),
                "manifest": hashlib.sha256(manifest.read_bytes()).hexdigest()
                if extra is not None
                else None,
            }
            print(path, len(fit), 0 if extra is None else len(extra), flush=True)
            if path.exists():
                if (
                    torch.load(path, map_location="cpu", weights_only=True).get(
                        "finetune"
                    )
                    != cfg
                ):
                    raise ValueError("Use a new output directory for changed inputs")
            else:
                saved = torch.load(base, map_location="cpu", weights_only=True)
                if saved["fold"] != fold or saved["a"] is not None:
                    raise ValueError("Wrong baseline")
                saved["b"] = fit_model(
                    saved, fit, originals, extra, args.data, args.steps
                )
                saved["finetune"] = cfg
                tmp = path.with_suffix(".tmp")
                torch.save(saved, tmp)
                tmp.replace(path)
            prob = predict(path, [originals[i] for i in val.Id])
            result = val[["Id", "Target", "fold", "bouquet_id"]].copy()
            result["prediction"] = prob.argmax(1)
            result[PROBS] = prob
            result.to_csv(path.with_suffix(".csv"), index=False)
            print(
                "BA",
                result.prediction.eq(result.Target)
                .groupby(result.Target)
                .mean()
                .mean(),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=768)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["control", "pseudo"],
        default=["control", "pseudo"],
    )
    torch.set_num_threads(4)
    run(parser.parse_args())
