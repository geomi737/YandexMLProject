"""Train a group classifier and fuse it with a fold-matched Compact species head."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fusion import DEVICE, mapping, network, read, seed
from torch import nn
from torch.nn import functional as F


def transform(x):
    n = len(x)
    rand = lambda width: torch.rand(n, width, device=x.device) * 2 - 1
    angle = rand(1) * 0.25
    scale = 1 + rand(1) * 0.14
    c, s = angle.cos() * scale, angle.sin() * scale
    flip = rand(1).sign()
    affine = torch.cat(
        [c * flip, -s, rand(1) * 0.12, s * flip, c, rand(1) * 0.12], 1
    ).view(n, 2, 3)
    grid = F.affine_grid(affine, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    return (
        x * (1 + rand(1)[:, :, None, None] * 0.19) + rand(1)[:, :, None, None] * 0.14
    ).clamp(-1, 1)


def train_a(images, labels, group, steps):
    # A learns both coarse morphology and distinctions between individual species.
    model = network("compact", len(group.unique()) + 30).to(
        DEVICE, memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(model.parameters(), weight_decay=0.015)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, total_steps=steps)
    weights = labels.bincount().float().pow(-0.75)[labels]
    indices = torch.multinomial(weights, steps * 32, replacement=True).view(steps, 32)
    ema = torch.optim.swa_utils.AveragedModel(
        model,
        multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.99),
        use_buffers=True,
    )
    for step, idx in enumerate(indices, 1):
        x = transform(images[idx].float() / 127.5 - 1).contiguous(
            memory_format=torch.channels_last
        )
        y = labels[idx]
        out = model(x)
        loss = F.cross_entropy(out[:, 30:], group[y], label_smoothing=0.03)
        loss = loss + F.cross_entropy(out[:, :30], y, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        lr.step()
        ema.update_parameters(model)
        if step % 200 == 0 or step == steps:
            print(step, round(loss.item(), 4), flush=True)
    return ema.module.eval()


def group_correction(scores, prob, group):
    # Keep within-group odds, and avoid counting B's group evidence twice.
    own = scores.softmax(1) @ F.one_hot(group, prob.shape[1]).to(scores)
    return (prob.clamp_min(1e-8).log() - own.clamp_min(1e-8).log())[:, group]


@torch.inference_mode()
def infer(saved, images):
    group = torch.tensor(saved["group"], device=DEVICE)
    k = len(group.unique())
    a, b = network("compact", 30 + k), network("compact", 30)
    for model, key in [(a, "a"), (b, "b")]:
        model.load_state_dict(saved[key])
        model.to(DEVICE).eval()
    prior = saved["prior"].to(DEVICE)
    assignment = F.one_hot(group, k).float()
    # Group posterior under uniform species prior, correcting the training sampler.
    mass = prior.exp() @ assignment
    offset = (mass / assignment.sum(0)).log()
    result = []
    for batch in images.split(32):
        x = batch.to(DEVICE).float() / 127.5 - 1
        z = (a(x) + a(x.flip(3))) / 2
        scores = (b(x) + b(x.flip(3))) / 2 - prior
        direct = (z[:, 30:] - offset).softmax(1)
        species = (z[:, :30] - prior).softmax(1)
        prob = 0.5 * (direct + species @ assignment)
        correction = group_correction(scores, prob, group)
        result.append(
            {
                "baseline": scores.softmax(1),
                "group_only": (
                    scores + 0.25 * group_correction(scores, direct, group)
                ).softmax(1),
                "fusion": (scores + 0.25 * correction).softmax(1),
                "stronger": (scores + 0.5 * correction).softmax(1),
                "auxiliary": species,
                "ensemble": 0.5 * (scores.softmax(1) + species),
            }
        )
    return {key: torch.cat([r[key] for r in result]).cpu().numpy() for key in result[0]}


def load_images(folder, ids):
    return torch.stack(
        [
            torch.from_numpy(np.array(read(folder / (i + ".jpg")))).permute(2, 0, 1)
            for i in ids
        ]
    )


def run(args):
    root, out = args.data, args.out
    groups = mapping(json.loads(args.groups.read_text(encoding="utf-8-sig")))
    tr = pd.read_csv(root / "train.csv").merge(
        pd.read_csv(root / "train_crop_bouquets.csv")[["Id", "bouquet_id"]],
        how="left",
        validate="1:1",
    )
    if (
        tr.isna().any().any()
        or set(tr.fold) != {0, 1, 2}
        or tr.groupby("bouquet_id").fold.nunique().max() != 1
    ):
        raise ValueError("Invalid bouquet split")
    out.mkdir(exist_ok=True, parents=True)
    images = load_images(root / "train", tr.Id)
    results = []
    for f in args.folds:
        seed(42)
        fit = tr[tr.fold != f]
        val = tr[tr.fold == f].copy()
        path = out / f"pair_{f}.pt"
        name = (
            "" if f == 0 else "fixed_"
        ) + f"color_bouquet_compact_rgb_112_fold{f}_300ep.pt"
        if not path.exists():
            b = torch.load(root / name, map_location="cpu", weights_only=True)
            labels = torch.tensor(
                fit.Target.to_numpy(), device=DEVICE, dtype=torch.long
            )
            print("Training fold", f, flush=True)
            a = train_a(
                images[fit.index.to_numpy()].to(DEVICE),
                labels,
                torch.tensor(groups, device=DEVICE),
                args.steps,
            )
            tmp = path.with_suffix(".tmp")
            torch.save(
                {
                    "a": a.cpu().state_dict(),
                    "b": b,
                    "group": groups.tolist(),
                    "fold": f,
                    "steps": args.steps,
                    "ids": fit.Id.tolist(),
                    "source": name,
                    "prior": 0.25 * labels.bincount().float().cpu().log(),
                },
                tmp,
            )
            tmp.replace(path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            saved["ids"] != fit.Id.tolist()
            or saved["group"] != groups.tolist()
            or saved["steps"] != args.steps
            or saved["fold"] != f
        ):
            raise ValueError("Incompatible checkpoint")
        pred = infer(saved, images[val.index.to_numpy()])
        np.savez_compressed(
            out / f"prob_{f}.npz", ids=val.Id.to_numpy(dtype=str), **pred
        )
        for key, p in pred.items():
            val[key] = p.argmax(1)
        val.to_csv(out / f"fold_{f}.csv", index=False)
        results.append(val)
        print(
            f,
            (val[list(pred)].eq(val.Target, axis=0)).groupby(val.Target).mean().mean(),
            flush=True,
        )
    all_rows = pd.concat(results).merge(
        pd.read_csv(root / "train_attributes.csv")[["Id", "dataset_tag"]],
        validate="1:1",
    )
    report = {}
    for name, rows in [
        ("all", all_rows),
        ("standard", all_rows[all_rows.dataset_tag == "standard"]),
    ]:
        report[name] = (
            rows[list(pred)].eq(rows.Target, axis=0).groupby(rows.Target).mean().mean()
        )
    table = pd.DataFrame(report)
    table.to_csv(out / "scores.csv")
    print(table)


def submission(args):
    folder = args.data / "kaggle_test"
    sample = pd.read_csv(folder / "sample_submission.csv")
    if len(sample) != 676 or not sample.Id.is_unique:
        raise ValueError("Unexpected submission template")
    images = load_images(folder, sample.Id)
    scores = []
    for f in args.folds:
        saved = torch.load(
            args.out / f"pair_{f}.pt", map_location="cpu", weights_only=True
        )
        if saved["fold"] != f:
            raise ValueError("Checkpoint fold mismatch")
        scores.append(infer(saved, images)[args.method])
    mean = np.mean(scores, axis=0)
    if not np.isfinite(mean).all() or not np.allclose(mean.sum(1), 1):
        raise ValueError("Invalid probabilities")
    sample["Target"] = mean.argmax(1)
    sample[["Id", "Target"]].to_csv(args.predict, index=False, mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--groups", type=Path, default=Path(__file__).with_name("groups_visual.json")
    )
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument(
        "--folds", type=int, nargs="+", choices=range(3), default=[0, 1, 2]
    )
    torch.set_num_threads(4)
    parser.add_argument(
        "--predict", type=Path, help="Local output CSV using saved pairs"
    )
    parser.add_argument(
        "--method",
        choices=[
            "fusion",
            "group_only",
            "stronger",
            "ensemble",
            "baseline",
            "auxiliary",
        ],
        default="fusion",
    )
    args = parser.parse_args()
    if args.predict:
        submission(args)
    else:
        run(args)
