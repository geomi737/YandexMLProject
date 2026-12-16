"""Learn to match two views of a bouquet window before supervised training."""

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
from PIL import Image
from torch import nn

from ..prepare import windows
from ..train import (
    DATA,
    SEED,
    PatchNet,
    fit,
    form_map,
    frames,
    pixels,
    plan,
    predict,
    whitening,
)
from .metric import Metric


def sources(tr, va):
    rows = pd.read_csv(DATA / "train_crop_bouquets.csv").merge(
        tr[["Id", "fold", "image_path"]], on="Id", validate="1:1"
    )
    expected = tr.set_index("Id").loc[rows.Id]
    np.testing.assert_array_equal(rows.bouquet_id, expected.bouquet_id)
    if len(rows) != len(tr) or any(
        set(rows[k]) & set(va[k]) for k in ("Id", "image_path", "bouquet_id")
    ):
        raise ValueError("Invalid bouquet split")
    return rows


def fragments(rows, path, smoke):
    """Work directly from the training photos, without JPEG caches or class targets."""
    rng = np.random.default_rng(832)
    records, chunks = [], []
    seen = set()
    buf = np.empty((512, 96, 96, 3), dtype=np.uint8)
    used = 0
    for group, (bouquet, part) in enumerate(rows.groupby("bouquet_id")):
        if smoke and group == 20:
            break
        if part.image_path.nunique() != 1 or part.fold.nunique() != 1:
            raise ValueError("Mixed source or fold")
        row = part.iloc[0]
        boxes = part[["x_min", "y_min", "x_max", "y_max"]].to_numpy()
        with Image.open(DATA / row.image_path) as source:
            for j, bounds in windows(*source.size, boxes, rng):
                view = (
                    source.crop(bounds)
                    .convert("RGB")
                    .resize((96, 96), Image.Resampling.BILINEAR)
                )
                digest = hashlib.sha256(view.tobytes()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                buf[used] = view
                used += 1
                records.append(
                    (group, bouquet, row.fold, row.image_path, j, *bounds, digest)
                )
                if used == len(buf):
                    chunks.append(torch.from_numpy(buf).cuda())
                    used = 0
    if used:
        chunks.append(torch.from_numpy(buf[:used]).cuda())
    table = pd.DataFrame(
        records,
        columns=[
            "group",
            "bouquet_id",
            "fold",
            "image_path",
            "window",
            "left",
            "top",
            "right",
            "bottom",
            "sha256_rgb96",
        ],
    )
    if len(table) < 64 or not table.bouquet_id.isin(rows.bouquet_id).all():
        raise ValueError("Insufficient or invalid sources")
    table.to_csv(path, mode="x", index=False)
    print(
        "Pretraining windows", len(table), "bouquets", table.group.nunique(), flush=True
    )
    return torch.cat(chunks), torch.tensor(table.group.to_numpy(), device="cuda")


def augment(rgb, r):
    x = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1
    a = r[:, 0] * math.pi
    side = 0.79 + 0.19 * r[:, 1]
    xscale = torch.where(r[:, 2] > 0, side, -side)
    affine = torch.stack(
        (
            a.cos() * xscale,
            -a.sin() * side,
            r[:, 3] * 0.20,
            a.sin() * xscale,
            a.cos() * side,
            r[:, 4] * 0.20,
        ),
        dim=1,
    )
    grid = F.affine_grid(
        affine.view(-1, 2, 3), (len(rgb), 3, 64, 64), align_corners=False
    )
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    color = r[:, 5:, None, None]
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * (1 + color[:, :1] * 0.65) * (color[:, 1:2] > -0.65)
    x = x * (1 + color[:, 2:5] * 0.32) + 0.25 * color[:, 5:6]
    blurred = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    x = x + (x - blurred) * (0.8 * color[:, 6:7] - 0.15)
    return x.clamp(-1, 1).contiguous(memory_format=torch.channels_last)


def similarities(z, group):
    """Symmetric NT-Xent. The companion view is the sole same-source candidate."""
    n = len(group)
    z = F.normalize(z.float(), dim=1)
    g = group.repeat(2)
    idx = torch.arange(2 * n, device=z.device)
    label = (idx + n) % (2 * n)
    mask = g[:, None] == g[None, :]
    mask[idx, label] = False
    return ((z @ z.T) / 0.2).masked_fill(mask, -1e4), label


def pretrain(model, bank, groups, steps, seed):
    proj = nn.Sequential(
        nn.Linear(256, 512, bias=False),
        nn.BatchNorm1d(512),
        nn.GELU(),
        nn.Linear(512, 128, bias=False),
    ).cuda()
    opt = torch.optim.AdamW(
        [*model.body.parameters(), *proj.parameters()],
        lr=0.002,
        weight_decay=0.025,
        fused=True,
    )
    generator = torch.Generator(device="cuda").manual_seed(seed + 87)
    ids = torch.randint(len(bank), (steps, 64), generator=generator, device="cuda")
    noise = 2 * torch.rand(steps, 128, 12, generator=generator, device="cuda") - 1
    start = time.monotonic()
    stats = []
    for i, pick in enumerate(ids):
        pct = (i + 1) / steps
        scale = min(1.0, 0.1 + 10 * pct) * (
            0.05 + 0.95 * math.cos(pct * math.pi / 2) ** 2
        )
        opt.param_groups[0]["lr"] = scale * 0.002
        x = augment(bank[pick.repeat(2)], noise[i])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            h = model.body(F.conv2d(x, model.filters, stride=2))
            z = proj(h.float().mean((2, 3)))
        scores, label = similarities(z, groups[pick])
        loss = F.cross_entropy(scores, label)
        loss.backward()
        opt.step()
        if i == 0 or (i + 1) % 256 == 0 or i + 1 == steps:
            if not torch.isfinite(loss):
                raise ValueError("Pretraining diverged")
            hit = (scores.argmax(1) == label).float().mean().item()
            print(
                "SSL",
                i + 1,
                "loss",
                round(loss.item(), 3),
                "matched",
                round(hit, 3),
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            stats.append((i + 1, loss.item(), hit))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0, choices=range(3))
    parser.add_argument("--steps", type=int, default=1536)
    parser.add_argument("--presteps", type=int, default=1536)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument(
        "--method", choices=("ssl", "supcon", "relations", "flat"), default="ssl"
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.encoder:
        parser.error("Smoke uses a fresh encoder")
    if args.smoke:
        args.steps = args.presteps = 3
    if min(args.steps, args.presteps) < 1:
        parser.error("Expected positive step counts")
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    tr, va, te = frames(args.fold)
    rows = sources(tr, va)
    args.out.mkdir(parents=True, exist_ok=False)
    bank = pixels(tr.Id, "train")
    sub, parent, keys = form_map(tr)
    net = PatchNet(whitening(bank[0]), parent).to(
        "cuda", memory_format=torch.channels_last
    )
    initial = net.species.weight.detach().clone()
    draws = plan(tr, args.steps, SEED)
    sig = hashlib.sha256(b"".join(v.numpy().tobytes() for v in draws)).hexdigest()
    source_sig = hashlib.sha256(rows.to_csv(index=False).encode()).hexdigest()
    provenance = {
        "presteps": args.presteps,
        "sources": source_sig,
        "seed": SEED,
        "fold": args.fold,
        "smoke": args.smoke,
    }
    checkpoint = None
    mode = args.method
    if args.encoder:
        if mode == "flat":
            parser.error("Use --method ssl for a pretrained plain classifier")
        if mode != "ssl":
            mode = "ssl_" + mode
        saved = torch.load(args.encoder, map_location="cpu", weights_only=True)
        if saved["provenance"] != provenance:
            raise ValueError("Different training sources or encoder settings")
        torch.testing.assert_close(saved["filters"], net.filters.cpu(), rtol=0, atol=0)
        net.body.load_state_dict(saved["body"])
        checkpoint = args.encoder
    elif mode == "ssl":
        fresh, groups = fragments(rows, args.out / "windows.csv", args.smoke)
        stats = pretrain(net, fresh, groups, args.presteps, SEED)
        del fresh, groups
        pd.DataFrame(stats, columns=["step", "loss", "pair_retrieval"]).to_csv(
            args.out / "learning.csv", index=False, mode="x"
        )
        checkpoint = args.out / "encoder.pt"
        torch.save(
            {
                "provenance": provenance,
                "body": net.body.state_dict(),
                "filters": net.filters,
            },
            checkpoint,
        )
    torch.testing.assert_close(initial, net.species.weight, rtol=0, atol=0)
    if checkpoint is None:
        provenance["presteps"] = 0
    metric = (
        Metric(args.method, tr, draws[2], args.fold)
        if args.method in ("supcon", "relations")
        else None
    )
    manifest = dict(
        **provenance,
        steps=args.steps,
        forms=keys,
        sampling=sig,
        params=sum(p.numel() for p in net.parameters()),
        encoder_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if checkpoint
        else None,
        metric_steps=sum(metric.active) if metric else 0,
        teachers=metric.hashes if metric else {},
    )
    (args.out / "config.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = fit(
        net, tr, bank, tuple(x.cuda() for x in draws), sub, mode, metric=metric
    )
    if args.smoke:
        va, te = va.head(8), te.head(5)
    query = tuple(
        torch.cat([a, b])
        for a, b in zip(
            pixels(va.Id, "train"), pixels(te.Id, "kaggle_test"), strict=True
        )
    )
    z = predict(result, query, False)
    if not np.isfinite(z).all() or z.shape != (len(va) + len(te), 6, 30):
        raise ValueError("Prediction failure")
    torch.save(
        {"model": result.state_dict(), "mode": mode, **manifest},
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
        "Saved",
        args.out,
        z.shape,
        "peak MB",
        round(torch.cuda.max_memory_allocated() / 1e6),
    )


if __name__ == "__main__":
    main()
