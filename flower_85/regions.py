"""Fit ResNet-18 with spatial CutMix supervision, from the original labels only."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn

from flower_rethink.train import DATA, frames
from sampling_factory.multitask_support import PADDING, make_model_pool_after_each_layer

from .dntrain import EPOCHS, SIZE, STEPS, B, sample

SEED = 81


class RegionNet(nn.Module):
    def __init__(self, seed=SEED):
        super().__init__()
        self.encoder = make_model_pool_after_each_layer(30, seed, dropout=0.0)
        self.patch = nn.Conv2d(256, 30, 1)

    def forward(self, x, *, regions=False):
        e = self.encoder
        x = e.relu(e.bn1(e.conv1(x)))
        h = e.layer3(e.layer2(e.layer1(x)))
        z = e.fc(e.avgpool(e.layer4(h)).flatten(1)).float()
        if regions:
            return z, self.patch(h).float()
        return z


def load_images(frame):
    # Alpha distinguishes padded pixels from dark leaves and petals.
    rgb = np.empty((len(frame), SIZE, SIZE, 4), dtype=np.uint8)
    for i, key in enumerate(frame.Id):
        with Image.open(DATA / "train" / (key + ".jpg")) as source:
            im = ImageOps.exif_transpose(source).convert("RGB").convert("RGBA")
            rgb[i] = ImageOps.pad(
                im, (SIZE, SIZE), Image.Resampling.BILINEAR, color=(*PADDING, 0)
            )
    return torch.from_numpy(rgb).permute(0, 3, 1, 2)


def plan(tr, n):
    rng = np.random.default_rng(SEED)
    ids = sample(tr, B, SEED, n).flatten(0, 1)
    length = len(ids)
    params = rng.uniform(-1, 1, (length, B, 12)).astype("float32")
    lam = rng.beta(0.4, 0.4, length)
    cut = rng.random(length) < 0.5
    r = np.sqrt(rng.random((length, 1))) / 2
    c = rng.random((length, 2))
    mixes = np.column_stack((lam, cut, c - r, c + r)).astype("float32")
    mixes[(EPOCHS - 60) * STEPS :, :2] = [1, 0]
    return ids, torch.from_numpy(params), torch.from_numpy(mixes)


def transform(batch, p, pad):
    angle = p[:, 0] * math.radians(16)
    factor = 1 + 0.14 * p[:, 1]
    sign = torch.where(p[:, 2] > 0, 1.0, -1.0)
    a, b = factor * angle.cos(), factor * angle.sin()
    mat = torch.stack((a * sign, -b, 0.14 * p[:, 3], b * sign, a, 0.14 * p[:, 4]), 1)
    grid = F.affine_grid(mat.reshape(-1, 2, 3), batch.shape, align_corners=False)
    x = F.grid_sample(batch.float() / 255 - pad, grid, align_corners=False) + pad
    rgb = x[:, :3] * 2 - 1
    jitter = p[:, 5:, None, None]
    grey = rgb.mean(1, keepdim=True)
    rgb = rgb + (rgb - grey) * 0.21 * jitter[:, 0:1]
    rgb = (
        rgb * (1 + 0.17 * jitter[:, 1:2] + 0.08 * jitter[:, 2:5])
        + 0.19 * jitter[:, 5:6]
    )
    # Only a minority of inputs are softened or sharpened.
    amount = jitter[:, 6:] * (jitter[:, 6:].abs() > 0.72) * 0.45
    rgb = rgb + amount * (rgb - F.avg_pool2d(rgb, 3, 1, 1, count_include_pad=False))
    return rgb.clamp(-1, 1), x[:, 3:]


def splice(rgb, valid, labels, mix, pos):
    lam, cut, x0, y0, x1, y1 = mix.unbind()
    inside = ((pos >= x0) & (pos < x1))[None, :] & ((pos >= y0) & (pos < y1))[:, None]
    keep = torch.where(cut.bool(), (~inside).float(), lam)
    image = torch.lerp(rgb.roll(1, 0), rgb, keep)
    target = torch.lerp(labels.roll(1, 0), labels, keep.mean())
    # Region weights preserve the visible fraction. Padded cells contribute zero.
    a = F.avg_pool2d(valid * keep, 8)
    b = F.avg_pool2d(valid.roll(1, 0) * (1 - keep), 8)
    tile = a * labels[:, :, None, None] + b * labels.roll(1, 0)[:, :, None, None]
    return image.contiguous(memory_format=torch.channels_last), target, tile


def run(args):
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    tr, va, _ = frames(0)
    if (len(tr), tr.bouquet_id.nunique(), len(va), va.bouquet_id.nunique()) != (
        2287,
        892,
        1144,
        439,
    ):
        raise ValueError("Unexpected fold")
    n = 1 if args.smoke else EPOCHS
    if args.smoke:
        tr = tr.head(128)
    samples = plan(tr, n)
    images = load_images(tr)
    cfg = {
        "variant": args.variant,
        "seed": SEED,
        "fold": 0,
        "epochs": n,
        "rows": len(tr),
        "groups": tr.bouquet_id.nunique(),
        "smoke": args.smoke,
        "train_sha": hashlib.sha256(
            tr[["Id", "Target", "bouquet_id", "image_path"]]
            .to_csv(index=False)
            .encode()
        ).hexdigest(),
        "pixels_sha": hashlib.sha256(
            memoryview(images.permute(0, 2, 3, 1).numpy())
        ).hexdigest(),
        "schedule_sha": hashlib.sha256(
            b"".join(v.numpy().tobytes() for v in samples)
        ).hexdigest(),
    }
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    tr[["Id", "Target", "bouquet_id", "image_path", "fold"]].to_csv(
        args.out / "sources.csv", index=False, mode="x"
    )
    print(cfg, flush=True)
    model = RegionNet().to("cuda", memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.2, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.001,
        total_steps=EPOCHS * STEPS,
        pct_start=0.1,
        cycle_momentum=False,
        div_factor=10.0,
        final_div_factor=10.0,
    )
    first = 0
    if args.resume:
        src = torch.load(args.resume, map_location="cpu", weights_only=True)
        if src["config"] != cfg:
            raise ValueError("Wrong training configuration")
        model.load_state_dict(src["model"])
        opt.load_state_dict(src["opt"])
        scheduler.load_state_dict(src["sched"])
        first = src["epoch"]
        if first >= n or first * STEPS != scheduler.last_epoch:
            raise ValueError("Inconsistent or final checkpoint")
        del src
    images = images.cuda()
    draws = [s.cuda() for s in samples]
    static = [s[0].clone() for s in draws]
    pad = torch.tensor([*PADDING, 0], device="cuda").view(1, 4, 1, 1) / 255.0
    pos = (torch.arange(SIZE, device="cuda") + 0.5) / SIZE
    labels = F.one_hot(torch.tensor(tr.Target.to_numpy(), device="cuda"), 30).float()
    local = args.variant == "region"

    def backward():
        opt.zero_grad(set_to_none=True)
        ix, params, mix = static
        x, valid = transform(images[ix], params, pad)
        x, y, tile = splice(x, valid, labels[ix], mix, pos)
        with torch.autocast("cuda", torch.bfloat16):
            if local:
                z, patches = model(x, regions=True)
                region_loss = F.cross_entropy(
                    patches, tile, reduction="sum"
                ) / tile.sum().clamp_min(1.0)
            else:
                z, region_loss = model(x), 0.0
            loss = F.cross_entropy(z, y, label_smoothing=0.1) + 0.2 * region_loss
        loss.backward()
        return loss

    start = time.monotonic()
    for e in range(first, n):
        costs = []
        for i in range(STEPS):
            for dest, array in zip(static, draws, strict=True):
                dest.copy_(array[e * STEPS + i])
            if not args.eager and e == first and i == 5:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    recorded = backward()
            if args.eager or (e == first and i < 5):
                loss = backward()
            else:
                graph.replay()
                loss = recorded
            opt.step()
            scheduler.step()
            costs.append(loss.detach().clone())
        cost = torch.stack(costs).mean().item()
        if not math.isfinite(cost):
            raise ValueError("Training diverged")
        row = {
            "epoch": e + 1,
            "train_loss": cost,
            "lr": scheduler.get_last_lr()[0],
            "seconds": round(time.monotonic() - start, 2),
            "peak_mb": round(torch.cuda.max_memory_allocated() / 1e6),
        }
        with (args.out / "history.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        if e == first or (e + 1) % 25 == 0:
            print(row, flush=True)
        if (e + 1) % 200 == 0 or e + 1 == n:
            torch.save(
                {
                    "config": cfg,
                    "epoch": e + 1,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": scheduler.state_dict(),
                },
                args.out / f"epoch_{e + 1}.pt",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--variant", choices=("region", "global"), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)


if __name__ == "__main__":
    main()
