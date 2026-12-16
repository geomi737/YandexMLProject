"""Fold-safe training of a multi-scale CNN with one-shot feature aggregation."""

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

from flower_rethink.train import DATA, ROOT, frames

PSEUDO = ROOT / "r2_pseudo_restored/fold_0"
SIZE = 112
REAL = 28
AUX = 4


def conv(ci, co, k=3):
    return nn.Sequential(
        nn.Conv2d(ci, co, k, padding=k // 2, bias=False), nn.BatchNorm2d(co), nn.GELU()
    )


class Aggregate(nn.Module):
    """Keep local details from every layer until the channel projection."""

    def __init__(self, ci, mid, co, depth):
        super().__init__()
        self.layers = nn.ModuleList(
            conv(ci if i == 0 else mid, mid) for i in range(depth)
        )
        self.fuse = conv(ci + mid * depth, co, 1)

    def forward(self, x):
        h = [F.avg_pool2d(x, 2)]
        for layer in self.layers:
            h.append(layer(h[-1]))
        return self.fuse(torch.cat(h, 1))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 48), nn.MaxPool2d(2), conv(48, 64))
        self.early = Aggregate(64, 64, 128, 3)
        self.middle = Aggregate(128, 128, 256, 4)
        self.late = Aggregate(256, 224, 512, 4)
        self.head = nn.Linear(512 + 256 + 128, 30)
        self.project = nn.Conv2d(256, 32, 1, bias=False)
        self.texture = nn.Linear(32 * 32, 30, bias=False)
        nn.init.zeros_(self.texture.weight)

    def forward(self, x):
        a = self.early(self.stem(x))
        b = self.middle(a)
        c = self.late(b)
        pooled = torch.cat([h.mean((2, 3)) for h in (a, b, c)], 1)
        z = self.project(b).float().flatten(2)
        with torch.autocast(x.device.type, enabled=False):
            z = z - z.mean(2, keepdim=True)
            cov = (z @ z.transpose(1, 2)).flatten(1) / z.shape[2]
            descriptor = F.normalize(cov / (cov.abs() + 1e-4).sqrt(), dim=1)
        return self.head(pooled).float() + self.texture(8 * descriptor).float()


def verify(tr, va, ps, meta):
    source = tr.drop_duplicates("bouquet_id").set_index("bouquet_id")
    if (
        meta["val_fold"] != 0
        or len(ps) != meta["total_selected"]
        or not ps.Id.is_unique
        or not ps.Target.isin(range(30)).all()
        or not ps.Id.eq("p2_f0_" + ps.bouquet_id + "_" + ps.attempt.astype(str)).all()
        or not ps.bouquet_id.isin(source.index).all()
        or ps.bouquet_id.isin(va.bouquet_id).any()
        or ps.image_path.isin(va.image_path).any()
    ):
        raise ValueError("Pseudo crop outside training bouquets")
    for key, col in [("fold", "source_fold"), ("image_path", "image_path")]:
        np.testing.assert_array_equal(source.loc[ps.bouquet_id, key], ps[col])


def bank(frame, folder, pseudo=False):
    pixels = np.empty((len(frame), 128, 128, 3), np.uint8)
    ratio = np.empty((len(frame), 2), np.float32)
    for i, row in enumerate(frame.itertuples()):
        file = folder / (row.Id + ".jpg")
        if pseudo and hashlib.sha256(file.read_bytes()).hexdigest() != row.jpeg_sha256:
            raise ValueError(f"Changed pseudo example {row.Id}")
        with Image.open(file) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            ratio[i] = np.asarray(rgb.size) / max(rgb.size)
            pixels[i] = rgb.resize((128, 128), Image.Resampling.BILINEAR)
    return torch.from_numpy(pixels).cuda(), torch.from_numpy(ratio).cuda()


def view(rgb, ratio, r, size, zoom=1.0, exponent=0.65):
    a = 0.42 * r[:, 0]
    sign = torch.where(r[:, 1] < 0, -1.0, 1.0)
    extent = ratio.clamp_min(0.20).pow(-exponent - 0.35 * r[:, 2:3])
    sx, sy = (extent * (1 + 0.155 * r[:, 3:4]) / zoom).unbind(1)
    theta = torch.stack(
        (
            sign * sx * a.cos(),
            -sx * a.sin(),
            r[:, 4] * 0.13,
            sign * sy * a.sin(),
            sy * a.cos(),
            r[:, 5] * 0.13,
        ),
        1,
    )
    grid = F.affine_grid(
        theta.view(-1, 2, 3), (len(rgb), 3, size, size), align_corners=False
    )
    image = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1
    image = F.grid_sample(image, grid, align_corners=False)
    color = r[:, 6:, None, None]
    grey = image.mean(1, keepdim=True)
    x = image + (image - grey) * 0.3 * color[:, 0:1]
    x = x * (1 + 0.20 * color[:, 1:2] + 0.12 * color[:, 2:5]) + 0.16 * color[:, 5:6]
    return x.clamp(-1, 1).contiguous(memory_format=torch.channels_last)


def schedule(tr, ps, steps, seed):
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)

    def choose(frame, n):
        y = torch.tensor(frame.Target.to_numpy())
        w = torch.bincount(y)[y].double().pow(-0.65)
        return torch.multinomial(w, steps * n, True, generator=gen).view(steps, n)

    ids = torch.cat((choose(tr, REAL), len(tr) + choose(ps, AUX)), 1)
    r = torch.rand(steps, REAL + AUX, 12, generator=gen) * 2 - 1
    beta = rng.beta(0.4, 0.4, steps)
    mix = np.maximum(beta, 1 - beta)
    mask = rng.random(steps) < 0.5
    side = np.sqrt(rng.random(steps))
    center = rng.random((steps, 2))
    low, high = (center - side[:, None] * 0.5), (center + side[:, None] * 0.5)
    params = np.column_stack((mix, mask, low, high)).astype("float32")
    params[int(steps * 0.9) :, :2] = [1, 0]
    return ids, r, torch.from_numpy(params)


def mix_images(x, y, params, pos):
    mix, cut, x1, y1, x2, y2 = params.unbind()
    patch = ((pos >= x1) & (pos < x2))[:, None] & ((pos >= y1) & (pos < y2))[None, :]
    weight = torch.where(cut.bool(), (~patch).float(), mix)
    return torch.lerp(x.roll(1, 0), x, weight), torch.lerp(
        y.roll(1, 0), y, weight.mean()
    )


@torch.inference_mode()
def logits(net, images, smoke):
    result = []
    net.eval()
    for rgb, ratio in zip(images[0].split(32), images[1].split(32), strict=True):
        r = torch.zeros(len(rgb), 12, device="cuda")
        z = []
        for size, scale in [(112, 1), (112, 1.15), (96, 1), (128, 1)]:
            x = view(rgb, ratio, r, size, scale)
            with torch.autocast("cuda", torch.bfloat16):
                z.extend(net(torch.cat((x, x.flip(3)))).chunk(2))
            if smoke:
                break
        result.append(torch.stack(z, 1).cpu().numpy())
    return np.concatenate(result)


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    tr, va, te = frames(0)
    ps = pd.read_csv(PSEUDO / "restored_boxes.csv")
    verify(tr, va, ps, json.loads((PSEUDO / "generation.json").read_text()))
    if args.smoke:
        args.steps = 10
        tr, ps, va, te = tr.head(128), ps.head(64), va.head(6), te.head(5)
    args.out.mkdir(exist_ok=False, parents=True)
    data = tuple(
        torch.cat([a, b])
        for a, b in zip(
            bank(tr, DATA / "train"), bank(ps, PSEUDO / "new_images", True), strict=True
        )
    )
    raw = schedule(tr, ps, args.steps, args.seed)
    signature = hashlib.sha256(b"".join(v.numpy().tobytes() for v in raw)).hexdigest()
    draws = tuple(x.cuda() for x in raw)
    ys = F.one_hot(torch.tensor(np.r_[tr.Target, ps.Target], device="cuda"), 30).float()
    model = Net().to("cuda", memory_format=torch.channels_last).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0016, weight_decay=0.14, fused=True
    )
    cfg = {
        "seed": args.seed,
        "steps": args.steps,
        "smoke": args.smoke,
        "sampling": signature,
        "fold": 0,
        "params": sum(p.numel() for p in model.parameters()),
        "graph": not args.eager,
    }
    print(cfg, "data", len(tr), len(ps), flush=True)
    (args.out / "config.json").write_text(json.dumps(cfg))
    ps.to_csv(args.out / "sources.csv", index=False, mode="x")
    static = tuple(a[0].clone() for a in draws)
    pos = (torch.arange(SIZE, device="cuda") + 0.5) / SIZE

    def forward_backward():
        ids, r, params = static
        x = view(data[0][ids], data[1][ids], r, SIZE)
        y = ys[ids]
        a, b = mix_images(x[:REAL], y[:REAL], params, pos)
        inp = torch.cat([a, x[REAL:]]).contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            z = model(inp)
            loss = F.cross_entropy(
                z[:REAL], b, label_smoothing=0.085
            ) + 0.20 * F.cross_entropy(z[REAL:], y[REAL:], label_smoothing=0.08)
        loss.backward()
        return loss

    start = time.monotonic()
    history = []
    for step in range(args.steps):
        progress = (step + 1) / args.steps
        factor = (
            (0.1 + 9 * progress)
            if progress < 0.1
            else 0.01 + 0.99 * math.cos((progress - 0.1) * math.pi / 1.8) ** 2
        )
        opt.param_groups[0]["lr"] = 0.0016 * factor
        for v, d in zip(static, draws, strict=True):
            v.copy_(d[step])
        if step == 5 and not args.eager:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                recorded_loss = forward_backward()
        if step < 5 or args.eager:
            loss = forward_backward()
        else:
            graph.replay()
            loss = recorded_loss
        opt.step()
        with torch.no_grad():
            rate = max(0.012, 1 / (step + 1))
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), rate)
            torch._foreach_lerp_(
                [x for x in ema.buffers() if x.is_floating_point()],
                [x for x in model.buffers() if x.is_floating_point()],
                rate,
            )
        if (step + 1) % 256 == 0 or step + 1 == args.steps or step == 9:
            if not torch.isfinite(loss):
                raise ValueError("Training diverged")
            elapsed = time.monotonic() - start
            history.append((step + 1, loss.item(), elapsed))
            print(
                step + 1,
                "loss",
                round(loss.item(), 3),
                "seconds",
                round(elapsed, 1),
                "peak MB",
                round(torch.cuda.max_memory_allocated() / 1e6),
                flush=True,
            )
        if (step + 1) % 4096 == 0 or step + 1 == args.steps:
            torch.save(
                {"model": ema.state_dict(), "step": step + 1, **cfg},
                args.out / f"ema_{step + 1}.pt",
            )
    pd.DataFrame(history, columns=["step", "loss", "seconds"]).to_csv(
        args.out / "history.csv", index=False, mode="x"
    )
    images = tuple(
        torch.cat((a, b))
        for a, b in zip(
            bank(va, DATA / "train"), bank(te, DATA / "kaggle_test"), strict=True
        )
    )
    z = logits(ema, images, args.smoke)
    if not np.isfinite(z).all():
        raise ValueError("Invalid prediction")
    np.savez_compressed(
        args.out / "scores.npz",
        z=z,
        ids=np.r_[va.Id, te.Id].astype(str),
        train_ids=tr.Id.to_numpy(str),
    )
    print("Saved", z.shape, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--steps", type=int, default=12288)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Expected positive step count")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)


if __name__ == "__main__":
    main()
