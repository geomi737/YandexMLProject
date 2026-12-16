"""Fit the team's DenseNet-121-112 architecture from scratch with a fixed budget."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import transforms as T

from flower_rethink.train import DATA, frames
from sampling_factory.multitask_support import (
    BATCH_SIZE,
    PADDING,
    SAMPLING_POWER,
    STEPS_PER_EPOCH,
    Flowers,
)

from .dense.model import build
from .train import PSEUDO, verify

STEPS = STEPS_PER_EPOCH
SEED = 43
EPOCHS = 800
P = 4
B = BATCH_SIZE
SIZE = 112
INPUTS = {
    DATA
    / "train.csv": "879d9a44594646aab994a0b1b53936e5e64757180edc188b07c908aaede009bc",
    DATA
    / "train_attributes.csv": "333dbe51f9afc8bdbdd8802a0dd801501bc0b2d3a2e59d54279545a5f22ee3da",
    PSEUDO
    / "new_samples.csv": "26191dde3a88d8a51acbfe5bed1548e4505badea8007119812583971a071829c",
}


def validate():
    tr, va, te = frames(0)
    for path, digest in INPUTS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"CSV has changed: {path}")
    ps = pd.read_csv(PSEUDO / "restored_boxes.csv")
    verify(tr, va, ps, json.loads((PSEUDO / "generation.json").read_text()))
    pd.testing.assert_frame_equal(
        ps[["Id", "Target", "fold"]], pd.read_csv(PSEUDO / "new_samples.csv")
    )
    return tr, ps, va, te


def sample(frame, batch, seed, epochs):
    y = torch.tensor(frame.Target.to_numpy())
    weight = torch.bincount(y)[y].double().pow(-SAMPLING_POWER)
    g = torch.Generator().manual_seed(seed)
    return torch.stack(
        [
            torch.multinomial(weight, batch * STEPS, True, generator=g)
            for _ in range(epochs)
        ]
    ).view(epochs, STEPS, batch)


def prepare(tr, ps):
    for row in ps.itertuples():
        path = PSEUDO / "new_images" / (row.Id + ".jpg")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.jpeg_sha256:
            raise ValueError(f"Changed pseudo example {row.Id}")
    aug = T.Compose(
        [
            T.RandomHorizontalFlip(),
            T.RandomAffine(
                12,
                translate=(0.07, 0.07),
                scale=(0.87, 1.12),
                interpolation=T.InterpolationMode.BILINEAR,
                fill=PADDING,
            ),
            T.ColorJitter(0.19, 0.17, 0.21, 0.015),
        ]
    )
    main = Flowers(tr, DATA / "train", aug, image_size=SIZE)
    pseudo = Flowers(ps, PSEUDO / "new_images", aug, image_size=SIZE)
    return main, pseudo


def batch_data(images, pseudo, ix, jx, mix, rng):
    data = torch.stack(
        [images[int(i)][0] for i in ix] + [pseudo[int(j)][0] for j in jx]
    )
    perm = torch.arange(B)
    lam = 1.0
    if mix:
        perm = torch.from_numpy(rng.permutation(B))
        x = data[:B]
        if rng.random() < 0.5:
            lam = rng.beta(0.4, 0.4)
            x.copy_(torch.lerp(x[perm], x, float(lam)))
        else:
            radius = int(np.sqrt(rng.random()) * SIZE) // 2
            center = rng.integers(0, SIZE, size=2)
            y0, x0 = np.maximum(0, center - radius)
            y1, x1 = np.minimum(SIZE, center + radius)
            x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
            lam = 1.0 - ((x1 - x0) * (y1 - y0)) / (SIZE * SIZE)
    labels = torch.tensor(
        [images.targets[int(i)] for i in ix] + [pseudo.targets[int(j)] for j in jx]
    )
    return data, labels, perm, float(lam)


def mixed_targets(y, types, perm, lam):
    main = F.one_hot(y[:B], 30).float()
    aux = F.one_hot(types, 6).float()
    return torch.lerp(main[perm], main, lam), torch.lerp(aux[perm], aux, lam)


def run(args):
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    tr, ps, _, _ = validate()
    cfg = {
        "architecture": "densenet121-112",
        "seed": SEED,
        "fold": 0,
        "epochs": EPOCHS,
        "smoke": args.smoke,
        "pseudo": len(ps),
        "real": len(tr),
        "input_hashes": list(INPUTS.values()),
    }
    if args.smoke:
        tr, ps = tr.head(128), ps.head(64)
    n = 2 if args.smoke else EPOCHS
    types = torch.tensor(pd.factorize(tr.object_type, sort=True)[0])
    if types.max().item() >= 6:
        raise ValueError("Unexpected object type")
    real = sample(tr, B, SEED, n)
    extra = sample(ps, P, SEED + 1, n)
    cfg["schedule"] = hashlib.sha256(
        real.numpy().tobytes() + extra.numpy().tobytes()
    ).hexdigest()
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    print("Data", len(tr), len(ps), flush=True)
    ds, pseudo = prepare(tr, ps)
    model = build(seed=SEED).to("cuda", memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.2, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.001,
        total_steps=EPOCHS * STEPS,
        pct_start=0.1,
        cycle_momentum=False,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=10.0,
    )
    first = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if ckpt["config"] != cfg:
            raise ValueError("Incompatible checkpoint")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        first = ckpt["epoch"]
        if first >= n or scheduler.last_epoch != first * STEPS:
            raise ValueError("Checkpoint is final or inconsistent")
        del ckpt
    x = torch.empty(
        B + P, 3, SIZE, SIZE, device="cuda", memory_format=torch.channels_last
    )
    main = torch.empty(B, 30, device="cuda")
    aux = torch.empty(B, 6, device="cuda")
    other = torch.empty(P, dtype=torch.long, device="cuda")

    def backward():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            scores, attributes = model(x[:B], return_aux=True)
            loss = F.cross_entropy(scores, main, label_smoothing=0.1)
            loss = loss + 0.1 * F.cross_entropy(attributes["object_type"], aux)
            loss = loss + 0.2 * F.cross_entropy(
                model(x[B:]), other, label_smoothing=0.1
            )
        loss.backward()
        return loss

    start = time.monotonic()
    for epoch in range(first, n):
        torch.random.default_generator.manual_seed(SEED + epoch * 1009)
        rng = np.random.default_rng(SEED + epoch * 1009)
        costs = []
        for i in range(STEPS):
            ix = real[epoch, i]
            batch, labels, perm, lam = batch_data(
                ds, pseudo, ix, extra[epoch, i], epoch < EPOCHS - 60, rng
            )
            targets, attrs = mixed_targets(labels, types[ix], perm, lam)
            x.copy_(batch, non_blocking=True)
            main.copy_(targets, non_blocking=True)
            aux.copy_(attrs, non_blocking=True)
            other.copy_(labels[B:], non_blocking=True)
            if not args.eager and epoch == first and i == 5:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    recorded = backward()
            if args.eager or (epoch == first and i < 5):
                loss = backward()
            else:
                graph.replay()
                loss = recorded
            opt.step()
            scheduler.step()
            costs.append(loss.detach().clone())
        cost = torch.stack(costs).mean().item()
        if not np.isfinite(cost):
            raise ValueError(f"Divergence at epoch {epoch + 1}")
        elapsed = time.monotonic() - start
        mb = round(torch.cuda.max_memory_allocated() / 1e6)
        with (args.out / "history.jsonl").open("a", encoding="utf-8") as file:
            file.write(
                json.dumps(
                    {
                        "epoch": epoch + 1,
                        "train_loss": cost,
                        "lr": scheduler.get_last_lr()[0],
                        "seconds": elapsed,
                        "peak_mb": mb,
                    }
                )
                + "\n"
            )
        if (epoch + 1) % 10 == 0 or epoch == first or args.smoke:
            print(
                epoch + 1,
                round(cost, 4),
                round(elapsed, 1),
                "seconds",
                mb,
                "MB",
                flush=True,
            )
        if (epoch + 1) % 50 == 0 or epoch + 1 == n or args.smoke:
            torch.save(
                {
                    "config": cfg,
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                args.out / f"epoch_{epoch + 1}.pt",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)


if __name__ == "__main__":
    main()
