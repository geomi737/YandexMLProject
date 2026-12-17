"""Paired Wide pilot. Run from the project root with -m sampling_factory.flower_localization."""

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

from .flower_localization_audit import ROOT, metadata
from .flower_localization_metrics import paired, summarize
from .flower_sweep import PADDING, D, save
from .sweep_models import build

SIZE = 96
BATCH = 32
LR = 0.0015
PRIOR = 0.15
SEED = 137
STEPS = 1536
NAMES = ("global_gap", "local_spatial_box")


class Head(nn.Module):
    """Both variants take only RGB. The box is used separately in the training loss."""

    def __init__(self, base, local):
        super().__init__()
        self.encoder = base.features[:-2]
        self.fc = base.fc
        self.attention = None
        if local:
            self.attention = nn.Conv2d(self.fc.in_features, 1, 1, bias=False)
            nn.init.zeros_(self.attention.weight)

    def forward(self, rgb):
        f = self.encoder(rgb)
        gap = f.float().mean((2, 3))
        weights = None
        if self.attention is not None:
            scores = self.attention(f).float()
            weights = scores.flatten(2).softmax(-1).view_as(scores)
            # GAP + half the difference between learned and uniform pooling.
            offset = weights - 1.0 / (f.shape[-1] * f.shape[-2])
            gap = gap + 0.5 * (offset * f).sum((2, 3))
        return self.fc(gap), weights


def box_mass(weights, prior):
    """Fraction of attention on the original rectangle, allowing any distribution inside."""
    cover = F.adaptive_avg_pool2d(prior, weights.shape[-2:])
    return (weights * cover).sum((1, 2, 3)), cover.mean((1, 2, 3))


def ordinary(ids, folder):
    pixels = []
    for ident in ids:
        with Image.open(D / folder / f"{ident}.jpg") as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
            pixels.append(
                np.asarray(
                    ImageOps.pad(
                        rgb, (SIZE, SIZE), Image.Resampling.BILINEAR, color=PADDING
                    )
                )
            )
    return np.stack(pixels)


def expanded(row, source, rng):
    w, h = row.x_max - row.x_min, row.y_max - row.y_min
    dl, dt, dr, db = np.rint(rng.uniform(0.06, 0.43, 4) * [w, h, w, h]).astype(int)
    left, top = max(0, row.x_min - dl), max(0, row.y_min - dt)
    right, bottom = (
        min(source.width, row.x_max + dr),
        min(source.height, row.y_max + db),
    )
    rgb = source.crop((left, top, right, bottom))
    mask = np.zeros((rgb.height, rgb.width), dtype=np.uint8)
    mask[row.y_min - top : row.y_max - top, row.x_min - left : row.x_max - left] = 255
    tile = ImageOps.pad(rgb, (SIZE, SIZE), Image.Resampling.BILINEAR, color=PADDING)
    box = ImageOps.pad(
        Image.fromarray(mask), (SIZE, SIZE), Image.Resampling.BILINEAR, color=0
    )
    return np.dstack((np.asarray(tile), np.asarray(box))), (left, top, right, bottom)


def train_bank(train, valid, out):
    for key in ["Id", "bouquet_id", "image_path"]:
        if set(train[key]) & set(valid[key]):
            raise ValueError(f"{key} train/validation leak")
    rng = np.random.default_rng(SEED)
    pixels = np.zeros((2 * len(train), SIZE, SIZE, 4), dtype=np.uint8)
    pixels[: len(train), :, :, :3] = ordinary(train.Id, "train")
    bounds = np.zeros((len(train), 4), dtype=int)
    for path, rows in train.groupby("image_path"):
        with Image.open(D / path) as raw:
            source = ImageOps.exif_transpose(raw).convert("RGB")
        for r in rows.itertuples():
            if source.size != (r.width, r.height):
                raise ValueError(path)
            pixels[len(train) + r.Index], bounds[r.Index] = expanded(r, source, rng)
    if not pixels[len(train) :, :, :, 3].any(axis=(1, 2)).all():
        raise ValueError("Empty transformed box")
    manifest = train.copy()
    manifest[["left", "top", "right", "bottom"]] = bounds
    manifest.to_csv(out / "train_original_and_expanded.csv", index=False)
    return torch.from_numpy(pixels).cuda().permute(0, 3, 1, 2)


def augment(batch):
    """One draw of geometry per RGB/rectangle pair. One RGB batch for both networks."""
    values = batch.float() / 255
    r = torch.rand(8, len(batch), device=values.device)
    angle = (r[0] - 0.5) * math.radians(42)
    scale = 0.84 + 0.35 * r[1]
    flip = torch.where(r[2] > 0.5, 1.0, -1.0)
    c, s = angle.cos() * scale, angle.sin() * scale
    theta = torch.stack(
        [c * flip, -s, (r[3] - 0.5) * 0.12, s * flip, c, (r[4] - 0.5) * 0.12], 1
    ).view(-1, 2, 3)
    grid = F.affine_grid(theta, values.shape, align_corners=False)
    view = F.grid_sample(values, grid, padding_mode="reflection", align_corners=False)
    rgb = view[:, :3] * 2 - 1
    grey = rgb.mean(1, keepdim=True)
    sat, gain, shift = r[5:, :, None, None, None]
    rgb = grey + (rgb - grey) * (0.8 + 0.4 * sat)
    rgb = rgb * (0.85 + 0.30 * gain) + (shift - 0.5) * 0.2
    return rgb.clamp(-1, 1).contiguous(memory_format=torch.channels_last), view[:, 3:]


def initialize(probe):
    base = build("wide", seed=SEED)
    pair = [Head(copy.deepcopy(base), False), Head(base, True)]
    digest = hashlib.sha256()
    for name, value in pair[0].state_dict().items():
        torch.testing.assert_close(value, pair[1].state_dict()[name], atol=0, rtol=0)
        digest.update(value.numpy().tobytes())
    for m in pair:
        m.to("cuda", memory_format=torch.channels_last).eval()
    with torch.no_grad():
        a, _ = pair[0](probe)
        b, _ = pair[1](probe)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    return pair, digest.hexdigest(), (a - b).abs().max().item()


def fit(train, valid, out, steps):
    bank = train_bank(train, valid, out)
    models, digest, init_diff = initialize(bank[:4, :3].float() / 127.5 - 1)
    labels = torch.tensor(train.Target.to_numpy(), device="cuda", dtype=torch.long)
    weight = torch.bincount(labels)[labels].float().pow(-0.75)
    # Index i+n identifies the expanded view of training Id i.
    torch.manual_seed(SEED)
    indices = torch.multinomial(weight.repeat(2), steps * BATCH, replacement=True).view(
        steps, BATCH
    )
    np.save(out / "shared_indices.npy", indices.cpu().numpy())
    optimizers = [
        torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.08, fused=True)
        for m in models
    ]
    schedules = [
        torch.optim.lr_scheduler.OneCycleLR(
            opt,
            LR,
            total_steps=steps,
            pct_start=0.1,
            cycle_momentum=False,
            div_factor=5,
            final_div_factor=10,
        )
        for opt in optimizers
    ]
    for m in models:
        m.train()
    t0 = time.perf_counter()
    log = []
    total = torch.zeros(5, device="cuda")
    for step, idx in enumerate(indices.unbind(), 1):
        rgb, box = augment(bank[idx])
        y = labels[idx % len(train)]
        context = (idx >= len(train)).float()
        for k, (model, opt, schedule) in enumerate(zip(models, optimizers, schedules)):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                logits, attn = model(rgb)
                ce = F.cross_entropy(logits, y, label_smoothing=0.06)
                loss = ce
                if attn is not None:
                    mass, area = box_mass(attn, box)
                    loss = ce + PRIOR * (
                        (1 - mass) * context
                    ).sum() / context.sum().clamp_min(1)
                    total[2] += mass.detach().sum()
                    total[3] += area.sum()
                    total[4] += context.sum()
            loss.backward()
            opt.step()
            schedule.step()
            total[k] += ce.detach()
        if step == 1 or step % 128 == 0 or step == steps:
            a, b, mass_sum, area_sum, n = total.tolist()
            elapsed = time.perf_counter() - t0
            if not np.isfinite([a, b, mass_sum]).all():
                raise FloatingPointError("Non-finite training statistics")
            log.append(
                {
                    "step": step,
                    "seconds": elapsed,
                    "ce_a": a / step,
                    "ce_b": b / step,
                    "expanded": n,
                    "attention_mass": mass_sum / max(n, 1),
                    "box_area": area_sum / max(n, 1),
                }
            )
            print(
                f"{out.name} {step}/{steps} {elapsed:.1f}s  CE {a / step:.3f}/{b / step:.3f}  mass/area {mass_sum / max(n, 1):.3f}/{area_sum / max(n, 1):.3f}",
                flush=True,
            )
    pd.DataFrame(log).to_csv(out / "train_stats.csv", index=False)
    norm = models[1].attention.weight.norm().item()
    if not norm > 0 or any(s.last_epoch != steps for s in schedules):
        raise RuntimeError("Attention or schedule did not update")
    for name, model in zip(NAMES, models):
        save(
            {
                "state": model.state_dict(),
                "steps": steps,
                "seed": SEED,
                "fold": int(valid.fold.iloc[0]),
                "name": name,
            },
            out / f"{name}.pt",
        )
    return {
        "shared_sha256": digest,
        "initial_max_diff": init_diff,
        "attention_norm": norm,
        "seconds_training": log[-1]["seconds"],
        "expanded_seen": int(n),
    }


@torch.inference_mode()
def predict(out, pixels, fold):
    """Reload final checkpoints; only padded ordinary crops are provided here."""
    predictions = []
    for k, name in enumerate(NAMES):
        state = torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True)
        if state["name"] != name or state["fold"] != fold:
            raise ValueError("Wrong checkpoint")
        m = Head(build("wide", SEED), bool(k))
        m.load_state_dict(state["state"])
        m.to("cuda", memory_format=torch.channels_last).eval()
        outputs = []
        for batch in torch.from_numpy(pixels).split(BATCH):
            x = batch.cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
            with torch.autocast("cuda", torch.bfloat16):
                logits, _ = m(x)
            outputs.append(logits.float().cpu())
        scores = torch.cat(outputs).numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError(name)
        predictions.append(scores)
    return predictions


def run(data, fold, out, smoke):
    train = data[data.fold != fold].reset_index(drop=True)
    valid = data[data.fold == fold].reset_index(drop=True)
    steps = STEPS
    if smoke:
        train = train[train.fold == 1].iloc[:96].reset_index(drop=True)
        valid = valid.iloc[:64].copy()
        steps = 8
    out.mkdir(parents=True, exist_ok=False)
    print(out, len(train), len(valid), "preparing RGB and source regions", flush=True)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    info = fit(train, valid, out, steps)
    test = pd.read_csv(D / "kaggle_test/sample_submission.csv")
    if smoke:
        test = test.iloc[:8]
    pixels = np.concatenate(
        [ordinary(valid.Id, "train"), ordinary(test.Id, "kaggle_test")]
    )
    a, b = predict(out, pixels, fold)
    np.savez_compressed(
        out / "ordinary_logits.npz",
        ids=np.concatenate([valid.Id, test.Id]).astype(str),
        global_gap=a,
        local_spatial_box=b,
    )
    for key, logits, name in zip(["pred_a", "pred_b"], [a, b], NAMES):
        valid[key] = logits[: len(valid)].argmax(1)
        test.assign(Target=logits[len(valid) :].argmax(1)).to_csv(
            out / f"test_wide96_{name}_seed{SEED}_fold{fold}_{steps}steps.csv",
            index=False,
        )
    valid[
        ["Id", "bouquet_id", "fold", "dataset_tag", "Target", "pred_a", "pred_b"]
    ].to_csv(out / "validation_wide96_global_vs_spatial_box.csv", index=False)
    scores = [
        summarize(valid, col, name) for col, name in zip(["pred_a", "pred_b"], NAMES)
    ]
    for records, filename in zip(zip(*scores), ["scores", "per_class"]):
        pd.concat(records).assign(fold=fold).to_csv(
            out / f"{filename}.csv", index=False
        )
    comparison, changes = paired(valid)
    comparison.assign(fold=fold).to_csv(out / "paired.csv", index=False)
    changes.to_csv(out / "corrected_and_lost.csv", index=False)
    info.update(
        fold=fold,
        smoke=smoke,
        seed=SEED,
        steps=steps,
        batch=BATCH,
        size=SIZE,
        lr=LR,
        prior=PRIOR,
        train=len(train),
        val=len(valid),
        test=len(test),
        train_bouquets=train.bouquet_id.nunique(),
        val_bouquets=valid.bouquet_id.nunique(),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        seconds=time.perf_counter() - t0,
    )
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info, flush=True)
    print(comparison.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--folds", nargs="+", type=int, choices=[0, 1], default=[0, 1])
    args = parser.parse_args()
    torch.set_num_threads(3)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This pilot requires a CUDA device with bfloat16")
    data = metadata()
    if args.smoke:
        run(data, 2, args.out / "smoke", True)
    else:
        for fold in args.folds:
            run(data, fold, args.out / f"fold{fold}", False)


if __name__ == "__main__":
    main()
