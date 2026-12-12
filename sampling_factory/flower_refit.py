"""Use previously held-out labelled images, with group cross-fitting to estimate the benefit."""

import argparse
import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from .evaluate_multitask import load_run
from .flower_stacking import make_folds, predictions
from .flower_sweep import BASE, OUT, PADDING, D, build, frames, save
from .sweep_report import report

WORK = Path("baseline_experiments/flower_refit")
SIZE = 128
TRAIN_SIZE = 112


def pixels(tr, v, t):
    result = []
    for frame, folder in [(tr, "train"), (v, "train"), (t, "kaggle_test")]:
        for i in frame.Id:
            with Image.open(D / folder / (i + ".jpg")) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                tile = ImageOps.pad(
                    im, (SIZE, SIZE), Image.Resampling.BILINEAR, color=PADDING
                )
                result.append(torch.from_numpy(np.array(tile)).permute(2, 0, 1))
    return torch.stack(result).cuda().contiguous(memory_format=torch.channels_last)


def starting_model(fold, arch, bilinear=False):
    if bilinear:
        from .flower_bilinear import WORK as checkpoint_folder
        from .flower_bilinear import Bilinear

        name = arch if fold == 0 else f"wide_f{fold}"
        checkpoint = torch.load(
            checkpoint_folder / name / "epoch_24.pt",
            map_location="cpu",
            weights_only=True,
        )
        if checkpoint["fold"] != fold or checkpoint["arch"] != name:
            raise ValueError("Mismatched bilinear weights")
        network = Bilinear(
            build({"se800": "se", "parallel": "base", "wide": "wide"}[arch]), fold != 0
        )
        network.load_state_dict(checkpoint["model"])
        return network
    if fold == 0:
        model, states = load_run((BASE if arch == "parallel" else OUT) / arch)
        model.load_state_dict(states["last"])
        return model.backbone
    name = f"wide_f{fold}"
    s = torch.load(OUT / name / "ema.pt", map_location="cpu", weights_only=True)
    assert s["config"]["fold"] == fold
    m = build("wide")
    m.load_state_dict(s["model"])
    return m


def contextual_crops(frame, images):
    """Keep the labelled flower and add a small margin from its original bouquet."""
    cache = WORK / "context128.npz"
    if cache.exists():
        with np.load(cache) as data:
            ids = data["ids"]
            tiles = data["tiles"]
    else:
        boxes = pd.read_csv(D / "train_crop_bouquets.csv")
        catalog = pd.read_csv(D / "train_bouquet_composition.csv").set_index(
            "bouquet_id"
        )
        ids, tiles = [], []
        for bouquet, rows in boxes.groupby("bouquet_id"):
            with Image.open(D / catalog.loc[bouquet, "image_path"]) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
            for row in rows.itertuples():
                dx = round((row.x_max - row.x_min) * 0.14)
                dy = round((row.y_max - row.y_min) * 0.14)
                box = (
                    max(0, row.x_min - dx),
                    max(0, row.y_min - dy),
                    min(rgb.width, row.x_max + dx),
                    min(rgb.height, row.y_max + dy),
                )
                tile = ImageOps.pad(
                    rgb.crop(box),
                    (SIZE, SIZE),
                    Image.Resampling.BILINEAR,
                    color=PADDING,
                )
                ids.append(row.Id)
                tiles.append(np.array(tile))
        tmp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ids=np.asarray(ids, dtype=str), tiles=np.stack(tiles))
        tmp.replace(cache)
    positions = pd.Index(frame.Id).get_indexer(ids)
    if (positions < 0).any():
        raise ValueError("Missing annotated flower")
    result = images[: len(frame)].clone()
    result[torch.as_tensor(positions, device="cuda")] = (
        torch.from_numpy(np.asarray(tiles)).permute(0, 3, 1, 2).cuda()
    )
    return result


def transform(x, training, size=TRAIN_SIZE):
    x = x.float() / 127.5 - 1
    n = len(x)
    if not training:
        return F.interpolate(
            x, size=(size, size), mode="bilinear", align_corners=False, antialias=True
        ).contiguous(memory_format=torch.channels_last)
    r = torch.rand(9, n, device=x.device)
    angle = (r[0] - 0.5) * math.radians(42)
    scale = 0.84 + 0.35 * r[1]
    h = torch.where(r[2] > 0.5, 1.0, -1.0)
    a = torch.stack(
        [
            angle.cos() * scale * h,
            -angle.sin() * scale,
            (r[3] - 0.5) * 0.12,
            angle.sin() * scale * h,
            angle.cos() * scale,
            (r[4] - 0.5) * 0.12,
        ],
        1,
    ).view(n, 2, 3)
    grid = F.affine_grid(a, (n, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * (0.8 + 0.4 * r[5, :, None, None, None])
    x = (
        x * (0.85 + 0.30 * r[6, :, None, None, None])
        + (r[7, :, None, None, None] - 0.5) * 0.20
    )
    return x.clamp(-1, 1).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(m, images, indices, sizes):
    m.eval()
    out = []
    for idx in torch.as_tensor(indices, device="cuda").split(32):
        parts = []
        for size in sizes:
            x = transform(images[idx], False, size)
            with torch.autocast("cuda", torch.bfloat16):
                for v in (x, x.flip(3)):
                    parts.append(m(v).float())
        out.append(torch.stack(parts).mean(0))
    return torch.cat(out)


def adaptation(
    initial,
    images,
    labels,
    ref_logits,
    base_indices,
    extra_indices,
    epochs,
    steps,
    seed,
    context=None,
):
    torch.manual_seed(seed)
    m = copy.deepcopy(initial).train()
    ema = copy.deepcopy(m).eval().requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=0.00012, weight_decay=0.08, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.00012,
        total_steps=epochs * steps,
        pct_start=0.15,
        cycle_momentum=False,
    )

    # Reserve 40% of each batch for newly observed groups; balance species in each source.
    def sample(pool, count):
        pool = torch.as_tensor(pool, device="cuda")
        weights = (
            torch.bincount(labels[pool], minlength=30)[labels[pool]].float().pow(-0.65)
        )
        return pool[
            torch.multinomial(weights, epochs * steps * count, replacement=True)
        ].view(-1, count)

    replay = sample(base_indices, 14)
    fresh = sample(extra_indices, 10)
    for i, (old, new) in enumerate(zip(replay, fresh)):
        idx = torch.cat((old, new))
        batch = images[idx]
        if context is not None:
            use_context = torch.rand(len(idx), device="cuda") < 0.35
            batch = torch.where(use_context[:, None, None, None], context[idx], batch)
        x = transform(batch, True)
        y = labels[idx]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            z = m(x).float()
        supervised = F.cross_entropy(z, y, label_smoothing=0.06)
        soft = (ref_logits[idx] / 2).softmax(1)
        stable = 4 * F.kl_div((z / 2).log_softmax(1), soft, reduction="batchmean")
        loss = supervised + 0.28 * stable
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 3.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 0.035)
            for a, b in zip(ema.buffers(), m.buffers()):
                if a.is_floating_point():
                    a.lerp_(b, 0.035)
                else:
                    a.copy_(b)
    return ema


def run(fold, arch, epochs, bilinear=False):
    torch.set_num_threads(2)
    torch.manual_seed(64)
    tr, v, t = frames(fold)
    folder = WORK / f"{'bilinear_' if bilinear else ''}{arch}_f{fold}"
    folder.mkdir(exist_ok=True, parents=True)
    model = (
        starting_model(fold, arch, bilinear)
        .cuda()
        .to(memory_format=torch.channels_last)
    )
    images = pixels(tr, v, t)
    context = contextual_crops(pd.concat([tr, v], ignore_index=True), images)
    n, m = len(tr), len(v)
    y = v.Target.to_numpy()
    labels = torch.tensor(np.concatenate([tr.Target, y]), device="cuda")
    ref_logits = predict(model, images, np.arange(n + m), [112])
    ref = OUT / ("final" if fold == 0 else f"wide_f{fold}_scales")
    with predictions(ref, v, t) as p:
        base = p["half_se800_prior_only" if fold == 0 else "control"]
    parent = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    groups = np.array([parent.get(i, i) for i in v.Id])
    assert set(groups).isdisjoint(parent.get(i, i) for i in tr.Id)
    support_splits = make_folds(y, groups, 5)
    fixed_file = folder / "fixed.npz"
    if not fixed_file.exists():
        fixed_model = adaptation(
            model,
            images,
            labels,
            ref_logits,
            np.arange(n),
            np.arange(n),
            epochs,
            32,
            64,
            context,
        )
        counts = torch.bincount(labels[:n], minlength=30)
        fixed_logits = predict(
            fixed_model, images, np.arange(n, len(images)), [96, 112, 128]
        )
        fixed_prob = (
            (fixed_logits - 0.5 * counts.float().log()).softmax(1).cpu().numpy()
        )
        np.savez_compressed(
            fixed_file, ids=np.concatenate([v.Id, t.Id]).astype(str), p=fixed_prob
        )
        save(
            {
                "model": fixed_model.cpu().state_dict(),
                "arch": arch,
                "fold": fold,
                "epochs": epochs,
            },
            folder / "fixed.pt",
        )
        del fixed_model
    oof = np.zeros((m, 30))
    splits = []
    test_idx = np.arange(n + m, len(images))
    for split, (support, held) in enumerate([*support_splits, (np.arange(m), None)]):
        path = folder / f"split_{split}.npz"
        query = test_idx if held is None else n + held
        ids = (
            t.Id.to_numpy(dtype=str)
            if held is None
            else v.iloc[held].Id.to_numpy(dtype=str)
        )
        if path.exists():
            with np.load(path) as data:
                assert (
                    np.array_equal(data["ids"], ids) and int(data["epochs"]) == epochs
                )
                prob = data["p"]
        else:
            adapted = adaptation(
                model,
                images,
                labels,
                ref_logits,
                np.arange(n),
                n + support,
                epochs,
                32,
                64 + split,
                context,
            )
            counts = torch.bincount(
                labels[np.r_[np.arange(n), n + support]], minlength=30
            )
            z = predict(adapted, images, query, [96, 112, 128])
            prob = (z - 0.5 * counts.float().log()).softmax(1).cpu().numpy()
            if held is None:
                save(
                    {
                        "model": adapted.cpu().state_dict(),
                        "arch": arch,
                        "bilinear": bilinear,
                        "seed": 64 + split,
                        "epochs": epochs,
                        "fold": fold,
                    },
                    folder / "all_labels.pt",
                )
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, ids=ids, p=prob, epochs=epochs)
            tmp.replace(path)
        if held is None:
            test = prob
        else:
            oof[held] = prob
            splits.extend((v.Id[i], groups[i], split) for i in held)
        print(arch, fold, split, len(query), flush=True)
    adapted = np.concatenate((oof, test))
    report(
        folder,
        fold,
        {"control": base, "adapted": adapted, "blend": 0.6 * adapted + 0.4 * base},
    )
    pd.DataFrame(splits, columns=["Id", "source_group", "split"]).to_csv(
        folder / "outer_splits.csv", index=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fold", type=int)
    p.add_argument("--arch", choices=["parallel", "se800", "wide"], default="parallel")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--bilinear", action="store_true")
    a = p.parse_args()
    if (a.fold == 0) == (a.arch == "wide"):
        p.error("Choose the matching fold-specific backbone.")
    run(a.fold, a.arch, a.epochs, a.bilinear)
