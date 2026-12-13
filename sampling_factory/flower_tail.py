"""Refit the last visual block on cached augmented feature maps with bouquet cross-fitting."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F

from .flower_compare import validate_groups
from .flower_local import WORK as PREVIOUS
from .flower_refit import pixels, starting_model, transform
from .flower_stacking import predictions
from .flower_sweep import D, frames, save
from .sweep_report import report

WORK = Path("baseline_experiments/flower_tail")
VIEWS = 8
STEPS = 448


class Tail(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.block = backbone.layer4
        self.classifier = backbone.fc

    def forward(self, x, texture):
        late = self.block(x)
        return self.classifier(late.mean((2, 3))).float() + texture


@torch.no_grad()
def cache(model, images, n_labelled):
    """Quantize non-negative layer-3 maps per channel. Keep the texture branch frozen."""
    maps = torch.empty(
        (n_labelled, VIEWS, 14, 14, 256), device="cuda", dtype=torch.uint8
    )
    scales = torch.empty((n_labelled, VIEWS, 256), device="cuda", dtype=torch.float16)
    texture = torch.empty((n_labelled, VIEWS, 30), device="cuda")
    captured = []
    hooks = [
        block.register_forward_hook(lambda m, inputs, out: captured.append(out))
        for block in (model.backbone.layer3, model.backbone.fc)
    ]
    for view in range(VIEWS):
        for start in range(0, n_labelled, 32):
            idx = slice(start, min(start + 32, n_labelled))
            x = transform(images[idx], view >= 2)
            if view == 1:
                x = x.flip(3)
            captured.clear()
            with torch.autocast("cuda", torch.bfloat16):
                logits = model(x)
            feats, global_scores = captured
            cols = feats.permute(0, 2, 3, 1).float()
            scale = cols.amax((1, 2)).clamp_min(1e-4) / 255
            maps[idx, view] = (cols / scale[:, None, None]).round().clamp(0, 255).byte()
            scales[idx, view] = scale
            texture[idx, view] = logits - global_scores.float()
        print("cached", view + 1, flush=True)
    for hook in hooks:
        hook.remove()
    return maps, scales, texture


def sample(frame, pool, count):
    subset = frame.iloc[pool]
    within = subset.groupby(["Target", "dataset_tag"]).Id.transform("count").to_numpy()
    species = np.bincount(subset.Target)[subset.Target]
    weight = torch.tensor(species**-0.50 * within**-0.25)
    rows = torch.multinomial(weight, count * STEPS, replacement=True)
    return torch.as_tensor(pool)[rows].view(STEPS, count).cuda()


def train(initial, features, frame, original, support, seed):
    torch.manual_seed(seed)
    maps, scales, texture = features
    model = copy.deepcopy(initial).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.00025, weight_decay=0.1, fused=True
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.00025, total_steps=STEPS, pct_start=0.12, cycle_momentum=False
    )
    y = torch.tensor(frame.Target.to_numpy(), device="cuda")
    targets = F.one_hot(y, 30).float()
    batches = torch.cat([sample(frame, original, 18), sample(frame, support, 14)], 1)
    views = torch.randint(VIEWS, batches.shape, device="cuda")
    rng = np.random.default_rng(seed)
    factors = rng.beta(0.35, 0.35, STEPS)
    average = [x for x in ema.state_dict().values() if x.is_floating_point()]
    current = [x for x in model.state_dict().values() if x.is_floating_point()]
    for i, (idx, view) in enumerate(zip(batches, views)):
        x = maps[idx, view].float() * scales[idx, view][:, None, None].float()
        side = texture[idx, view]
        target = targets[idx]
        if i < 0.8 * STEPS and rng.uniform() < 0.55:
            perm = torch.randperm(len(x), device="cuda")
            alpha = float(factors[i])
            x = x.lerp(x[perm], alpha)
            side = side.lerp(side[perm], alpha)
            target = target.lerp(target[perm], alpha)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(x.permute(0, 3, 1, 2), side)
            loss = F.cross_entropy(logits, target, label_smoothing=0.06)
        loss.backward()
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(average, current, 0.035)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    return ema


@torch.inference_mode()
def evaluate(model, tail, images, indices):
    """Use clean feature maps without uint8 compression for evaluation."""
    captured = []
    hooks = [
        block.register_forward_hook(lambda m, inputs, out: captured.append(out))
        for block in (model.backbone.layer3, model.backbone.fc)
    ]
    outputs = []
    for idx in torch.as_tensor(indices, device="cuda").split(32):
        logits = []
        for size in (96, 112, 128):
            x = transform(images[idx], False, size)
            with torch.autocast("cuda", torch.bfloat16):
                for view in (x, x.flip(3)):
                    captured.clear()
                    score = model(view)
                    middle, global_score = captured
                    logits.append(tail(middle, score - global_score.float()))
        outputs.append(torch.stack(logits, 1).cpu().numpy())
    for hook in hooks:
        hook.remove()
    return np.concatenate(outputs)


def run(arch, tr, v, t, images, split_seed):
    folder = WORK / f"{arch}_{split_seed}"
    folder.mkdir(exist_ok=True, parents=True)
    frame = pd.concat([tr, v], ignore_index=True)
    groups = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    source = groups.loc[v.Id].to_numpy()
    assert set(source).isdisjoint(groups.loc[tr.Id])
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=split_seed)
    splits = list(splitter.split(v, v.Target, source))
    n, m = len(tr), len(v)
    all_rows = np.arange(m)
    splits.append((all_rows, np.arange(m, m + len(t))))
    model = (
        starting_model(0, arch, True)
        .eval()
        .cuda()
        .to(memory_format=torch.channels_last)
    )
    tail = Tail(model.backbone).eval()
    torch.manual_seed(145)
    features = None
    ids = np.concatenate([v.Id, t.Id]).astype(str)
    raw = np.empty((len(ids), 6, 30), dtype=np.float32)
    prior = np.empty((len(ids), 30))
    partition = np.full(m, -1)
    for split, (support, q) in enumerate(splits):
        start = time.monotonic()
        if split < 5:
            assert (
                set(source[support]).isdisjoint(source[q])
                and (partition[q] == -1).all()
            )
            partition[q] = split
        fit = np.r_[np.arange(n), n + support]
        prior[q] = np.log(np.bincount(frame.Target.to_numpy()[fit], minlength=30))
        path = folder / f"split_{split}.npz"
        if path.exists():
            with np.load(path) as data:
                assert np.array_equal(data["ids"], ids[q])
                assert np.array_equal(data["fit"], frame.Id.to_numpy(dtype=str)[fit])
                assert int(data["steps"]) == STEPS and int(data["views"]) == VIEWS
                raw[q] = data["logits"]
        else:
            if features is None:
                features = cache(model, images, len(frame))
            adapted = train(
                tail, features, frame, np.arange(n), n + support, split_seed + split
            )
            raw[q] = evaluate(model, adapted, images, n + q)
            if not np.isfinite(raw[q]).all():
                raise ValueError("Invalid logits")
            if split == 5:
                save(
                    {
                        "model": adapted.state_dict(),
                        "arch": arch,
                        "split_seed": split_seed,
                    },
                    folder / "all_labels.pt",
                )
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                ids=ids[q],
                fit=frame.Id.to_numpy(dtype=str)[fit],
                steps=STEPS,
                views=VIEWS,
                logits=raw[q],
            )
            tmp.replace(path)
        print(arch, split, len(q), round(time.monotonic() - start, 1), flush=True)
    table = v[["Id"]].assign(source=source, split=partition)
    validate_groups(v, table, ["split"])
    table.to_csv(folder / "partitions.csv", index=False)
    with predictions(PREVIOUS / "blend", v, t) as p:
        control = p["refit_0.15"]
    scores = {"control": control}
    for power in (0.25, 0.5, 0.75):
        p = softmax(raw.mean(1) - power * prior, axis=1)
        scores[f"tail_{power}"] = p
        scores[f"blend_{power}"] = 0.70 * control + 0.30 * p
    report(folder, 0, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=["se800", "parallel"])
    parser.add_argument("--split-seed", type=int, default=1933)
    args = parser.parse_args()
    torch.set_num_threads(2)
    tr, v, t = frames(0)
    images = pixels(tr, v, t)
    for name in args.models:
        run(name, tr, v, t, images, args.split_seed)
