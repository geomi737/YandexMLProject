"""Match local patterns to training crops and aggregate evidence over whole bouquets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from torch.nn import functional as F

from .flower_local import WORK as PREVIOUS
from .flower_refit import pixels, starting_model, transform
from .flower_stacking import make_folds, predictions
from .flower_sweep import D, frames
from .sweep_report import report

WORK = Path("baseline_experiments/flower_patches")


@torch.inference_mode()
def extract(images, arch):
    net = (
        starting_model(0, arch, True)
        .backbone.cuda()
        .eval()
        .to(memory_format=torch.channels_last)
    )
    rows = []
    for batch in images.split(32):
        parts = []
        for size in (96, 128):
            x = transform(batch, False, size)
            for flip in (False, True):
                tile = x.flip(3) if flip else x
                with torch.autocast("cuda", torch.bfloat16):
                    stem = net.maxpool(net.relu(net.bn1(net.conv1(tile))))
                    early = net.layer2(net.layer1(stem))
                    mid = net.layer3(early)
                    late = net.layer4(mid)
                pooled = torch.cat(
                    [
                        F.adaptive_avg_pool2d(b.float(), (5, 5))
                        for b in (early, mid, late)
                    ],
                    1,
                )
                parts.append(pooled.flip(3) if flip else pooled)
        rows.append(torch.stack(parts).mean(0).flatten(2).transpose(1, 2))
    return torch.cat(rows).split([128, 256, 512], dim=2)


def whiten(x, n):
    x = x - x[:n].mean((0, 1))
    scale = x[:n].std((0, 1)).clamp_min(1e-4)
    return F.normalize(x / scale.sqrt(), dim=2)


@torch.inference_mode()
def match(feats, n, m):
    """For every query patch, find its closest match in each labelled image."""
    items, patches, channels = feats.shape
    support = feats[: n + m].flatten(0, 1).half().T.contiguous()
    axis = torch.linspace(-1, 1, 5, device="cuda")
    distance = (axis[:, None].square() + axis.square()).flatten()
    centre = (-1.75 * distance).softmax(0)
    whole = torch.full_like(centre, 1 / patches)
    weights = torch.stack([whole, centre])
    results = []
    for batch in feats[n:].split(24):
        dots = batch.reshape(-1, channels).half() @ support
        best = dots.view(len(batch), patches, n + m, patches).amax(-1).float()
        results.append(weights @ best)
    values = torch.cat(results)
    assert values.shape == (items - n, 2, n + m)
    return values


def compare(images, tr, v, t):
    for arch in ("se800", "parallel"):
        print("Extracting", arch, flush=True)
        early, mid, late = [whiten(x, len(tr)) for x in extract(images, arch)]
        # Spatial similarity and texture similarity have different receptive fields.
        result = {}
        for level, features in (
            ("texture", torch.cat([early, mid], 2) / 2**0.5),
            ("species", late),
        ):
            similarity = match(features, len(tr), len(v))
            result[level] = similarity.cpu().numpy()
            print(arch, level, flush=True)
        out = WORK / f"{arch}.npz"
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.concatenate([tr.Id, v.Id, t.Id]).astype(str), **result)
        tmp.replace(out)


def classify(similarity, labels, fit, q):
    # The temperature of the log mean exp controls the effective neighbour count.
    selected = similarity[torch.as_tensor(q, device="cuda")]
    values = []
    for species in range(30):
        idx = torch.as_tensor(fit[labels[fit] == species], device="cuda")
        cls = selected.index_select(1, idx)
        best = cls.topk(5, dim=1).values
        values.append(
            torch.stack(
                [
                    best.mean(1),
                    cls.mean(1),
                    cls.mul(25).logsumexp(1).sub(np.log(len(idx))) / 25,
                ],
                1,
            )
        )
    return torch.stack(values, 2).cpu().numpy()


def score(tr, v, t):
    n, m = len(tr), len(v)
    ids = np.concatenate([tr.Id, v.Id, t.Id])
    parent = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    groups = parent.loc[v.Id].to_numpy()
    assert set(parent.loc[tr.Id]).isdisjoint(groups)
    labels = np.concatenate([tr.Target, v.Target])
    query = np.arange(len(v) + len(t))
    splits = make_folds(v.Target.to_numpy(), groups, 5)
    splits.append((np.arange(m), query[m:]))
    with predictions(PREVIOUS / "pool_f0", v, t) as p:
        fixed = {"control": p["zoom_median_0.75"]}
    with predictions(PREVIOUS / "blend", v, t) as p:
        extra = {"control": p["refit_0.15"]}
    for level in ("texture", "species"):
        sim = 0
        for arch in ("parallel", "se800"):
            with np.load(WORK / f"{arch}.npz") as data:
                assert np.array_equal(data["ids"], ids)
                sim = sim + torch.as_tensor(data[level], device="cuda") / 2
        for j, region in enumerate(("whole", "centre")):
            train_only = classify(sim[:, j], labels, np.arange(n), query)
            grouped = np.zeros_like(train_only)
            for support, q in splits:
                grouped[q] = classify(
                    sim[:, j], labels, np.r_[np.arange(n), n + support], q
                )
            for scores, raw in ((fixed, train_only), (extra, grouped)):
                for k, mode in enumerate(("nearest", "mean", "smooth")):
                    z = raw[:, k]
                    # Scale each image independently to account for varying background complexity.
                    z = (z - z.mean(1, keepdims=True)) / np.maximum(
                        z.std(1, keepdims=True), 1e-5
                    )
                    tag = f"{level}_{region}_{mode}"
                    p = softmax(1.6 * z, axis=1)
                    scores[tag] = p
                    scores[tag + "_mix"] = 0.85 * scores["control"] + 0.15 * p
                    scores[tag + "_log"] = softmax(
                        np.log(scores["control"].clip(min=1e-8)) + 0.25 * z, axis=1
                    )
    report(WORK / "fixed", 0, fixed)
    report(WORK / "crossfit", 0, extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    tr, v, t = frames(0)
    WORK.mkdir(exist_ok=True, parents=True)
    if not args.cached:
        compare(pixels(tr, v, t), tr, v, t)
    score(tr, v, t)
