"""Evaluate alternate lighting and sharpness on a common set of flower views."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .flower_bilinear import Crops
from .flower_local import WORK as PREVIOUS
from .flower_refit import starting_model
from .flower_stacking import predictions
from .flower_sweep import frames
from .sweep_report import report

WORK = Path("baseline_experiments/flower_color")
NAMES = ("clean", "neutral", "balance", "light", "sharp", "soft", "contrast")


def variants(x):
    # Estimate illumination from highlights to preserve strongly colored petals.
    rgb = x.add(1).mul(0.5).clamp(0, 1)
    white = rgb.flatten(2).quantile(0.97, dim=2)[:, :, None, None]
    gain = (white.mean(1, keepdim=True) / white.clamp_min(0.1)).clamp(0.7, 1.4)
    grey = x.mean(1, keepdim=True)
    smoothed = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
    mean = x.mean((2, 3), keepdim=True)
    return {
        "clean": x,
        "neutral": 0.55 * x + 0.45 * grey,
        "balance": rgb * gain * 2 - 1,
        "light": rgb.pow(0.72) * 2 - 1,
        "sharp": x + 0.75 * (x - smoothed),
        "soft": (x + smoothed) / 2,
        "contrast": (x - mean) * 1.3 + mean,
    }


@torch.inference_mode()
def extract(name, v, t, fold):
    net = None
    ids = np.concatenate([v.Id, t.Id]).astype(str)
    outputs = []
    for size in (96, 128):
        path = WORK / f"{name}_{size}.npz"
        if path.exists():
            with np.load(path) as data:
                assert np.array_equal(data["ids"], ids) and list(data["names"]) == list(
                    NAMES
                )
                outputs.append(data["logits"])
            continue
        if net is None:
            net = (
                starting_model(fold, "wide" if fold else name, True)
                .eval()
                .cuda()
                .to(memory_format=torch.channels_last)
            )
            datasets = [Crops(v, "train", False), Crops(t, "kaggle_test", False)]
        chunks = []
        for ds in datasets:
            ds.size = size
            for batch, _ in DataLoader(ds, batch_size=24):
                versions = variants(batch.cuda())
                parts = []
                for key in NAMES:
                    x = versions[key].clamp(-1, 1)
                    pair = torch.cat([x, x.flip(3)]).contiguous(
                        memory_format=torch.channels_last
                    )
                    with torch.autocast("cuda", torch.bfloat16):
                        scores = net(pair).float()
                    parts.append(torch.stack(scores.chunk(2)).mean(0))
                chunks.append(torch.stack(parts, 1).cpu().numpy())
        result = np.concatenate(chunks)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ids=ids, names=NAMES, logits=result)
        tmp.replace(path)
        outputs.append(result)
        print(name, size, flush=True)
    return np.mean(outputs, axis=0)


def run(fold):
    torch.set_num_threads(2)
    WORK.mkdir(exist_ok=True, parents=True)
    tr, v, t = frames(fold)
    models = [f"wide_f{fold}"] if fold else ["parallel", "se800"]
    z = np.stack([extract(name, v, t, fold) for name in models], 1)
    prior = 0.75 * np.log(np.bincount(tr.Target))
    with predictions(PREVIOUS / f"pool_f{fold}", v, t) as p:
        fixed = {"control": p["zoom_median_0.75"]}
    if fold:
        # Transfer the selected formula as-is to the shorter control networks.
        p = softmax(z.mean(2) - prior, axis=2).mean(1)
        fixed["all_mix"] = 0.75 * fixed["control"] + 0.25 * p
        report(WORK / f"transfer_f{fold}", fold, fixed)
        return
    with predictions(PREVIOUS / "blend", v, t) as p:
        extra = {"control": p["refit_0.15"]}
    # Preserve the original ensemble. Only apply the change induced by the new lighting.
    clean = softmax(z[:, :, 0] - prior, axis=2).mean(1)
    for name, i in [(key, [idx]) for idx, key in enumerate(NAMES)] + [
        ("lighting", [1, 2, 3]),
        ("all", list(range(len(NAMES)))),
    ]:
        prob = softmax(z[:, :, i].mean(2) - prior, axis=2).mean(1)
        fixed[name] = prob
        for scores in [fixed, extra]:
            scores[name + "_mix"] = 0.75 * scores["control"] + 0.25 * prob
            if name != "clean":
                adjusted = (scores["control"] + 0.25 * (prob - clean)).clip(min=1e-8)
                scores[name + "_delta"] = adjusted / adjusted.sum(1, keepdims=True)
    report(WORK / "fixed", 0, fixed)
    report(WORK / "crossfit", 0, extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", type=int, choices=[0, 1, 2], default=[0])
    for fold in parser.parse_args().folds:
        run(fold)
