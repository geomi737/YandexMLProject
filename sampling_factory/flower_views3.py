"""Evaluate bilinear heads at three scales with contrasting views of the same flower."""

from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .flower_bilinear import WORK as CHECKPOINTS
from .flower_bilinear import Bilinear, Crops
from .flower_stacking import predictions
from .flower_sweep import OUT, build, frames
from .sweep_report import report

WORK = Path("baseline_experiments/flower_views3")


@torch.inference_mode()
def extract(name, fold, v, t):
    ckpt = CHECKPOINTS / name / "epoch_24.pt"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if state["fold"] != fold or state["arch"] != name:
        raise ValueError("Wrong bilinear split")
    model = Bilinear(
        build("wide" if fold else ("se" if name == "se800" else "base")), bool(fold)
    )
    model.load_state_dict(state["model"])
    model = model.cuda().to(memory_format=torch.channels_last).eval()
    ids = np.concatenate([v.Id, t.Id]).astype(str)
    datasets = [Crops(v, "train", False), Crops(t, "kaggle_test", False)]
    results = []
    for size in (96, 112, 128):
        path = WORK / f"{name}_{size}.npz"
        if path.exists():
            with np.load(path) as cached:
                assert np.array_equal(cached["ids"], ids)
                results.append(cached["z"])
            continue
        chunks = []
        for ds in datasets:
            ds.size = size
            for x, _ in DataLoader(ds, batch_size=24):
                x = x.cuda()
                pre = [x]
                for angle, scale in ((18, 1.0), (-18, 1.0), (0, 1.20)):
                    pre.append(
                        TF.affine(
                            x,
                            angle,
                            [0, 0],
                            scale,
                            [0.0, 0.0],
                            interpolation=InterpolationMode.BILINEAR,
                        )
                    )
                pre.extend([x.rot90(1, (2, 3)), x.rot90(3, (2, 3))])
                with torch.autocast("cuda", torch.bfloat16):
                    z = torch.stack(
                        [
                            model(
                                a.contiguous(memory_format=torch.channels_last)
                            ).float()
                            for b in pre
                            for a in (b, b.flip(3))
                        ],
                        1,
                    )
                chunks.append(z.cpu().numpy())
        raw = np.concatenate(chunks)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ids=ids, z=raw)
        tmp.replace(path)
        results.append(raw)
        print(name, size, flush=True)
    return np.stack(results, 1)


def run(fold):
    tr, v, t = frames(fold)
    ref = OUT / ("final" if fold == 0 else f"wide_f{fold}_scales")
    with predictions(ref, v, t) as p:
        base = p["half_se800_prior_only" if fold == 0 else "control"]
    scores = {"control": base}
    prior = np.log(np.bincount(tr.Target))
    models = ["se800", "parallel"] if fold == 0 else [f"wide_f{fold}"]
    averages = {}
    for name in models:
        raw = extract(name, fold, v, t)
        for key, subset in [
            ("small_angles", raw[:, :, :8]),
            ("rotations", raw),
            ("zoom", raw[:, :, [0, 1, 6, 7]]),
        ]:
            logits = subset.reshape(len(raw), -1, 30)
            for power in [0.25, 0.75]:
                recipe = f"{key}_{power}"
                p = softmax(logits.mean(1) - power * prior, axis=1)
                scores[name + "_" + recipe] = p
                scores[name + "_mix_" + recipe] = (p + base) / 2
                averages.setdefault(recipe, []).append(p)
    for recipe, values in averages.items():
        scores[recipe] = np.mean(values, axis=0)
        scores["mix_" + recipe] = (scores[recipe] + base) / 2
    report(WORK / f"fold{fold}", fold, scores)


if __name__ == "__main__":
    torch.set_num_threads(3)
    WORK.mkdir(exist_ok=True, parents=True)
    for fold in [1, 2, 0]:
        run(fold)
