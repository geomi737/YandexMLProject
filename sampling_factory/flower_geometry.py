"""Evaluate full-image geometry and orientation on each fold using its own weights."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy.special import softmax
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import pil_to_tensor

from .evaluate_multitask import load_run
from .flower_sweep import BASE, OUT, PADDING, D, build, frames
from .sweep_report import report

WORK = Path("baseline_experiments/flower_geometry")


class FlowerViews(Dataset):
    def __init__(self, val, test, size):
        self.items = [
            (D / folder / (name + ".jpg"))
            for folder, frame in [("train", val), ("kaggle_test", test)]
            for name in frame.Id
        ]
        self.size = size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        with Image.open(self.items[i]) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            n = self.size
            square = rgb.resize((n, n), Image.Resampling.BILINEAR)
            full = ImageOps.pad(rgb, (n, n), Image.Resampling.BILINEAR, color=PADDING)
            # Partially correct aspect ratio, retaining the entire field of view.
            w, h = rgb.size
            partial = rgb.resize(
                (
                    max(1, round(n * (w / max(w, h)) ** 0.5)),
                    max(1, round(n * (h / max(w, h)) ** 0.5)),
                ),
                Image.Resampling.BILINEAR,
            )
            pw, ph = partial.size
            top, left = (n - ph) // 2, (n - pw) // 2
            reflected = Image.fromarray(
                np.pad(
                    np.array(partial),
                    ((top, n - ph - top), (left, n - pw - left), (0, 0)),
                    mode="reflect",
                )
            )
            center = ImageOps.fit(rgb, (n, n), Image.Resampling.BILINEAR)
            return torch.stack(
                [pil_to_tensor(v) for v in [full, square, reflected, center]]
            )


@torch.inference_mode()
def collect(model, loader):
    model = model.cuda().to(memory_format=torch.channels_last).eval()
    batches = []
    for batch in loader:
        batch = batch.cuda().float() / 127.5 - 1
        geometries = []
        for x in batch.unbind(1):
            # Eight right-angle rotations and reflections preserve the pixel grid.
            views = []
            with torch.autocast("cuda", torch.bfloat16):
                for k in range(4):
                    r = x.rot90(k, (2, 3))
                    for v in (r, r.flip(3)):
                        views.append(
                            model(
                                v.contiguous(memory_format=torch.channels_last)
                            ).float()
                        )
            geometries.append(torch.stack(views, 1))
        batches.append(torch.stack(geometries, 1).cpu().numpy())
    return np.concatenate(batches)


@torch.inference_mode()
def run(fold):
    torch.set_num_threads(3)
    tr, v, t = frames(fold)
    ids = np.concatenate([v.Id, t.Id]).astype(str)
    prior = np.log(np.bincount(tr.Target))
    models = ["parallel", "se800"] if fold == 0 else [f"wide_f{fold}"]
    ref = OUT / ("final" if fold == 0 else models[0] + "_scales")
    assert np.array_equal(pd.read_csv(ref / "validation.csv").Id, v.Id)
    assert np.array_equal(pd.read_csv(ref / "submission_local.csv").Id, t.Id)
    with np.load(ref / "predictions.npz") as prev:
        base = prev["half_se800_prior_only" if fold == 0 else "control"]
    candidates = {}
    WORK.mkdir(exist_ok=True, parents=True)
    for name in models:
        if fold == 0:
            model, states = load_run((BASE if name == "parallel" else OUT) / name)
            kinds = ["best", "last"]
        else:
            model = build("wide")
            kinds = ["raw", "ema"]
            states = {
                kind: torch.load(
                    OUT / name / (kind + ".pt"), map_location="cpu", weights_only=True
                )["model"]
                for kind in kinds
            }
        for size in (112, 144):
            loader = DataLoader(FlowerViews(v, t, size), batch_size=24)
            for k in kinds:
                path = WORK / f"{name}_{size}_{k}.npz"
                if path.exists():
                    with np.load(path) as cached:
                        assert np.array_equal(cached["ids"], ids)
                        z = cached["z"]
                else:
                    model.load_state_dict(states[k])
                    z = collect(model, loader)
                    temp = path.with_suffix(".tmp.npz")
                    np.savez_compressed(temp, ids=ids, z=z)
                    temp.replace(path)
                print(name, size, k, flush=True)
                for key, geoms in [
                    ("pad", [0]),
                    ("square", [1]),
                    ("reflect", [2]),
                    ("crop", [3]),
                    ("whole", [0, 1, 2]),
                    ("all", [0, 1, 2, 3]),
                ]:
                    for orient in (2, 8):
                        raw = z[:, geoms, :orient].reshape(len(z), -1, 30)
                        for power in (0.25, 0.75):
                            p = softmax(raw.mean(1) - power * prior, axis=1)
                            candidates.setdefault(f"{key}_{orient}_{power}", []).append(
                                p
                            )
    scores = {"control": base}
    for key, parts in candidates.items():
        p = np.mean(parts, axis=0)
        scores[key] = p
        scores["mix_" + key] = 0.5 * (base + p)
    report(WORK / f"fold{fold}", fold, scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fold", type=int)
    run(p.parse_args().fold)
