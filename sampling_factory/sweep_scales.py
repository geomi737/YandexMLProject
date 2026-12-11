"""Apply the two fixed inference recipes to exactly the same checkpoints."""

import argparse
import hashlib

import numpy as np
import torch
from torch.utils.data import DataLoader

from .evaluate_multitask import load_run, logits
from .flower_sweep import OUT, D, Flowers, build, frames
from .sweep_report import aggregate, report


@torch.inference_mode()
def predict(model, frame, size):
    loader = DataLoader(Flowers(frame, D / "train", image_size=size), batch_size=16)
    return logits(model, loader, torch.device("cuda")).numpy()


def collect(name, kind, fold, v, t, team=None):
    if team:
        model, states = team
        model.load_state_dict(states[kind])
        size = 112
    else:
        s = torch.load(
            OUT / name / (kind + ".pt"), map_location="cpu", weights_only=True
        )
        assert s["config"]["fold"] == fold
        size = s["config"]["size"]
        model = build(s["config"].get("arch", "base"))
        model.load_state_dict(s["model"])
    digest = hashlib.sha256()
    for val in model.state_dict().values():
        digest.update(val.detach().cpu().contiguous().numpy().tobytes())
    ids = np.concatenate([v.Id, t.Id]).astype(str)
    path = OUT / f"{name}_{kind}_{digest.hexdigest()[:12]}_scales.npz"
    if path.exists():
        z = np.load(path)
        assert np.array_equal(ids, z["ids"])
        return z["z"]
    model = model.to("cuda", memory_format=torch.channels_last).eval()
    parts = []
    for side in [size - 16, size, size + 16]:
        val = predict(model, v, side)
        test = logits(
            model,
            DataLoader(Flowers(t, D / "kaggle_test", image_size=side), batch_size=16),
            torch.device("cuda"),
        ).numpy()
        parts.append(np.concatenate([val, test]))
    z = np.concatenate(parts, axis=1)
    np.savez_compressed(path, z=z, ids=ids)
    return z


def run(a):
    torch.set_num_threads(3)
    tr, v, t = frames(a.fold)
    prior = np.log(np.bincount(tr.Target))
    if a.team and a.fold:
        raise ValueError("Team weights are only for fold 0")
    team = load_run(OUT / a.name) if a.team else None
    raw = [collect(a.name, k, a.fold, v, t, team) for k in a.kinds]
    scores = {
        key: np.mean([aggregate(z, prior, pool, power) for z in raw], 0)
        for key, pool, power in [
            ("control", "mean", 0.25),
            ("median_only", "median", 0.25),
            ("prior_only", "mean", 0.75),
            ("locked", "median", 0.75),
        ]
    }
    report(OUT / (a.name + "_scales"), a.fold, scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--kinds", nargs="+", default=["raw", "ema"])
    p.add_argument("--team", action="store_true")
    run(p.parse_args())
