"""Classify flowers using intermediate CNN features and correlations between channels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .evaluate_multitask import load_run
from .flower_sweep import BASE, OUT, D, Flowers, build, frames
from .sweep_report import report

WORK = Path("baseline_experiments/flower_covariance")


def encoder(name, fold):
    if name in ("parallel", "se800"):
        if fold != 0:
            raise ValueError("Team weights require fold 0")
        folder = BASE / name if name == "parallel" else OUT / name
        model, states = load_run(folder)
        model.load_state_dict(states["best"])
        model = model.backbone
        blocks = [model.layer2, model.layer3, model.layer4]
    else:
        state = torch.load(OUT / name / "ema.pt", map_location="cpu", weights_only=True)
        if state["config"]["fold"] != fold:
            raise ValueError("Incompatible checkpoint split")
        model = build(state["config"]["arch"])
        model.load_state_dict(state["model"])
        blocks = [model.features[i] for i in (4, 6, 8)]
    return model.cuda().eval().to(memory_format=torch.channels_last), blocks


def descriptors(feature, projection):
    x = feature.float().flatten(2)
    mean = x.mean(2)
    compressed = projection @ (x - mean.unsqueeze(2))
    covariance = compressed @ compressed.transpose(1, 2) / x.shape[2]
    # Signed square roots reduce the influence of a single high-energy channel.
    covariance = covariance.sign() * covariance.abs().sqrt()
    rows, cols = torch.triu_indices(48, 48, device=x.device)
    return F.normalize(torch.cat((mean, x.std(2, unbiased=False)), dim=1)), F.normalize(
        covariance[:, rows, cols]
    )


@torch.inference_mode()
def extract(name, fold, size):
    tr, val, test = frames(fold)
    ids = np.concatenate([a.Id.to_numpy(dtype=str) for a in (tr, val, test)])
    model, blocks = encoder(name, fold)
    features = {}
    projections = {}

    def capture(i, x):
        if i not in projections:
            rng = torch.Generator(device=x.device).manual_seed(941 + i)
            projections[i] = F.normalize(
                torch.randn(48, x.shape[1], generator=rng, device=x.device)
            )
        features[i] = descriptors(x, projections[i])

    hooks = [
        b.register_forward_hook(lambda m, a, x, i=i: capture(i, x))
        for i, b in enumerate(blocks)
    ]
    parts = []
    for frame, folder in [
        (tr, D / "train"),
        (val, D / "train"),
        (test, D / "kaggle_test"),
    ]:
        dataset = Flowers(frame, folder, image_size=size)
        for x, _ in DataLoader(dataset, batch_size=24):
            x = x.cuda().contiguous(memory_format=torch.channels_last)
            pooled = []
            for view in (x, x.flip(3)):
                with torch.autocast("cuda", torch.bfloat16):
                    model(view)
                pooled.append([p for i in range(len(blocks)) for p in features[i]])
            parts.append([F.normalize((a + b) / 2).cpu() for a, b in zip(*pooled)])
    for hook in hooks:
        hook.remove()
    return ids, [torch.cat(z).cuda() for z in zip(*parts)]


def ridge(kernel, labels, strength):
    n = len(labels)
    pos = F.one_hot(labels, 30).float()
    weights = (n / (30 * torch.bincount(labels)[labels])).sqrt()
    train = kernel[:n] * weights[:, None] * weights[None, :]
    train.diagonal().add_(strength)
    factor = torch.linalg.cholesky(train)
    coef = torch.cholesky_solve(pos * weights[:, None], factor)
    return kernel[n:] @ (weights[:, None] * coef)


def evaluate_model(name, fold, size):
    torch.set_num_threads(3)
    tr, _val, _test = frames(fold)
    ids, features = extract(name, fold, size)
    n = len(tr)
    kernels = []
    for f in features:
        f = F.normalize(f - f[:n].mean(0))
        similarity = (f @ f[:n].T).clamp(-1, 1)
        kernels.append(0.5 * similarity + 0.5 * torch.exp(2 * (similarity - 1)))
    groups = {"texture": [1, 3, 5], "pooled": [0, 2, 4], "all": list(range(6))}
    scores = {}
    for group, indices in groups.items():
        kernel = torch.stack([kernels[i] for i in indices]).mean(0)
        for strength in (0.1, 1.0):
            pred = ridge(
                kernel, torch.tensor(tr.Target.to_numpy(), device="cuda"), strength
            )
            scores[f"{group}_{strength}"] = (pred * 12).softmax(1).cpu().numpy()
    np.savez_compressed(WORK / f"{name}_{size}.npz", ids=ids[n:], **scores)


def run(fold, models, sizes):
    WORK.mkdir(exist_ok=True, parents=True)
    _, v, t = frames(fold)
    ids = np.concatenate([v.Id, t.Id])
    if fold == 0:
        ref = OUT / "final"
        with np.load(ref / "winner.npz") as z:
            base = np.concatenate([z["validation"], z["test"]])
    else:
        ref = OUT / f"wide_f{fold}_scales"
        with np.load(ref / "predictions.npz") as z:
            base = z["control"]
    assert np.array_equal(pd.read_csv(ref / "validation.csv").Id, v.Id)
    assert np.array_equal(pd.read_csv(ref / "submission_local.csv").Id, t.Id)
    candidates = {}
    for name in models:
        for size in sizes:
            evaluate_model(name, fold, size)
            with np.load(WORK / f"{name}_{size}.npz") as data:
                assert np.array_equal(data["ids"], ids)
                for k in data.files:
                    if k != "ids":
                        candidates.setdefault(k, []).append(data[k])
            print("extracted", name, size, flush=True)
    scores = {"control": base}
    for key, values in candidates.items():
        p = np.mean(values, axis=0)
        scores[key] = p
        scores["mix_" + key] = 0.65 * base + 0.35 * p
    report(WORK / f"fold{fold}", fold, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", type=int)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--sizes", nargs="+", type=int, default=[112, 144])
    args = parser.parse_args()
    run(args.fold, args.models, args.sizes)
