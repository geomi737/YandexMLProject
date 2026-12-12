"""Re-estimate BatchNorm statistics on original training flowers and on each source domain."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Subset

from .evaluate_multitask import load_run
from .flower_stacking import predictions, visual_context
from .flower_sweep import BASE, OUT, D, Flowers, build, frames
from .sweep_report import report

WORK = Path("baseline_experiments/flower_norm")


@torch.no_grad()
def recalibrate(model, data, indices):
    model = copy.deepcopy(model).eval()
    layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for layer in layers:
        layer.reset_running_stats()
        layer.train()
    rng = np.random.default_rng(216)
    seen = 0
    for x, _ in DataLoader(
        Subset(data, rng.permutation(indices).tolist()), batch_size=32
    ):
        for layer in layers:
            layer.momentum = len(x) / (seen + len(x))
        seen += len(x)
        x = x.cuda(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.bfloat16):
            model(x)
    return model.eval()


@torch.inference_mode()
def evaluate(model, loaders):
    parts = []
    for loader in loaders:
        z = []
        for x, _ in loader:
            x = x.cuda(memory_format=torch.channels_last)
            with torch.autocast("cuda", torch.bfloat16):
                z.append(
                    ((model(x).float() + model(x.flip(3)).float()) / 2).cpu().numpy()
                )
        parts.append(np.concatenate(z))
    return np.concatenate(parts)


def source_probability(tr, v, t):
    rgb = np.array(
        [
            visual_context(D / folder / (i + ".jpg"))
            for frame, folder in [(tr, "train"), (v, "train"), (t, "kaggle_test")]
            for i in frame.Id
        ]
    )
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=400))
    clf.fit(rgb[: len(tr)], tr.dataset_tag.eq("standard"))
    return clf.predict_proba(rgb[len(tr) :])[:, 1, None]


def run(fold):
    torch.set_num_threads(3)
    tr, v, t = frames(fold)
    folder = WORK / f"fold{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    ref = OUT / ("final" if fold == 0 else f"wide_f{fold}_scales")
    with predictions(ref, v, t) as p:
        base = p["half_se800_prior_only" if fold == 0 else "control"]
    gate = source_probability(tr, v, t)
    held = (gate[: len(v), 0] > 0.5) == v.dataset_tag.eq("standard")
    print("source accuracy", float(held.mean()), flush=True)
    np.savez_compressed(
        folder / "domain.npz", prob=gate, ids=np.concatenate([v.Id, t.Id]).astype(str)
    )
    prior = np.log(np.bincount(tr.Target))
    scores = {"control": base}
    outputs = {}
    for name in ["parallel", "se800"] if fold == 0 else [f"wide_f{fold}"]:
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
        model = model.cuda().to(memory_format=torch.channels_last).eval()
        for kind in kinds:
            model.load_state_dict(states[kind])
            for size in (112, 144):
                train = Flowers(tr, D / "train", image_size=size)
                loaders = [
                    DataLoader(Flowers(frame, D / f, image_size=size), batch_size=32)
                    for frame, f in [(v, "train"), (t, "kaggle_test")]
                ]
                raw = evaluate(model, loaders)
                logits = {"original": raw}
                for dom in ("all", "standard", "new_bouquet"):
                    idx = (
                        np.arange(len(tr))
                        if dom == "all"
                        else np.flatnonzero(tr.dataset_tag.eq(dom))
                    )
                    adapted = recalibrate(model, train, idx)
                    logits[dom] = evaluate(adapted, loaders)
                logits["gated"] = (
                    gate * logits["standard"] + (1 - gate) * logits["new_bouquet"]
                )
                for key, z in list(logits.items()):
                    if key != "original":
                        logits["half_" + key] = (raw + z) / 2
                for key, z in logits.items():
                    outputs.setdefault(key, []).append(z)
                print(name, kind, size, flush=True)
    for k, z in outputs.items():
        p = np.mean([softmax(a - 0.5 * prior, axis=1) for a in z], axis=0)
        scores[k] = p
        scores["mix_" + k] = 0.6 * base + 0.4 * p
    report(folder, fold, scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fold", type=int)
    run(p.parse_args().fold)
