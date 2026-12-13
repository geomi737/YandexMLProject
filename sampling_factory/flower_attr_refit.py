"""Adapt the attribute-conditioned texture model to newly labelled bouquets."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax

from .flower_attributes import infer, network
from .flower_compare import validate_groups
from .flower_fusion4 import texture_scores
from .flower_local import WORK as PREVIOUS
from .flower_refit import adaptation, contextual_crops, pixels, predict
from .flower_stacking import make_folds, predictions
from .flower_sweep import D, frames, save
from .sweep_report import report

WORK = Path("baseline_experiments/flower_attr_refit")
ARCH = "linear800"


def train(tr, v, t):
    frame = pd.concat([tr, v], ignore_index=True)
    ids = np.concatenate([v.Id, t.Id]).astype(str)
    parents = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    groups = parents.loc[v.Id].to_numpy()
    assert set(groups).isdisjoint(parents.loc[tr.Id])
    splits = make_folds(v.Target.to_numpy(), groups, 5)
    n, m = len(tr), len(v)
    splits.append((np.arange(m), np.arange(m, len(ids))))
    state = torch.load(
        PREVIOUS / f"{ARCH}_texture.pt", map_location="cpu", weights_only=True
    )
    assert state["arch"] == ARCH and state["fold"] == 0
    net = network(ARCH)
    net.load_state_dict(state["model"])
    net.eval()
    images = pixels(tr, v, t)
    context = contextual_crops(frame, images)
    targets = torch.tensor(frame.Target.to_numpy(), device="cuda")
    reference = predict(net, images, np.arange(len(frame)), [112])
    partition = np.full(m, -1)
    all_scores = np.empty((len(ids), 12, 30), dtype=np.float32)
    for split, (support, q) in enumerate(splits):
        start = time.monotonic()
        if split < 5:
            partition[q] = split
        fit = np.r_[np.arange(n), n + support]
        fit_ids = frame.Id.to_numpy(dtype=str)[fit]
        path = WORK / f"split_{split}.npz"
        if path.exists():
            with np.load(path) as a:
                assert np.array_equal(a["ids"], ids[q]) and np.array_equal(
                    a["fit"], fit_ids
                )
                all_scores[q] = a["z"]
        else:
            adapted = adaptation(
                net,
                images,
                targets,
                reference,
                np.arange(n),
                n + support,
                epochs=8,
                steps=32,
                seed=360 + split,
                context=context,
            )
            all_scores[q] = infer(
                adapted, images[torch.as_tensor(n + q, device="cuda")]
            )
            if not np.isfinite(all_scores[q]).all():
                raise ValueError("Non-finite predictions")
            if split == 5:
                save(
                    {"arch": ARCH, "model": adapted.state_dict()},
                    WORK / "all_labels.pt",
                )
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, ids=ids[q], fit=fit_ids, z=all_scores[q])
            tmp.replace(path)
        print(split, len(q), round(time.monotonic() - start, 1), flush=True)
    parts = v[["Id"]].assign(source=groups, split=partition)
    validate_groups(v, parts, ["split"])
    parts.to_csv(WORK / "partitions.csv", index=False)
    return all_scores


def evaluate(tr, v, t, raw):
    with predictions(PREVIOUS / "blend", v, t) as p:
        control = p["refit_0.15"]
    with predictions(WORK.parent / "flower_domain5" / "crossfit", v, t) as p:
        routed = p["source_texture_1.0"]
    attr = texture_scores(tr, v, t)
    scores = {"control": control}
    prior = 0.5 * np.log(np.bincount(tr.Target))
    for name, z in [
        ("whole", raw.reshape(len(raw), 3, 2, 2, 30)[:, :, 0].mean((1, 2))),
        ("zoom", raw.mean(1)),
    ]:
        p = softmax(z - prior, axis=1)
        scores[name] = p
        for key, x in [
            ("replace_linear", 0.085 * (p - attr[ARCH])),
            ("replace_pair", 0.17 * (p - attr["pair"])),
            ("add", 0.15 * (p - control)),
        ]:
            for base, ref in [("raw", control), ("routed", routed)]:
                adjusted = (ref + x).clip(min=1e-8)
                scores[f"{base}_{name}_{key}"] = adjusted / adjusted.sum(
                    1, keepdims=True
                )
    report(WORK, 0, scores)


if __name__ == "__main__":
    torch.set_num_threads(2)
    WORK.mkdir(exist_ok=True, parents=True)
    tr, v, t = frames(0)
    evaluate(tr, v, t, train(tr, v, t))
