"""Filter training fragments by classifier agreement and bouquet composition."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .bags import build_groups
from .train import DATA, ROOT, PatchNet, form_map, frames, pixels, sample


def restore(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    weights = ck.pop("model")
    net = PatchNet(
        weights["filters"],
        torch.tensor([cls for cls, _ in ck["forms"]]),
        deep=ck["mode"] == "deep",
        dense=ck["mode"] == "dense",
    )
    net.load_state_dict(weights)
    return net.to("cuda", memory_format=torch.channels_last).eval(), ck


@torch.inference_mode()
def teachers(folders, tr):
    models, hashes = [], []
    for mode, folder in zip(("flat", "bags"), folders, strict=True):
        path = folder / f"{mode}.pt"
        net, config = restore(path)
        if (
            config["mode"] != mode
            or config["fold"] != 0
            or config["forms"] != form_map(tr)[2]
        ):
            raise ValueError(f"Incorrect checkpoint {path}")
        with np.load(folder / f"{mode}.npz") as pack:
            np.testing.assert_array_equal(pack["train_ids"], tr.Id)
            np.testing.assert_array_equal(pack["sampling"], config["sampling"])
        models.append(net)
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    return models, hashes


@torch.inference_mode()
def score(models, candidates):
    result = []
    for start in range(0, len(candidates), 96):
        x, wh = pixels(
            candidates.Id.iloc[start : start + 96],
            (ROOT / "sweep_v2/pseudo_images").resolve(),
        )
        raw = sample(x, wh)
        zoom = sample(x, wh, zoom=1.15).flip(3)
        scores = []
        with torch.autocast("cuda", torch.bfloat16):
            for model in models:
                z, _ = model(torch.cat([raw, zoom]), False)
                scores.extend(z.softmax(1).chunk(2))
        result.append(torch.stack(scores, 1).cpu().numpy())
    return np.concatenate(result)


def select(candidates, p, pools, weight):
    """Keep at most two non-annotated fragments for each bouquet and species."""
    if p.shape != (len(candidates), 4, 30) or p.min() < 0:
        raise ValueError("Invalid probabilities")
    np.testing.assert_allclose(p.sum(2), 1.0, atol=1e-5)
    scores = p.mean(1)
    top = scores.argmax(1)
    support = np.empty(len(p), dtype=float)
    for group, index in enumerate(pools):
        support[index] = weight[group, top[index]]
    confidence = scores.max(1)
    keep = (support > 0) & (confidence >= 0.60) & (p.argmax(2) == top[:, None]).all(1)
    info = candidates.assign(Target=top, confidence=confidence, weak=support < 1)
    chosen = (
        info[keep]
        .sort_values("confidence", ascending=False, kind="stable")
        .groupby(["bouquet_id", "Target"])
        .head(2)
    )
    return chosen, scores[chosen.index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", nargs=2, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    tr, va, _ = frames(0)
    candidates, pools, weight = build_groups(
        tr,
        pd.read_csv(ROOT / "sweep_v2/candidates.csv"),
        pd.read_csv(DATA / "train_bouquet_composition.csv"),
        pd.read_csv(DATA / "classes.csv"),
    )
    pd.testing.assert_frame_equal(
        candidates, pd.read_csv(args.teachers[1] / "candidate_ids.csv")
    )
    models, hashes = teachers(args.teachers, tr)
    args.out.mkdir(parents=True, exist_ok=False)
    p = score(models, candidates)
    chosen, target = select(candidates, p, pools, weight)
    if chosen.empty or set(chosen.bouquet_id) & set(va.bouquet_id):
        raise ValueError("Empty or contaminated selection")
    chosen.to_csv(args.out / "selected.csv", index=False, mode="x")
    np.savez_compressed(
        args.out / "predictions.npz",
        ids=candidates.Id.to_numpy(str),
        p=p,
        teachers=hashes,
    )
    np.savez_compressed(
        args.out / "labels.npz",
        ids=chosen.Id.to_numpy(str),
        target=target,
        teachers=hashes,
        train_ids=tr.Id.to_numpy(str),
    )
    print(
        "Selected, groups, species, catalog-only",
        len(chosen),
        chosen.bouquet_id.nunique(),
        chosen.Target.nunique(),
        chosen.weak.sum(),
    )


if __name__ == "__main__":
    main()
