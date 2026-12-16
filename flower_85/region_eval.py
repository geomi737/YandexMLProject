"""Reproduce the two final checkpoints and compare predeclared decisions on fold 0."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from flower_rethink.train import DATA, ROOT, frames
from sampling_factory.multitask_support import Flowers

from .evaluate import baseline, evaluate
from .regions import EPOCHS, SEED, STEPS, RegionNet, load_images, plan


def views(x):
    for size in (112, 96, 128):
        for view in (x, x[:, :, 6:-6, 6:-6]):
            y = F.interpolate(
                view, size=size, mode="bilinear", antialias=True, align_corners=False
            )
            yield y
            yield y.flip(3)


def expected(tr):
    cols = ["Id", "Target", "bouquet_id", "image_path"]
    pixels = load_images(tr).permute(0, 2, 3, 1).numpy()
    data = b"".join(v.numpy().tobytes() for v in plan(tr, EPOCHS))
    return {
        "seed": SEED,
        "epochs": EPOCHS,
        "fold": 0,
        "rows": len(tr),
        "groups": tr.bouquet_id.nunique(),
        "smoke": False,
        "pixels_sha": hashlib.sha256(memoryview(pixels)).hexdigest(),
        "train_sha": hashlib.sha256(tr[cols].to_csv(index=False).encode()).hexdigest(),
        "schedule_sha": hashlib.sha256(data).hexdigest(),
    }


def restore(folder, variant, tr, shared):
    path = folder / f"epoch_{EPOCHS}.pt"
    cfg = dict(shared, variant=variant)
    if json.loads((folder / "config.json").read_text()) != cfg:
        raise ValueError(f"{variant}: source data or training plan changed")
    manifest = pd.read_csv(folder / "sources.csv")
    pd.testing.assert_frame_equal(
        manifest, tr[["Id", "Target", "bouquet_id", "image_path", "fold"]]
    )
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if (
        ckpt["config"] != cfg
        or ckpt["epoch"] != EPOCHS
        or ckpt["sched"]["last_epoch"] != EPOCHS * STEPS
    ):
        raise ValueError(f"{variant}: incomplete checkpoint")
    model = RegionNet()
    model.load_state_dict(ckpt["model"])
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return model.eval().to("cuda", memory_format=torch.channels_last), digest


@torch.inference_mode()
def predict(model, ds):
    result = []
    for x, _ in DataLoader(ds, batch_size=24):
        batch = [
            model(v.contiguous(memory_format=torch.channels_last))
            for v in views(x.cuda())
        ]
        result.append(torch.stack(batch, 1).cpu().numpy())
    return np.concatenate(result)


def decisions(tr, left, right):
    prior = 0.25 * np.log(np.bincount(tr.Target, minlength=30))
    scores = []
    for z in (left, right):
        if z.shape != (len(left), 12, 30) or not np.isfinite(z).all():
            raise ValueError("Invalid 12-view logits")
        scores.append(softmax(1.4 * (z.astype(np.float64).mean(1) - prior), axis=1))
    a, b = scores
    return {
        "global12": a,
        "region12": b,
        "equal12": 0.5 * (a + b),
        "global1": softmax(left[:, 0], axis=1),
        "region1": softmax(right[:, 0], axis=1),
    }


def historical(control, dn, pair):
    """Report transfers separately. None of these enter the clean comparison."""
    return {
        "reference": control,
        "reference70_pair30": 0.7 * control + 0.3 * pair,
        "reference50_dn25_pair25": 0.5 * control + 0.25 * (dn + pair),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--control", type=Path, default=ROOT / "f85_global_s81")
    parser.add_argument("--region", type=Path, default=ROOT / "f85_region_s81")
    parser.add_argument("--check", type=Path)
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    tr, va, te = frames(0)
    shared = expected(tr)
    ids = np.r_[va.Id, te.Id].astype(str)
    datasets = Flowers(va, DATA / "train"), Flowers(te, DATA / "kaggle_test")
    cache = {"ids": ids, "train_ids": tr.Id.to_numpy(str)}
    for variant, folder in (("global", args.control), ("region", args.region)):
        model, sha = restore(folder, variant, tr, shared)
        z = np.concatenate([predict(model, ds) for ds in datasets])
        del model
        cache[variant] = z
        cache[f"{variant}_sha256"] = sha
        print(variant, sha, z.shape, flush=True)
    if args.check:
        with np.load(args.check / "logits.npz") as prev:
            for key, value in cache.items():
                np.testing.assert_array_equal(prev[key], value)
        print("Exact logit replay", flush=True)
    models = decisions(tr, cache["global"], cache["region"])
    tag = "R18_s81_originals_e800_CutMix14"
    table = evaluate(args.out, va, te, tag, models)
    np.savez_compressed(args.out / "logits.npz", **cache)
    # Keep one named test CSV for the primary clean pair even if it loses.
    row = table.query("model == 'equal12' and subset == 'all'").iloc[0]
    path = args.out / f"submission_{tag}_equal12_f0_BA{row.ba * 100:.2f}.csv"
    export = te.assign(Target=models["equal12"][len(va) :].argmax(1))
    if row.gain <= 0:
        export.to_csv(path, mode="x", index=False)
    pd.testing.assert_frame_equal(pd.read_csv(path), export)
    if args.historical:
        ref = baseline(va, te)
        with np.load(ROOT / "f85_dn_scores/predictions.npz") as dn:
            np.testing.assert_array_equal(dn["ids"], ids)
            np.testing.assert_array_equal(dn["reference"], ref)
            transfer = historical(ref, dn["priority05_s35"], models["equal12"])
        evaluate(args.out / "historical", va, te, tag, transfer)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
