"""Reproduce the two final heads, score equal inputs and measure transfer separately."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from flower_rethink.train import DATA, ROOT, frames
from sampling_factory.multitask_support import Flowers

from ..dneval import representations
from ..evaluate import baseline
from ..standard.score import report
from .mine import digest, teacher
from .train import (
    COUNT,
    MINED,
    SEED,
    STEPS,
    CrossScale,
    reviewed,
    sample,
    signature,
    stem,
    verify,
)


def load(tr, extra, args):
    plan = sample(tr, extra, STEPS)
    updates = {}
    if args.reviewed:
        plan, updates = reviewed(plan, extra, len(tr))
    net, sha = teacher(tr, "region")
    cfg = {
        "seed": SEED,
        "steps": STEPS,
        "smoke": False,
        "teacher": sha,
        "schedule": signature(plan),
        "selected": digest(args.mined / "selected.csv"),
        **updates,
    }
    weights = args.run / "heads.pt"
    ckpt = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    log = pd.read_csv(args.run / "history.csv")
    np.testing.assert_array_equal(log.step, np.arange(1, STEPS + 1))
    if (
        ckpt["config"] != cfg
        or cfg != json.loads((args.run / "config.json").read_text())
        or not np.isfinite(log.values).all()
    ):
        raise ValueError("Wrong student run")
    backbone = stem(net)
    base = CrossScale(net).to("cuda", memory_format=torch.channels_last).eval()
    heads = [base]
    for arm in ("template", "mined"):
        head = copy.deepcopy(base)
        head.load_state_dict(ckpt[arm])
        heads.append(head.eval())
    return backbone, heads, plan, cfg


@torch.inference_mode()
def predict(frame, folder, backbone, heads):
    ds = Flowers(frame[["Id"]], DATA / folder, image_size=112)
    batches = []
    for i, (x, _) in enumerate(DataLoader(ds, batch_size=24)):
        outputs = []
        for view in representations(x.cuda()):
            h = backbone(view.contiguous(memory_format=torch.channels_last))
            outputs.append(torch.stack([head(h)[0] for head in heads], 1))
        batches.append(torch.stack(outputs, 2).cpu().numpy())
        if i % 16 == 0:
            print(folder, i * 24 + len(x), "of", len(ds), flush=True)
    return np.concatenate(batches)


def prior(tr, plan):
    # Both arms have identical labels. Count each of the last four slots at half weight.
    y = tr.Target.to_numpy()[plan[0]]
    w = np.ones(y.shape)
    w[:, -COUNT:] = 0.5
    counts = np.bincount(y.ravel(), weights=w.ravel(), minlength=30)
    if (counts <= 0).any():
        raise ValueError("Unrepresented class")
    return np.log(counts / counts.mean())


def choices(tr, plan, z):
    if z.shape[1:] != (3, 6, 30) or not np.isfinite(z).all():
        raise ValueError("Wrong shape or non-finite logits")
    original, template, mined = z.astype(float).mean(2).transpose(1, 0, 2)
    original -= 0.25 * np.log(np.bincount(tr.Target, minlength=30))
    bias = prior(tr, plan)
    return {
        "template": softmax(1.4 * (template - bias), axis=1),
        "mined": softmax(1.4 * (mined - bias), axis=1),
        "original": softmax(1.4 * original, axis=1),
    }


def transfer(control, scores):
    a, b = scores["template"], scores["mined"]
    change = (np.log(b.clip(min=1e-12)) - np.log(a.clip(min=1e-12))).clip(-1, 1)
    return {
        "reference": control,
        "mined_delta25": softmax(
            np.log(control.clip(min=1e-12)) + 0.25 * change, axis=1
        ),
        "template25": 0.75 * control + 0.25 * a,
        "mined25": 0.75 * control + 0.25 * b,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", type=Path, default=ROOT / "f85_mine_train")
    p.add_argument("--mined", type=Path, default=MINED)
    p.add_argument("--check", type=Path)
    p.add_argument(
        "--reviewed",
        type=Path,
        help="Use reviewed labels and verify the same control against this unfiltered scoring directory",
    )
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    tr, va, te = frames(0)
    extra = verify(tr, args.mined)
    backbone, heads, plan, cfg = load(tr, extra, args)
    z = np.concatenate(
        [
            predict(f, d, backbone, heads)
            for f, d in [(va, "train"), (te, "kaggle_test")]
        ]
    )
    cache = {
        "ids": np.r_[va.Id, te.Id].astype(str),
        "train_ids": tr.Id.to_numpy(str),
        "extra_ids": extra.Id.to_numpy(str),
        "z": z,
        "sha256": digest(args.run / "heads.pt"),
    }
    if args.check:
        with np.load(args.check / "logits.npz") as prev:
            for name, value in cache.items():
                np.testing.assert_array_equal(prev[name], value)
        print("Exact replay", flush=True)
    with np.load(ROOT / "f85_pair_scores/logits.npz") as previous:
        np.testing.assert_array_equal(previous["ids"], cache["ids"])
        np.testing.assert_allclose(
            z[:, 0, [0, 1]], previous["region"][:, [0, 1]], rtol=0, atol=1e-5
        )
    models = choices(tr, plan, z)
    tag = f"R18_cross48_pair{len(extra)}_s{SEED}_{STEPS}steps_6tta"
    if args.reviewed:
        tag += f"_kept{cfg['retained']}"
        with np.load(args.reviewed / "logits.npz") as old:
            for key in ["ids", "train_ids", "extra_ids"]:
                np.testing.assert_array_equal(old[key], cache[key])
            np.testing.assert_array_equal(old["z"][:, :2], z[:, :2])
            old_scores = choices(tr, plan, old["z"])
        print("Original and matched control reproduced exactly", flush=True)
    report(args.out, va, te, tag, models)
    np.savez_compressed(args.out / "logits.npz", **cache)
    if args.reviewed:
        from ..evaluate import evaluate

        evaluate(
            args.out / "filter",
            va,
            te,
            tag,
            {"automatic": old_scores["mined"], "reviewed": models["mined"]},
        )
    report(
        args.out / "transfer",
        va,
        te,
        "R5Patch_" + tag,
        transfer(baseline(va, te), models),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
