"""Verify the paired training plan, replay both backbones and assess extra crops."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from flower_rethink.train import DATA, ROOT, frames
from sampling_factory.flower_bilinear import Bilinear
from sampling_factory.multitask_support import Flowers

from ..evaluate import baseline, evaluate
from ..region_eval import predict
from ..regions import EPOCHS, RegionNet
from .adapt import BUDGET, SEED, draws, verify_images


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_run(folder, tr, extra):
    a, b = draws(tr, extra, BUDGET)
    with np.load(folder / "plan.npz") as plan:
        np.testing.assert_array_equal(plan["ids"], np.r_[tr.Id, extra.Id])
        np.testing.assert_array_equal(plan["template"], a.numpy())
        np.testing.assert_array_equal(plan["repeat"], b.numpy())


def restore(path, variant, arm, sha):
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    expected = {
        "steps": BUDGET,
        "variant": variant,
        "seed": SEED,
        "source": sha,
        "arm": arm,
        "smoke": False,
    }
    if ckpt["config"] != expected:
        raise ValueError(f"{variant}/{arm}: wrong inputs or budget")
    model = Bilinear(RegionNet().encoder, False)
    model.load_state_dict(ckpt["weights"])
    return model.eval().to("cuda", memory_format=torch.channels_last)


def comparison(cache, tr):
    prior = 0.5 * np.log(np.bincount(tr.Target, minlength=30))
    models = {}
    for arm in ("template", "repeat"):
        for variant in ("global", "region"):
            key = arm + "_" + variant
            z = cache[key]
            if z.shape != (len(cache["ids"]), 12, 30) or not np.isfinite(z).all():
                raise ValueError("Invalid repeat predictions")
            models[key] = softmax(1.4 * (z.astype(float).mean(1) - prior), axis=1)
        models[arm] = (models[arm + "_global"] + models[arm + "_region"]) / 2
    return {
        name: models[name]
        for name in (
            "template",
            "repeat",
            "template_global",
            "repeat_global",
            "template_region",
            "repeat_region",
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pair", type=Path, default=ROOT / "f85_pair_scores")
    parser.add_argument("--check", type=Path)
    parser.add_argument("--control", type=Path, default=ROOT / "f85_global_s81")
    parser.add_argument("--region", type=Path, default=ROOT / "f85_region_s81")
    parser.add_argument(
        "--adapt-global", type=Path, default=ROOT / "f85_repadapt_global"
    )
    parser.add_argument(
        "--adapt-region", type=Path, default=ROOT / "f85_repadapt_region"
    )
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    tr, va, te = frames(0)
    extra = verify_images()
    ids = np.r_[va.Id, te.Id].astype(str)
    data = (Flowers(va, DATA / "train"), Flowers(te, DATA / "kaggle_test"))
    cache = {
        "ids": ids,
        "train_ids": tr.Id.to_numpy(str),
        "extra_ids": extra.Id.to_numpy(str),
    }
    for variant, source, folder in (
        ("global", args.control, args.adapt_global),
        ("region", args.region, args.adapt_region),
    ):
        sha = digest(source / f"epoch_{EPOCHS}.pt")
        with np.load(args.pair / "logits.npz") as pack:
            np.testing.assert_array_equal(pack["ids"], ids)
            np.testing.assert_array_equal(pack[variant + "_sha256"], sha)
        verify_run(folder, tr, extra)
        for arm in ("template", "repeat"):
            path = folder / (arm + ".pt")
            net = restore(path, variant, arm, sha)
            key = arm + "_" + variant
            cache[key] = np.concatenate([predict(net, ds) for ds in data])
            cache[key + "_sha256"] = digest(path)
            print(key, cache[key + "_sha256"], flush=True)
            del net
    if args.check:
        with np.load(args.check / "logits.npz") as pack:
            for name, value in cache.items():
                np.testing.assert_array_equal(pack[name], value)
        print("Exact repeat replay", flush=True)
    tag = "R18_s81_Bilinear768_255crops_12tta"
    models = comparison(cache, tr)
    evaluate(args.out, va, te, tag, models)
    np.savez_compressed(args.out / "logits.npz", **cache)
    with np.load(args.pair / "predictions.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], ids)
        pair = pack["equal12"]
    evaluate(
        args.out / "original",
        va,
        te,
        tag,
        {
            "original": pair,
            "template": models["template"],
            "repeat": models["repeat"],
            "pair50_repeat50": 0.5 * (pair + models["repeat"]),
        },
    )
    if args.historical:
        ref = baseline(va, te)
        evaluate(
            args.out / "historical",
            va,
            te,
            tag,
            {
                "reference": ref,
                "reference70_template30": 0.7 * ref + 0.3 * models["template"],
                "reference70_repeat30": 0.7 * ref + 0.3 * models["repeat"],
            },
        )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
