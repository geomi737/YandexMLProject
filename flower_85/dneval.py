"""Use the final training step only. Test inference never reads validation targets."""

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

from flower_rethink.train import DATA
from round2_upgrade.team.priority import correct, membership
from sampling_factory.multitask_support import Flowers

from .dense.model import build
from .dntrain import EPOCHS, INPUTS, SEED, STEPS, validate
from .evaluate import baseline, evaluate


def representations(x):
    zoom = F.interpolate(x, size=119, mode="bilinear", align_corners=False)[
        :, :, 3:115, 3:115
    ]
    small = F.interpolate(
        x, size=96, mode="bilinear", align_corners=False, antialias=True
    )
    for view in (x, zoom, small):
        yield view
        yield view.flip(3)


def restore(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    if (
        cfg["input_hashes"] != list(INPUTS.values())
        or cfg["fold"] != 0
        or cfg["smoke"]
        or cfg["seed"] != SEED
        or cfg["epochs"] != EPOCHS
        or ckpt["epoch"] != EPOCHS
        or ckpt["scheduler"]["last_epoch"] != EPOCHS * STEPS
    ):
        raise ValueError(
            "Expected the last checkpoint of the full schedule on folds 1+2"
        )
    model = build(seed=SEED)
    model.load_state_dict(ckpt["model"])
    return model.eval().to("cuda", memory_format=torch.channels_last)


@torch.inference_mode()
def predict(model, frame, folder):
    dataset = Flowers(frame, DATA / folder, None, image_size=112)
    result = []
    for x, _ in DataLoader(dataset, batch_size=24):
        scores = []
        for view in representations(x.cuda()):
            z, aux = model(
                view.contiguous(memory_format=torch.channels_last), return_aux=True
            )
            scores.append(torch.cat([z, aux["object_type"]], dim=1))
        result.append(torch.stack(scores, 1).cpu().numpy())
    return np.concatenate(result)


def candidates(tr, scores, ref):
    if scores.shape != (len(ref), 6, 36) or not np.isfinite(scores).all():
        raise ValueError("Unexpected view layout")
    z = scores[:, :, :30].astype(np.float64)
    aux = softmax(scores[:, :, 30:], axis=2).mean(1)
    attr = pd.factorize(tr.object_type, sort=True)[0]
    stats = membership(tr.assign(type_id=attr))
    # Two distinct recipes fixed before the checkpoint is evaluated.
    priority = correct(softmax(z, axis=2).mean(1), aux, stats, alpha=0.5, s=3.5)
    # The sampler raises the training frequencies to 1 - 0.75.
    residual_prior = 0.25 * np.log(np.bincount(tr.Target, minlength=30))
    adjusted = softmax(1.4 * (z.mean(1) - residual_prior), axis=1)
    return {
        "reference": ref,
        "plain": softmax(z[:, 0], axis=1),
        "priority05_s35": priority,
        "prior025": adjusted,
        "ref75_dn25_prior025": 0.75 * ref + 0.25 * adjusted,
        "ref75_dn25_priority05_s35": 0.75 * ref + 0.25 * priority,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--check", type=Path, help="Verify against an earlier evaluation"
    )
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    tr, _, va, te = validate()
    ref = baseline(va, te)
    net = restore(args.weights)
    z = np.concatenate((predict(net, va, "train"), predict(net, te, "kaggle_test")))
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    ids = np.r_[va.Id, te.Id].astype(str)
    if args.check:
        with np.load(args.check / "logits.npz") as pack:
            np.testing.assert_array_equal(pack["ids"], ids)
            np.testing.assert_array_equal(pack["sha256"], digest)
            np.testing.assert_allclose(pack["z"], z, rtol=0, atol=1e-5)
    evaluate(args.out, va, te, "DN121_112_s43_R2_e800_tta6", candidates(tr, z, ref))
    np.savez_compressed(args.out / "logits.npz", z=z, ids=ids, sha256=digest)
    (args.out / "config.json").write_text(
        json.dumps({"sha256": digest, "seed": SEED, "epoch": EPOCHS})
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
