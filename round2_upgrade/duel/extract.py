"""Cache pooled embeddings of the restored-pseudo, variable-sharpness networks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flower_pyramid.data import ordinary, split

from ..encode import ARCHS
from ..finetune import RUNS, SEED, D, batch_view, checkpoint


@torch.inference_mode()
def encode(arch, fold, pixels, n, ids, out):
    base = RUNS / f"{arch}_f{fold}"
    model, parent = checkpoint(fold, arch)
    saved = torch.load(base / "sharp.pt", map_location="cpu", weights_only=True)
    expected = {
        "arch": arch,
        "fold": fold,
        "mode": "sharp",
        "parent": parent,
        "seed": SEED,
        "steps": 256,
    }
    if not expected.items() <= saved.items():
        raise ValueError(f"Unexpected checkpoint {base}")
    model.load_state_dict(saved["model"])
    model.eval()
    with np.load(base / "sharp.npz") as prev:
        np.testing.assert_array_equal(prev["train_ids"], ids[:n])
        np.testing.assert_array_equal(prev["ids"], ids[n:])
        np.testing.assert_array_equal(prev["checkpoint"], parent)
        control = prev["logits"][:, :2]
    pooled = []

    def capture(_, args):
        pooled.append(args[0].float().cpu())

    last = model.fc if arch == "wide" else model.backbone.fc
    hook = last.register_forward_pre_hook(capture)

    def one(factor, flip):
        scores = []
        pooled.clear()
        for x in pixels.split(48):
            f = torch.full((len(x),), factor, device="cuda")
            with torch.autocast("cuda", torch.bfloat16):
                scores.append(
                    model(batch_view(x, "base_flip" if flip else "base", f)).float()
                )
        return torch.cat(scores).cpu().numpy(), torch.cat(pooled).numpy()

    try:
        regular, soft = [], []
        for factor, results in [(1.0, regular), (0.75, soft)]:
            for flip in (False, True):
                results.append(one(factor, flip))
    finally:
        hook.remove()

    def logits(pair):
        return np.stack([z[n:] for z, _ in pair], axis=1)

    def vectors(pair):
        return np.mean([x for _, x in pair], axis=0)

    # Different alignment of first/last partial GPU batches can affect rounding.
    delta = np.abs(logits(regular) - control)
    print(arch, fold, "mean abs drift", delta.mean(), "max", delta.max(), flush=True)
    if not np.isfinite(delta).all() or delta.mean() > 0.001 or delta.max() > 0.15:
        raise ValueError("Prediction drift against sharpness-trained model")
    np.savez(
        out / f"{arch}_f{fold}.npz",
        ids=ids,
        raw=vectors(regular),
        soft=vectors(soft),
        z=logits(soft),
        parent=parent,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--folds", nargs="+", type=int, choices=(0, 1, 2), default=(0, 1, 2)
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic = True
    test = pd.read_csv(D / "kaggle_test/sample_submission.csv")
    train = pd.read_csv(D / "train.csv")
    raw = np.concatenate(
        [ordinary(D, train.Id, "train", 112), ordinary(D, test.Id, "kaggle_test", 112)]
    )
    index = pd.Index(np.r_[train.Id, test.Id])
    if not index.is_unique:
        raise ValueError("Repeated IDs")
    for fold in args.folds:
        tr, va = split(D, fold)
        ids = np.r_[tr.Id, va.Id, test.Id].astype(str)
        pos = index.get_indexer(ids)
        if (pos < 0).any():
            raise ValueError("Missing crops")
        pixels = torch.as_tensor(raw[pos], device="cuda")
        for arch in ARCHS if fold == 0 else ("wide",):
            encode(arch, fold, pixels, len(tr), ids, args.out)
        del pixels


if __name__ == "__main__":
    main()
