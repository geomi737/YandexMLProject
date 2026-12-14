"""Run two additional detail levels on validation crops of sharp-trained models only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from flower_pyramid.data import ordinary, split

from ..encode import ARCHS
from ..finetune import RUNS, SEED, D, batch_view, checkpoint

EXTRA = Path("baseline_experiments/r2_tta_sharp")


@torch.inference_mode()
def extra(arch, fold, pixels, tr, va, out):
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
    with np.load(base / "sharp.npz") as cache:
        if (
            not np.array_equal(cache["ids"][: len(va)], va.Id)
            or not np.array_equal(cache["train_ids"], tr.Id)
            or cache["checkpoint"].item() != parent
        ):
            raise ValueError("Incompatible validation cache")
        reference = cache["logits"][: len(va)]
        np.testing.assert_allclose(
            cache["log_counts"], np.log(np.bincount(tr.Target, minlength=30))
        )

    def score(factor, flip=False):
        logits = []
        for x in pixels.split(48):
            f = torch.full((len(x),), factor, device="cuda")
            with torch.autocast("cuda", torch.bfloat16):
                logits.append(
                    model(batch_view(x, "base_flip" if flip else "base", f)).float()
                )
        return torch.cat(logits).cpu().numpy()

    # Check all original crop logits before reusing the previous six and two views.
    check = score(1.0)
    print(
        arch,
        fold,
        "base max logit drift",
        abs(check - reference[:, 0]).max(),
        flush=True,
    )
    np.testing.assert_allclose(check, reference[:, 0], atol=1.0e-4, rtol=0.0)
    z = np.stack(
        [score(k, flip) for k in (1.25, 0.75) for flip in (False, True)], axis=1
    )
    if not np.isfinite(z).all():
        raise ValueError("Invalid scores")
    np.savez(
        out / f"{arch}_f{fold}.npz",
        ids=va.Id.to_numpy(dtype=str),
        logits=z,
        levels=[1.25, 1.25, 0.75, 0.75],
        parent=parent,
    )
    print(arch, fold, z.shape, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EXTRA)
    out = parser.parse_args().out
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic = True
    for fold in (0, 1, 2):
        tr, va = split(D, fold)
        pixels = torch.as_tensor(ordinary(D, va.Id, "train", 112), device="cuda")
        for arch in (*ARCHS, "wide") if fold == 0 else ("wide",):
            extra(arch, fold, pixels, tr, va, out)


if __name__ == "__main__":
    main()
