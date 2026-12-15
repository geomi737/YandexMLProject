"""Transfer four patch origins to the original Round 5 zoom branch without refitting."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from round2_upgrade.duel.run import checked
from round2_upgrade.finetune import checkpoint
from round2_upgrade.score import saved
from round2_upgrade.style.replay import median_zoom, rebuild
from round2_upgrade.style.zoom import logits
from sampling_factory.flower_bilinear import Crops
from sampling_factory.flower_domain5 import metadata, source_gate
from sampling_factory.flower_pool import views
from sampling_factory.flower_sweep import frames

from .score import check_group
from .train import ROOT, shift
from .train import frames as checked_frames


@torch.inference_mode()
def dense(va, te, raw, out):
    models = [checkpoint(0, arch)[0].eval() for arch in ("parallel", "se800")]
    sources = (Crops(va, "train", False), Crops(te, "kaggle_test", False))
    blocks = []
    for k, size in enumerate((96, 112, 128)):
        start = monotonic()
        parts = []
        for ds in sources:
            ds.size = size
            for x, _ in DataLoader(ds, batch_size=24):
                x = x.cuda()
                if not parts:
                    for m, model in enumerate(models):
                        original = logits(model, x).cpu().numpy()
                        np.testing.assert_allclose(
                            original, raw[: len(x), m, k], atol=1e-5
                        )
                enlarged = TF.affine(
                    x,
                    0,
                    [0, 0],
                    1.2,
                    [0.0, 0.0],
                    interpolation=InterpolationMode.BILINEAR,
                )
                inputs = []
                for d in ((0, 1), (1, 0), (1, 1)):
                    for img in (x, enlarged):
                        v = shift(img, d)
                        inputs.extend([v, v.flip(-1)])
                batch = torch.cat(inputs).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", torch.bfloat16):
                    scores = [
                        torch.cat(
                            [net(chunk).float() for chunk in batch.split(72)]
                        ).reshape(3, 4, len(x), 30)
                        for net in models
                    ]
                parts.append(
                    torch.stack(scores, 2).permute(3, 2, 0, 1, 4).cpu().numpy()
                )
        z = np.concatenate(parts)
        if z.shape != (len(va) + len(te), 2, 3, 4, 30) or not np.isfinite(z).all():
            raise ValueError("Invalid shifted logits")
        blocks.append(z)
        np.savez_compressed(
            out / f"size{size}.npz", z=z, ids=np.r_[va.Id, te.Id].astype(str)
        )
        print(size, round(monotonic() - start, 1), "seconds", flush=True)
    return np.stack(blocks, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    tr, va, te = frames(0)
    train, valid, test = checked_frames(0)
    np.testing.assert_array_equal(tr.Id, train.Id)
    np.testing.assert_array_equal(va.Id, valid.Id)
    np.testing.assert_array_equal(te.Id, test.Id)
    ids = np.r_[va.Id, te.Id]
    prior = 0.75 * np.log(np.bincount(tr.Target))
    raw = views(0, ids)[:, :, :, [0, 1, 6, 7]]
    whole = checked(ROOT / "flower_views3/fold0", va, te, "control")
    light = checked(ROOT / "flower_color/fixed", va, te, "all")
    gate = source_gate(metadata(tr, va, te)[3]["standard"])
    reference = saved("flower_round5/fixed", va, te)
    control = median_zoom(raw, prior)
    replay = rebuild(whole, control, light, gate)
    np.testing.assert_allclose(replay, reference, atol=2e-6)
    np.testing.assert_array_equal(replay.argmax(1), reference.argmax(1))
    args.out.mkdir(exist_ok=False, parents=True)
    if args.cache:
        blocks = []
        for size in (96, 112, 128):
            with np.load(args.cache / f"size{size}.npz") as pack:
                np.testing.assert_array_equal(pack["ids"], ids)
                z = pack["z"]
                if z.shape != (len(ids), 2, 3, 4, 30) or not np.isfinite(z).all():
                    raise ValueError(f"Bad cached logits, size {size}")
                blocks.append(z)
        extra = np.stack(blocks, 2)
    else:
        extra = dense(va, te, raw, args.out)
    combined = np.concatenate([raw[:, :, :, None], extra], axis=3)
    branches = {
        "control": control,
        "mean4_median12": median_zoom(combined.mean(3), prior),
        "median48": median_zoom(combined, prior),
    }
    full = {k: rebuild(whole, p, light, gate) for k, p in branches.items()}
    tables = [
        check_group(args.out, valid, te, "zoom", branches),
        check_group(args.out, valid, te, "fixed", full),
    ]
    for k, p in full.items():
        if (
            k != "control"
            and tables[1].query("model == @k and subset == 'all'").gain.item() > 0
        ):
            te.assign(Target=p[len(va) :].argmax(1)).to_csv(
                args.out / f"submission_round5_fixed_f0_zoom_four_origins_{k}.csv",
                mode="x",
                index=False,
            )
    pd.concat(tables, ignore_index=True).to_csv(
        args.out / "round5.csv", index=False, mode="x", float_format="%.8f"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
