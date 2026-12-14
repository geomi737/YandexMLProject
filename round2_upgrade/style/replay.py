"""Rebuild Round 5 fixed and swap its median-zoom predictions only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from flower_pyramid.data import split
from round2_upgrade.duel.residual import evaluate_group, normalize
from round2_upgrade.duel.run import checked
from round2_upgrade.score import DATA, ROOT, saved
from sampling_factory.flower_domain5 import metadata, source_gate
from sampling_factory.flower_pool import views
from sampling_factory.flower_sweep import frames

from .train import ARCHS
from .zoom import MODES, SIZES, ZOOM


def median_zoom(z, prior):
    centered = z - z.mean(-1, keepdims=True)
    m = np.median(centered.reshape(len(z), z.shape[1], -1, 30), axis=2)
    return softmax(m - prior, axis=2).mean(1)


def rebuild(whole, zoom, light, gate):
    raw = (whole + zoom) / 2
    correction = normalize(raw + gate * (whole - zoom)) - raw
    base = sum(
        weight * normalize(p.clip(min=1e-8) ** 1.4)
        for weight, p in zip((0.375, 0.375, 0.25), (whole, zoom, light), strict=True)
    )
    return normalize(base + correction)


def proposals(folder, ids, prior):
    raw = views(0, ids)[:, :, :, [0, 1, 6, 7]]
    scores = {"control": median_zoom(raw, prior)}
    for mode in MODES:
        blocks = []
        for size in SIZES:
            with np.load(folder / f"size{size}.npz") as pack:
                np.testing.assert_array_equal(pack["ids"], ids)
                blocks.append(np.stack([pack[f"{arch}_{mode}"] for arch in ARCHS], 1))
        scores[mode] = median_zoom(np.stack(blocks, 2), prior)
    scores["style_focus"] = 0.5 * (scores["style"] + scores["focus"])
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ZOOM)
    parser.add_argument("--out", type=Path, default=ROOT / "r2_style_replay")
    args = parser.parse_args()
    tr, va, te = frames()
    train, valid = split(DATA, 0)
    np.testing.assert_array_equal(train.Id, tr.Id)
    np.testing.assert_array_equal(valid.Id, va.Id)
    ids = np.r_[va.Id, te.Id]
    prior = 0.75 * np.log(np.bincount(tr.Target))
    components = proposals(args.input, ids, prior)
    whole = checked(ROOT / "flower_views3/fold0", va, te, "control")
    light = checked(ROOT / "flower_color/fixed", va, te, "all")
    gate = source_gate(metadata(tr, va, te)[3]["standard"])
    scores = {key: rebuild(whole, p, light, gate) for key, p in components.items()}
    reference = saved("flower_round5/fixed", va, te)
    np.testing.assert_allclose(scores["control"], reference, atol=2e-6)
    np.testing.assert_array_equal(scores["control"].argmax(1), reference.argmax(1))
    print("Round 5 max drift", np.abs(scores["control"] - reference).max())
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for key, predictions in (("zoom_only", components), ("fixed_replace_zoom", scores)):
        name = f"R18_f0_{key}_median12"
        evaluate_group(name, valid, te, predictions, args.out)
        folder = args.out / name
        rows.append(
            pd.read_csv(folder / "scores.csv")
            .merge(pd.read_csv(folder / "paired.csv"), how="left", validate="1:1")
            .assign(experiment=key)
        )
    pd.concat(rows, ignore_index=True).to_csv(
        args.out / "replay.csv", mode="x", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
