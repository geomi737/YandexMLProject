"""Separate Fourier evidence, radial statistics and centring under the same penalty."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from flower_pyramid.evaluate import evaluate

from .extract import DATA, ROOT, SIZE, channels, frames, spectrum
from .fit import gram, ridge


def radial_only(rings):
    # Each of three annuli has 4x3 coherence, 3x17 power and 4x3 radial statistics.
    return rings.reshape(len(rings), 3, 75)[:, :, -12:].reshape(len(rings), 36)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    tr, va, _ = frames()
    ids = np.r_[tr.Id, va.Id].astype(str)
    with np.load(args.root / "rings.npz") as pack:
        np.testing.assert_array_equal(pack["ids"][: len(ids)], ids)
        low = pack["low"][: len(ids)]
        rings = pack["rings"][: len(ids)]
    table = pd.read_csv(args.root / "fit/inner.csv")
    row = table.loc[table.selected & table.ring_fraction.gt(0)].iloc[0]
    out = args.root / "ablation"
    out.mkdir()
    middle = np.ones(2, dtype=np.float32) * ((SIZE - 1) / 2)
    centered = []
    for identifier in ids:
        with Image.open(DATA / "train" / f"{identifier}.jpg") as raw:
            centered.append(spectrum(channels(ImageOps.exif_transpose(raw)), middle))
    centered = np.stack(centered)
    fit, query = np.arange(len(tr)), np.arange(len(tr), len(ids))
    local = gram(low, fit, query)
    variants = {
        "local": low,
        "radial": radial_only(rings),
        "midpoint": centered,
        "adaptive": rings,
    }
    for key, block in variants.items():
        k = (
            local
            if key == "local"
            else (1 - row.ring_fraction) * local
            + row.ring_fraction * gram(block, fit, query)
        )
        va[key] = ridge(k, tr.Target.to_numpy(), row.penalty).argmax(1)
    with np.load(args.root / "fit/evidence.npz") as scores:
        np.testing.assert_array_equal(va.adaptive, scores["polar"][: len(va)].argmax(1))
    results = []
    for key in ["local", "radial", "midpoint"]:
        folder = out / key
        folder.mkdir()
        scores, pairs = evaluate(va, [key, "adaptive"], folder)
        for item in scores.itertuples():
            part = va if item.subset == "all" else va[va.dataset_tag == item.subset]
            np.testing.assert_allclose(
                item.ba, balanced_accuracy_score(part.Target, part[item.model])
            )
        results.append(scores.merge(pairs, how="left", validate="1:1"))
    combined = pd.concat(results, ignore_index=True)
    print(combined.query("subset == 'all'").round(6).to_string(index=False))
    combined.to_csv(out / "ablation.csv", index=False, mode="x", float_format="%.8f")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
