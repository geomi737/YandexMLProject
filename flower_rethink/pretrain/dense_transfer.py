"""Use the overlapping stem as the fourth member, keeping all weights fixed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from round2_upgrade.score import saved

from ..train import ROOT, frames
from .compare import load_run
from .transfer import compare, origins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tr, va, te = frames(0)
    ids = np.r_[va.Id, te.Id]
    reference = saved("flower_round5/fixed", va, te)
    single, shifted = {}, {}
    signature = None
    for mode, folder in (
        ("flat", "rethink_origins_five"),
        ("ssl", "rethink_origins_ssl_four"),
        ("dense", "rethink_long_dense_origins"),
    ):
        draws, single[mode], _ = load_run("long_" + mode, mode, tr, va, te, 6144)
        if signature is not None and draws != signature:
            raise ValueError("Unpaired draws")
        signature = draws
        path = ROOT / folder / f"patch80_{mode}_6144steps_f0_prior075_6views"
        with np.load(path / "predictions.npz") as pack:
            np.testing.assert_array_equal(pack["ids"], ids)
            np.testing.assert_allclose(pack["base"], single[mode], atol=1e-6)
            shifted[mode] = pack["four_origins"]
    three = origins("rethink_origins_complete", "flat12288_bags6144_deep6144", ids)
    compact = {"three": three, **{k: (3 * three + z) / 4 for k, z in shifted.items()}}
    blend = {
        "control": reference,
        **{k: 0.90 * reference + 0.10 * z for k, z in compact.items()},
    }
    args.out.mkdir(exist_ok=False, parents=True)
    scores = []
    for name, models in [
        ("Patch80_f0_6144_6views", single),
        ("Patch80_f0_6144_24views", shifted),
        ("Patch80_f0_24views_flat12288_bags6144_deep6144_plus", compact),
        ("Round5fixed90_Patch80_10_24views_f0", blend),
    ]:
        scores.append(compare(args.out, va, te, name, models))
    pd.concat(scores, ignore_index=True).to_csv(
        args.out / "dense_transfer.csv", mode="x", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
