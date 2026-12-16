"""Transfer a paired SSL signal and pairwise view preferences to frozen ensembles."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit, softmax
from threadpoolctl import threadpool_limits

from round2_upgrade.duel.run import checked
from round2_upgrade.score import saved
from sampling_factory.flower_color import NAMES
from sampling_factory.flower_pool import views

from ..score import check_group
from ..train import ROOT, frames
from .compare import load_run


def pairwise(p, families, share=0.20):
    """Pool pairwise preferences and recover centred log odds by least squares."""
    top = np.argsort(-p, axis=1, kind="stable")[:, :4]
    mass = np.take_along_axis(p, top, axis=1)
    if not families or not 0 <= share <= 1:
        raise ValueError("Invalid views or share")
    votes = []
    for z in families:
        z = np.take_along_axis(z, top[:, None, :], axis=2)
        votes.append(expit(z[:, :, :, None] - z[:, :, None, :]).mean(axis=1))
    logits = logit(np.mean(votes, axis=0).clip(1e-7, 1 - 1e-7)).mean(axis=2)
    revised = softmax(
        (1 - share) * np.log(mass.clip(min=1e-12)) + share * logits, axis=1
    )
    result = p.copy()
    np.put_along_axis(result, top, revised * mass.sum(1, keepdims=True), axis=1)
    return result


def families(fold, ids, prior):
    geo = views(fold, ids).reshape(len(ids), -1, 30)
    color = []
    for arch in [f"wide_f{fold}"] if fold else ["parallel", "se800"]:
        for size in (96, 128):
            with np.load(ROOT / "flower_color" / f"{arch}_{size}.npz") as pack:
                np.testing.assert_array_equal(pack["ids"], ids)
                np.testing.assert_array_equal(pack["names"], NAMES)
                color.append(pack["logits"])
    return [geo - prior, np.concatenate(color, axis=1) - prior]


def origins(folder, keys, ids):
    name = f"patch80_mean_{keys}_f0_prior075_6views"
    with np.load(ROOT / folder / name / "predictions.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], ids)
        return pack["four_origins"]


def compare(out, v, t, name, models):
    table = check_group(out, v, t, name, models)
    for candidate in table.query("subset == 'all' and gain > 0").model:
        label = models[candidate][len(v) :].argmax(1)
        path = out / f"submission_{name}_{candidate}.csv"
        t.assign(Target=label).to_csv(path, mode="x", index=False)
        submitted = pd.read_csv(path)
        np.testing.assert_array_equal(submitted.Id, t.Id)
        np.testing.assert_array_equal(submitted.Target, label)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    tables = []
    for fold in (0, 1, 2):
        tr, v, t = frames(fold)
        ids = np.r_[v.Id, t.Id]
        prior = 0.75 * np.log(np.bincount(tr.Target))
        groups = families(fold, ids, prior)
        if fold:
            p = checked(ROOT / f"flower_color/transfer_f{fold}", v, t, "all_mix")
            tables.append(
                compare(
                    args.out,
                    v,
                    t,
                    f"wide_f{fold}_color_mix",
                    {"control": p, "pairwise_top4_w020": pairwise(p, groups)},
                )
            )
            continue
        p = saved("flower_round5/fixed", v, t)
        s1, flat, _ = load_run("long_flat", "flat", tr, v, t, 6144)
        s2, ssl, _ = load_run("long_ssl", "ssl", tr, v, t, 6144)
        if s1 != s2:
            raise ValueError("Unpaired draws")
        # Isolate the direction of the pretraining change rather than both classifiers' biases.
        contrast = (np.log(ssl.clip(min=1e-8)) - np.log(flat.clip(min=1e-8))).clip(
            -2, 2
        )
        delta = softmax(np.log(p.clip(min=1e-12)) + 0.10 * contrast, axis=1)
        key = "flat12288_bags6144_deep6144"
        three = origins("rethink_origins_complete", key, ids)
        four = origins("rethink_origins_ssl_four", key + "_ssl6144", ids)
        with np.load(
            ROOT
            / "rethink_origins_five"
            / "patch80_flat_6144steps_f0_prior075_6views/predictions.npz"
        ) as pack:
            np.testing.assert_array_equal(pack["ids"], ids)
            np.testing.assert_allclose(pack["base"], flat, atol=1e-6)
            four_flat = (3 * three + pack["four_origins"]) / 4
        with np.load(
            ROOT
            / "rethink_origins_ssl_four"
            / "patch80_ssl_6144steps_f0_prior075_6views/predictions.npz"
        ) as pack:
            np.testing.assert_array_equal(pack["ids"], ids)
            np.testing.assert_allclose(pack["base"], ssl, atol=1e-6)
            np.testing.assert_allclose(
                (3 * three + pack["four_origins"]) / 4, four, atol=1e-6
            )
        tables.append(
            compare(
                args.out,
                v,
                t,
                "Patch80_24views_origins_f0",
                {
                    "three": three,
                    "flat12288_bags_deep_ssl6144": four,
                    "flat12288_bags_deep_flat6144": four_flat,
                },
            )
        )
        tables.append(
            compare(
                args.out,
                v,
                t,
                "Round5_fixed_f0",
                {
                    "control": p,
                    "pairwise_top4_w020": pairwise(p, groups),
                    "ssl6144_log_ratio_w010": delta,
                    "Patch80_4models_24views_w010": 0.90 * p + 0.10 * four,
                    "Patch80_3models_24views_w010": 0.90 * p + 0.10 * three,
                    "Patch80_4models_flat_24views_w010": 0.90 * p + 0.10 * four_flat,
                },
            )
        )
    pd.concat(tables, ignore_index=True).to_csv(
        args.out / "transfer.csv", mode="x", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
