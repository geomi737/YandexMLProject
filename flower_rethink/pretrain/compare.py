"""Paired, bouquet-resampled evaluations of the pretraining runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from ..oof import export
from ..train import DATA, ROOT, SEED, frames


def load_run(folder, key, tr, va, te, steps):
    p = ROOT / f"rethink_{folder}_f{va.fold.iloc[0]}"
    cfg = json.loads((p / "config.json").read_text())
    if (cfg["seed"], cfg["fold"], cfg["steps"]) != (SEED, va.fold.iloc[0], steps):
        raise ValueError(f"Wrong training config: {folder}")
    if key == "ssl":
        if cfg["presteps"] != 1536 or cfg["smoke"]:
            raise ValueError("Unexpected pretraining budget")
        base = ROOT / f"rethink_ssl_f{cfg['fold']}"
        crops = pd.read_csv(base / "windows.csv")
        sources = tr.drop_duplicates("bouquet_id").set_index("bouquet_id")
        if not crops.sha256_rgb96.is_unique or set(crops.bouquet_id) & set(
            va.bouquet_id
        ):
            raise ValueError("Training windows overlap or repeat")
        for col in ("fold", "image_path"):
            np.testing.assert_array_equal(
                crops[col], sources.loc[crops.bouquet_id, col]
            )
        if (
            cfg["encoder_sha256"]
            != json.loads((base / "config.json").read_text())["encoder_sha256"]
        ):
            raise ValueError("Different initial encoder")
    with np.load(p / f"{key}.npz") as pack:
        np.testing.assert_array_equal(pack["train_ids"], tr.Id)
        np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, te.Id])
        np.testing.assert_array_equal(pack["sampling"], cfg["sampling"])
        z = pack["logits"]
    if z.shape != (len(va) + len(te), 6, 30) or not np.isfinite(z).all():
        raise ValueError("Invalid prediction array")
    prior = 0.75 * np.log(np.bincount(tr.Target))
    return cfg["sampling"], softmax(z.mean(1) - prior, axis=1), z[:, 0].argmax(1)


def interval(frame, delta, trials=5000):
    """Resample bouquets within each fold and recompute class support in each draw."""
    groups, keys = pd.factorize(
        pd.MultiIndex.from_frame(frame[["fold", "bouquet_id"]]), sort=True
    )
    sizes = np.unique(keys.get_level_values(0), return_counts=True)[1]
    counts = np.zeros((len(keys), 30), dtype=np.int64)
    hits = np.zeros_like(counts)
    np.add.at(counts, (groups, frame.Target), 1)
    np.add.at(hits, (groups, frame.Target), delta)
    rng = np.random.default_rng(202612)
    values = []
    for i in range(0, trials, 100):
        weights = np.concatenate(
            [
                rng.multinomial(n, np.full(n, 1 / n), size=min(100, trials - i))
                for n in sizes
            ],
            axis=1,
        )
        support = weights @ counts
        values.extend(
            ((weights @ hits) / support.clip(min=1)).sum(1) / (support > 0).sum(1)
        )
    return np.quantile(values, [0.025, 0.975])


def report(frame, name, models, rows, changes, classes):
    first = frame[models[0]]
    for key in models[1:]:
        changed = frame[key] != first
        one = frame.loc[
            changed, ["Id", "Target", "fold", "bouquet_id", "dataset_tag"]
        ].copy()
        one["experiment"], one["model"] = name, key
        one["before"], one["after"] = first[changed], frame.loc[changed, key]
        one["change"] = np.select(
            [one.after == one.Target, one.before == one.Target],
            ["fixed", "lost"],
            default="both_wrong",
        )
        changes.append(one)
    for subset in ("all", "standard", "new_bouquet"):
        part = frame if subset == "all" else frame[frame.dataset_tag == subset]
        y = part.Target.to_numpy()
        base = y == part[models[0]].to_numpy()
        b = balanced_accuracy_score(y, part[models[0]])
        support = np.bincount(y, minlength=30)
        for key in models:
            hit = y == part[key].to_numpy()
            ba = balanced_accuracy_score(y, part[key])
            delta = hit.astype(int) - base
            lo, hi = interval(part, delta) if key != models[0] else (0.0, 0.0)
            rows.append(
                [
                    name,
                    key,
                    models[0],
                    subset,
                    len(part),
                    part.bouquet_id.nunique(),
                    ba,
                    (~hit).sum(),
                    (delta > 0).sum(),
                    (delta < 0).sum(),
                    ba - b,
                    lo,
                    hi,
                ]
            )
            count = np.bincount(y[hit], minlength=30)
            for species in range(30):
                n = support[species]
                classes.append(
                    [
                        name,
                        key,
                        subset,
                        species,
                        n,
                        count[species],
                        count[species] / n if n else np.nan,
                    ]
                )


def paired(fold, entries):
    tr, va, te = frames(fold)
    tests, signatures = {}, {}
    for folder, mode, steps, label in entries:
        sig, p, single = load_run(folder, mode, tr, va, te, steps)
        if sig != signatures.setdefault(steps, sig):
            raise ValueError("Unpaired draws")
        va[label + "_raw"] = single[: len(va)]
        va[label] = p[: len(va)].argmax(1)
        tests[label] = p
    return va, te, tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    tables = [], [], []
    short = [("patch", "flat", 1536, "flat"), ("ssl", "ssl", 1536, "ssl")]
    folds = [paired(f, short) for f in range(3)]
    data = pd.concat([v for v, _, _ in folds], ignore_index=True)
    reference = pd.read_csv(DATA / "train.csv")
    order = pd.Index(data.Id).get_indexer(reference.Id)
    if (
        (order < 0).any()
        or len(data) != len(reference)
        or data.groupby("bouquet_id").fold.nunique().max() != 1
    ):
        raise ValueError("Incomplete OOF coverage or group split")
    data = data.iloc[order].reset_index(drop=True)
    np.testing.assert_array_equal(
        data[["Id", "Target", "fold"]], reference[["Id", "Target", "fold"]]
    )
    te = folds[0][1]
    for v, test, _ in folds:
        np.testing.assert_array_equal(test.Id, te.Id)
        report(v, f"fold{v.fold.iloc[0]}", ["flat", "ssl"], *tables)
    for key in ("flat", "ssl"):
        valid = np.concatenate([p[key][: len(v)] for v, _, p in folds])[order]
        test = np.mean([p[key][len(v) :] for v, _, p in folds], axis=0)
        np.testing.assert_array_equal(data[key], valid.argmax(1))
        export(args.out, data, te, key, valid, test, SEED, 1536)
    report(data, "oof", ["flat", "ssl"], *tables)
    report(data, "oof_raw", ["flat_raw", "ssl_raw"], *tables)
    data[
        [
            "Id",
            "Target",
            "fold",
            "bouquet_id",
            "dataset_tag",
            "flat",
            "ssl",
            "flat_raw",
            "ssl_raw",
        ]
    ].to_csv(args.out / "held_out.csv", index=False, mode="x")
    if args.extended:
        entries = [
            *short,
            ("supcon", "supcon", 1536, "supcon"),
            ("relations", "relations", 1536, "relations"),
            ("budget", "flat", 3840, "flat3840"),
            ("long_flat", "flat", 6144, "flat6144"),
            ("long_ssl", "ssl", 6144, "ssl6144"),
        ]
        v, _, prob = paired(0, entries)
        for suffix in ("", "_raw"):
            for experiment, models in (
                ("loss", ["flat", "supcon", "relations"]),
                ("budget", ["flat3840", "ssl"]),
                ("long", ["flat6144", "ssl6144"]),
            ):
                report(v, experiment + suffix, [m + suffix for m in models], *tables)
        from round2_upgrade.score import saved

        control = saved("flower_round5/fixed", v, te)
        candidates = {
            "round5": control,
            "flat10": 0.9 * control + 0.1 * prob["flat6144"],
            "ssl10": 0.9 * control + 0.1 * prob["ssl6144"],
        }
        for key, p in candidates.items():
            v[key] = p[: len(v)].argmax(1)
        report(v, "transfer", list(candidates), *tables)
        for key, p in candidates.items():
            if key != "round5" and balanced_accuracy_score(
                v.Target, v[key]
            ) > balanced_accuracy_score(v.Target, v.round5):
                te.assign(Target=p[len(v) :].argmax(1)).to_csv(
                    args.out
                    / f"submission_Round5_fixed_Patch80_{key}_6144steps_fold0.csv",
                    index=False,
                    mode="x",
                )
    rows, changes, classes = tables
    summary = pd.DataFrame(
        rows,
        columns=[
            "experiment",
            "model",
            "control",
            "subset",
            "n",
            "groups",
            "ba",
            "errors",
            "fixed",
            "lost",
            "gain",
            "lo",
            "hi",
        ],
    )
    summary.to_csv(args.out / "scores.csv", mode="x", index=False, float_format="%.8f")
    pd.concat(changes, ignore_index=True).to_csv(
        args.out / "changed_ids.csv", mode="x", index=False
    )
    pd.DataFrame(
        classes,
        columns=[
            "experiment",
            "model",
            "subset",
            "Target",
            "support",
            "correct",
            "recall",
        ],
    ).to_csv(args.out / "per_class.csv", mode="x", index=False, float_format="%.8f")
    print(summary.query("subset == 'all'").round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
