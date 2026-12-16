"""Read-only fold-0 check from original CSVs and unrounded model probabilities."""

import argparse
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import pandas as pd

DATA = Path("flower-atlas-train")
INDEX = ["Id", "bouquet_id", "Target", "dataset_tag", "fold"]
ANCHOR = Path("baseline_experiments/rethink_ssl_paired/Round5_fixed_f0/predictions.npz")
SUBMISSION = Path(
    "flower_rethink/pretrain/results/"
    "submission_Round5fixed90_Patch80_10_flat12288_bags6144_deep6144_24views_F0_BA83.13.csv"
)


def split():
    full = pd.read_csv(DATA / "train.csv").set_index("Id", verify_integrity=True)
    for table, field in [
        ("train_attributes", "dataset_tag"),
        ("train_crop_bouquets", "bouquet_id"),
    ]:
        data = pd.read_csv(DATA / (table + ".csv")).set_index(
            "Id", verify_integrity=True
        )
        full[field] = data.loc[full.index, field]
    paths = pd.read_csv(DATA / "train_bouquet_composition.csv").set_index(
        "bouquet_id", verify_integrity=True
    )
    full["photo"] = full.bouquet_id.map(paths.image_path)
    train, val = full[full.fold != 0], full[full.fold == 0]
    test = pd.read_csv(DATA / "kaggle_test/sample_submission.csv").Id
    if (
        full.isna().any().any()
        or set(full.fold) != {0, 1, 2}
        or not full.Target.isin(range(30)).all()
        or set(val.dataset_tag) != {"standard", "new_bouquet"}
        or (
            len(train),
            train.bouquet_id.nunique(),
            len(val),
            val.bouquet_id.nunique(),
            len(test),
        )
        != (2287, 892, 1144, 439, 676)
        or set(train.bouquet_id) & set(val.bouquet_id)
        or set(train.photo) & set(val.photo)
        or not test.is_unique
        or set(test) & set(full.index)
    ):
        raise ValueError("Invalid Flower Atlas fold 0")
    return train.index.to_numpy(), val.reset_index()[INDEX], test


def intervals(frame, hit):
    """Bootstrap class recalls jointly, then subtract control BA in each draw."""
    names, group = np.unique(frame.bouquet_id, return_inverse=True)
    n = len(names)
    counts = np.zeros((n, 30, hit.shape[1] + 1))
    np.add.at(counts, (group, frame.Target), np.column_stack((np.ones(len(hit)), hit)))
    rng = np.random.default_rng(202612)
    parts = []
    for _ in range(50):
        copies = rng.multinomial(n, np.full(n, 1 / n), size=100)
        totals = (copies @ counts.reshape(n, -1)).reshape(100, 30, -1)
        support = totals[:, :, :1]
        recall = totals[:, :, 1:] / np.where(support == 0, np.nan, support)
        parts.append(np.nanmean(recall, axis=1))
    scores = np.concatenate(parts)
    return np.percentile(scores - scores[:, :1], [2.5, 97.5], axis=0)


def verify_sources(train, val, args):
    """Audit the training manifests, not actual GPU sampling or teacher selection."""
    root = Path("baseline_experiments/r2_pseudo_restored/fold_0")
    pseudo = pd.read_csv(root / "restored_boxes.csv")
    parents = pd.read_csv(DATA / "train_crop_bouquets.csv").set_index("Id")
    if (
        len(pseudo) != 2475
        or not pseudo.Id.is_unique
        or not pseudo.bouquet_id.isin(parents.loc[train, "bouquet_id"]).all()
        or pseudo.bouquet_id.isin(val.bouquet_id).any()
    ):
        raise ValueError("Unexpected Round 2 training bouquets")
    pd.testing.assert_frame_equal(
        pseudo[["Id", "Target", "fold"]], pd.read_csv(root / "new_samples.csv")
    )
    if args.train_archive:
        pd.testing.assert_frame_equal(
            pseudo, pd.read_csv(args.train_archive.parent / "sources.csv")
        )
    if args.weights:
        cfg = json.loads((args.weights.parent / "config.json").read_text())
        paths = [
            DATA / "train.csv",
            DATA / "train_attributes.csv",
            root / "new_samples.csv",
        ]
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        np.testing.assert_array_equal(cfg["input_hashes"], hashes)
        if (cfg["real"], cfg["pseudo"], cfg["fold"], cfg["smoke"]) != (
            len(train),
            len(pseudo),
            0,
            False,
        ):
            raise ValueError("Expected the complete fold-0 training set")


def verify_metrics(folder, val, labels, tag):
    models = list(labels)
    base = models[0]
    expected = []
    for model in models[1:]:
        for row, before, after in zip(
            val.itertuples(), labels[base], labels[model], strict=True
        ):
            if before != after:
                status = (
                    "fixed"
                    if row.Target == after
                    else ("lost" if row.Target == before else "both_wrong")
                )
                expected.append(
                    (
                        row.Id,
                        row.Target,
                        row.fold,
                        row.bouquet_id,
                        row.dataset_tag,
                        tag,
                        model,
                        before,
                        after,
                        status,
                    )
                )
    changes = pd.read_csv(folder / "changes.csv")
    np.testing.assert_array_equal(
        changes.columns,
        [
            "Id",
            "Target",
            "fold",
            "bouquet_id",
            "dataset_tag",
            "experiment",
            "model",
            "before",
            "after",
            "change",
        ],
    )
    if list(changes.itertuples(index=False, name=None)) != expected:
        raise ValueError(f"{folder}: changed IDs or paired outcomes do not match")
    classes = []
    scores = []
    for subset in ["all", "standard", "new_bouquet"]:
        part = val if subset == "all" else val[val.dataset_tag == subset]
        hit = labels.loc[part.index].eq(part.Target, axis="index")
        cuts = intervals(part, hit.to_numpy())
        support = part.Target.value_counts().reindex(range(30), fill_value=0)
        correct = hit.groupby(part.Target).sum().reindex(range(30), fill_value=0)
        recall = correct.div(support, axis=0)
        ba = recall.mean()
        for i, model in enumerate(models):
            for cls in range(30):
                classes.append(
                    (
                        tag,
                        model,
                        subset,
                        cls,
                        support[cls],
                        correct[model][cls],
                        recall[model][cls],
                    )
                )
            scores.append(
                (
                    tag,
                    model,
                    base,
                    subset,
                    len(part),
                    part.bouquet_id.nunique(),
                    ba[model],
                    (~hit[model]).sum(),
                    (hit[model] & ~hit[base]).sum(),
                    (~hit[model] & hit[base]).sum(),
                    ba[model] - ba[base],
                    *cuts[:, i],
                )
            )
    per_class = pd.DataFrame(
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
    )
    stats = pd.DataFrame(
        scores,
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
    for name, result in [("scores", stats), ("per_class", per_class)]:
        pd.testing.assert_frame_equal(
            pd.read_csv(folder / f"{name}.csv"),
            result,
            check_exact=False,
            atol=5.1e-9,
            rtol=0,
        )
    print(folder, "paired changes:", len(expected), "class rows:", len(classes))
    print(
        stats[["model", "subset", "ba", "errors", "fixed", "lost"]].to_string(
            index=False, float_format="%.8f"
        )
    )
    return stats


def paired_probs(archive, train):
    np.testing.assert_array_equal(archive["train_ids"], train)
    tr = pd.read_csv(DATA / "train.csv").set_index("Id").loc[train]
    prior = np.log(np.bincount(tr.Target, minlength=30)) / 4
    predicted = {}
    for arm in ("global", "region"):
        logits = archive[arm]
        if logits.shape != (1820, 12, 30) or not np.isfinite(logits).all():
            raise ValueError(f"Bad logits for {arm}")
        for count in (1, 12):
            scores = (
                logits[:, 0].astype(float)
                if count == 1
                else (logits.astype(float).mean(1) - prior) * 1.4
            )
            prob = np.exp(scores - scores.max(1, keepdims=True))
            predicted[f"{arm}{count}"] = prob / prob.sum(1, keepdims=True)
    predicted["equal12"] = (predicted["global12"] + predicted["region12"]) / 2
    return predicted


def check(folder, args):
    train, val, test = split()
    ids = np.r_[val.Id, test]
    if args.r2:
        verify_sources(train, val, args)
    if args.train_archive:
        with np.load(args.train_archive) as source:
            np.testing.assert_array_equal(source["train_ids"], train)
            np.testing.assert_array_equal(source["ids"], ids)
    paired = {}
    if args.weights or args.pair_weights or (folder / "logits.npz").exists():
        with np.load(folder / "logits.npz") as logits:
            np.testing.assert_array_equal(logits["ids"], ids)
            if "global" in logits or args.pair_weights:
                paired = paired_probs(logits, train)
            if args.pair_weights:
                for arm, path in zip(
                    ("global", "region"), args.pair_weights, strict=True
                ):
                    with path.open("rb") as fp:
                        digest = hashlib.file_digest(fp, "sha256").hexdigest()
                    np.testing.assert_array_equal(logits[f"{arm}_sha256"], digest)
            if args.weights:
                with args.weights.open("rb") as fp:
                    digest = hashlib.file_digest(fp, "sha256").hexdigest()
                np.testing.assert_array_equal(logits["sha256"], digest)
    with np.load(folder / "predictions.npz") as raw:
        np.testing.assert_array_equal(raw["ids"], ids)
        for name, expected in paired.items():
            np.testing.assert_allclose(
                raw[name],
                expected,
                atol=2e-7 if name.endswith("1") else 1e-12,
                rtol=1e-6 if name.endswith("1") else 0,
            )
        if args.round5:
            with np.load(ANCHOR) as anchor:
                np.testing.assert_array_equal(anchor["ids"], ids)
                np.testing.assert_array_equal(
                    anchor["Patch80_3models_24views_w010"], raw["reference"]
                )
            pd.testing.assert_frame_equal(
                pd.read_csv(SUBMISSION),
                pd.DataFrame(
                    {"Id": test, "Target": raw["reference"][len(val) :].argmax(1)}
                ),
            )
        predictions = {}
        for key in raw.files:
            if key == "ids":
                continue
            p = raw[key]
            if p.shape != (len(ids), 30) or not np.isfinite(p).all() or p.min() < 0:
                raise ValueError(f"Bad predictions for {key}")
            np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0)
            predictions[key] = p.argmax(1)
    labels = pd.DataFrame(predictions)
    part = labels.iloc[: len(val)]
    pd.testing.assert_frame_equal(
        pd.read_csv(folder / "validation.csv"), pd.concat([val, part], axis=1)
    )
    tag = pd.read_csv(folder / "scores.csv", nrows=1).experiment.item()
    stats = verify_metrics(folder, val, part, tag)
    for row in stats.query(
        "subset == 'all' and (gain > 0 or model == 'equal12')"
    ).itertuples():
        path = folder / f"submission_{tag}_{row.model}_f0_BA{row.ba * 100:.2f}.csv"
        target = labels[row.model].to_numpy()[len(val) :]
        pd.testing.assert_frame_equal(
            pd.read_csv(path), pd.DataFrame({"Id": test, "Target": target})
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--r2",
        action="store_true",
        help="Check restored Round 2 pseudo and input manifests",
    )
    parser.add_argument(
        "--round5",
        action="store_true",
        help="Verify the archived reference and its test CSV",
    )
    parser.add_argument(
        "--train-archive",
        type=Path,
        help="Optional NPZ with train_ids and ids, e.g. OSA scores",
    )
    parser.add_argument(
        "--weights", type=Path, help="Checkpoint with digest saved in logits.npz"
    )
    parser.add_argument(
        "--pair-weights", type=Path, nargs=2, metavar=("GLOBAL", "REGION")
    )
    parser.add_argument(
        "--replay", type=Path, help="A second evaluation of the same model"
    )
    args = parser.parse_args()
    check(args.folder, args)
    if args.replay:
        if args.folder.samefile(args.replay):
            parser.error("Use a separate replay directory")
        check(args.replay, args)
        for name in ["predictions.npz", "logits.npz"]:
            if name == "logits.npz" and not any(
                (d / name).exists() for d in [args.folder, args.replay]
            ):
                continue
            with np.load(args.folder / name) as a, np.load(args.replay / name) as b:
                np.testing.assert_array_equal(a.files, b.files)
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key], strict=True)
            print("Exact replay:", name)


if __name__ == "__main__":
    main()
