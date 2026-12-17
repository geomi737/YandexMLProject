"""Check saved paired runs against original IDs, then export small review tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .flower_localization import BATCH, NAMES, SEED, STEPS, ordinary, predict
from .flower_localization_audit import ROOT, D, internal, metadata, sample
from .flower_localization_metrics import overlap_diagnostics, paired, summarize

RESULTS = Path(__file__).with_name("flower_localization_results")


def verify(data, root, fold, replay):
    folder = root / f"fold{fold}"
    config = json.loads((folder / "run.json").read_text())
    train = pd.read_csv(folder / "train_original_and_expanded.csv")
    valid = pd.read_csv(folder / "validation_wide96_global_vs_spatial_box.csv")
    for frame, expected in [
        (train, data[data.fold != fold]),
        (valid, data[data.fold == fold]),
    ]:
        np.testing.assert_array_equal(frame.Id, expected.Id)
        for key in ["Target", "dataset_tag", "bouquet_id", "fold"]:
            np.testing.assert_array_equal(frame[key], expected[key])
    for key in ["image_path", "x_min", "x_max", "y_min", "y_max"]:
        np.testing.assert_array_equal(train[key], data[data.fold != fold][key])
    if (
        set(train.bouquet_id) & set(valid.bouquet_id)
        or not train.eval(
            "0 <= left <= x_min < x_max <= right <= width and 0 <= top <= y_min < y_max <= bottom <= height"
        ).all()
    ):
        raise ValueError("Invalid training context")
    idx = np.load(folder / "shared_indices.npy")
    np.testing.assert_equal(idx.shape, (STEPS, BATCH))
    if idx.min() < 0 or idx.max() >= len(train) * 2:
        raise ValueError("Invalid sampled index")
    np.testing.assert_equal(int((idx >= len(train)).sum()), config["expanded_seen"])
    np.testing.assert_equal(
        (config["seed"], config["steps"], config["initial_max_diff"]),
        (SEED, STEPS, 0.0),
    )
    test = pd.read_csv(D / "kaggle_test/sample_submission.csv")
    if replay:
        pixels = np.concatenate(
            [ordinary(valid.Id, "train"), ordinary(test.Id, "kaggle_test")]
        )
        outputs = predict(folder, pixels, fold)
    with np.load(folder / "ordinary_logits.npz") as logits:
        np.testing.assert_array_equal(
            logits["ids"], np.concatenate([valid.Id, test.Id])
        )
        for k, name in enumerate(NAMES):
            expected = logits[name].argmax(1)
            np.testing.assert_array_equal(
                expected[: len(valid)], valid[["pred_a", "pred_b"][k]]
            )
            submission = pd.read_csv(
                folder / f"test_wide96_{name}_seed{SEED}_fold{fold}_{STEPS}steps.csv"
            )
            np.testing.assert_array_equal(submission.Id, test.Id)
            np.testing.assert_array_equal(submission.Target, expected[len(valid) :])
            if replay:
                np.testing.assert_array_equal(outputs[k].argmax(1), expected)
    result = data[data.fold == fold].merge(valid, validate="1:1", how="left")
    print("Verified", folder, len(valid), len(test), "replayed:", replay)
    return result, config["shared_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=RESULTS / "tables")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Also rerun inference from final weights on CUDA.",
    )
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Choose a fresh --out directory: {args.out}")
    data = metadata()
    inner = internal(data)
    notes = pd.read_csv(RESULTS / "visual_review.csv")
    sampled = sample(inner)
    np.testing.assert_array_equal(
        sampled.Id,
        pd.read_csv(args.root / "audit" / "internal_standard_matched.csv").Id,
    )
    reviewed = sampled.merge(notes, on=["panel", "Id"], validate="1:1")
    if (
        len(reviewed) != 36
        or reviewed.bouquet_id.nunique() != 36
        or reviewed.correct.sum() != 12
    ):
        raise ValueError("Review does not match the fixed sample")
    print(pd.crosstab(reviewed.category, reviewed.correct))
    details, stats = overlap_diagnostics(inner, ["prediction"])
    overlap = [stats.assign(fold=2)]
    overlap_pairs = []
    ids = [details]
    scores, recalls, comparisons, flips, digests = [], [], [], [], []
    for fold in [0, 1]:
        result, digest = verify(data, args.root, fold, args.replay)
        digests.append(digest)
        details, stats = overlap_diagnostics(result, ["pred_a", "pred_b"])
        ids.append(details)
        overlap.append(stats.assign(fold=fold))
        for label, rows in details.groupby("bin", sort=False):
            by_bin, _ = paired(rows.assign(dataset_tag="standard"))
            overlap_pairs.append(
                by_bin[by_bin.subset == "standard"].assign(fold=fold, bin=label)
            )
        for name, key in zip(NAMES, ["pred_a", "pred_b"]):
            s, c = summarize(result, key, name)
            scores.append(s.assign(fold=fold))
            recalls.append(c.assign(fold=fold))
        comparison, changes = paired(result)
        np.testing.assert_allclose(comparison.gain, scores[-1].ba - scores[-2].ba)
        np.testing.assert_array_equal(
            comparison.fixed - comparison.lost, scores[-1].correct - scores[-2].correct
        )
        pd.testing.assert_frame_equal(
            changes.reset_index(drop=True),
            pd.read_csv(args.root / f"fold{fold}" / "corrected_and_lost.csv"),
        )
        comparisons.append(comparison.assign(fold=fold))
        flips.append(changes)
    np.testing.assert_equal(digests[0], digests[1])
    classes = pd.read_csv(D / "classes.csv")[["Target", "label_id", "label_ru"]]
    class_table = pd.concat(recalls).merge(classes, on="Target", validate="m:1")
    outputs = {
        "matched_internal_standard_review": reviewed,
        "wide96_global_vs_spatial_box_ba": pd.concat(scores),
        "wide96_global_vs_spatial_box_by_class": class_table,
        "wide96_global_vs_spatial_box_paired": pd.concat(comparisons),
        "wide96_global_vs_spatial_box_corrected_lost": pd.concat(flips),
        "standard_overlap_by_fold": pd.concat(overlap),
        "wide96_global_vs_spatial_box_by_overlap": pd.concat(overlap_pairs),
        "standard_overlap_by_id": pd.concat(ids),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in outputs.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    for table in [scores, comparisons, overlap]:
        print(pd.concat(table).to_string(index=False))


if __name__ == "__main__":
    main()
