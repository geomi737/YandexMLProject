"""Audit round 5 and draw a class-matched diagnostic set from internal fold 2."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from training_utils.metrics import ConfusionAccumulator

from .flower_localization_metrics import summarize
from .flower_sweep import D, ba, frames

BASE = Path("baseline_experiments")
ROOT = BASE / "flower_localization"
FIXED = BASE / "flower_round5/fixed"
INNER = BASE / "fixed_train1_bouquet_compact_rgb_112_fold2_60ep"


def metadata():
    """Recover the project split, checking every crop and parent before use."""
    tr, va, _ = frames(0)
    data = pd.concat([tr, va], ignore_index=True)
    links = pd.read_csv(D / "train_crop_bouquets.csv")
    parents = pd.read_csv(
        D / "train_bouquet_composition.csv",
        usecols=["bouquet_id", "image_path", "width", "height"],
    )
    data = data.merge(links, how="left", validate="1:1", on="Id").merge(
        parents, how="left", validate="m:1", on="bouquet_id"
    )
    if len(data) != len(pd.read_csv(D / "train.csv")) or data.isna().any().any():
        raise ValueError("Missing or incomplete links")
    for key in ["Id", "bouquet_id", "image_path"]:
        if data.groupby(key).fold.nunique().max() != 1:
            raise ValueError(f"{key} crosses a fold boundary")
    if not data.eval(
        "0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height"
    ).all():
        raise ValueError("Invalid source coordinates")
    return data


def fixed(data):
    validation = pd.read_csv(FIXED / "validation.csv")
    test = pd.read_csv(FIXED / "submission_local.csv")
    original = data.query("fold == 0").reset_index(drop=True)
    expected = frames(0)[2]
    for key in validation.columns.drop(["prediction", "control"]):
        np.testing.assert_array_equal(validation[key], original[key])
    np.testing.assert_array_equal(test.Id, expected.Id)
    with (
        np.load(FIXED / "winner.npz") as win,
        np.load(FIXED / "predictions.npz") as candidates,
    ):
        probs = np.vstack([win["validation"], win["test"]])
        np.testing.assert_equal(probs.shape, (len(original) + len(test), 30))
        if not (np.isfinite(probs) & (probs >= 0)).all():
            raise ValueError("Invalid probabilities")
        np.testing.assert_allclose(probs.sum(1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(probs, candidates[win["recipe"].item()])
        np.testing.assert_array_equal(
            validation.prediction, win["validation"].argmax(1)
        )
        np.testing.assert_array_equal(test.Target, win["test"].argmax(1))
        np.testing.assert_array_equal(
            validation.control, candidates["control"][: len(validation)].argmax(1)
        )
        print(
            "Matched validation, submission and winning candidate:",
            win["recipe"].item(),
            probs.shape,
        )
    return original.assign(prediction=validation.prediction)


def internal(data):
    part = data.query("fold == 2").reset_index(drop=True)
    csv = pd.read_csv(INNER.with_suffix(".predictions.csv"))
    counts = np.bincount(data.query("fold == 1").Target, minlength=30)
    adjust = 0.25 * np.log(counts)
    with np.load(INNER.with_suffix(".logits.npz")) as logits:
        for key, col in [("ids", "Id"), ("targets", "Target")]:
            np.testing.assert_array_equal(logits[key], part[col])
            np.testing.assert_array_equal(csv[col], part[col])
        np.testing.assert_allclose(logits["adjustment"], adjust, atol=1e-6)
        np.testing.assert_array_equal(
            (logits["logits"] - adjust).argmax(1), csv.prediction
        )
    return part.assign(prediction=csv.prediction)


def sample(part):
    rng = np.random.default_rng(137)
    group = part.query("dataset_tag == 'standard'")
    used = set()
    selected = []
    for label in rng.permutation(30):
        rows = group[group.Target == label]
        rows = rows.sample(frac=1, random_state=rng)
        chosen = []
        for correct in (True, False, False):
            candidates = rows[(rows.Target == rows.prediction) == correct]
            candidates = candidates[
                ~candidates.bouquet_id.isin(used.union(x.bouquet_id for x in chosen))
            ]
            if candidates.empty:
                break
            chosen.append(candidates.iloc[0])
        if len(chosen) == 3:
            selected.extend([chosen[1], chosen[2], chosen[0]])
            used.update(x.bouquet_id for x in chosen)
        if len(selected) == 36:
            break
    if len(used) != 36:
        raise ValueError("Too few distinct bouquets")
    result = pd.DataFrame(selected).reset_index(drop=True)
    names = pd.read_csv(D / "classes.csv").set_index("Target").label_id
    result.insert(0, "panel", np.arange(1, 37))
    return result.assign(
        truth=result.Target.map(names),
        guess=result.prediction.map(names),
        correct=result.Target == result.prediction,
    )


def draw(sampled, out):
    font = ImageFont.load_default(size=17)
    for page in range(3):
        grid = Image.new("RGB", (3 * 482, 4 * 266), "#182028")
        draw = ImageDraw.Draw(grid)
        for i, row in enumerate(sampled.iloc[page * 12 : (page + 1) * 12].itertuples()):
            x, y = i % 3 * 482, i // 3 * 266
            draw.text(
                (x + 5, y + 4),
                f"{row.panel:02}   {row.truth}  ->  {row.guess}",
                font=font,
                fill="#85ebcb" if row.correct else "#ffb48e",
            )
            with Image.open(D / row.image_path) as source:
                src = ImageOps.exif_transpose(source).convert("RGB")
                if src.size != (row.width, row.height):
                    raise ValueError(row.image_path)
                src.thumbnail((232, 232))
                a, b = src.width / row.width, src.height / row.height
                box = (row.x_min * a, row.y_min * b, row.x_max * a, row.y_max * b)
                ImageDraw.Draw(src).rectangle(box, outline="#00ffef", width=2)
                grid.paste(
                    src, (x + (238 - src.width) // 2, y + 26 + (232 - src.height) // 2)
                )
            with Image.open(D / "train" / f"{row.Id}.jpg") as crop:
                pic = ImageOps.contain(crop, (232, 232))
                grid.paste(
                    pic,
                    (
                        x + 240 + (238 - pic.width) // 2,
                        y + 26 + (232 - pic.height) // 2,
                    ),
                )
        grid.save(out / f"internal_standard_{page + 1}.jpg", quality=95, subsampling=0)


def score(frame, model):
    summary, classes = summarize(frame, "prediction", model)
    for row in summary.itertuples():
        part = frame if row.subset == "all" else frame[frame.dataset_tag == row.subset]
        np.testing.assert_allclose(row.ba, ba(part.Target, part.prediction.to_numpy()))
        np.testing.assert_allclose(
            row.ba, (part.Target == part.prediction).groupby(part.Target).mean().mean()
        )
    print(summary.to_string(index=False))
    return summary, classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "audit")
    out = parser.parse_args().out
    data = metadata()
    print(data.groupby("fold").agg({"Id": "size", "bouquet_id": "nunique"}))
    y, p = np.array([0, 0, 1]), np.array([0, 2, 1])
    old = ConfusionAccumulator()
    old.update(torch.tensor(y), torch.tensor(p), 30)
    probe = pd.DataFrame({"Target": y, "prediction": p, "dataset_tag": "standard"})
    np.testing.assert_allclose(summarize(probe, "prediction", "probe")[0].ba[:2], 0.75)
    np.testing.assert_allclose(ba(y, p), 0.75)
    print(
        "Two observed classes: observed BA",
        ba(y, p),
        "legacy macro recall",
        old.compute_metrics(0.0, 3)["Recall macro"],
    )
    outer = fixed(data)
    inner = internal(data)
    results = [score(outer, "round5_fixed_fold0"), score(inner, "compact_train1_fold2")]
    selected = sample(inner)
    out.mkdir(parents=True, exist_ok=False)
    for frames_to_save, name in zip(zip(*results), ["audit_scores", "audit_per_class"]):
        pd.concat(frames_to_save).to_csv(out / f"{name}.csv", index=False)
    selected.to_csv(out / "internal_standard_matched.csv", index=False)
    draw(selected, out)


if __name__ == "__main__":
    main()
