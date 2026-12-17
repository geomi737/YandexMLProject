"""Replay full experiments from weights and combine verified comparison tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import ordinary, split
from .evaluate import FILES, META
from .predict import csv_name, infer, load, test_frame


def plot_gains(out, pairs):
    """Compare the net change and the contribution of the training signal."""
    from matplotlib.figure import Figure

    panels = [
        ("resnet18", "Новая сеть с рамкой против ResNet18"),
        ("pyramid", "Вклад рамки при одной архитектуре"),
    ]
    data = pairs[pairs.model == "pyramid_box"]
    if not {"resnet18", "pyramid"} <= set(data.control):
        return
    fig = Figure(figsize=(11.4, 4.8), layout="constrained", facecolor="#f9faf7")
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    colors = ["#146c72", "#ca6225", "#57519d"]
    for ax, (control, title) in zip(axes, panels, strict=True):
        ax.axvline(0, color="#647478", linewidth=1)
        ax.grid(axis="x", color="#e1e6e5")
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=11, loc="left", weight="bold", pad=15)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Разница BA, п. п.")
        for i, (fold, group) in enumerate(
            data[data.control == control].groupby("fold")
        ):
            color = colors[i % 3]
            y = np.array([2, 1, 0]) - 0.18 * i
            gain, lo, hi = (
                group.set_index("subset")
                .loc[["all", "standard", "new_bouquet"], ["gain", "lo", "hi"]]
                .to_numpy()
                .T
                * 100
            )
            ax.hlines(y, lo, hi, color=color, linewidth=2)
            ax.scatter(gain, y, color=color, s=48, label=f"Фолд {fold}", zorder=3)
        ax.set_yticks([2, 1, 0], ["Все", "standard", "new_bouquet"])
        ax.set_ylim(-0.9, 2.45)
        ax.legend(loc="lower center", ncols=3, frameon=False)
    fig.suptitle(
        "Прирост точности и 95%-е интервалы по букетам", weight="bold", fontsize=15
    )
    fig.savefig(out / "paired_gains.png", dpi=140)


def plot_attention(out, fold, valid, images, maps, labels):
    from matplotlib.colors import LogNorm
    from matplotlib.figure import Figure

    # Select without looking at outcomes. Each row has one distinct class and bouquet.
    rows = valid[valid.dataset_tag == "standard"].sample(frac=1, random_state=137)
    rows = rows.drop_duplicates("bouquet_id").drop_duplicates("Target").head(6)
    if rows.empty:
        return
    fig = Figure(
        figsize=(10.2, len(rows) * 2.1 + 1.6), layout="constrained", facecolor="#f4f4ef"
    )
    axes = fig.subplots(len(rows), 3, squeeze=False)
    fig.suptitle(f"Фолд {fold}   /   Обычные кропы standard", weight="bold", size=16)
    names = ["Вид по разметке", "Без подсказки", "С подсказкой"]
    for row, (i, record) in enumerate(rows.iterrows()):
        for col, key in enumerate(["Target", "pyramid", "pyramid_box"]):
            ax = axes[row, col]
            size = images[i].shape[0]
            ax.imshow(images[i], extent=(0, size, 0, size))
            if col:
                heat = maps[key][i, 0]
                overlay = ax.imshow(
                    heat * heat.size,
                    extent=(0, size, 0, size),
                    interpolation="bilinear",
                    norm=LogNorm(vmin=0.25, vmax=16, clip=True),
                    cmap="inferno",
                    alpha=0.58,
                )
            title = (names[col] + "\n" if row == 0 else "") + labels[record[key]]
            ax.set_title(
                title,
                fontsize=11,
                color="#243537"
                if not col or record[key] == record.Target
                else "#aa3321",
            )
            ax.set_axis_off()
    bar = fig.colorbar(
        overlay,
        ax=axes[:, 1:],
        orientation="horizontal",
        shrink=0.8,
        aspect=40,
        pad=0.02,
        ticks=[0.25, 1, 4, 16],
    )
    bar.set_ticklabels(["≤0,25", "1", "4", "≥16"])
    bar.set_label("Вес области относительно равномерного внимания", size=10)
    fig.savefig(out / f"attention_fold{fold}.png", dpi=130)
    rows.to_csv(out / f"attention_fold{fold}_ids.csv", index=False)


def replay(folder, root, out):
    config = json.loads((folder / "run.json").read_text())
    models = config["models"]
    base = next(iter(models.values()))
    fold, size = base["fold"], base["size"]
    if base["smoke"]:
        raise ValueError("A full experiment is required")
    train, valid = split(root, fold)
    manifest = pd.read_csv(folder / "train_sources.csv")
    pd.testing.assert_frame_equal(train, manifest[train.columns])
    if not manifest.eval(
        "0 <= left <= x_min < x_max <= right <= width and 0 <= top <= y_min < y_max <= bottom <= height"
    ).all():
        raise ValueError("Invalid training regions")
    idx = np.load(folder / "indices.npy")
    np.testing.assert_equal(idx.shape, (base["steps"], base["batch"]))
    if idx.min() < 0 or idx.max() >= 2 * len(train):
        raise ValueError("Invalid training sample index")
    frame = pd.read_csv(folder / "validation.csv")
    pd.testing.assert_frame_equal(valid[META], frame[META])
    test = test_frame(root)
    images = ordinary(root, frame.Id, "train", size)
    test_images = ordinary(root, test.Id, "kaggle_test", size)
    maps = {}
    with np.load(folder / "logits.npz") as cached:
        np.testing.assert_array_equal(frame.Id, cached["validation_ids"])
        np.testing.assert_array_equal(test.Id, cached["test_ids"])
        for name, spec in models.items():
            net, actual = load(folder / f"{name}.pt", "cuda")
            np.testing.assert_equal(actual, spec)
            weights = []
            if name.startswith("pyramid"):
                hook = net.register_forward_hook(
                    lambda m, x, y, bucket=weights: bucket.append(y[1].cpu())
                )
            y = infer(net, images, spec["batch"], "cuda").argmax(1)
            if weights:
                hook.remove()
                maps[name] = torch.cat(weights).numpy()
                np.testing.assert_allclose(maps[name].sum((1, 2, 3)), 1.0, atol=1e-5)
            t = infer(net, test_images, spec["batch"], "cuda").argmax(1)
            np.testing.assert_array_equal(y, frame[name])
            np.testing.assert_array_equal(y, cached["val_" + name].argmax(1))
            np.testing.assert_array_equal(t, cached["test_" + name].argmax(1))
            pd.testing.assert_frame_equal(
                test.assign(Target=t), pd.read_csv(folder / csv_name(spec))
            )
            print(
                f"Verified fold {fold} {name}: {len(y)} validation, {len(t)} test",
                flush=True,
            )
    if {"pyramid", "pyramid_box"} <= maps.keys():
        labels = pd.read_csv(root / "classes.csv").set_index("Target").label_ru
        plot_attention(out, fold, frame, images, maps, labels)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("flower-atlas-train"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    args.out.mkdir(parents=True, exist_ok=False)
    tables = {key: [] for key in FILES}
    folds = set()
    for folder in args.runs:
        frame = replay(folder, args.data, args.out)
        fold = frame.fold.iloc[0]
        if fold in folds:
            raise ValueError("Supply at most one run per fold")
        folds.add(fold)
        for key in FILES:
            table = pd.read_csv(folder / key)
            if key == "scores.csv":
                for row in table.itertuples():
                    sub = (
                        frame
                        if row.subset == "all"
                        else frame[frame.dataset_tag == row.subset]
                    )
                    recall = sub[row.model].eq(sub.Target).groupby(sub.Target).mean()
                    np.testing.assert_allclose(recall.mean(), row.ba)
            tables[key].append(table)
            if (
                key in ("paired.csv", "changed_ids.csv")
                and (folder / "box_ablation").exists()
            ):
                tables[key].append(pd.read_csv(folder / "box_ablation" / key))
    labels = pd.read_csv(args.data / "classes.csv").set_index("Target").label_ru
    for key, parts in tables.items():
        table = pd.concat(parts, ignore_index=True)
        if key == "paired.csv":
            plot_gains(args.out, table)
        for column in ("Target", "pred_a", "pred_b"):
            if column in table:
                table[column + "_ru"] = table[column].map(labels)
        table.to_csv(args.out / key, index=False, mode="x", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
