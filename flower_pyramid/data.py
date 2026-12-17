"""Bouquet-disjoint flower splits and RGB inputs. Only training uses source frames."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

PADDING = (124, 116, 104)
KEYS = ("Id", "bouquet_id", "image_path")


def split(root: Path, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the original pilot's row order, including for holdouts other than 0."""
    data = pd.read_csv(root / "train.csv", usecols=["Id", "Target", "fold"])
    attrs = pd.read_csv(root / "train_attributes.csv", usecols=["Id", "dataset_tag"])
    boxes = pd.read_csv(root / "train_crop_bouquets.csv")
    sources = pd.read_csv(
        root / "train_bouquet_composition.csv",
        usecols=["bouquet_id", "image_path", "width", "height"],
    )
    data = (
        data.merge(attrs, on="Id", how="left", validate="1:1")
        .merge(boxes, on="Id", how="left", validate="1:1")
        .merge(sources, on="bouquet_id", how="left", validate="m:1")
    )
    if data.isna().any().any() or not data.Target.isin(range(30)).all():
        raise ValueError("Missing crop metadata or invalid class")
    if not data.dataset_tag.isin(["standard", "new_bouquet"]).all():
        raise ValueError("Unexpected dataset tag")
    if not data.eval(
        "0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height"
    ).all():
        raise ValueError("Crop outside the source frame")
    for key in KEYS:
        if (data.groupby(key).fold.nunique() > 1).any():
            raise ValueError(f"{key} crosses a fold boundary")
    data = pd.concat([data[data.fold != 0], data[data.fold == 0]])
    held = data.fold == fold
    if not held.any() or held.all():
        raise ValueError(f"Empty train or validation for fold {fold}")
    return data[~held].reset_index(drop=True), data[held].reset_index(drop=True)


def _read(path):
    with Image.open(path) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


def _pad(image, size, color=PADDING):
    return np.asarray(
        ImageOps.pad(image, (size, size), Image.Resampling.BILINEAR, color)
    )


def crop_pixels(path: Path, size: int) -> np.ndarray:
    return _pad(_read(path), size)


def ordinary(root: Path, ids, folder: str, size: int) -> np.ndarray:
    """Load inference inputs from crop IDs only, preserving their order."""
    if folder not in ("train", "kaggle_test"):
        raise ValueError(f"Invalid crop folder {folder}")
    ids = list(ids)
    pixels = np.empty((len(ids), size, size, 3), dtype=np.uint8)
    for i, ident in enumerate(ids):
        pixels[i] = crop_pixels(root / folder / f"{ident}.jpg", size)
    return pixels


def training_bank(root: Path, train, valid, size: int, seed: int):
    """Manifest row i maps to ordinary input i and expanded input i + len(train)."""
    for key in (*KEYS, "fold"):
        if set(train[key]) & set(valid[key]):
            raise ValueError(f"Training and validation share {key}")
    if train.empty or train.Id.duplicated().any():
        raise ValueError("Training requires distinct crop IDs")
    manifest = train.reset_index(drop=True)
    n = len(manifest)
    bank = np.zeros((2 * n, size, size, 4), dtype=np.uint8)
    bank[:n, :, :, :3] = ordinary(root, manifest.Id, "train", size)
    bounds = np.empty((n, 4), dtype=int)
    rng = np.random.default_rng(seed)
    for path, group in manifest.groupby("image_path", sort=True):
        source = _read(root / path)
        for row in group.itertuples():
            if source.size != (row.width, row.height):
                raise ValueError(f"Incorrect source dimensions for {path}")
            x, y, x2, y2 = row.x_min, row.y_min, row.x_max, row.y_max
            w, h = x2 - x, y2 - y
            margins = np.rint(rng.uniform(0.06, 0.43, 4) * [w, h, w, h]).astype(int)
            left, top = max(0, x - margins[0]), max(0, y - margins[1])
            right, bottom = (
                min(row.width, x2 + margins[2]),
                min(row.height, y2 + margins[3]),
            )
            bounds[row.Index] = left, top, right, bottom
            tile = source.crop((left, top, right, bottom))
            mask = Image.new("L", tile.size)
            mask.paste(255, (x - left, y - top, x2 - left, y2 - top))
            bank[n + row.Index, :, :, :3] = _pad(tile, size)
            bank[n + row.Index, :, :, 3] = _pad(mask, size, color=0)
    if not bank[n:, :, :, 3].any(axis=(1, 2)).all():
        raise ValueError("Empty transformed box")
    manifest[["left", "top", "right", "bottom"]] = bounds
    return bank, manifest
