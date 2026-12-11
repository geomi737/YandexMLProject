"""Build fold-safe bouquet proposals, then relabel with independent model predictions."""

import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import pil_to_tensor

from .flower_sweep import (
    BASE,
    OUT,
    D,
    base_model,
    build,
    frames,
    initial,
)
from .train_multitask import PADDING, PSEUDO_DIR, MultiTaskResNet18

IMG = OUT / "pseudo_images"


def candidates():
    tr, va, _ = frames()
    boxes = pd.read_csv(D / "train_crop_bouquets.csv")
    train = boxes.merge(tr[["Id", "fold"]], on="Id")
    assert set(train.bouquet_id).isdisjoint(boxes[boxes.Id.isin(va.Id)].bouquet_id)
    fold = train.set_index("bouquet_id").fold.to_dict()
    catalog = pd.read_csv(D / "train_bouquet_composition.csv").set_index("bouquet_id")
    IMG.mkdir(parents=True, exist_ok=True)
    records = []
    seen = set()

    def add(i, b, img, source):
        rgb = img.convert("RGB")
        tiny = np.array(rgb.resize((9, 8))).astype(int)
        sig = (
            b,
            np.packbits(tiny[:, 1:].mean(2) > tiny[:, :-1].mean(2)).tobytes(),
            tuple(tiny.mean((0, 1)).astype(int) // 16),
        )
        if sig in seen:
            return
        seen.add(sig)
        path = IMG / (i + ".jpg")
        rgb.thumbnail((256, 256))
        rgb.save(path, quality=95)
        records.append({"Id": i, "bouquet_id": b, "fold": fold[b], "source": source})

    for i in pd.read_csv(PSEUDO_DIR / "new_samples.csv").Id:
        b = i.split("sf_")[1].rsplit("_", 2)[0]
        if b in fold:
            with Image.open(PSEUDO_DIR / "new_images" / (i + ".jpg")) as im:
                add(i, b, im, "team")
    for f in sorted((D / "pseudo_v2").glob("exclude_0_*.csv")):
        for r in pd.read_csv(f).itertuples():
            if r.bouquet_id in fold and r.held_out == 0:
                with Image.open(D / r.image_path) as im:
                    add(r.Id, r.bouquet_id, im, "previous")
    rng = np.random.default_rng(832)
    for b, g in train.groupby("bouquet_id"):
        boxes = g[["x_min", "y_min", "x_max", "y_max"]].to_numpy()
        with Image.open(D / catalog.loc[b, "image_path"]) as im:
            w, h = im.size
            typical = np.median(np.sqrt(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)))
            for j in range(14):
                side = int(
                    np.clip(typical * rng.uniform(0.8, 1.35), 36, min(w, h) * 0.6)
                )
                x, y = (
                    np.mean(boxes[j % len(boxes)].reshape(2, 2), axis=0)
                    + rng.normal(size=2) * typical * 0.95
                )
                lo = np.clip(
                    [x - side / 2, y - side / 2], 0, [w - side, h - side]
                ).astype(int)
                hi = lo + side
                overlap = np.maximum(
                    0, np.minimum(hi, boxes[:, 2:]) - np.maximum(lo, boxes[:, :2])
                ).prod(1)
                if (
                    overlap
                    / (side**2 + np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) - overlap)
                    > 0.45
                ).any():
                    continue
                add(f"new_{b}_{j}", b, im.crop((*lo, *hi)), "fresh")
                boxes = np.vstack([boxes, [*lo, *hi]])
    df = pd.DataFrame(records)
    assert df.Id.is_unique and df.fold.isin([1, 2]).all()
    df.to_csv(OUT / "candidates.csv", index=False)
    print(df.source.value_counts(), flush=True)


class Images(Dataset):
    def __init__(self, ids):
        self.ids = list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(IMG / (self.ids[i] + ".jpg")) as im:
            return (
                pil_to_tensor(
                    ImageOps.pad(
                        im.convert("RGB"),
                        (112, 112),
                        method=Image.Resampling.BILINEAR,
                        color=PADDING,
                    )
                ).float()
                / 127.5
                - 1
            )


def teacher(name):
    if name == "parallel":
        m = base_model()
        m.load_state_dict(initial())
    elif name == "residual":
        m = MultiTaskResNet18(
            30,
            {"object_type": 6, "arrangement_type": 2, "difficulty": 3},
            42,
            head_mode="residual-mlp",
        )
        m.load_state_dict(
            torch.load(
                BASE / "residual/seed_42.pt", map_location="cpu", weights_only=False
            )["best"]["model_state_dict"]
        )
    else:
        s = torch.load(OUT / name / "best.pt", map_location="cpu", weights_only=True)
        assert s["config"]["fold"] == 0
        m = build(s["config"].get("arch", "base"))
        m.load_state_dict(s["model"])
    return m


@torch.inference_mode()
def score(name, df):
    path = OUT / ("teacher_" + name + ".npz")
    if path.exists():
        z = np.load(path)
        assert np.array_equal(z["ids"], df.Id)
        return z["p"]
    model = teacher(name).to("cuda", memory_format=torch.channels_last).eval()
    pred = []
    for x in DataLoader(Images(df.Id), batch_size=16):
        x = x.cuda()
        crop = torch.nn.functional.interpolate(
            x[:, :, 6:-6, 6:-6], size=112, mode="bilinear", align_corners=False
        )
        with torch.autocast("cuda", torch.bfloat16):
            p = torch.stack(
                [
                    model(v.contiguous(memory_format=torch.channels_last)).float()
                    for v in (x, x.flip(3), crop, crop.flip(3))
                ],
                1,
            )
        pred.append((p / 0.65).softmax(-1).cpu().numpy())
    p = np.concatenate(pred)
    np.savez_compressed(path, p=p, ids=df.Id.to_numpy(dtype=str))
    print(name, len(p), flush=True)
    return p


def label(second):
    df = pd.read_csv(OUT / "candidates.csv")
    teachers = ["parallel", "residual"] + (["soft1"] if second else [])
    p = np.stack([score(n, df) for n in teachers], 1)
    avg = p.mean((1, 2))
    labels = avg.argmax(1)
    agree = (p.argmax(3) == labels[:, None, None]).mean((1, 2))
    names = pd.read_csv(D / "classes.csv").sort_values("Target").label_id.tolist()
    cat = pd.read_csv(D / "train_bouquet_composition.csv").set_index("bouquet_id")
    allowed = cat.loc[df.bouquet_id, names].to_numpy()[np.arange(len(df)), labels] > 0
    keep = (
        allowed
        & (agree >= 0.875)
        & (avg.max(1) >= 0.70)
        & (p.mean(2).argmax(2) == labels[:, None]).all(1)
    )
    df["Target"] = labels
    df["confidence"] = avg.max(1)
    df[[f"p{i}" for i in range(30)]] = avg
    selected = (
        df[keep]
        .sort_values("confidence", ascending=False)
        .groupby(["bouquet_id", "Target"])
        .head(12)
    )
    selected.to_csv(OUT / ("soft2.csv" if second else "soft1.csv"), index=False)
    print(
        "retained",
        len(selected),
        "classes",
        selected.Target.nunique(),
        selected.source.value_counts(),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "first", "second"])
    a = p.parse_args()
    if a.stage == "prepare":
        candidates()
    else:
        label(a.stage == "second")
