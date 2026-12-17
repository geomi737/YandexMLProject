"""Inference only. Score fresh proposals with fold-matched Compact and two ResNet classifiers."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fusion import DEVICE, Species, network
from pseudo_boxes import BOX, metadata, overlap
from torch.nn import functional as F

HERE = Path(__file__).parent
P = [f"p_{i}" for i in range(30)]


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def ready(model, state):
    model.load_state_dict(state)
    return model.to(DEVICE, memory_format=torch.channels_last).eval()


class Teachers:
    def __init__(self, f, train):
        pair = load(HERE / "residual_runs" / f"pair_{f}.pt")
        ctrl = load(HERE / "team_fusion" / f"control_{f}.pt")
        fused = load(HERE / "team_fusion" / f"fusion_{f}.pt")
        if any(s["fold"] != f for s in (pair, ctrl, fused)) or set(pair["ids"]) != set(
            train.loc[train.fold != f, "Id"]
        ):
            raise ValueError("Wrong teacher split")
        self.compact = ready(
            network("compact", 30 + len(set(pair["group"]))), pair["a"]
        )
        self.control = ready(Species("team", 0, ctrl["hidden"]), ctrl["b"])
        k = len(fused["groups"])
        self.group = ready(network("team", k), fused["a"])
        self.fusion = ready(Species("team", k, fused["hidden"]), fused["b"])
        self.prior = pair["prior"].to(DEVICE)
        assert all(torch.allclose(s["prior"], pair["prior"]) for s in (ctrl, fused))

    def screen(self, x, allowed):
        z = torch.cat([self.compact(b)[:, :30].float() for b in x.split(96)])
        p = (z - self.prior).softmax(1)
        return (p * allowed).amax(1).cpu().numpy()

    def vote(self, x):
        views = torch.cat([x, x.flip(3)])

        def prob(z):
            left, right = z.float().chunk(2)
            return ((left + right) * 0.5 - self.prior).softmax(1)

        a = prob(self.compact(views)[:, :30])
        b = prob(self.control(views))
        c = prob(self.fusion(views, self.group(views).float().softmax(1)))
        center = F.interpolate(
            x[:, :, 12:100, 12:100],
            size=(112, 112),
            mode="bilinear",
            align_corners=False,
        )
        inside = (self.compact(center)[:, :30].float() - self.prior).softmax(1)
        return torch.stack([a, b, c, inside], 1)


def shortlist(boxes, score):
    chosen = []
    for i in np.argsort(-score):
        if score[i] < 0.14 or len(chosen) >= 32:
            break
        if chosen and overlap(boxes[i : i + 1], boxes[chosen]).max() > 0.65:
            continue
        chosen.append(i)
    return chosen


@torch.inference_mode()
def score(teachers, cache, key, allowed):
    with np.load(cache / (key + ".npz")) as z:
        boxes = z["boxes"]
        if not len(boxes):
            return []
        x = (
            torch.from_numpy(z["pixels"]).to(DEVICE).permute(0, 3, 1, 2).float() / 127.5
            - 1
        )
    with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
        keep = shortlist(
            boxes, teachers.screen(x, torch.as_tensor(allowed, device=DEVICE))
        )
        if not keep:
            return []
        pred = (
            torch.cat([teachers.vote(batch) for batch in x[keep].split(16)])
            .cpu()
            .numpy()
        )
    return records(key, boxes[keep], pred, allowed)


def records(key, boxes, pred, allowed):
    rows = []
    for box, views in zip(boxes, pred):
        raw = views[:3].mean(0)
        target = int(raw.argmax())
        votes = int((views[:3].argmax(1) == target).sum())
        if (
            not allowed[target]
            or votes < 2
            or raw[target] < 0.42
            or views[3, target] < 0.10
        ):
            continue
        soft = raw * allowed
        soft = soft / soft.sum()
        confidence = float(raw[target])
        strict = (
            votes == 3
            and confidence >= 0.70
            and views[3].argmax() == target
            and views[3, target] >= 0.25
        )
        ident = key + "_" + "_".join(map(str, box))
        row = {
            "Id": ident,
            "bouquet_id": key,
            "Target": target,
            "votes": votes,
            "confidence": confidence,
            "center_score": float(views[3, target]),
            "strict": bool(strict),
            "weight": round(0.2 + 0.4 * np.clip((confidence - 0.7) / 0.3, 0, 1), 5)
            if strict
            else 0.0,
        }
        row.update(zip(BOX, box))
        row.update(zip(P, soft))
        rows.append(row)
    return rows


@torch.inference_mode()
def rescore_legacy(args, train, meta, names, folds):
    from fusion import pad, tensor
    from PIL import Image, ImageOps

    old = pd.read_csv(args.data / "all_mined.csv")
    if not old.bouquet_id.map(folds).eq(old.fold).all():
        raise ValueError("Legacy bouquet split mismatch")
    out = args.cache / "legacy"
    out.mkdir(exist_ok=True)
    for f in args.folds:
        teachers = Teachers(f, train)
        for i, (key, group) in enumerate(old[old.fold == f].groupby("bouquet_id")):
            path = out / (key + ".csv")
            if path.exists():
                continue
            boxes = group[BOX].to_numpy()
            with Image.open(args.data / meta.loc[key, "image_path"]) as src:
                im = ImageOps.exif_transpose(src).convert("RGB")
            x = tensor([pad(im.crop(tuple(box))) for box in boxes])
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                pred = (
                    torch.cat([teachers.vote(batch) for batch in x.split(12)])
                    .cpu()
                    .numpy()
                )
            rows = records(
                key, boxes, pred, meta.loc[key, names].to_numpy(dtype=float) > 0
            )
            for row in rows:
                row.update(fold=f, held_out=f)
            tmp = path.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(path)
            if i % 100 == 0:
                print("legacy", f, i, flush=True)


def main(args):
    torch.set_num_threads(4)
    train, meta, names = metadata(args.data)
    folds = train.groupby("bouquet_id").fold.first()
    if args.legacy:
        return rescore_legacy(args, train, meta, names, folds)
    for f in args.folds:
        teachers = Teachers(f, train)
        out = args.cache / f"scores_{f}"
        out.mkdir(exist_ok=True)
        for i, (key, fold) in enumerate(folds[folds != f].items()):
            path = out / (key + ".csv")
            if path.exists():
                continue
            allowed = meta.loc[key, names].to_numpy(dtype=float) > 0
            rows = score(teachers, args.cache, key, allowed)
            for row in rows:
                row.update(fold=int(fold), held_out=f)
            tmp = path.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(path)
            if i % 50 == 0:
                print(f, i, key, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument(
        "--folds", nargs="+", type=int, choices=range(3), default=[0, 1, 2]
    )
    main(parser.parse_args())
