"""Two independent RGB networks with probability fusion after global pooling."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms as T
from torchvision.models.resnet import BasicBlock, ResNet

from bouquet_crop import BouquetCrops
from compact import compact_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAD = (124, 116, 104)
augment = T.Compose(
    [
        T.RandomHorizontalFlip(),
        T.RandomAffine(
            12,
            translate=(0.07, 0.07),
            scale=(0.87, 1.12),
            interpolation=T.InterpolationMode.BILINEAR,
            fill=PAD,
        ),
        T.ColorJitter(0.19, 0.17),
    ]
)


class DropBlock(BasicBlock):
    def forward(self, x):
        return nn.functional.dropout(super().forward(x), 0.2, self.training)


def network(arch, outputs):
    if arch == "compact":
        return compact_model(outputs)
    # Team architecture from best_current/example.ipynb, revision 3e0baad.
    net = ResNet(DropBlock, [2, 2, 2, 2], num_classes=outputs)
    net.conv1 = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1, bias=False),
    )
    net.maxpool = nn.Identity()
    for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
        block = stage[0]
        if block.downsample is not None:
            block.stride = 1
            block.conv1.stride = block.downsample[0].stride = (1, 1)
        stage.add_module("avgpool", nn.AvgPool2d(2))
    return nn.Sequential(*list(net.children())[:-1], nn.Flatten(), net.fc)


class Species(nn.Module):
    def __init__(self, arch, groups, hidden):
        super().__init__()
        base = network(arch, 30)
        self.encoder = base[:-1]
        width = base[-1].in_features + groups
        self.head = (
            nn.Sequential(
                nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 30)
            )
            if hidden
            else nn.Linear(width, 30)
        )

    def forward(self, images, probs=None):
        features = self.encoder(images)
        if probs is not None:
            features = torch.cat((features, probs), dim=1)
        return self.head(features)


def mapping(groups):
    if any(not g for g in groups) or sorted(sum(groups, [])) != list(range(30)):
        raise ValueError("Assign each Target 0..29 to exactly one nonempty group")
    result = np.empty(30, dtype=int)
    for i, members in enumerate(groups):
        result[members] = i
    return result


def pad(image):
    return ImageOps.pad(
        image.convert("RGB"), (112, 112), method=Image.Resampling.BILINEAR, color=PAD
    )


def read(path):
    with Image.open(path) as im:
        return pad(ImageOps.exif_transpose(im))


def tensor(images):
    return (
        torch.stack([T.functional.pil_to_tensor(im) for im in images])
        .to(DEVICE, dtype=torch.float32, memory_format=torch.channels_last)
        .div_(127.5)
        .sub_(1)
    )


def fit(model, frame, images, crops, cfg, teachers=None, coarse=False):
    y = frame.Target.to_numpy()
    labels = mapping(cfg["groups"])[y] if coarse else y
    weights = np.bincount(y)[y].astype(float) ** (-0.75)
    if teachers:
        for fold, (seen, teacher) in teachers.items():
            if set(seen) & {fold, *set(range(3)).difference(frame.fold)}:
                raise ValueError("Teacher saw held-out bouquets")
            teacher.eval().requires_grad_(False)
    model.to(DEVICE, memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(model.parameters(), weight_decay=0.015)
    steps = cfg["steps"] * cfg["epochs"]
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, total_steps=steps)
    rng = np.random.default_rng(cfg["seed"])
    ids, folds = frame.Id.to_numpy(), frame.fold.to_numpy()
    for step in range(steps):
        idx = rng.choice(len(y), cfg["batch"], p=weights / weights.sum())
        batch = []
        for i in idx:
            im = images[ids[i]]
            if crops is not None and random.random() < 0.5:
                im = pad(crops[crops.positions[ids[i]]])
            batch.append(augment(im))
        x = tensor(batch)
        probs = None
        if teachers:
            probs = x.new_empty((len(idx), len(cfg["groups"])))
            with torch.no_grad():
                for f in np.unique(folds[idx]):
                    mask = torch.as_tensor(folds[idx] == f, device=DEVICE)
                    probs[mask] = teachers[f][1](x[mask]).softmax(1)
        logits = model(x) if coarse else model(x, probs)
        loss = nn.functional.cross_entropy(
            logits, torch.as_tensor(labels[idx], device=DEVICE), label_smoothing=0.05
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (step + 1) % cfg["steps"] == 0:
            print(
                "epoch",
                (step + 1) // cfg["steps"],
                "loss",
                round(loss.item(), 4),
                flush=True,
            )
    return model.eval()


@torch.inference_mode()
def predict(path, images):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    k = len(saved["groups"]) if saved["a"] is not None else 0
    a = network(saved["arch"], k) if k else None
    b = Species(saved["arch"], k, saved["hidden"])
    for key, model in (("a", a), ("b", b)):
        if model is not None:
            model.load_state_dict(saved[key])
            model.to(DEVICE).eval()
    outputs = []
    for start in range(0, len(images), 16):
        x = tensor(images[start : start + 16])
        views = []
        for view in (x, x.flip(3)):
            p = a(view).softmax(1) if k else x.new_empty((len(view), 0))
            scores = b(view, p) - saved["prior"].to(DEVICE)
            views.append(torch.cat((scores.softmax(1), p), 1))
        outputs.append(torch.stack(views).mean(0).cpu().numpy())
    return np.concatenate(outputs)


def seed(value):
    random.seed(value)
    torch.manual_seed(value)


def train(args):
    root, out = args.data, args.out
    groups = json.loads(args.groups.read_text(encoding="utf-8-sig"))
    mapping(groups)
    cfg = dict(
        groups=groups,
        arch=args.arch,
        hidden=args.hidden,
        seed=args.seed,
        epochs=args.epochs,
        steps=args.steps,
        batch=args.batch,
        crops=args.crops,
    )
    tr = pd.read_csv(root / "train.csv")
    tr = tr.merge(
        pd.read_csv(root / "train_crop_bouquets.csv")[["Id", "bouquet_id"]],
        how="left",
        validate="1:1",
    )
    if (
        tr.isna().any().any()
        or set(tr.fold) != {0, 1, 2}
        or tr.groupby("bouquet_id").fold.nunique().max() != 1
        or any(set(t.Target) != set(range(30)) for _, t in tr.groupby("fold"))
    ):
        raise ValueError("Invalid bouquet split or missing labels")
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Use a separate output directory for changed settings")
    config.write_text(json.dumps(cfg, indent=2))
    images = {i: read(root / "train" / (i + ".jpg")) for i in tr.Id}
    crops = None
    if args.crops:
        crops = BouquetCrops(root, tr, tr.iloc[:0])
        crops.positions = dict(zip(tr.Id, range(len(tr))))

    def teacher(seen):
        rows = tr[tr.fold.isin(seen)]
        path = out / ("teacher_" + "".join(map(str, seen)) + ".pt")
        seed(args.seed)
        model = network(args.arch, len(groups))
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if (
                saved["ids"] != rows.Id.tolist()
                or saved["targets"] != rows.Target.tolist()
            ):
                raise ValueError("Cached teacher split changed")
            model.load_state_dict(saved["state"])
        else:
            print("Training", path, flush=True)
            fit(model, rows, images, crops, cfg, coarse=True)
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(
                    state=model.state_dict(),
                    ids=rows.Id.tolist(),
                    targets=rows.Target.tolist(),
                ),
                tmp,
            )
            tmp.replace(path)
        return seen, model.to(DEVICE).eval()

    results = []
    for f in args.folds:
        seen = sorted({0, 1, 2} - {f})
        rows = tr[tr.fold != f]
        val = tr[tr.fold == f]
        teachers = {i: teacher([j for j in seen if j != i]) for i in seen}
        a = teacher(seen)[1]
        prior = (
            torch.as_tensor(np.bincount(rows.Target.to_numpy())).float().log() * 0.25
        )
        for mode in ["fusion", "control"] if args.control else ["fusion"]:
            path = out / f"{mode}_{f}.pt"
            print("Training", path, flush=True)
            seed(args.seed)
            fused = mode == "fusion"
            b = Species(args.arch, len(groups) if fused else 0, args.hidden)
            fit(b, rows, images, crops, cfg, teachers if fused else None)
            torch.save(
                dict(
                    **cfg,
                    fold=f,
                    prior=prior,
                    a=a.state_dict() if fused else None,
                    b=b.state_dict(),
                ),
                path,
            )
            pred = predict(path, [images[i] for i in val.Id])
            result = val.copy()
            result["mode"] = mode
            result["prediction"] = pred[:, :30].argmax(1)
            for i, column in enumerate(pred.T):
                result[
                    ("species_" + str(i)) if i < 30 else ("group_" + str(i - 30))
                ] = column
            result.to_csv(path.with_suffix(".csv"), index=False)
            results.append(result)
    combined = pd.concat(results).merge(
        pd.read_csv(root / "train_attributes.csv")[["Id", "dataset_tag"]],
        validate="m:1",
    )
    for mode, part in combined.groupby("mode"):
        assert part.Id.is_unique
        for name, sub in [
            ("all", part),
            ("standard", part[part.dataset_tag == "standard"]),
        ]:
            print(
                mode,
                name,
                len(sub),
                sub.prediction.eq(sub.Target).groupby(sub.Target).mean().mean(),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--predict", type=Path, nargs="+")
    parser.add_argument(
        "--groups", type=Path, default=Path(__file__).with_name("groups_visual.json")
    )
    parser.add_argument("--arch", choices=["compact", "team"], default="compact")
    parser.add_argument(
        "--folds", type=int, choices=range(3), nargs="+", default=[0, 1, 2]
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    for flag in ("control", "hidden", "crops"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.predict:
        folder = args.data / "kaggle_test"
        sample = pd.read_csv(folder / "sample_submission.csv")
        assert sample.Id.is_unique and len(sample) == 676
        images = [read(folder / (i + ".jpg")) for i in sample.Id]
        scores = np.mean([predict(p, images)[:, :30] for p in args.predict], axis=0)
        if not np.isfinite(scores).all():
            raise ValueError("Invalid probabilities")
        sample["Target"] = scores.argmax(1)
        sample[["Id", "Target"]].to_csv(args.out, index=False, mode="x")
    else:
        train(args)


if __name__ == "__main__":
    main()
