"""Compare the team's fold-0 models and reproduce a local CSV from saved weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

if __package__:
    from .train_multitask import PADDING, Flowers, MultiTaskResNet18
else:
    from train_multitask import PADDING, Flowers, MultiTaskResNet18


def average_snapshots(paths):
    if not paths:
        raise ValueError("Missing late checkpoints")
    total = {}
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=True)
        for key, value in state.items():
            if key not in total or not value.is_floating_point():
                total[key] = value.clone()
            else:
                total[key].add_(value)
    for value in total.values():
        if value.is_floating_point():
            value.div_(len(paths))
    return total


def views(x):
    yield x
    yield x.flip(3)
    for angle, scale in ((-10, 1.0), (10, 1.0), (0, 1.10)):
        v = TF.affine(
            x,
            angle,
            [0, 0],
            scale,
            [0.0, 0.0],
            interpolation=InterpolationMode.BILINEAR,
            fill=[c / 127.5 - 1 for c in PADDING],
        )
        yield v
        yield v.flip(3)


@torch.inference_mode()
def logits(model, loader, device):
    batches = []
    for x, _ in loader:
        x = x.to(device, memory_format=torch.channels_last)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            batches.append(
                torch.stack([model(v).float() for v in views(x)], dim=1).cpu()
            )
    return torch.cat(batches)


def load_run(folder):
    cfg = json.loads((folder / "results.json").read_text(encoding="utf-8"))["config"]
    if (
        cfg["validation_fold"] != 0
        or cfg["image_size"] != 112
        or cfg["num_classes"] != 30
    ):
        raise ValueError("Expected fold 0, 112 pixels and 30 classes")
    # Only load locally generated optimizer checkpoints.
    state = torch.load(
        folder / f"seed_{cfg['seed']}.pt", map_location="cpu", weights_only=False
    )
    if len(state["metrics"]["val"]) != cfg["epochs"]:
        raise ValueError(f"Training incomplete in {folder}")
    model = MultiTaskResNet18(
        30,
        cfg["attr_sizes"],
        cfg["seed"],
        dropout=cfg["dropout"],
        head_mode=cfg["head_mode"],
        mlp_hidden=cfg["mlp_hidden"] or 128,
    )
    if cfg.get("se"):
        from sampling_factory.sweep_models import add_se
        add_se(model.backbone)
    late = [
        folder / f"epoch_{e}.pt"
        for e in range(max(1, cfg["epochs"] - 99), cfg["epochs"] + 1)
        if e % 25 == 0 or e == cfg["epochs"]
    ]
    return model, {
        "best": state["best"]["model_state_dict"],
        "last": state["model"],
        "average": average_snapshots(late),
    }


def predictions(z, prior):
    # All choices use only class counts from the original training split.
    for count, name in [(1, "plain"), (2, "flip"), (8, "views")]:
        mean = z[:, :count].mean(1)
        yield name, mean.softmax(1).numpy()
        if count > 1:
            yield name + "_prior", (mean - prior).softmax(1).numpy()
            yield name + "_prob", z[:, :count].softmax(2).mean(1).numpy()


def run(data, folders, out, multiscale=False):
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    train = pd.read_csv(data / "train.csv")
    val = train[train.fold == 0].merge(
        pd.read_csv(data / "train_attributes.csv"), validate="1:1"
    )
    test_dir = data / "kaggle_test"
    sample = pd.read_csv(test_dir / "sample_submission.csv")
    if len(val) != 1144 or len(sample) != 676 or not sample.Id.is_unique:
        raise ValueError("Unexpected validation or test IDs")
    prior = (
        0.25
        * torch.tensor(np.bincount(train.loc[train.fold != 0, "Target"])).float().log()
    )
    ids = np.concatenate([val.Id.values, sample.Id.values]).astype(str)
    loaders = {}

    def cached_logits(model, key, size):
        cache = out / (key + ("" if size == 112 else f"_{size}px") + ".npz")
        if cache.exists():
            with np.load(cache) as z:
                if not np.array_equal(z["ids"], ids):
                    raise ValueError("Cached IDs changed")
                return torch.from_numpy(z["logits"])
        if size not in loaders:
            loaders[size] = [
                DataLoader(Flowers(frame, folder, image_size=size), batch_size=32)
                for frame, folder in [(val, data / "train"), (sample, test_dir)]
            ]
        raw = torch.cat([logits(model, loader, device) for loader in loaders[size]])
        tmp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ids=ids, logits=raw.numpy())
        tmp.replace(cache)
        return raw

    scores = {}
    for folder in folders:
        model, states = load_run(folder)
        model.to(device, memory_format=torch.channels_last).eval()
        for kind, state in states.items():
            model.load_state_dict(state)
            key = folder.name + "_" + kind
            digest = hashlib.sha256()
            for value in state.values():
                digest.update(value.contiguous().numpy().tobytes())
            cache_key = f"{key}_{digest.hexdigest()[:16]}"
            raw = cached_logits(model, cache_key, 112)
            for view, p in predictions(raw, prior):
                scores[key + "_" + view] = p
            if multiscale:
                scales = [cached_logits(model, cache_key, s) for s in (96, 112, 128)]
                mean = torch.cat(scales, dim=1).mean(1)
                scores[key + "_scales"] = mean.softmax(1).numpy()
                scores[key + "_scales_prior"] = (mean - prior).softmax(1).numpy()
            print("Evaluated", key, flush=True)
    for folder in folders:
        prefix = folder.name + "_best_"
        for key in list(scores):
            if key.startswith(prefix):
                view = key[len(prefix) :]
                scores[folder.name + "_both_" + view] = (
                    scores[key] + scores[folder.name + "_last_" + view]
                ) / 2
    if len(folders) > 1:
        prefix = folders[0].name + "_"
        for key in list(scores):
            if key.startswith(prefix):
                suffix = key[len(prefix) :]
                scores["ensemble_" + suffix] = np.mean(
                    [scores[f.name + "_" + suffix] for f in folders], axis=0
                )
    rows = []
    for name, p in scores.items():
        if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1):
            raise ValueError(name)
        correct = val.Target.eq(p[: len(val)].argmax(1))
        standard = val.dataset_tag.eq("standard")
        rows.append(
            {
                "recipe": name,
                "ba": correct.groupby(val.Target).mean().mean(),
                "standard": correct[standard].groupby(val.Target).mean().mean(),
                "accuracy": correct.mean(),
            }
        )
    table = pd.DataFrame(rows).sort_values(["ba", "standard"], ascending=False)
    table.to_csv(out / "scores.csv", index=False)
    print(table.head(12).to_string(index=False))
    winner = table.iloc[0].recipe
    p = scores[winner]
    val["prediction"] = p[: len(val)].argmax(1)
    val.to_csv(out / "validation.csv", index=False)
    sample["Target"] = p[len(val) :].argmax(1)
    sample[["Id", "Target"]].to_csv(out / "submission_local.csv", index=False)
    np.savez_compressed(
        out / "winner.npz", recipe=winner, validation=p[: len(val)], test=p[len(val) :]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument(
        "--multiscale",
        action="store_true",
        help="Also average views at 96, 112 and 128 pixels",
    )
    args = parser.parse_args()
    run(args.data, args.runs, args.out, args.multiscale)
