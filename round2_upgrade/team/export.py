"""Export six-view class and object probabilities before LA or Priority Rate.

Run in the team's e5d37d1a environment from the project root:
python -m round2_upgrade.team.export --data flower-atlas-train --out round2_raw

This implements a stated TTA recipe. The original make_6x_tta_sub.py and
checkpoint hashes are unavailable. Each OOF image uses its two held-out
checkpoints only. Those checkpoints were selected on that fold's metric.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ARCHS = {
    "r18": ("resnet18", "ensemble_3fold_round2"),
    "dn121": ("densenet121-112", "ensemble_3fold_densenet121_112_round2"),
}
FOLDS = (0, 1, 2)
SEEDS = (42, 43)
ATTRS = {"object_type": 6, "arrangement_type": 2, "difficulty": 3}
OBJECTS = ["bract", "bud", "flower", "foliage", "inflorescence", "other"]
METRIC = "Recall macro"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(path, columns):
    frame = pd.read_csv(path, usecols=columns, dtype={"Id": str})
    require(
        not frame.empty and frame.Id.is_unique and not frame.isna().any().any(),
        f"Missing or duplicated entries in {path}",
    )
    require(frame.Id.str.fullmatch(r"[a-zA-Z0-9_-]+").all(), f"Invalid ID in {path}")
    return frame


def inputs(data):
    train = manifest(data / "train.csv", ["Id", "Target", "fold"])
    attrs = manifest(data / "train_attributes.csv", ["Id", *ATTRS])
    groups = manifest(data / "train_crop_bouquets.csv", ["Id", "bouquet_id"])
    if (data / "kaggle_test/sample_submission.csv").is_file():
        test = manifest(data / "kaggle_test/sample_submission.csv", ["Id"])
        folder = data / "kaggle_test"
    else:
        test = manifest(data / "test.csv", ["Id"])
        folder = data / "test"
    require(set(train.Id) == set(attrs.Id) == set(groups.Id), "Inconsistent train IDs")
    require(set(train.Id).isdisjoint(test.Id), "Shared test and train IDs")
    require(
        set(train.fold) == set(FOLDS) and train.Target.isin(range(30)).all(),
        "Invalid class or fold",
    )
    require(
        attrs[list(ATTRS)].nunique().to_dict() == ATTRS
        and sorted(attrs.object_type.unique()) == OBJECTS,
        "Unexpected attribute mapping",
    )
    train = train.merge(groups, on="Id", validate="1:1", sort=False)
    require(
        train.groupby("bouquet_id").fold.nunique().eq(1).all(),
        "Training bouquet spans folds",
    )
    test["Target"] = 0  # Flowers expects a label column, never used in inference.
    return train, test, folder


def runs(data, factory, train):
    """Match all 12 results files to the input manifests before inference."""
    entries = {}
    common = {
        "train_csv_sha256": sha(data / "train.csv"),
        "attributes_csv_sha256": sha(data / "train_attributes.csv"),
        "head_mode": "parallel",
        "image_size": 112,
        "use_pseudo": True,
        "epochs": 800,
        "num_classes": 30,
        "selection_metric": METRIC,
        "attr_sizes": ATTRS,
        "aux_weights": {"object_type": 0.1, "arrangement_type": 0.0, "difficulty": 0.0},
    }
    for fold in FOLDS:
        pseudo = factory / "pseudo_round2" / f"fold_{fold}" / "new_samples.csv"
        samples = manifest(pseudo, ["Id", "Target", "fold"])
        parent = samples.Id.str.extract(
            rf"^p2_f{fold}_(bqt_[0-9a-f]{{16}})_\d+$", expand=False
        )
        held = train.fold.eq(fold)
        require(
            samples.fold.eq(3).all() and samples.Target.isin(range(30)).all(),
            f"Invalid pseudo labels in {pseudo}",
        )
        require(
            parent.isin(train.loc[~held, "bouquet_id"]).all(),
            f"Unknown or held-out pseudo parent in {pseudo}",
        )
        counts = {
            "validation_fold": fold,
            "validation_samples": int(held.sum()),
            "original_samples": int((~held).sum()),
            "pseudo_samples": len(samples),
            "pseudo_csv_sha256": sha(pseudo),
        }
        for key, (arch, folder) in ARCHS.items():
            for seed in SEEDS:
                path = factory / folder / f"fold_{fold}_seed_{seed}"
                log = json.loads((path / "results.json").read_text(encoding="utf-8"))
                expected = dict(
                    **common, **counts, seed=seed, architecture=f"{arch}_multitask"
                )
                for name, value in expected.items():
                    require(
                        log["config"].get(name) == value, f"Unexpected {name} in {path}"
                    )
                final = log["stages"][-1]
                best = final["best"]
                require(
                    final["epochs"] == 800
                    and 1 <= best["epoch"] <= 800
                    and 0 <= best[METRIC] <= 1,
                    f"Invalid best epoch/score in {path}",
                )
                entries[key, fold, seed] = (path / f"seed_{seed}.pt", best)
    missing = [str(path) for path, _ in entries.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Round 2 checkpoints: " + ", ".join(missing))
    return entries


def load_model(entry, arch, seed, device):
    from sampling_factory.eval_3fold import MultiTaskResNet18

    path, reference = entry
    best = torch.load(path, map_location="cpu", weights_only=True)["best"]
    require(
        best["epoch"] == reference["epoch"]
        and best["metric"] == METRIC
        and math.isclose(best["score"], reference[METRIC], abs_tol=1e-7, rel_tol=0),
        f"Checkpoint disagrees with results.json in {path}",
    )
    model = MultiTaskResNet18(
        30, ATTRS, seed=seed, backbone_name=arch, head_mode="parallel"
    )
    model.load_state_dict(best["model_state_dict"], strict=True)
    return model.eval().to(device=device, dtype=torch.float32)


@torch.inference_mode()
def predict(model, loader, device):
    from sampling_factory.eval_3fold import zoom_batch

    require(not model.training, "Evaluation mode required")
    result = []
    for x, _ in loader:
        x = x.to(device=device, dtype=torch.float32)
        zoom = zoom_batch(x, 1.06)
        small = F.interpolate(
            x, size=96, mode="bilinear", align_corners=False, antialias=True
        )
        predictions = []
        for view in (x, x.flip(3), zoom, zoom.flip(3), small, small.flip(3)):
            logits, other = model(view, return_aux=True)
            probs = logits.float().softmax(1)
            aux = other["object_type"].float().softmax(1)
            require(
                probs.shape == (len(x), 30) and aux.shape == (len(x), 6),
                "Invalid output dimensions",
            )
            predictions.append(torch.cat((probs, aux), dim=1))
        result.append(torch.stack(predictions).mean(0).cpu())
    values = torch.cat(result).numpy()
    require(np.isfinite(values).all(), "Invalid probability")
    return values


def export(train, test, folder, data, entries, out, device, batch):
    from sampling_factory.eval_3fold import Flowers

    out.mkdir(parents=True, exist_ok=False)

    def loader(frame, path):
        return DataLoader(
            Flowers(frame.reset_index(drop=True), path, image_size=112),
            batch_size=batch,
            shuffle=False,
        )

    testing = loader(test, folder)
    oof = {key: np.zeros((len(train), 36), np.float32) for key in ARCHS}
    total = {key: np.zeros((len(test), 36), np.float32) for key in ARCHS}
    for fold in FOLDS:
        held = train.fold.eq(fold).to_numpy()
        valid = loader(train[held], data / "train")
        for key, (arch, _) in ARCHS.items():
            for seed in SEEDS:
                print(f"{arch} fold {fold} seed {seed}", flush=True)
                model = load_model(entries[key, fold, seed], arch, seed, device)
                oof[key][held] += predict(model, valid, device) / len(SEEDS)
                total[key] += predict(model, testing, device) / (
                    len(SEEDS) * len(FOLDS)
                )
                del model
    for key in ARCHS:
        for table in (oof[key], total[key]):
            for group in (table[:, :30], table[:, 30:]):
                require(
                    np.allclose(group.sum(1), 1, atol=1e-5, rtol=0),
                    f"Invalid {key} probabilities",
                )
        with (out / f"{key}.npz").open("xb") as file:
            np.savez_compressed(
                file,
                ids=train.Id.to_numpy(dtype=str),
                fold=train.fold.to_numpy(dtype=np.int64),
                test_ids=test.Id.to_numpy(dtype=str),
                probs=oof[key][:, :30],
                test_probs=total[key][:, :30],
                aux=oof[key][:, 30:],
                test_aux=total[key][:, 30:],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("flower-atlas-train"))
    parser.add_argument(
        "--factory", type=Path, default=Path("sampling_factory/self_training")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--batch", type=int, default=48)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    train, test, folder = inputs(args.data)
    entries = runs(args.data, args.factory, train)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print("object_type:", OBJECTS, flush=True)
    export(train, test, folder, args.data, entries, args.out, device, args.batch)


if __name__ == "__main__":
    main()
