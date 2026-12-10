import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from ansamble_experiment.experiment import load_data, make_member, make_train_loader
from ansamble_experiment.overfix_experiment import DROPOUT, cache_validation, read_checkpoint, train_member, write_json
from sampling_factory.confident import MixedBatchLoader, PSEUDO_LOSS_WEIGHT
from sampling_factory.generate import DATA_DIR, FACTORY_DIR
from sampling_factory.train import GeneratedFlowers, load_generated

REFERENCE_DIR = FACTORY_DIR / "self_training" / "round_02"
OUTPUT_DIR = FACTORY_DIR / "self_training" / "hard_weight_4"
SEED = 42


def hard_sampler(loader, labels, hard, multiplier):
    base = loader.sampler.weights
    weighted = base * torch.where(hard, multiplier, 1.0)
    class_mass = torch.bincount(labels, weights=base)
    adjusted_mass = torch.bincount(labels, weights=weighted)
    weighted *= class_mass[labels] / adjusted_mass[labels]
    sampler = WeightedRandomSampler(weighted, loader.sampler.num_samples, generator=loader.sampler.generator)
    total_draws = sampler.num_samples
    summary = {
        "expected_hard_per_epoch_before": total_draws * (base[hard].sum() / base.sum()).item(),
        "expected_hard_per_epoch_after": total_draws * (weighted[hard].sum() / weighted.sum()).item(),
    }
    return DataLoader(loader.dataset, batch_size=loader.batch_size, sampler=sampler), summary


@torch.inference_mode()
def evaluate_checkpoint(path, train, val, train_hard, val_hard, *, num_classes, device):
    checkpoint = read_checkpoint(path)["best"]
    model = make_member(num_classes, SEED, dropout=DROPOUT)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device=device, memory_format=torch.channels_last).eval()
    result = {"epoch": checkpoint["epoch"], "checkpoint_score": checkpoint["score"]}
    augmentation = train.augmentation
    train.augmentation = None
    try:
        train_loader = DataLoader(train, batch_size=val.batch_size)
        for split, loader, hard in (("train", train_loader, train_hard), ("val", val, val_hard)):
            losses, labels, predictions = [], [], []
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                for images, target in loader:
                    logits = model(images.to(device))
                    losses.append(F.cross_entropy(logits, target.to(device), reduction="none").cpu())
                    labels.append(target.cpu())
                    predictions.append(logits.argmax(dim=1).cpu())
            losses, labels, predictions = map(torch.cat, (losses, labels, predictions))
            result[split] = {}
            for name, mask in (("all", torch.ones_like(hard)), ("hard", hard)):
                hits, targets = predictions[mask].eq(labels[mask]), labels[mask]
                counts = torch.bincount(targets, minlength=num_classes)
                counts_correct = torch.bincount(targets[hits], minlength=num_classes)
                present = counts > 0
                result[split][name] = {
                    "samples": int(mask.sum()), "classes": int(present.sum()),
                    "correct": int(hits.sum()), "accuracy": hits.double().mean().item(),
                    "balanced_accuracy": (counts_correct[present].double() / counts[present]).mean().item(),
                    "loss": losses[mask].double().mean().item(),
                }
    finally:
        train.augmentation = augmentation
    if abs(result["val"]["all"]["balanced_accuracy"] - checkpoint["score"]) > 1e-8:
        raise ValueError(f"Could not reproduce the validation score in {path}")
    return result


def run(data_dir, output_dir, *, multiplier, device=None):
    if multiplier < 1:
        raise ValueError("The hard-example multiplier must be at least one")
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    reference = json.loads((REFERENCE_DIR / "results.json").read_text())["config"]
    if (device.type != reference["device"] or str(torch.__version__) != reference["torch"]
            or hashlib.sha256((data_dir / "train.csv").read_bytes()).hexdigest() != reference["train_csv_sha256"]
            or hashlib.sha256((REFERENCE_DIR / "new_samples.csv").read_bytes()).hexdigest() != reference["new_samples_sha256"]):
        raise ValueError("Expected the same training data, pseudo-labels and runtime as round_02")
    epochs = reference["epochs"]
    original, val, num_classes = load_data(data_dir, overfix_augmentation=True)
    val = cache_validation(val)
    labels = load_generated(data_dir, REFERENCE_DIR)
    pseudo = GeneratedFlowers(labels, REFERENCE_DIR / "new_images", original.augmentation)

    frame = pd.read_csv(data_dir / "train.csv")
    attributes_path = data_dir / "train_attributes.csv"
    attributes = pd.read_csv(attributes_path, usecols=["Id", "difficulty"])
    frame = frame.merge(attributes, on="Id", validate="one_to_one")
    train_rows, val_rows = frame[frame.fold.ne(0)], frame[frame.fold.eq(0)]
    if train_rows.Target.tolist() != original.targets or val_rows.Target.tolist() != val.dataset.tensors[1].tolist():
        raise ValueError("Difficulty annotations do not align with the data loaders")
    train_hard = torch.tensor(train_rows.difficulty.eq("hard").tolist())
    val_hard = torch.tensor(val_rows.difficulty.eq("hard").tolist())
    if not train_hard.any() or not val_hard.any():
        raise ValueError("Both splits need hard examples")
    original_loader, sampling = hard_sampler(
        make_train_loader(original, SEED), torch.tensor(original.targets), train_hard, multiplier,
    )

    path = output_dir / "results.json"
    config = {**reference, "seeds": [SEED], "hard_multiplier": multiplier,
              "attributes_sha256": hashlib.sha256(attributes_path.read_bytes()).hexdigest()}
    if path.is_file():
        results = json.loads(path.read_text())
        if results["config"] != config:
            raise ValueError("Saved configuration differs. Use a separate output directory.")
    else:
        baseline_path = REFERENCE_DIR / "checkpoints" / "pseudo" / f"seed_{SEED}.pt"
        baseline = evaluate_checkpoint(baseline_path, original, val, train_hard, val_hard,
                                       num_classes=num_classes, device=device)
        results = {"config": config, "sampling": sampling, "baseline": baseline}
        write_json(path, results)
    print("Hard samples per epoch", sampling, flush=True)
    print("Baseline", json.dumps(results["baseline"]), flush=True)
    checkpoint_path = output_dir / "checkpoints" / f"seed_{SEED}.pt"
    train_member(SEED, original, val, num_classes=num_classes, end_epoch=epochs, path=checkpoint_path,
                 device=device, train_loader=MixedBatchLoader(original_loader, pseudo),
                 pseudo_loss_weight=PSEUDO_LOSS_WEIGHT)
    results["hard_oversampled"] = evaluate_checkpoint(
        checkpoint_path, original, val, train_hard, val_hard, num_classes=num_classes, device=device,
    )
    write_json(path, results)
    print("Hard oversampling", json.dumps(results["hard_oversampled"]), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare one ResNet-18 with more frequent hard-example sampling.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--multiplier", type=float, default=4.0)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, multiplier=args.multiplier)
