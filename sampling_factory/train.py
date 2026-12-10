import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset
from torchvision.transforms.functional import pil_to_tensor

from ansamble_experiment.experiment import (
    BATCH_SIZE, BEST_METRIC, IMAGE_SIZE, LEARNING_RATE, SAMPLING_POWER, STEPS_PER_EPOCH, load_data,
)
from ansamble_experiment.overfix_experiment import (
    DROPOUT, WEIGHT_DECAY, OUTPUT_DIR as TEACHER_DIR,
)
from ansamble_experiment.overfix_experiment import (
    cache_validation, evaluate_stage, train_member, write_json,
)
from sampling_factory.generate import DATA_DIR, FACTORY_DIR, FIELDS, load_bouquets, source_and_attempt

SEEDS = (42, 43, 44, 45, 46)


class GeneratedFlowers(Dataset):
    def __init__(self, rows, image_dir, augmentation):
        self.ids = rows.Id.tolist()
        self.targets = rows.Target.tolist()
        self.image_dir = image_dir
        self.augmentation = augmentation

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.image_dir / f"{self.ids[index]}.jpg") as source:
            image = source.convert("RGB")
        if self.augmentation is not None:
            image = self.augmentation(image)
        return pil_to_tensor(image).float().div_(127.5).sub_(1), self.targets[index]


def load_generated(data_dir, output_dir):
    generation_path = output_dir / "generation.json"
    generation = json.loads(generation_path.read_text()) if generation_path.is_file() else {}
    bouquets, _, _ = load_bouquets(data_dir, mono_only=generation.get("mono_only", False))
    frame = pd.read_csv(output_dir / "new_samples.csv")
    if tuple(frame.columns) != FIELDS or not frame.Id.is_unique or not frame.fold.eq(3).all():
        raise ValueError("Expected unique Id, Target, fold rows with fold=3")
    if frame.empty:
        raise ValueError("No generated crops")
    original_ids = set(pd.read_csv(data_dir / "train.csv", usecols=["Id"]).Id)
    for (image_id, target, _) in frame.itertuples(index=False, name=None):
        bouquet, _, _ = source_and_attempt(image_id)
        if (image_id in original_ids or bouquet not in bouquets or target not in bouquets[bouquet][1]
                or not (output_dir / "new_images" / f"{image_id}.jpg").is_file()):
            raise ValueError(f"Invalid generated sample: {image_id}")
    return frame


def run(data_dir, output_dir, *, epochs=500, device=None):
    if epochs < 1:
        raise ValueError("Expected positive epochs")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    generated = load_generated(data_dir, output_dir)
    original, val_loader, num_classes = load_data(data_dir, overfix_augmentation=True)
    pseudo = GeneratedFlowers(generated, output_dir / "new_images", original.augmentation)
    train_images = ConcatDataset((original, pseudo))
    train_images.targets = original.targets + pseudo.targets
    val_loader = cache_validation(val_loader)

    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    results_path = output_dir / "results.json"
    config = {
        "dropout": DROPOUT, "weight_decay": WEIGHT_DECAY, "epochs": epochs, "seeds": list(SEEDS),
        "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE, "steps_per_epoch": STEPS_PER_EPOCH,
        "learning_rate": LEARNING_RATE, "sampling_power": SAMPLING_POWER,
        "validation_fold": 0,
        "selection_metric": BEST_METRIC, "device": str(device), "torch": str(torch.__version__),
        "train_csv_sha256": hashlib.sha256((data_dir / "train.csv").read_bytes()).hexdigest(),
        "new_samples_sha256": hashlib.sha256((output_dir / "new_samples.csv").read_bytes()).hexdigest(),
    }
    if results_path.is_file():
        results = json.loads(results_path.read_text())
        if results["config"] != config:
            raise ValueError("Saved run configuration differs. Use a separate output directory.")
    else:
        teacher = json.loads((TEACHER_DIR / "results.json").read_text())
        results = {
            "config": config,
            "original_training_samples": len(original),
            "generated_training_samples": len(pseudo),
            "validation_samples": len(val_loader.dataset),
            "num_classes": num_classes,
            "teacher": teacher["stages"][-1]["ensemble"],
            "stages": [],
        }
        write_json(results_path, results)
    print(f"{device} · train {len(original)} originals + {len(pseudo)} crops · "
          f"val {len(val_loader.dataset)} · seeds {SEEDS}", flush=True)

    complete = {stage["epochs_per_member"] for stage in results["stages"]}
    milestones = [target for target in (60, 200) if target < epochs] + [epochs]
    for target in milestones:
        if target in complete:
            continue
        for seed in SEEDS:
            train_member(
                seed, train_images, val_loader, num_classes=num_classes,
                end_epoch=target, path=checkpoint_dir / f"seed_{seed}.pt",
                device=device,
            )
        stage = {"epochs_per_member": target, **evaluate_stage(
            checkpoint_dir, val_loader, num_classes, device, stages_seeds=SEEDS,
            reference_checkpoint=None,
        )}
        results["stages"].append(stage)
        write_json(results_path, results)
        print(f"Stage {target}: ensemble {stage['ensemble'][BEST_METRIC]:.2%} BA, "
              f"teacher {results['teacher'][BEST_METRIC]:.2%} BA", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an ensemble on original and generated crops.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=FACTORY_DIR)
    parser.add_argument("--epochs", type=int, default=500)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, epochs=args.epochs)
