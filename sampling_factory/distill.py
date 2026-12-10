import argparse
import hashlib
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ansamble_experiment.experiment import BATCH_SIZE, BEST_METRIC, IMAGE_SIZE, DataModel, load_data, make_train_loader
from ansamble_experiment.overfix_experiment import cache_validation, load_ensemble, read_checkpoint, train_member, write_json
from sampling_factory.confident import MixedBatchLoader, PSEUDO_LOSS_WEIGHT
from sampling_factory.no_maxpool import (
    DATA_DIR, ONECYCLE_DIR, REFERENCE_DIR, SEED, SEEDS, TWO_CONV_STEM, best_validation,
    make_model_layer4_stride1, make_model_two_conv_stem, onecycle_directory,
)
from sampling_factory.train import GeneratedFlowers, load_generated

TEACHER_DIR = ONECYCLE_DIR.with_name(f"{ONECYCLE_DIR.name}_112")
OUTPUT_DIR = TEACHER_DIR.with_name(f"{TEACHER_DIR.name}_distilled")
TEMPERATURE = 2.0
DISTILLATION_WEIGHT = 0.3


class TeacherTargets(Dataset):
    def __init__(self, dataset, probabilities):
        self.dataset = dataset
        self.targets = dataset.targets
        self.probabilities = probabilities

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, target = self.dataset[index]
        return image, target, self.probabilities[index]


class DistillationBatchLoader(MixedBatchLoader):
    def __iter__(self):
        for original, pseudo in self.batches():
            images, labels, original_probs = original
            pseudo_images, pseudo_labels, pseudo_probs = pseudo
            self.teacher_probabilities = torch.cat((original_probs, pseudo_probs))
            yield torch.cat((images, pseudo_images)), torch.cat((labels, pseudo_labels))


@dataclass
class DistillationTrainer(DataModel):
    pseudo_loss_weight: float = PSEUDO_LOSS_WEIGHT

    def _training_loss(self, logits, targets, loader, cross_entropy):
        hard_loss = super()._training_loss(logits, targets, loader, cross_entropy)
        log_probabilities = (logits.float() / TEMPERATURE).log_softmax(dim=1)
        teacher = loader.teacher_probabilities.to(logits.device)
        divergence = F.kl_div(log_probabilities, teacher, reduction="none").sum(dim=1)
        pseudo_count = loader.pseudo_batch_size
        soft_loss = divergence[:-pseudo_count].mean() + self.pseudo_loss_weight * divergence[-pseudo_count:].mean()
        return (1 - DISTILLATION_WEIGHT) * hard_loss + DISTILLATION_WEIGHT * TEMPERATURE ** 2 * soft_loss


@torch.inference_mode()
def teacher_probabilities(ensemble, dataset, device):
    augmentation = dataset.augmentation
    dataset.augmentation = None
    predictions = []
    try:
        loader = DataLoader(dataset, batch_size=2 * BATCH_SIZE)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            for images, _ in loader:
                images = images.to(device)
                probabilities = torch.stack([
                    (member(images).float() / TEMPERATURE).softmax(dim=1) for member in ensemble.models
                ]).mean(dim=0)
                predictions.append(probabilities.cpu())
    finally:
        dataset.augmentation = augmentation
    return torch.cat(predictions)


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run(data_dir, teacher_dir, output_dir):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the teacher experiment")
    device = torch.device("cuda")
    report = json.loads((teacher_dir / "ensemble_results.json").read_text())
    reference = report["config"]
    image_size, epochs = reference["image_size"], reference["epochs"]
    if (reference["seeds"] != list(SEEDS) or report["completed_seeds"] != list(SEEDS)
            or reference["validation_fold"] != 0 or reference["layer4_stride"] != 1
            or reference["maxpool"] != "identity" or reference.get("stem") not in (None, TWO_CONV_STEM)
            or reference["torch"] != str(torch.__version__)
            or file_hash(data_dir / "train.csv") != reference["train_csv_sha256"]
            or file_hash(REFERENCE_DIR / "new_samples.csv") != reference["new_samples_sha256"]):
        raise ValueError("Training data and settings must match the complete teacher ensemble")
    model_factory = make_model_two_conv_stem if reference.get("stem") == TWO_CONV_STEM else make_model_layer4_stride1
    schedule = dict(reference["lr_scheduler"])
    if schedule.pop("name") != "OneCycleLR":
        raise ValueError("Expected the OneCycleLR teacher configuration")
    scheduler_factory = partial(torch.optim.lr_scheduler.OneCycleLR, **schedule)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "results.json"
    checkpoint_path = output_dir / f"seed_{SEED}.pt"
    config = {**reference, "seeds": [SEED], "distillation": {
        "temperature": TEMPERATURE, "weight": DISTILLATION_WEIGHT, "teacher_seeds": list(SEEDS),
        "teacher_checkpoint_sha256": [file_hash(teacher_dir / f"seed_{seed}.pt") for seed in SEEDS],
        "teacher_input": "unaugmented_train_crops",
    }}
    results = {"config": config, "teacher": report["ensemble"], "stages": []}
    if path.is_file():
        results = json.loads(path.read_text())
        if results["config"] != config:
            raise ValueError("Saved run configuration differs. Use a separate output directory.")
    elif checkpoint_path.exists():
        raise ValueError("Checkpoint is missing its experiment configuration")
    else:
        write_json(path, results)

    completed = {stage["epochs"] for stage in results["stages"]}
    if epochs in completed and checkpoint_path.is_file():
        return results
    original, val, num_classes = load_data(data_dir, overfix_augmentation=True, image_size=image_size)
    val = cache_validation(val)
    pseudo_dir = (REFERENCE_DIR if image_size == IMAGE_SIZE else teacher_dir) / "new_images"
    if not pseudo_dir.is_dir() and image_size != IMAGE_SIZE:
        pseudo_dir = onecycle_directory(image_size) / "new_images"
    pseudo = GeneratedFlowers(load_generated(data_dir, REFERENCE_DIR), pseudo_dir, original.augmentation)
    teacher, checkpoints = load_ensemble(teacher_dir, num_classes=num_classes, stages_seeds=SEEDS,
                                         reference_checkpoint=None, model_factory=model_factory)
    if [checkpoint["epoch"] for checkpoint in checkpoints] != [member["best_epoch"] for member in report["members"]]:
        raise ValueError("Teacher checkpoints do not match the saved ensemble")
    teacher.to(device=device, memory_format=torch.channels_last).eval()
    original_probs = teacher_probabilities(teacher, original, device)
    pseudo_probs = teacher_probabilities(teacher, pseudo, device)
    del teacher, checkpoints
    original_data = TeacherTargets(original, original_probs)
    pseudo_data = TeacherTargets(pseudo, pseudo_probs)
    train_loader = DistillationBatchLoader(make_train_loader(original_data, SEED), pseudo_data)
    baseline = read_checkpoint(teacher_dir / f"seed_{SEED}.pt")["metrics"]["val"]
    print(f"Teacher targets computed on {len(original)} labeled + {len(pseudo)} pseudo-labeled training crops", flush=True)
    for target in [stage for stage in (60, 200) if stage < epochs] + [epochs]:
        if target in completed:
            continue
        train_member(SEED, original_data, val, num_classes=num_classes, end_epoch=target, path=checkpoint_path,
                     device=device, train_loader=train_loader, trainer_type=DistillationTrainer,
                     model_factory=model_factory, scheduler_factory=scheduler_factory)
        history = read_checkpoint(checkpoint_path)["metrics"]["val"]
        control, student = best_validation(baseline, target), best_validation(history, target)
        results["stages"].append({"epochs": target, "baseline": control, "student": student})
        write_json(path, results)
        print(f"Epoch budget {target} · original {control[BEST_METRIC]:.2%} BA · student {student[BEST_METRIC]:.2%} BA", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distill the 112px ResNet18 ensemble into one model.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--teacher-dir", type=Path, default=TEACHER_DIR)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.teacher_dir.with_name(f"{args.teacher_dir.name}_distilled")
    run(args.data_dir, args.teacher_dir, output_dir)
