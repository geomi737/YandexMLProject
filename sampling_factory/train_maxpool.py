"""Compare pooling, regularization, and convolutional blocks with best_current."""

import argparse
import json
from functools import partial
from hashlib import sha256
from math import isfinite
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torchvision.models import resnet50
from torchvision.transforms import ColorJitter, RandomAffine, RandomVerticalFlip

from ansamble_experiment.experiment import BEST_METRIC, Flowers, load_data, make_train_loader
from ansamble_experiment.overfix_experiment import cache_validation, read_checkpoint, train_member, write_json
from sampling_factory.dual_branch import make_model_dual_isotropic
from sampling_factory.no_maxpool import (
    LEAKY_RELU_SLOPE, make_model_plain_5x5, make_model_pool_after_each_layer,
    make_model_single_conv_stem, make_model_three_conv_stem, make_model_with_leaky_relu,
)
from TrainingUtils import MixedBatchLoader


ROOT = Path(__file__).resolve().parent
DATA_DIR = (
    Path.home() / ".cache/kagglehub/competitions/bouquet-flowers-yndxlcm"
    / "bouquet30_kaggle_participants"
)
OUTPUT_DIR = ROOT / "self_training" / "maxpool_all"
PSEUDO_DIR = ROOT / "self_training" / "latest_pseudo"
SEED = 42
IMAGE_SIZE = 112
EPOCHS = 500
DROPOUT = 0.2
WEIGHT_DECAY = 0.1
PSEUDO_BATCH_SIZE = 4
PSEUDO_LOSS_WEIGHT = 0.2


def make_model(num_classes, seed, *, dropout):
    model = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        del stage.avgpool
        stage.add_module("maxpool", nn.MaxPool2d(2, stride=2))
    model.avgpool = nn.AdaptiveMaxPool2d(1)
    return model


def make_vanilla_resnet50(num_classes, seed, *, dropout):
    if dropout != 0:
        raise ValueError("Vanilla ResNet50 requires dropout=0.")
    # Match the augmentation RNG state after initializing the reference model.
    make_model_pool_after_each_layer(num_classes, seed, dropout=0)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return resnet50(weights=None, num_classes=num_classes)


def make_resnet50d(num_classes, seed, *, dropout):
    model = make_vanilla_resnet50(num_classes, seed, dropout=dropout)
    with torch.random.fork_rng(devices=[]):
        first = nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False)
        second = nn.Conv2d(32, 32, 3, padding=1, bias=False)
        third = nn.Conv2d(32, 64, 3, padding=1, bias=False)
        for conv in (first, second, third):
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
        model.conv1 = nn.Sequential(
            first, nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            second, nn.BatchNorm2d(32), nn.ReLU(inplace=True), third,
        )

    for stage in (model.layer2, model.layer3, model.layer4):
        block = stage[0]
        conv, norm = block.downsample
        conv.stride = (1, 1)
        block.downsample = nn.Sequential(
            nn.AvgPool2d(2, stride=2, ceil_mode=True, count_include_pad=False), conv, norm,
        )
    return model


def run(data_dir, output_dir, device, *, pooling=None, dropout=DROPOUT, weight_decay=WEIGHT_DECAY,
        block="residual", architecture="resnet18", stem="default", activation="relu",
        vertical_flip=False, color_jitter=True, affine_rotation=True):
    if architecture == "resnet18":
        pooling = pooling or "max"
        model_factory = {
            ("residual", "max", "default"): make_model,
            ("residual", "avg", "default"): make_model_pool_after_each_layer,
            ("residual", "avg", "single-conv"): make_model_single_conv_stem,
            ("residual", "avg", "three-conv"): make_model_three_conv_stem,
            ("plain-5x5", "avg", "default"): make_model_plain_5x5,
        }[block, pooling, stem]
    else:
        if pooling is not None or block != "residual" or stem != "default" or dropout != 0:
            raise ValueError("ResNet50 variants use their own architecture, with dropout=0.")
        model_factory, pooling, architecture_label = {
            "resnet50": (make_vanilla_resnet50, "standard", "torchvision_resnet50"),
            "resnet50d": (make_resnet50d, "avg_down", "resnet50d"),
            "dual-isotropic": (make_model_dual_isotropic, "avg", "dual_branch_isotropic_128"),
        }[architecture]
    if activation == "leaky-relu":
        model_factory = partial(make_model_with_leaky_relu, model_factory=model_factory)
    original, raw_val, num_classes = load_data(data_dir, image_size=IMAGE_SIZE)
    if not affine_rotation:
        affine = next(
            transform for transform in original.augmentation.transforms if isinstance(transform, RandomAffine)
        )
        affine.degrees = [0.0, 0.0]
    if not color_jitter:
        original.augmentation.transforms = [
            transform for transform in original.augmentation.transforms
            if not isinstance(transform, ColorJitter)
        ]
    if vertical_flip:
        original.augmentation.transforms.append(RandomVerticalFlip(p=0.5))
    pseudo_csv = PSEUDO_DIR / "new_samples.csv"
    pseudo_frame = pd.read_csv(pseudo_csv)
    pseudo = Flowers(
        pseudo_frame[pseudo_frame.fold == 3], PSEUDO_DIR / "new_images",
        original.augmentation, image_size=IMAGE_SIZE,
    )
    original_loader = make_train_loader(original, SEED)
    fit = MixedBatchLoader(original_loader, pseudo, pseudo_batch_size=PSEUDO_BATCH_SIZE)
    val = cache_validation(raw_val)
    schedule = {
        "max_lr": 1e-3, "total_steps": EPOCHS * len(fit), "pct_start": 0.1,
        "anneal_strategy": "cos", "cycle_momentum": False,
        "div_factor": 10.0, "final_div_factor": 10.0,
    }
    config = {
        "pooling": pooling, "seed": SEED, "epochs": EPOCHS, "image_size": IMAGE_SIZE,
        "dropout": dropout, "weight_decay": weight_decay, "selection_metric": BEST_METRIC,
        "validation_fold": 0, "batch_size": original_loader.batch_size, "steps_per_epoch": len(fit),
        "pseudo_batch_size": PSEUDO_BATCH_SIZE, "pseudo_loss_weight": PSEUDO_LOSS_WEIGHT,
        "original_samples": len(original), "pseudo_samples": len(pseudo),
        "validation_samples": len(val.dataset), "num_classes": num_classes,
        "lr_scheduler": schedule, "torch": str(torch.__version__), "device": str(device),
        "train_csv_sha256": sha256((data_dir / "train.csv").read_bytes()).hexdigest(),
        "pseudo_csv_sha256": sha256(pseudo_csv.read_bytes()).hexdigest(),
    }
    if block != "residual":
        config["block"] = block
    if stem != "default":
        config["stem"] = stem
    if architecture != "resnet18":
        config.update(architecture=architecture_label, pretrained=False)
    if activation == "leaky-relu":
        config.update(activation=activation, negative_slope=LEAKY_RELU_SLOPE)
    if vertical_flip:
        config["vertical_flip_probability"] = 0.5
    if not color_jitter:
        config["color_jitter"] = False
    if not affine_rotation:
        config["affine_degrees"] = affine.degrees
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "results.json"
    checkpoint = output_dir / f"seed_{SEED}.pt"
    if path.is_file():
        results = json.loads(path.read_text())
        if results["config"] != config:
            raise ValueError("Saved pooling experiment configuration differs.")
    else:
        if checkpoint.exists():
            raise ValueError("Checkpoint exists without its configuration.")
        results = {"config": config, "stages": []}
        write_json(path, results)

    print(f"{architecture} · stem {stem} · pooling {pooling} · {block} · {activation} · seed {SEED} · "
          f"dropout {dropout:g} · wd {weight_decay:g} · "
          f"train {len(original)} + {len(pseudo)} pseudo · "
          f"val {len(val.dataset)} · steps {schedule['total_steps']}", flush=True)
    scheduler = partial(torch.optim.lr_scheduler.OneCycleLR, **schedule)
    completed = {stage["epochs"] for stage in results["stages"]}
    for target in (200, EPOCHS):
        if target in completed:
            continue
        train_member(
            SEED, original, val, num_classes=num_classes, end_epoch=target,
            path=checkpoint, device=device, train_loader=fit, model_factory=model_factory,
            dropout=dropout, weight_decay=weight_decay,
            scheduler_factory=scheduler, pseudo_loss_weight=PSEUDO_LOSS_WEIGHT,
        )
        state = read_checkpoint(checkpoint)
        history = state["metrics"]["val"][:target]
        if len(history) != target:
            raise ValueError(f"Expected {target} completed validation epochs.")
        best = max(history, key=lambda row: row[BEST_METRIC])
        results["stages"].append({"epochs": target, "best": best, "last": history[-1]})
        write_json(path, results)
        print(f"Stage {target}: best {best[BEST_METRIC]:.2%} at epoch {best['epoch']} · "
              f"last {history[-1][BEST_METRIC]:.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--architecture",
        choices=("resnet18", "resnet50", "resnet50d", "dual-isotropic"),
        default="resnet18",
    )
    parser.add_argument("--stem", choices=("default", "single-conv", "three-conv"), default="default")
    parser.add_argument("--pooling", choices=("avg", "max"))
    parser.add_argument("--block", choices=("residual", "plain-5x5"), default="residual")
    parser.add_argument("--activation", choices=("relu", "leaky-relu"), default="relu")
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--vertical-flip", action="store_true", help="Flip training images vertically with p=0.5")
    parser.add_argument("--no-color-jitter", dest="color_jitter", action="store_false",
                        help="Disable ColorJitter for training images")
    parser.add_argument("--no-affine-rotation", dest="affine_rotation", action="store_false",
                        help="Set the training RandomAffine angle to zero while keeping translation and scale")
    args = parser.parse_args()
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be in [0, 1)")
    if not isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and non-negative")
    if args.block == "plain-5x5" and (args.pooling != "avg" or args.dropout != 0):
        parser.error("--block plain-5x5 requires --pooling avg and --dropout 0")
    if args.stem != "default" and (
        args.architecture != "resnet18" or args.block != "residual" or args.pooling != "avg"
    ):
        parser.error(f"--stem {args.stem} requires --architecture resnet18 --block residual --pooling avg")
    if args.architecture != "resnet18" and (
        args.pooling is not None or args.block != "residual" or args.dropout != 0
    ):
        parser.error("ResNet50 variants require --dropout 0 and use their own pooling and blocks")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")
    run(
        args.data_dir, args.output_dir, torch.device("cuda"),
        pooling=args.pooling, dropout=args.dropout, weight_decay=args.weight_decay,
        block=args.block, architecture=args.architecture, stem=args.stem, activation=args.activation,
        vertical_flip=args.vertical_flip, color_jitter=args.color_jitter,
        affine_rotation=args.affine_rotation,
    )


if __name__ == "__main__":
    main()
