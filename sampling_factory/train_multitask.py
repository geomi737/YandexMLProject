"""Multi-task ResNet-18 training with auxiliary attribute heads feeding the main classifier."""

import argparse
import copy
import json
import sys
from hashlib import sha256
from math import isfinite
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sampling_factory.multitask_support import (
    BATCH_SIZE, BEST_METRIC, Flowers, LEARNING_RATE, PADDING, SAMPLING_POWER, STEPS_PER_EPOCH,
    cache_validation, write_json, make_model_pool_after_each_layer,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = (
    Path.home() / ".cache/kagglehub/competitions/bouquet-flowers-yndxlcm"
    / "bouquet30_kaggle_participants"
)
PSEUDO_DIR = ROOT / "self_training" / "latest_pseudo"
# Git on Windows can check out the relative symlink as a plain text file.
if PSEUDO_DIR.is_file():
    PSEUDO_DIR = (PSEUDO_DIR.parent / PSEUDO_DIR.read_text().strip()).resolve()
OUTPUT_DIR = ROOT / "self_training" / "resnet18_multitask_residual_mlp_wd_02"

SEED = 42
IMAGE_SIZE = 112
EPOCHS = 500
DROPOUT = 0.0
WEIGHT_DECAY = 0.2
PSEUDO_BATCH_SIZE = 4
PSEUDO_LOSS_WEIGHT = 0.2

ATTR_COLUMNS = ("object_type", "arrangement_type", "difficulty")
DEFAULT_AUX_WEIGHTS = (0.2, 0.1, 0.1)


class FlowersWithAttributes(Dataset):
    def __init__(self, frame, image_dir, attr_maps, augmentation=None, *, image_size=IMAGE_SIZE):
        self.targets = frame.Target.tolist()
        self.attrs = [
            [attr_maps[col][val] for col, val in zip(ATTR_COLUMNS, row)]
            for row in frame[list(ATTR_COLUMNS)].itertuples(index=False, name=None)
        ]
        self.augmentation = augmentation
        self.images = []
        for image_id in frame.Id:
            with Image.open(image_dir / f"{image_id}.jpg") as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                self.images.append(ImageOps.pad(
                    rgb, (image_size, image_size),
                    method=Image.Resampling.BILINEAR, color=PADDING,
                ))

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = self.images[index]
        if self.augmentation is not None:
            image = self.augmentation(image)
        pixels = T.functional.pil_to_tensor(image).float().div_(127.5).sub_(1.0)
        return pixels, self.targets[index], torch.tensor(self.attrs[index], dtype=torch.long)


class MultiTaskResNet18(nn.Module):
    def __init__(
        self,
        num_classes: int,
        attr_sizes: dict[str, int],
        seed: int,
        *,
        dropout: float = 0.0,
        head_mode: str = "residual-mlp",
        mlp_hidden: int = 128,
    ):
        super().__init__()
        self.backbone = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
        feat_dim = self.backbone.fc.in_features
        self.head_mode = head_mode
        self.attr_names = tuple(attr_sizes.keys())
        self.aux_heads = nn.ModuleDict({
            name: nn.Linear(feat_dim, size)
            for name, size in attr_sizes.items()
        })
        total_aux = sum(attr_sizes.values())
        if head_mode == "parallel":
            self.cond_mlp = None
        elif head_mode == "linear":
            self.cond_mlp = nn.Linear(feat_dim + total_aux, num_classes)
        elif head_mode in ("mlp", "residual-mlp"):
            self.cond_mlp = nn.Sequential(
                nn.Linear(feat_dim + total_aux, mlp_hidden),
                nn.LayerNorm(mlp_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(mlp_hidden, num_classes),
            )
            if head_mode == "residual-mlp":
                nn.init.zeros_(self.cond_mlp[-1].weight)
                nn.init.zeros_(self.cond_mlp[-1].bias)
        else:
            raise ValueError(f"Unsupported head_mode: {head_mode}")

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        m = self.backbone
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer1(x)
        x = m.layer2(x)
        x = m.layer3(x)
        x = m.layer4(x)
        return m.avgpool(x).flatten(1)

    def forward(self, x: torch.Tensor, *, return_aux: bool = False):
        feat = self.extract_features(x)
        aux_logits = {name: self.aux_heads[name](feat) for name in self.attr_names}
        if self.head_mode == "parallel":
            class_logits = self.backbone.fc(feat)
        else:
            aux_probs = torch.cat([F.softmax(aux_logits[name], dim=1) for name in self.attr_names], dim=1)
            cond_input = torch.cat((feat, aux_probs), dim=1)
            if self.head_mode in ("mlp", "linear"):
                class_logits = self.cond_mlp(cond_input)
            else:
                class_logits = self.backbone.fc(feat) + self.cond_mlp(cond_input)
        if return_aux:
            return class_logits, aux_logits
        return class_logits


def compute_metrics(preds: torch.Tensor, targets: torch.Tensor, loss: float, num_classes: int) -> dict[str, float]:
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
    idx = targets * num_classes + preds
    cm += torch.bincount(idx, minlength=num_classes * num_classes).view(num_classes, num_classes)
    tp = cm.diag().float()
    support = cm.sum(dim=1).float()
    pred_count = cm.sum(dim=0).float()

    valid_r = support > 0
    recalls = torch.zeros(num_classes)
    recalls[valid_r] = tp[valid_r] / support[valid_r]
    recall_macro = recalls[valid_r].mean().item()

    valid_p = pred_count > 0
    precisions = torch.zeros(num_classes)
    precisions[valid_p] = tp[valid_p] / pred_count[valid_p]
    precision_macro = precisions.mean().item()

    denom = precisions + recalls
    f1 = torch.where(denom > 0, 2 * precisions * recalls / denom.clamp(min=1e-12), torch.zeros_like(denom))
    f1_macro = f1[valid_r].mean().item()
    accuracy = (tp.sum() / support.sum().clamp(min=1)).item()
    return {
        "Loss": float(loss),
        "Recall macro": float(recall_macro),
        "Precision macro": float(precision_macro),
        "F1 macro": float(f1_macro),
        "Accuracy": float(accuracy),
    }


def make_sampler(targets, num_samples: int, seed: int) -> WeightedRandomSampler:
    labels = torch.tensor(targets, dtype=torch.long)
    weights = torch.bincount(labels)[labels].double().pow(-SAMPLING_POWER)
    return WeightedRandomSampler(weights, num_samples, generator=torch.Generator().manual_seed(seed))


def soft_ce(logits: torch.Tensor, y1: torch.Tensor, y2: torch.Tensor, lam: float, label_smoothing: float) -> torch.Tensor:
    return (
        lam * F.cross_entropy(logits, y1, label_smoothing=label_smoothing)
        + (1.0 - lam) * F.cross_entropy(logits, y2, label_smoothing=label_smoothing)
    )


def rand_bbox(h: int, w: int, lam: float) -> tuple[int, int, int, int]:
    cut_rat = (1.0 - lam) ** 0.5
    cut_h = int(h * cut_rat)
    cut_w = int(w * cut_rat)
    cy = int(torch.randint(h, (1,)).item())
    cx = int(torch.randint(w, (1,)).item())
    y1 = max(cy - cut_h // 2, 0)
    y2 = min(cy + cut_h // 2, h)
    x1 = max(cx - cut_w // 2, 0)
    x2 = min(cx + cut_w // 2, w)
    return y1, y2, x1, x2


@torch.no_grad()
def evaluate(model: nn.Module, val_loader, device: torch.device, num_classes: int, *, use_bf16: bool = True) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_preds, all_targets = [], []
    amp_enabled = use_bf16 and device.type == "cuda"
    for x, y in val_loader:
        x = x.to(device=device, memory_format=torch.channels_last, non_blocking=True)
        y = y.to(device=device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(x)
            loss = F.cross_entropy(logits.float(), y, reduction="sum")
        total_loss += loss.item()
        total_n += y.size(0)
        all_preds.append(logits.argmax(dim=1).cpu())
        all_targets.append(y.cpu())
    return compute_metrics(torch.cat(all_preds), torch.cat(all_targets), total_loss / max(total_n, 1), num_classes)


def load_multitask_data(data_dir: Path, image_size: int):
    train_df = pd.read_csv(data_dir / "train.csv")
    attr_df = pd.read_csv(data_dir / "train_attributes.csv")
    classes = pd.read_csv(data_dir / "classes.csv").sort_values("Target").Target.tolist()
    merged = train_df.merge(attr_df, on="Id", how="inner", validate="one_to_one")
    if len(merged) != len(train_df):
        raise ValueError("train.csv and train_attributes.csv IDs do not match 1-to-1.")

    attr_maps = {}
    for col in ATTR_COLUMNS:
        values = sorted(merged[col].dropna().unique().tolist())
        attr_maps[col] = {val: i for i, val in enumerate(values)}

    fit_df = merged[merged.fold != 0].reset_index(drop=True)
    val_df = merged[merged.fold == 0].reset_index(drop=True)

    augmentation = T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomAffine(
            12, translate=(0.07, 0.07), scale=(0.87, 1.12),
            interpolation=T.InterpolationMode.BILINEAR, fill=PADDING,
        ),
        T.ColorJitter(brightness=0.19, contrast=0.17, saturation=0.21, hue=0.015),
    ])
    train_ds = FlowersWithAttributes(fit_df, data_dir / "train", attr_maps, augmentation, image_size=image_size)
    val_loader = DataLoader(Flowers(val_df, data_dir / "train", image_size=image_size), batch_size=2 * BATCH_SIZE)
    return train_ds, val_loader, len(classes), attr_maps


def run(
    data_dir: Path,
    output_dir: Path,
    device: torch.device,
    *,
    head_mode: str = "residual-mlp",
    mlp_hidden: int = 128,
    aux_weights: tuple[float, float, float] = DEFAULT_AUX_WEIGHTS,
    epochs: int = EPOCHS,
    dropout: float = DROPOUT,
    weight_decay: float = WEIGHT_DECAY,
    label_smoothing: float = 0.0,
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
    mixup_off_last: int = 50,
    use_pseudo: bool = True,
    num_workers: int = 6,
    use_bf16: bool = True,
    se: bool = False,
):
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    train_ds, raw_val, num_classes, attr_maps = load_multitask_data(data_dir, IMAGE_SIZE)
    val_loader = cache_validation(raw_val)
    pin = device.type == "cuda"
    train_sampler = make_sampler(train_ds.targets, STEPS_PER_EPOCH * BATCH_SIZE, SEED)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=train_sampler,
        num_workers=num_workers, pin_memory=pin, persistent_workers=(num_workers > 0),
    )

    pseudo_loader = None
    pseudo_sampler = None
    pseudo_csv = PSEUDO_DIR / "new_samples.csv"
    pseudo_samples = 0
    if use_pseudo:
        pseudo_frame = pd.read_csv(pseudo_csv)
        pseudo_ds = Flowers(
            pseudo_frame[pseudo_frame.fold == 3], PSEUDO_DIR / "new_images",
            train_ds.augmentation, image_size=IMAGE_SIZE,
        )
        pseudo_samples = len(pseudo_ds)
        pseudo_sampler = make_sampler(pseudo_ds.targets, STEPS_PER_EPOCH * PSEUDO_BATCH_SIZE, SEED + 1)
        pseudo_workers = min(2, num_workers)
        pseudo_loader = DataLoader(
            pseudo_ds, batch_size=PSEUDO_BATCH_SIZE, sampler=pseudo_sampler,
            num_workers=pseudo_workers, pin_memory=pin, persistent_workers=(pseudo_workers > 0),
        )

    attr_sizes = {col: len(attr_maps[col]) for col in ATTR_COLUMNS}
    aux_weight_map = dict(zip(ATTR_COLUMNS, aux_weights))

    schedule = {
        "max_lr": LEARNING_RATE, "total_steps": epochs * STEPS_PER_EPOCH, "pct_start": 0.1,
        "anneal_strategy": "cos", "cycle_momentum": False,
        "div_factor": 10.0, "final_div_factor": 10.0,
    }
    config = {
        "architecture": "resnet18_multitask",
        "head_mode": head_mode,
        "mlp_hidden": mlp_hidden if head_mode in ("mlp", "residual-mlp") else None,
        "aux_weights": aux_weight_map,
        "attr_sizes": attr_sizes,
        "seed": SEED,
        "epochs": epochs,
        "image_size": IMAGE_SIZE,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "mixup_alpha": mixup_alpha,
        "mixup_off_last": mixup_off_last if (mixup_alpha > 0 or cutmix_alpha > 0) else 0,
        "selection_metric": BEST_METRIC,
        "validation_fold": 0,
        "batch_size": BATCH_SIZE,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "use_pseudo": use_pseudo,
        "pseudo_batch_size": PSEUDO_BATCH_SIZE if use_pseudo else 0,
        "pseudo_loss_weight": PSEUDO_LOSS_WEIGHT if use_pseudo else 0.0,
        "original_samples": len(train_ds),
        "pseudo_samples": pseudo_samples,
        "validation_samples": len(val_loader.dataset),
        "num_classes": num_classes,
        "lr_scheduler": schedule,
        "torch": str(torch.__version__),
        "device": str(device),
        "train_csv_sha256": sha256((data_dir / "train.csv").read_bytes()).hexdigest(),
        "attributes_csv_sha256": sha256((data_dir / "train_attributes.csv").read_bytes()).hexdigest(),
        "pseudo_csv_sha256": sha256(pseudo_csv.read_bytes()).hexdigest() if use_pseudo else None,
    }
    if cutmix_alpha > 0.0:
        config["cutmix_alpha"] = cutmix_alpha
    if se:
        config["se"] = True

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"
    checkpoint_path = output_dir / f"seed_{SEED}.pt"
    if results_path.is_file():
        results = json.loads(results_path.read_text())
        if results["config"] != config:
            raise ValueError("Saved multitask experiment configuration differs.")
    else:
        if checkpoint_path.exists():
            raise ValueError("Checkpoint exists without its configuration.")
        results = {"config": config, "stages": []}
        write_json(results_path, results)

    model = MultiTaskResNet18(
        num_classes, attr_sizes, SEED, dropout=dropout, head_mode=head_mode, mlp_hidden=mlp_hidden,
    )
    if se:
        from sampling_factory.sweep_models import add_se
        add_se(model.backbone)
    model.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay, fused=(device.type == "cuda"),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, **schedule)

    metrics = {"train": [], "val": []}
    best_checkpoint = {"epoch": 0, "metric": BEST_METRIC, "score": -1.0, "model_state_dict": None}

    if checkpoint_path.is_file():
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        metrics = saved["metrics"]
        best_checkpoint = saved["best"]
        train_sampler.generator.set_state(saved["train_sampler_rng"])
        if pseudo_sampler is not None and "pseudo_sampler_rng" in saved:
            pseudo_sampler.generator.set_state(saved["pseudo_sampler_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        del saved

    start_epoch = len(metrics["val"]) + 1
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"multitask resnet18 ({head_mode}) · params {total_params:,} · seed {SEED} · "
        f"wd {weight_decay:g} · ls {label_smoothing:g} · mixup {mixup_alpha:g} · cutmix {cutmix_alpha:g} · "
        f"bf16 {use_bf16} · workers {num_workers} · aux {aux_weight_map} · "
        f"train {len(train_ds)} + {pseudo_samples} pseudo · val {len(val_loader.dataset)} · start ep {start_epoch}/{epochs}",
        flush=True,
    )

    stage_targets = [t for t in (200, epochs) if t <= epochs]
    completed_stages = {s["epochs"] for s in results["stages"]}

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        trn_loss_sum = 0.0
        trn_n = 0
        trn_preds, trn_targets = [], []
        use_mix_now = (mixup_alpha > 0.0 or cutmix_alpha > 0.0) and epoch <= (epochs - mixup_off_last)
        mixup_beta = torch.distributions.Beta(mixup_alpha, mixup_alpha) if (use_mix_now and mixup_alpha > 0.0) else None
        cutmix_beta = torch.distributions.Beta(cutmix_alpha, cutmix_alpha) if (use_mix_now and cutmix_alpha > 0.0) else None

        pseudo_iter = iter(pseudo_loader) if pseudo_loader is not None else None
        last_lr = optimizer.param_groups[0]["lr"]

        amp_enabled = use_bf16 and device.type == "cuda"
        for x, y, attrs in train_loader:
            x = x.to(device=device, memory_format=torch.channels_last, non_blocking=True)
            y = y.to(device=device, non_blocking=True)
            attrs = attrs.to(device=device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                if use_mix_now:
                    perm = torch.randperm(x.size(0), device=device)
                    do_cutmix = (cutmix_beta is not None) and (
                        mixup_beta is None or float(torch.rand(1).item()) < 0.5
                    )
                    if do_cutmix:
                        lam = float(cutmix_beta.sample().item())
                        y1, y2, x1, x2 = rand_bbox(x.size(2), x.size(3), lam)
                        x_in = x.clone()
                        x_in[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
                        lam = 1.0 - ((y2 - y1) * (x2 - x1) / (x.size(2) * x.size(3)))
                    else:
                        lam = float(mixup_beta.sample().item())
                        x_in = lam * x + (1.0 - lam) * x[perm]
                    class_logits, aux_logits = model(x_in, return_aux=True)
                    loss = soft_ce(class_logits.float(), y, y[perm], lam, label_smoothing)
                    for col_idx, col in enumerate(ATTR_COLUMNS):
                        w = aux_weight_map[col]
                        if w > 0:
                            loss = loss + w * soft_ce(aux_logits[col].float(), attrs[:, col_idx], attrs[perm, col_idx], lam, 0.0)
                    dom_y = y if lam >= 0.5 else y[perm]
                else:
                    class_logits, aux_logits = model(x, return_aux=True)
                    loss = F.cross_entropy(class_logits.float(), y, label_smoothing=label_smoothing)
                    for col_idx, col in enumerate(ATTR_COLUMNS):
                        w = aux_weight_map[col]
                        if w > 0:
                            loss = loss + w * F.cross_entropy(aux_logits[col].float(), attrs[:, col_idx])
                    dom_y = y

                if pseudo_iter is not None:
                    px, py = next(pseudo_iter)
                    px = px.to(device=device, memory_format=torch.channels_last, non_blocking=True)
                    py = py.to(device=device, non_blocking=True)
                    p_logits = model(px)
                    loss = loss + PSEUDO_LOSS_WEIGHT * F.cross_entropy(p_logits.float(), py, label_smoothing=label_smoothing)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            last_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()

            trn_loss_sum += loss.item() * y.size(0)
            trn_n += y.size(0)
            trn_preds.append(class_logits.detach().argmax(dim=1).cpu())
            trn_targets.append(dom_y.cpu())

        train_row = compute_metrics(torch.cat(trn_preds), torch.cat(trn_targets), trn_loss_sum / max(trn_n, 1), num_classes)
        train_row["epoch"] = epoch
        val_row = evaluate(model, val_loader, device, num_classes, use_bf16=use_bf16)
        val_row["epoch"] = epoch
        val_row["Learning rate"] = last_lr

        metrics["train"].append(train_row)
        metrics["val"].append(val_row)

        if val_row[BEST_METRIC] > best_checkpoint["score"]:
            best_checkpoint = {
                "epoch": epoch,
                "metric": BEST_METRIC,
                "score": val_row[BEST_METRIC],
                "model_state_dict": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
            }

        if epoch == start_epoch or epoch % 10 == 0 or epoch == epochs:
            print(
                f"seed {SEED} · epoch {epoch}/{epochs} · "
                f"val BA {val_row[BEST_METRIC]:.2%} · trn BA {train_row[BEST_METRIC]:.2%} · "
                f"best {best_checkpoint['score']:.2%} (ep {best_checkpoint['epoch']}) · lr {last_lr:.3g}",
                flush=True,
            )

        if epoch % 25 == 0 or epoch == epochs or epoch in stage_targets:
            state = {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best": best_checkpoint,
                "metrics": metrics,
                "train_sampler_rng": train_sampler.generator.get_state(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            if pseudo_sampler is not None:
                state["pseudo_sampler_rng"] = pseudo_sampler.generator.get_state()
            tmp = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(state, tmp)
            tmp.replace(checkpoint_path)
            if epoch > epochs - 100:
                # Keep the late checkpoints for a prediction ensemble.
                snapshot = output_dir / f"epoch_{epoch}.pt"
                tmp = snapshot.with_suffix(".pt.tmp")
                torch.save(state["model"], tmp)
                tmp.replace(snapshot)

        if epoch in stage_targets and epoch not in completed_stages:
            history = metrics["val"][:epoch]
            best_row = max(history, key=lambda r: r[BEST_METRIC])
            results["stages"].append({"epochs": epoch, "best": best_row, "last": history[-1]})
            completed_stages.add(epoch)
            write_json(results_path, results)
            print(
                f"Stage {epoch}: best {best_row[BEST_METRIC]:.2%} at epoch {best_row['epoch']} · "
                f"last {history[-1][BEST_METRIC]:.2%}",
                flush=True,
            )


def parse_aux_weights(raw: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != len(ATTR_COLUMNS) or any(not isfinite(v) or v < 0 for v in parts):
        raise argparse.ArgumentTypeError("Expected 3 non-negative floats: object_type,arrangement_type,difficulty")
    return tuple(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--head", choices=("residual-mlp", "mlp", "linear", "parallel"), default="residual-mlp")
    parser.add_argument("--se", action="store_true", help="Add channel attention after each residual block")
    parser.add_argument("--multitask", action="store_true",
                        help="Feed supervised attribute probabilities into the species head. With --head parallel, use a conditioned linear head.")
    parser.add_argument("--mlp-hidden", type=int, default=128)
    parser.add_argument("--aux-weights", type=parse_aux_weights, default=DEFAULT_AUX_WEIGHTS,
                        help="Comma-separated weights for object_type,arrangement_type,difficulty (default: 0.2,0.1,0.1)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--mixup", type=float, default=0.0, help="Mixup Beta alpha (0 disables)")
    parser.add_argument("--cutmix", type=float, default=0.0, help="CutMix Beta alpha (0 disables; 50/50 with Mixup if both > 0)")
    parser.add_argument("--mixup-off-last", type=int, default=50, help="Disable Mixup/CutMix for the last N epochs")
    parser.add_argument("--no-pseudo", dest="use_pseudo", action="store_false")
    parser.add_argument("--workers", type=int, default=6, help="DataLoader num_workers for train (default: 6)")
    parser.add_argument("--no-bf16", dest="use_bf16", action="store_false", help="Disable bfloat16 autocast")
    args = parser.parse_args()
    if args.multitask:
        if not all(args.aux_weights):
            parser.error("--multitask needs three positive --aux-weights (or omit --aux-weights for defaults)")
        if args.head == "parallel":
            args.head = "linear"
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")
    run(
        args.data_dir, args.output_dir, torch.device("cuda"),
        head_mode=args.head, mlp_hidden=args.mlp_hidden, aux_weights=args.aux_weights,
        epochs=args.epochs, dropout=args.dropout, weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing, mixup_alpha=args.mixup,
        cutmix_alpha=args.cutmix, mixup_off_last=args.mixup_off_last, use_pseudo=args.use_pseudo,
        num_workers=args.workers, use_bf16=args.use_bf16, se=args.se,
    )


if __name__ == "__main__":
    main()
