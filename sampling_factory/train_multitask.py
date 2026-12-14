"""Multi-task ResNet-18 training with auxiliary attribute heads feeding the main classifier."""

import argparse
import copy
import json
import random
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
from torchvision.models import densenet121

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ansamble_experiment.experiment import (
    BATCH_SIZE, BEST_METRIC, Flowers, LEARNING_RATE, PADDING, SAMPLING_POWER, STEPS_PER_EPOCH,
)
from ansamble_experiment.overfix_experiment import cache_validation, write_json
from sampling_factory.cct_112 import make_cct_112
from sampling_factory.convnext_112 import make_convnext_112
from sampling_factory.looped_cct_112 import make_looped_cct_112, make_looped_cct_dhvt, make_looped_cct_sandwich
from sampling_factory.resnet18_ms_attn import make_resnet18_ms_attn
from sampling_factory.se_densenet121_112 import make_se_densenet121_112
from sampling_factory.no_maxpool import (
    make_model_pool_after_each_layer,
    make_resnet34_pool_after_each_layer,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = (
    Path.home() / ".cache/kagglehub/competitions/bouquet-flowers-yndxlcm"
    / "bouquet30_kaggle_participants"
)
PSEUDO_DIR = ROOT / "self_training" / "latest_pseudo"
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
        backbone_name: str = "resnet18",
        head_dropout: float = 0.0,
    ):
        super().__init__()
        self.is_densenet = False
        self.is_convnext = False
        if backbone_name == "resnet18":
            self.backbone = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
            feat_dim = self.backbone.fc.in_features
        elif backbone_name == "resnet34":
            self.backbone = make_resnet34_pool_after_each_layer(num_classes, seed, dropout=dropout)
            feat_dim = self.backbone.fc.in_features
        elif backbone_name == "convnext-112":
            self.backbone = make_convnext_112(num_classes, seed)
            feat_dim = self.backbone.fc.in_features
            self.is_convnext = True
        elif backbone_name == "cct-112":
            self.backbone = make_cct_112(num_classes, seed)
            feat_dim = self.backbone.fc.in_features
            self.is_convnext = True
        elif backbone_name == "looped-cct-112":
            self.backbone = make_looped_cct_112(num_classes, seed)
            feat_dim = self.backbone.fc.in_features
            self.is_convnext = True
        elif backbone_name == "looped-cct-sandwich":
            self.backbone = make_looped_cct_sandwich(num_classes, seed)
            feat_dim = self.backbone.fc.in_features
            self.is_convnext = True
        elif backbone_name == "looped-cct-dhvt":
            self.backbone = make_looped_cct_dhvt(num_classes, seed)
            feat_dim = self.backbone.fc.in_features
            self.is_convnext = True
        elif backbone_name == "resnet18-ms-attn":
            self.backbone = make_resnet18_ms_attn(num_classes, seed, dropout=dropout)
            feat_dim = self.backbone.fc.in_features
            self.is_convnext = True
        elif backbone_name == "se-densenet121-112":
            self.backbone = make_se_densenet121_112(num_classes, seed)
            feat_dim = self.backbone.fc.in_features
            self.is_convnext = True
        elif backbone_name in ("densenet121", "densenet121-112"):
            torch.manual_seed(seed)
            self.backbone = densenet121(weights=None, num_classes=num_classes)
            if backbone_name == "densenet121-112":
                c1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
                c2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False)
                for conv in (c1, c2):
                    nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
                self.backbone.features.conv0 = nn.Sequential(c1, nn.BatchNorm2d(32), nn.ReLU(inplace=True), c2)
                self.backbone.features.pool0 = nn.Identity()
            feat_dim = self.backbone.classifier.in_features
            self.is_densenet = True
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
        self.head_mode = head_mode
        self.head_drop = nn.Dropout(head_dropout) if head_dropout > 0.0 else nn.Identity()
        self.attr_names = tuple(attr_sizes.keys())
        self.aux_heads = nn.ModuleDict({
            name: nn.Linear(feat_dim, size)
            for name, size in attr_sizes.items()
        })
        total_aux = sum(attr_sizes.values())
        if head_mode == "parallel":
            self.cond_mlp = None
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
        if self.is_convnext:
            return m.extract_features(x)
        if self.is_densenet:
            out = F.relu(m.features(x), inplace=True)
            return F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer1(x)
        x = m.layer2(x)
        x = m.layer3(x)
        x = m.layer4(x)
        return m.avgpool(x).flatten(1)

    def forward(self, x: torch.Tensor, *, return_aux: bool = False):
        feat = self.head_drop(self.extract_features(x))
        aux_logits = {name: self.aux_heads[name](feat) for name in self.attr_names}
        fc = self.backbone.classifier if self.is_densenet else self.backbone.fc
        if self.head_mode == "parallel":
            class_logits = fc(feat)
        else:
            aux_probs = torch.cat([F.softmax(aux_logits[name], dim=1) for name in self.attr_names], dim=1)
            cond_input = torch.cat((feat, aux_probs), dim=1)
            if self.head_mode == "mlp":
                class_logits = self.cond_mlp(cond_input)
            else:
                class_logits = fc(feat) + self.cond_mlp(cond_input)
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


class PseudoFlowers(Flowers):
    def __init__(self, frame, image_dir, augmentation=None, *, image_size=IMAGE_SIZE, soft_probs_map=None):
        super().__init__(frame, image_dir, augmentation, image_size=image_size)
        self.soft_probs = (
            torch.stack([soft_probs_map[img_id].float() for img_id in frame.Id], dim=0)
            if soft_probs_map is not None
            else None
        )

    def __getitem__(self, index):
        pixels, target = super().__getitem__(index)
        if self.soft_probs is not None:
            return pixels, target, self.soft_probs[index]
        return pixels, target


class MergedFlowers(torch.utils.data.Dataset):
    """Unifies real train crops and pseudo-crops into a single dataset with full Mixup/CutMix."""

    def __init__(
        self,
        real_ds,
        pseudo_ds: PseudoFlowers,
        num_classes: int,
        label_smoothing: float = 0.1,
        pseudo_soft_alpha: float = 0.5,
    ):
        self.real_ds = real_ds
        self.pseudo_ds = pseudo_ds
        self.n_real = len(real_ds)
        self.num_classes = num_classes
        self.label_smoothing = float(label_smoothing)
        self.pseudo_soft_alpha = float(pseudo_soft_alpha)
        self.targets = list(real_ds.targets) + list(pseudo_ds.targets)

    def __len__(self) -> int:
        return self.n_real + len(self.pseudo_ds)

    def _smooth_onehot(self, y: int) -> torch.Tensor:
        t = torch.full((self.num_classes,), self.label_smoothing / self.num_classes, dtype=torch.float32)
        t[int(y)] += 1.0 - self.label_smoothing
        return t

    def __getitem__(self, index: int):
        if index < self.n_real:
            pixels, y, attrs = self.real_ds[index]
            tprobs = self._smooth_onehot(y)
            return pixels, int(y), tprobs, attrs, 1
        p_idx = index - self.n_real
        if self.pseudo_ds.soft_probs is not None:
            pixels, y, soft = self.pseudo_ds[p_idx]
            smooth = self._smooth_onehot(y)
            tprobs = (1.0 - self.pseudo_soft_alpha) * smooth + self.pseudo_soft_alpha * soft
        else:
            pixels, y = self.pseudo_ds[p_idx]
            tprobs = self._smooth_onehot(y)
        dummy_attrs = torch.zeros(len(ATTR_COLUMNS), dtype=torch.long)
        return pixels, int(y), tprobs, dummy_attrs, 0


class RandomDownscale:
    def __init__(self, p: float = 0.25, min_size: int = 40, max_size: int = 76):
        self.p = p
        self.min_size = min_size
        self.max_size = max_size

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.p <= 0.0 or random.random() >= self.p:
            return img
        w, h = img.size
        hi = min(self.max_size, min(w, h) - 1)
        if hi <= self.min_size:
            return img
        s = random.randint(self.min_size, hi)
        return img.resize((s, s), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)


def load_multitask_data(
    data_dir: Path, image_size: int, *, val_fold: int = 0,
    extra_train_dir: Path | None = None, downscale_p: float = 0.0,
    train_image_size: int | None = None,
):
    train_img_size = image_size if train_image_size is None else train_image_size
    train_df = pd.read_csv(data_dir / "train.csv")
    attr_df = pd.read_csv(data_dir / "train_attributes.csv")
    classes = pd.read_csv(data_dir / "classes.csv").sort_values("Target").Target.tolist()
    merged = train_df.merge(attr_df, on="Id", how="inner")
    if len(merged) != len(train_df):
        raise ValueError("train.csv and train_attributes.csv IDs do not match 1-to-1.")

    attr_maps = {}
    for col in ATTR_COLUMNS:
        values = sorted(merged[col].dropna().unique().tolist())
        attr_maps[col] = {val: i for i, val in enumerate(values)}

    fit_df = merged[merged.fold != val_fold].reset_index(drop=True)
    val_df = merged[merged.fold == val_fold].reset_index(drop=True)

    aug_list = [
        T.RandomHorizontalFlip(),
        T.RandomAffine(
            12, translate=(0.07, 0.07), scale=(0.87, 1.12),
            interpolation=T.InterpolationMode.BILINEAR, fill=PADDING,
        ),
        T.ColorJitter(brightness=0.19, contrast=0.17, saturation=0.21, hue=0.015),
    ]
    if downscale_p > 0.0:
        aug_list.append(RandomDownscale(p=downscale_p, min_size=40, max_size=76))
    augmentation = T.Compose(aug_list)
    train_ds = FlowersWithAttributes(fit_df, data_dir / "train", attr_maps, augmentation, image_size=train_img_size)
    if extra_train_dir is not None:
        extra_df = pd.read_csv(extra_train_dir / "new_samples.csv")
        extra_ds = FlowersWithAttributes(extra_df, extra_train_dir / "new_images", attr_maps, augmentation, image_size=train_img_size)
        train_ds.targets.extend(extra_ds.targets)
        train_ds.attrs.extend(extra_ds.attrs)
        train_ds.images.extend(extra_ds.images)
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
    backbone_name: str = "resnet18",
    seed: int = SEED,
    image_size: int = IMAGE_SIZE,
    val_fold: int = 0,
    val_from: int = 1,
    use_compile: bool = False,
    pseudo_dir: Path = PSEUDO_DIR,
    pseudo_soft_alpha: float = 0.0,
    extra_train_dir: Path | None = None,
    downscale_p: float = 0.0,
    init_backbone: Path | None = None,
    lr: float = LEARNING_RATE,
    ema_decay: float = 0.0,
    pseudo_batch_size: int = PSEUDO_BATCH_SIZE,
    pseudo_loss_weight: float = PSEUDO_LOSS_WEIGHT,
    merge_pseudo: bool = False,
    batch_size: int = BATCH_SIZE,
    head_dropout: float = 0.0,
    init_full_ckpt: Path | None = None,
    multi_scale: tuple[int, ...] = (),
    unified_pseudo_bn: bool = False,
):
    if val_fold != 0 and use_pseudo and pseudo_dir.resolve() == PSEUDO_DIR.resolve():
        raise ValueError("latest_pseudo excludes only fold 0; pass --pseudo-dir <fold_dir> or --no-pseudo for val_fold != 0.")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    train_img_size = max([image_size, *multi_scale]) if multi_scale else image_size
    train_ds, raw_val, num_classes, attr_maps = load_multitask_data(
        data_dir, image_size, val_fold=val_fold, extra_train_dir=extra_train_dir,
        downscale_p=downscale_p, train_image_size=train_img_size,
    )
    val_loader = cache_validation(raw_val)
    pin = device.type == "cuda"

    pseudo_loader = None
    pseudo_sampler = None
    pseudo_csv = pseudo_dir / "new_samples.csv"
    pseudo_samples = 0
    has_soft_pseudo = False
    pseudo_ds = None
    if use_pseudo:
        pseudo_frame = pd.read_csv(pseudo_csv)
        pseudo_frame = pseudo_frame[pseudo_frame.fold == 3].reset_index(drop=True)
        soft_path = pseudo_dir / "soft_probs.pt"
        soft_map = torch.load(soft_path, map_location="cpu", weights_only=False) if (pseudo_soft_alpha > 0.0 and soft_path.is_file()) else None
        has_soft_pseudo = soft_map is not None
        pseudo_ds = PseudoFlowers(
            pseudo_frame, pseudo_dir / "new_images",
            train_ds.augmentation, image_size=train_img_size, soft_probs_map=soft_map,
        )
        pseudo_samples = len(pseudo_ds)

    if merge_pseudo and use_pseudo and pseudo_ds is not None:
        merged_ds = MergedFlowers(
            train_ds, pseudo_ds, num_classes,
            label_smoothing=label_smoothing, pseudo_soft_alpha=pseudo_soft_alpha,
        )
        train_sampler = make_sampler(merged_ds.targets, STEPS_PER_EPOCH * batch_size, seed)
        train_loader = DataLoader(
            merged_ds, batch_size=batch_size, sampler=train_sampler,
            num_workers=num_workers, pin_memory=pin, persistent_workers=(num_workers > 0),
        )
    else:
        train_sampler = make_sampler(train_ds.targets, STEPS_PER_EPOCH * batch_size, seed)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=train_sampler,
            num_workers=num_workers, pin_memory=pin, persistent_workers=(num_workers > 0),
        )
        if pseudo_ds is not None:
            pseudo_sampler = make_sampler(pseudo_ds.targets, STEPS_PER_EPOCH * pseudo_batch_size, seed + 1)
            p_workers = max(2, num_workers // 2) if pseudo_batch_size > 4 else 0
            pseudo_loader = DataLoader(
                pseudo_ds, batch_size=pseudo_batch_size, sampler=pseudo_sampler,
                num_workers=p_workers, pin_memory=pin, persistent_workers=(p_workers > 0),
            )

    attr_sizes = {col: len(attr_maps[col]) for col in ATTR_COLUMNS}
    aux_weight_map = dict(zip(ATTR_COLUMNS, aux_weights))

    schedule = {
        "max_lr": lr, "total_steps": epochs * STEPS_PER_EPOCH, "pct_start": 0.1,
        "anneal_strategy": "cos", "cycle_momentum": False,
        "div_factor": 10.0, "final_div_factor": 10.0,
    }
    config = {
        "architecture": f"{backbone_name}_multitask",
        "head_mode": head_mode,
        "mlp_hidden": mlp_hidden if head_mode != "parallel" else None,
        "aux_weights": aux_weight_map,
        "attr_sizes": attr_sizes,
        "seed": seed,
        "epochs": epochs,
        "image_size": image_size,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "mixup_alpha": mixup_alpha,
        "mixup_off_last": mixup_off_last if (mixup_alpha > 0 or cutmix_alpha > 0) else 0,
        "selection_metric": BEST_METRIC,
        "validation_fold": val_fold,
        "batch_size": batch_size,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "use_pseudo": use_pseudo,
        "pseudo_batch_size": 0 if (not use_pseudo or merge_pseudo) else pseudo_batch_size,
        "pseudo_loss_weight": 0.0 if (not use_pseudo or merge_pseudo) else pseudo_loss_weight,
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
    if ema_decay > 0.0:
        config["ema_decay"] = ema_decay
    if merge_pseudo:
        config["merge_pseudo"] = True
    if head_dropout > 0.0:
        config["head_dropout"] = head_dropout
    if init_full_ckpt is not None:
        config["init_full_ckpt"] = str(init_full_ckpt)
    if multi_scale:
        config["multi_scale"] = list(multi_scale)
    if unified_pseudo_bn:
        config["unified_pseudo_bn"] = True

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"
    checkpoint_path = output_dir / f"seed_{seed}.pt"
    if results_path.is_file():
        results = json.loads(results_path.read_text())
        if results["config"] != config:
            raise ValueError("Saved multitask experiment configuration differs.")
    else:
        if checkpoint_path.exists():
            raise ValueError("Checkpoint exists without its configuration.")
        results = {"config": config, "stages": []}
        write_json(results_path, results)

    raw_model = MultiTaskResNet18(
        num_classes, attr_sizes, seed, dropout=dropout, head_mode=head_mode,
        mlp_hidden=mlp_hidden, backbone_name=backbone_name, head_dropout=head_dropout,
    ).to(device=device, memory_format=torch.channels_last)
    if init_full_ckpt is not None and not checkpoint_path.is_file():
        pre = torch.load(init_full_ckpt, map_location="cpu", weights_only=False)
        sd = pre["best"]["model_state_dict"] if "best" in pre else pre["model"]
        raw_model.load_state_dict(sd, strict=True)
        print(f"Loaded full checkpoint from {init_full_ckpt} (best ep {pre.get('best', {}).get('epoch', '?')})", flush=True)
    elif init_backbone is not None and not checkpoint_path.is_file():
        pre = torch.load(init_backbone, map_location="cpu", weights_only=False)
        sd = pre["backbone_state_dict"] if "backbone_state_dict" in pre else pre
        filtered = {k: v for k, v in sd.items() if not k.startswith(("fc.", "classifier."))}
        missing, unexpected = raw_model.backbone.load_state_dict(filtered, strict=False)
        print(
            f"Loaded pretrained backbone from {init_backbone} "
            f"(loaded {len(filtered)} tensors, skipped head: {missing})",
            flush=True,
        )
    optimizer = torch.optim.AdamW(
        raw_model.parameters(), lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, **schedule)

    metrics = {"train": [], "val": []}
    best_checkpoint = {"epoch": 0, "metric": BEST_METRIC, "score": -1.0, "model_state_dict": None}
    ema_model = copy.deepcopy(raw_model).eval() if ema_decay > 0.0 else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)
    ema_updates = 0

    if checkpoint_path.is_file():
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(saved["model"])
        if ema_model is not None and "ema_model" in saved:
            ema_model.load_state_dict(saved["ema_model"])
            ema_updates = saved.get("ema_updates", 0)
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

    model = torch.compile(raw_model) if (use_compile and device.type == "cuda") else raw_model

    start_epoch = len(metrics["train"]) + 1
    total_params = sum(p.numel() for p in raw_model.parameters())
    ms_str = f" · mscale {list(multi_scale)}" if multi_scale else ""
    ubn_str = " · unified_bn" if unified_pseudo_bn else ""
    print(
        f"multitask {backbone_name} ({head_mode}) · img {image_size}{ms_str}{ubn_str} · fold {val_fold} · params {total_params:,} · seed {seed} · "
        f"wd {weight_decay:g} · ls {label_smoothing:g} · mixup {mixup_alpha:g} · cutmix {cutmix_alpha:g} · "
        f"bf16 {use_bf16} · compile {use_compile} · val_from {val_from} · workers {num_workers} · aux {aux_weight_map} · "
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
        for batch in train_loader:
            if merge_pseudo and use_pseudo:
                x, y, tprobs, attrs, has_attrs = batch
                tprobs = tprobs.to(device=device, non_blocking=True)
                has_attrs = has_attrs.to(device=device, non_blocking=True).bool()
            else:
                x, y, attrs = batch
                tprobs = None
                has_attrs = None
            x = x.to(device=device, memory_format=torch.channels_last, non_blocking=True)
            y = y.to(device=device, non_blocking=True)
            attrs = attrs.to(device=device, non_blocking=True)

            step_size = multi_scale[int(torch.randint(len(multi_scale), (1,)).item())] if multi_scale else None
            if step_size is not None and x.size(2) != step_size:
                x = F.interpolate(
                    x, size=(step_size, step_size), mode="bilinear", align_corners=False, antialias=True,
                ).to(memory_format=torch.channels_last)

            px = py = psoft = None
            if pseudo_iter is not None and unified_pseudo_bn:
                if has_soft_pseudo:
                    px, py, psoft = next(pseudo_iter)
                    psoft = psoft.to(device=device, non_blocking=True)
                else:
                    px, py = next(pseudo_iter)
                px = px.to(device=device, memory_format=torch.channels_last, non_blocking=True)
                py = py.to(device=device, non_blocking=True)
                if step_size is not None and px.size(2) != step_size:
                    px = F.interpolate(
                        px, size=(step_size, step_size), mode="bilinear", align_corners=False, antialias=True,
                    ).to(memory_format=torch.channels_last)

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
                    dom_y = y if lam >= 0.5 else y[perm]
                else:
                    x_in = x
                    perm = None
                    lam = 1.0
                    dom_y = y

                if px is not None:
                    b_main = x_in.size(0)
                    x_cat = torch.cat([x_in, px], dim=0).to(memory_format=torch.channels_last)
                    all_logits, all_aux = model(x_cat, return_aux=True)
                    class_logits = all_logits[:b_main]
                    aux_logits = {k: v[:b_main] for k, v in all_aux.items()}
                    p_logits = all_logits[b_main:].float()
                else:
                    class_logits, aux_logits = model(x_in, return_aux=True)
                    p_logits = None

                if use_mix_now:
                    if tprobs is not None:
                        mixed_t = lam * tprobs + (1.0 - lam) * tprobs[perm]
                        loss = -(mixed_t * F.log_softmax(class_logits.float(), dim=1)).sum(dim=1).mean()
                        valid_aux = has_attrs & has_attrs[perm]
                        if valid_aux.any():
                            for col_idx, col in enumerate(ATTR_COLUMNS):
                                w = aux_weight_map[col]
                                if w > 0:
                                    loss = loss + w * soft_ce(
                                        aux_logits[col][valid_aux].float(),
                                        attrs[valid_aux, col_idx],
                                        attrs[perm][valid_aux, col_idx],
                                        lam, 0.0,
                                    )
                    else:
                        loss = soft_ce(class_logits.float(), y, y[perm], lam, label_smoothing)
                        for col_idx, col in enumerate(ATTR_COLUMNS):
                            w = aux_weight_map[col]
                            if w > 0:
                                loss = loss + w * soft_ce(aux_logits[col].float(), attrs[:, col_idx], attrs[perm, col_idx], lam, 0.0)
                else:
                    if tprobs is not None:
                        loss = -(tprobs * F.log_softmax(class_logits.float(), dim=1)).sum(dim=1).mean()
                        if has_attrs.any():
                            for col_idx, col in enumerate(ATTR_COLUMNS):
                                w = aux_weight_map[col]
                                if w > 0:
                                    loss = loss + w * F.cross_entropy(aux_logits[col][has_attrs].float(), attrs[has_attrs, col_idx])
                    else:
                        loss = F.cross_entropy(class_logits.float(), y, label_smoothing=label_smoothing)
                        for col_idx, col in enumerate(ATTR_COLUMNS):
                            w = aux_weight_map[col]
                            if w > 0:
                                loss = loss + w * F.cross_entropy(aux_logits[col].float(), attrs[:, col_idx])

                if pseudo_iter is not None:
                    if p_logits is None:
                        if has_soft_pseudo:
                            px, py, psoft = next(pseudo_iter)
                            psoft = psoft.to(device=device, non_blocking=True)
                        else:
                            px, py = next(pseudo_iter)
                            psoft = None
                        px = px.to(device=device, memory_format=torch.channels_last, non_blocking=True)
                        py = py.to(device=device, non_blocking=True)
                        if step_size is not None and px.size(2) != step_size:
                            px = F.interpolate(
                                px, size=(step_size, step_size), mode="bilinear", align_corners=False, antialias=True,
                            ).to(memory_format=torch.channels_last)
                        p_logits = model(px).float()
                    p_hard = F.cross_entropy(p_logits, py, label_smoothing=label_smoothing)
                    if psoft is not None:
                        p_soft = -(psoft * F.log_softmax(p_logits, dim=1)).sum(dim=1).mean()
                        p_loss = (1.0 - pseudo_soft_alpha) * p_hard + pseudo_soft_alpha * p_soft
                    else:
                        p_loss = p_hard
                    loss = loss + pseudo_loss_weight * p_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            last_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            if ema_model is not None:
                ema_updates += 1
                d = min(ema_decay, (1.0 + ema_updates) / (10.0 + ema_updates))
                with torch.no_grad():
                    for p_ema, p_raw in zip(ema_model.parameters(), raw_model.parameters()):
                        p_ema.lerp_(p_raw, 1.0 - d)
                    for b_ema, b_raw in zip(ema_model.buffers(), raw_model.buffers()):
                        if b_ema.is_floating_point():
                            b_ema.lerp_(b_raw, 1.0 - d)
                        else:
                            b_ema.copy_(b_raw)

            trn_loss_sum += loss.item() * y.size(0)
            trn_n += y.size(0)
            trn_preds.append(class_logits.detach().argmax(dim=1).cpu())
            trn_targets.append(dom_y.cpu())

        train_row = compute_metrics(torch.cat(trn_preds), torch.cat(trn_targets), trn_loss_sum / max(trn_n, 1), num_classes)
        train_row["epoch"] = epoch
        metrics["train"].append(train_row)

        do_val = (epoch >= val_from) or (epoch in stage_targets) or (epoch == epochs)
        val_row = None
        if do_val:
            eval_target = ema_model if ema_model is not None else model
            save_source = ema_model if ema_model is not None else raw_model
            val_row = evaluate(eval_target, val_loader, device, num_classes, use_bf16=use_bf16)
            val_row["epoch"] = epoch
            val_row["Learning rate"] = last_lr
            metrics["val"].append(val_row)

            if val_row[BEST_METRIC] > best_checkpoint["score"]:
                best_checkpoint = {
                    "epoch": epoch,
                    "metric": BEST_METRIC,
                    "score": val_row[BEST_METRIC],
                    "model_state_dict": copy.deepcopy({k: v.detach().cpu() for k, v in save_source.state_dict().items()}),
                }

        if epoch == start_epoch or epoch % 10 == 0 or epoch == epochs:
            val_str = f"{val_row[BEST_METRIC]:.2%}" if val_row is not None else "skip"
            best_str = f"{best_checkpoint['score']:.2%} (ep {best_checkpoint['epoch']})" if best_checkpoint["epoch"] > 0 else "—"
            print(
                f"seed {seed} · epoch {epoch}/{epochs} · "
                f"val BA {val_str} · trn BA {train_row[BEST_METRIC]:.2%} · "
                f"best {best_str} · lr {last_lr:.3g}",
                flush=True,
            )

        if epoch % 25 == 0 or epoch == epochs or epoch in stage_targets:
            state = {
                "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best": best_checkpoint,
                "metrics": metrics,
                "train_sampler_rng": train_sampler.generator.get_state(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            if ema_model is not None:
                state["ema_model"] = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
                state["ema_updates"] = ema_updates
            if pseudo_sampler is not None:
                state["pseudo_sampler_rng"] = pseudo_sampler.generator.get_state()
            tmp = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(state, tmp)
            tmp.replace(checkpoint_path)

        if epoch in stage_targets and epoch not in completed_stages:
            history = [r for r in metrics["val"] if r["epoch"] <= epoch]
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


def parse_multi_scale(raw: str) -> tuple[int, ...]:
    if not raw.strip():
        return ()
    parts = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not parts or any(s <= 0 or s % 16 != 0 for s in parts):
        raise argparse.ArgumentTypeError("Expected comma-separated positive multiples of 16, e.g. 96,112,128")
    return tuple(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--backbone", choices=("resnet18", "resnet34", "densenet121", "densenet121-112", "convnext-112", "cct-112", "looped-cct-112", "looped-cct-sandwich", "looped-cct-dhvt", "resnet18-ms-attn", "se-densenet121-112"), default="resnet18")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--head", choices=("residual-mlp", "mlp", "parallel"), default="residual-mlp")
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
    parser.add_argument("--pseudo-dir", type=Path, default=PSEUDO_DIR)
    parser.add_argument("--pseudo-soft-alpha", type=float, default=0.0, help="Blend weight for soft teacher distillation loss on pseudo-crops (0..1)")
    parser.add_argument("--pseudo-batch-size", type=int, default=PSEUDO_BATCH_SIZE, help=f"Pseudo batch size per step (default: {PSEUDO_BATCH_SIZE})")
    parser.add_argument("--pseudo-loss-weight", type=float, default=PSEUDO_LOSS_WEIGHT, help=f"Pseudo loss weight (default: {PSEUDO_LOSS_WEIGHT})")
    parser.add_argument("--merge-pseudo", action="store_true", help="Merge pseudo-crops directly into main train dataset with full Mixup/CutMix")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help=f"Main train batch size (default: {BATCH_SIZE})")
    parser.add_argument("--head-dropout", type=float, default=0.0, help="Dropout applied strictly before fc/aux heads (default: 0.0)")
    parser.add_argument("--init-full-ckpt", type=Path, default=None, help="Load full model weights (backbone+heads) from a Phase 1 checkpoint for clean fine-tuning")
    parser.add_argument("--extra-train-dir", type=Path, default=None, help="Optional dir with ground-truth extra crops (e.g. bbox jitter) merged into train")
    parser.add_argument("--downscale-p", type=float, default=0.0, help="Probability of RandomDownscale(40..76 -> 112) augmentation")
    parser.add_argument("--init-backbone", type=Path, default=None, help="Optional pretrained backbone_best.pt to initialize conv layers")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Peak learning rate (default: 1e-3)")
    parser.add_argument("--workers", type=int, default=6, help="DataLoader num_workers for train (default: 6)")
    parser.add_argument("--no-bf16", dest="use_bf16", action="store_false", help="Disable bfloat16 autocast")
    parser.add_argument("--val-from", type=int, default=1, help="Run per-epoch validation starting from this epoch (default: 1)")
    parser.add_argument("--compile", dest="use_compile", action="store_true", help="Enable torch.compile(model)")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="Enable Model EMA with given decay (e.g. 0.998; 0 disables)")
    parser.add_argument("--multi-scale", type=parse_multi_scale, default=(), help="Comma-separated train resolutions (multiples of 16), e.g. 96,112,128")
    parser.add_argument("--unified-pseudo-bn", action="store_true", help="Run main and pseudo batches in a single forward pass for unified BatchNorm stats")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")
    run(
        args.data_dir, args.output_dir, torch.device("cuda"),
        head_mode=args.head, mlp_hidden=args.mlp_hidden, aux_weights=args.aux_weights,
        epochs=args.epochs, dropout=args.dropout, weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing, mixup_alpha=args.mixup,
        cutmix_alpha=args.cutmix, mixup_off_last=args.mixup_off_last, use_pseudo=args.use_pseudo,
        num_workers=args.workers, use_bf16=args.use_bf16,
        backbone_name=args.backbone, seed=args.seed,
        image_size=args.image_size, val_fold=args.val_fold,
        val_from=args.val_from, use_compile=args.use_compile,
        pseudo_dir=args.pseudo_dir, pseudo_soft_alpha=args.pseudo_soft_alpha,
        extra_train_dir=args.extra_train_dir, downscale_p=args.downscale_p,
        init_backbone=args.init_backbone, lr=args.lr, ema_decay=args.ema_decay,
        pseudo_batch_size=args.pseudo_batch_size, pseudo_loss_weight=args.pseudo_loss_weight,
        merge_pseudo=args.merge_pseudo, batch_size=args.batch_size,
        head_dropout=args.head_dropout, init_full_ckpt=args.init_full_ckpt,
        multi_scale=args.multi_scale, unified_pseudo_bn=args.unified_pseudo_bn,
    )


if __name__ == "__main__":
    main()
