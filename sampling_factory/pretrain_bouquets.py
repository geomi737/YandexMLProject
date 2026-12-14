"""Multi-label pretraining of our modified ResNet-18 (or DenseNet-121-112) from scratch on full bouquet photos."""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sampling_factory.train_multitask import DATA_DIR, MultiTaskResNet18

ROOT = Path(__file__).resolve().parent


class BouquetsDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, data_dir: Path, label_cols: list[str], transform):
        self.labels = torch.tensor(frame[label_cols].to_numpy(dtype=np.float32))
        self.transform = transform
        self.images = []
        for rel_path in frame["image_path"]:
            with Image.open(data_dir / rel_path) as raw:
                rgb = ImageOps.exif_transpose(raw).convert("RGB")
                # Pre-resize to 256 max side to keep RAM low and crops sharp
                rgb.thumbnail((256, 256), Image.Resampling.BILINEAR)
                self.images.append(rgb.copy())

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.transform(self.images[idx])
        pixels = T.functional.pil_to_tensor(img).float().div_(127.5).sub_(1.0)
        return pixels, self.labels[idx]


def load_bouquet_splits(data_dir: Path, val_fold: int):
    tr = pd.read_csv(data_dir / "train.csv")
    cb = pd.read_csv(data_dir / "train_crop_bouquets.csv", usecols=["Id", "bouquet_id"])
    comp = pd.read_csv(data_dir / "train_bouquet_composition.csv")
    classes = pd.read_csv(data_dir / "classes.csv").sort_values("Target")
    label_cols = classes["label_id"].tolist()

    bqt_folds = tr.merge(cb, on="Id", validate="one_to_one")[["bouquet_id", "fold"]].drop_duplicates()
    if bqt_folds["bouquet_id"].duplicated().any():
        raise ValueError("A bouquet appears in multiple folds!")

    merged = comp.merge(bqt_folds, on="bouquet_id", how="inner")
    fit_df = merged[merged.fold != val_fold].reset_index(drop=True)
    val_df = merged[merged.fold == val_fold].reset_index(drop=True)
    return fit_df, val_df, label_cols


@torch.no_grad()
def evaluate_multilabel(model, loader, device, use_bf16: bool = True):
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_probs, all_targets = [], []
    for x, y in loader:
        x = x.to(device=device, memory_format=torch.channels_last, non_blocking=True)
        y = y.to(device=device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y, reduction="sum")
        total_loss += loss.item()
        total_n += y.numel()
        all_probs.append(torch.sigmoid(logits.float()).cpu())
        all_targets.append(y.cpu())
    probs = torch.cat(all_probs, dim=0)
    targets = torch.cat(all_targets, dim=0)
    preds = (probs >= 0.5).float()
    tp = (preds * targets).sum(dim=0)
    fp = (preds * (1.0 - targets)).sum(dim=0)
    fn = ((1.0 - preds) * targets).sum(dim=0)
    f1 = (2 * tp / (2 * tp + fp + fn).clamp(min=1e-8)).mean().item()
    # Macro AP (simple rank-based AP per class)
    aps = []
    for c in range(targets.size(1)):
        t = targets[:, c]
        if t.sum() == 0:
            continue
        order = torch.argsort(probs[:, c], descending=True)
        t_sorted = t[order]
        cum_tp = torch.cumsum(t_sorted, dim=0)
        prec = cum_tp / torch.arange(1, len(t_sorted) + 1, dtype=torch.float32)
        aps.append((prec * t_sorted).sum().item() / t.sum().item())
    m_ap = float(np.mean(aps)) if aps else 0.0
    return total_loss / max(total_n, 1), m_ap, f1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("resnet18", "densenet121-112"), default="resnet18")
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--mixup", type=float, default=0.4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compile", dest="use_compile", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "self_training" / "pretrain_bouquets_fold0")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)

    fit_df, val_df, label_cols = load_bouquet_splits(args.data_dir, args.val_fold)
    num_classes = len(label_cols)

    train_tf = T.Compose([
        T.RandomResizedCrop(args.image_size, scale=(0.55, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    ])
    val_tf = T.Compose([
        T.Resize((args.image_size, args.image_size)),
    ])
    train_ds = BouquetsDataset(fit_df, args.data_dir, label_cols, train_tf)
    val_ds = BouquetsDataset(val_df, args.data_dir, label_cols, val_tf)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.workers, pin_memory=True, persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    raw_model = MultiTaskResNet18(
        num_classes, {"object_type": 6, "arrangement_type": 2, "difficulty": 3},
        args.seed, dropout=0.0, head_mode="parallel", backbone_name=args.backbone,
    ).to(device=device, memory_format=torch.channels_last)
    model = torch.compile(raw_model) if args.use_compile else raw_model

    # Mild positive weighting since avg ~2.5 positives out of 30 classes
    pos_counts = train_ds.labels.sum(dim=0).clamp(min=1.0)
    neg_counts = (len(train_ds) - pos_counts).clamp(min=1.0)
    pos_weight = torch.sqrt(neg_counts / pos_counts).to(device)

    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader),
        pct_start=0.1, anneal_strategy="cos", cycle_momentum=False,
        div_factor=10.0, final_div_factor=20.0,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_map = -1.0
    best_state = None
    best_ep = 0
    print(
        f"Multi-label bouquet pretrain ({args.backbone}) · img {args.image_size} · fold {args.val_fold} · "
        f"train {len(train_ds)} bouquets · val {len(val_ds)} bouquets · epochs {args.epochs}",
        flush=True,
    )

    beta_dist = torch.distributions.Beta(args.mixup, args.mixup) if args.mixup > 0 else None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device=device, memory_format=torch.channels_last, non_blocking=True)
            y = y.to(device=device, non_blocking=True)
            if beta_dist is not None and epoch <= args.epochs - 20:
                lam = float(beta_dist.sample().item())
                perm = torch.randperm(x.size(0), device=device)
                x = lam * x + (1.0 - lam) * x[perm]
                y = lam * y + (1.0 - lam) * y[perm]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pos_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            val_loss, val_map, val_f1 = evaluate_multilabel(model, val_loader, device)
            if val_map > best_map:
                best_map = val_map
                best_ep = epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in raw_model.backbone.state_dict().items()})
            print(
                f"ep {epoch:3d}/{args.epochs} · val BCE {val_loss:.4f} · val mAP {val_map:.2%} · "
                f"val F1 {val_f1:.2%} · best mAP {best_map:.2%} (ep {best_ep})",
                flush=True,
            )

    out_ckpt = args.output_dir / "backbone_best.pt"
    torch.save({
        "backbone_name": args.backbone,
        "val_fold": args.val_fold,
        "best_epoch": best_ep,
        "best_map": best_map,
        "backbone_state_dict": best_state,
    }, out_ckpt)
    (args.output_dir / "results.json").write_text(json.dumps({
        "backbone": args.backbone, "val_fold": args.val_fold, "epochs": args.epochs,
        "image_size": args.image_size, "best_epoch": best_ep, "best_map": best_map,
    }, indent=2))
    print(f"Saved pretrained backbone (mAP {best_map:.2%} at ep {best_ep}) -> {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
