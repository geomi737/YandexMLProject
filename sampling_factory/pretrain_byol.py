"""Botanical BYOL Self-Supervised Pretraining from scratch on bouquet patches + train crops (strictly leak-free).

Key design choices for fine-grained flowers (30 species):
1. Strictly excludes all bouquets belonging to --val-fold (zero leakage).
2. Samples 80% random flower-sized patches (10%-34% of bouquet short side) from full-resolution
   bouquets/train/ photos (tens of thousands of unlabelled flowers!) + 20% train crops.
3. Positive pairs (view1, view2) are two augmented crops of the SAME flower patch.
4. Color-preserving botanical augmentations: NO RandomGrayscale, mild ColorJitter (hue=0.02) so petal
   hue/saturation remain discriminative, paired with strong geometry (RRC, flips, rotation, blur, erasing).
5. Symmetric BYOL loss with cosine EMA target network (correct lerp_ for BN floating buffers).
6. Online collapse monitor (embedding std) + frozen Cosine kNN Balanced Accuracy on val_fold every 10 epochs.
7. Saves {"backbone_state_dict": ...} directly compatible with train_multitask.py --init-backbone.
"""

import argparse
import copy
import io
import json
import math
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ansamble_experiment.experiment import Flowers, PADDING
from sampling_factory.train_multitask import DATA_DIR, MultiTaskResNet18

ROOT = Path(__file__).resolve().parent


class BotanicalTwoViewTransform:
    """Two-view BYOL transform tuned for fine-grained flower recognition (preserves petal hue)."""

    def __init__(self, image_size: int = 112):
        self.geo_color = T.Compose([
            T.RandomResizedCrop(
                image_size, scale=(0.52, 1.0), ratio=(0.8, 1.25),
                interpolation=T.InterpolationMode.BILINEAR, antialias=True,
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.15),
            T.RandomAffine(
                degrees=22, translate=(0.06, 0.06), scale=(0.90, 1.10),
                interpolation=T.InterpolationMode.BILINEAR, fill=PADDING,
            ),
            T.RandomApply([
                T.ColorJitter(brightness=0.22, contrast=0.20, saturation=0.20, hue=0.02),
            ], p=0.8),
            T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.4))], p=0.3),
        ])
        self.erasing = T.RandomErasing(p=0.15, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.0)

    def _to_tensor(self, img: Image.Image) -> torch.Tensor:
        x = T.functional.pil_to_tensor(img).float().div_(127.5).sub_(1.0)
        return self.erasing(x)

    def __call__(self, patch: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        return self._to_tensor(self.geo_color(patch)), self._to_tensor(self.geo_color(patch))


class BouquetSSLDataset(Dataset):
    """Samples flower-sized patches from full bouquets (80%) + labelled train crops (20%) with zero val leakage."""

    def __init__(
        self,
        bouquet_jpegs: list[bytes],
        crop_jpegs: list[bytes],
        samples_per_epoch: int,
        image_size: int = 112,
        bouquet_prob: float = 0.80,
    ):
        self.bouquet_jpegs = bouquet_jpegs
        self.crop_jpegs = crop_jpegs
        self.samples_per_epoch = samples_per_epoch
        self.bouquet_prob = bouquet_prob
        self.transform = BotanicalTwoViewTransform(image_size=image_size)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _decode(self, raw_bytes: bytes) -> Image.Image:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            return im.convert("RGB")

    def _sample_flower_patch(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        short = min(w, h)
        side = max(32, int(round(random.uniform(0.10, 0.34) * short)))
        aspect = random.uniform(0.82, 1.22)
        cw = max(32, min(w, int(round(side * aspect))))
        ch = max(32, min(h, int(round(side / aspect))))
        left = random.randint(0, max(0, w - cw))
        top = random.randint(0, max(0, h - ch))
        return img.crop((left, top, left + cw, top + ch))

    def __getitem__(self, index: int):
        if random.random() < self.bouquet_prob:
            bqt = self._decode(self.bouquet_jpegs[random.randrange(len(self.bouquet_jpegs))])
            patch = self._sample_flower_patch(bqt)
        else:
            patch = self._decode(self.crop_jpegs[random.randrange(len(self.crop_jpegs))])
        return self.transform(patch)


def make_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim, bias=True),
    )


class BYOLModel(nn.Module):
    def __init__(self, backbone_name: str, seed: int, proj_hidden: int = 1024, proj_dim: int = 256):
        super().__init__()
        attr_sizes = {"object_type": 6, "arrangement_type": 2, "difficulty": 3}
        self.online_enc = MultiTaskResNet18(
            30, attr_sizes, seed=seed, head_mode="parallel", backbone_name=backbone_name,
        )
        # Infer feature dimension cleanly
        with torch.no_grad():
            feat_dim = self.online_enc.extract_features(torch.zeros(2, 3, 112, 112)).shape[1]
        self.feat_dim = feat_dim
        self.online_proj = make_mlp(feat_dim, proj_hidden, proj_dim)
        self.online_pred = make_mlp(proj_dim, proj_hidden, proj_dim)

        self.target_enc = copy.deepcopy(self.online_enc)
        self.target_proj = copy.deepcopy(self.online_proj)
        for p in list(self.target_enc.parameters()) + list(self.target_proj.parameters()):
            p.requires_grad_(False)

    def forward_online(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.online_enc.extract_features(x)
        z = self.online_proj(h)
        q = self.online_pred(z)
        return q, z

    @torch.no_grad()
    def forward_target(self, x: torch.Tensor) -> torch.Tensor:
        h = self.target_enc.extract_features(x)
        return self.target_proj(h)

    @torch.no_grad()
    def update_target(self, tau: float):
        for p_t, p_o in zip(self.target_enc.parameters(), self.online_enc.parameters()):
            p_t.lerp_(p_o, 1.0 - tau)
        for b_t, b_o in zip(self.target_enc.buffers(), self.online_enc.buffers()):
            if b_t.is_floating_point():
                b_t.lerp_(b_o, 1.0 - tau)
            else:
                b_t.copy_(b_o)
        for p_t, p_o in zip(self.target_proj.parameters(), self.online_proj.parameters()):
            p_t.lerp_(p_o, 1.0 - tau)
        for b_t, b_o in zip(self.target_proj.buffers(), self.online_proj.buffers()):
            if b_t.is_floating_point():
                b_t.lerp_(b_o, 1.0 - tau)
            else:
                b_t.copy_(b_o)


def byol_loss(q: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q.float(), dim=1)
    z_target = F.normalize(z_target.float(), dim=1)
    return 2.0 - 2.0 * (q * z_target).sum(dim=1).mean()


@torch.inference_mode()
def eval_knn_ba(
    encoder: MultiTaskResNet18,
    train_eval_loader: DataLoader,
    val_eval_loader: DataLoader,
    device: torch.device,
    *,
    k: int = 15,
    temp: float = 0.07,
    num_classes: int = 30,
) -> float:
    """Frozen cosine-weighted kNN Balanced Accuracy on val_fold (zero gradients, zero labels in training)."""
    encoder.eval()
    use_amp = device.type == "cuda"

    def extract(loader):
        feats, targets = [], []
        for x, y in loader:
            x = x.to(device=device, memory_format=torch.channels_last, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                f = encoder.extract_features(x).float()
            feats.append(F.normalize(f, dim=1).cpu())
            targets.append(y)
        return torch.cat(feats, dim=0), torch.cat(targets, dim=0)

    tr_f, tr_y = extract(train_eval_loader)
    va_f, va_y = extract(val_eval_loader)
    sim = va_f @ tr_f.T  # (N_val, N_train)
    top_sim, top_idx = sim.topk(k, dim=1)
    top_y = tr_y[top_idx]
    weights = torch.exp(top_sim / temp)
    scores = torch.zeros(len(va_y), num_classes)
    scores.scatter_add_(1, top_y, weights)
    preds = scores.argmax(dim=1)
    correct = torch.bincount(va_y[preds == va_y], minlength=num_classes).float()
    total = torch.bincount(va_y, minlength=num_classes).float().clamp(min=1.0)
    return 100.0 * (correct / total).mean().item()


def load_ssl_images(data_dir: Path, val_fold: int, max_bouquet_side: int = 900):
    train_df = pd.read_csv(data_dir / "train.csv")
    boxes_df = pd.read_csv(data_dir / "train_crop_bouquets.csv", usecols=["Id", "bouquet_id"])
    manifests = pd.read_csv(data_dir / "train_bouquet_composition.csv").set_index("bouquet_id")
    merged = train_df.merge(boxes_df, on="Id", validate="one_to_one")

    heldout_bqts = set(merged.loc[merged.fold == val_fold, "bouquet_id"])
    fit_df = merged.loc[merged.fold != val_fold].reset_index(drop=True)
    val_df = merged.loc[merged.fold == val_fold].reset_index(drop=True)
    fit_bqts = sorted(set(fit_df["bouquet_id"]) - heldout_bqts)
    if set(fit_bqts) & heldout_bqts:
        raise RuntimeError("Leakage detected between train and heldout bouquets!")

    bouquet_jpegs: list[bytes] = []
    for bqt_id in fit_bqts:
        p = data_dir / manifests.at[bqt_id, "image_path"]
        with Image.open(p) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            w, h = im.size
            if max(w, h) > max_bouquet_side:
                scale = max_bouquet_side / max(w, h)
                im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            bouquet_jpegs.append(buf.getvalue())

    crop_jpegs: list[bytes] = []
    for img_id in fit_df["Id"].tolist():
        crop_jpegs.append((data_dir / "train" / f"{img_id}.jpg").read_bytes())

    total_mb = (sum(len(b) for b in bouquet_jpegs) + sum(len(b) for b in crop_jpegs)) / (1024 * 1024)
    print(f"Cached compressed JPEGs in RAM: {total_mb:.1f} MB total", flush=True)
    return bouquet_jpegs, crop_jpegs, fit_df, val_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("densenet121-112", "resnet18", "resnet18-ms-attn"), default="densenet121-112")
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--samples-per-epoch", type=int, default=12800)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--tau-base", type=float, default=0.99)
    parser.add_argument("--tau-end", type=float, default=0.999)
    parser.add_argument("--bouquet-prob", type=float, default=0.80)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "self_training" / "byol_dn121_f0")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    t0 = time.time()
    print(f"Loading SSL bouquets & crops for val_fold={args.val_fold} (strictly leak-free)...", flush=True)
    bouquet_imgs, crop_imgs, fit_df, val_df = load_ssl_images(args.data_dir, args.val_fold)
    print(f"Loaded {len(bouquet_imgs)} bouquets + {len(crop_imgs)} crops in {time.time()-t0:.1f}s", flush=True)

    ssl_ds = BouquetSSLDataset(
        bouquet_imgs, crop_imgs,
        samples_per_epoch=args.samples_per_epoch,
        image_size=args.image_size,
        bouquet_prob=args.bouquet_prob,
    )
    ssl_loader = DataLoader(
        ssl_ds, batch_size=args.batch_size, shuffle=False, drop_last=True,
        num_workers=args.workers, pin_memory=True, persistent_workers=(args.workers > 0),
    )
    tr_eval_loader = DataLoader(Flowers(fit_df, args.data_dir / "train", image_size=args.image_size), batch_size=128, shuffle=False)
    va_eval_loader = DataLoader(Flowers(val_df, args.data_dir / "train", image_size=args.image_size), batch_size=128, shuffle=False)

    model = BYOLModel(args.backbone, seed=args.seed).to(device=device)
    model.online_enc.to(memory_format=torch.channels_last)
    model.target_enc.to(memory_format=torch.channels_last)

    online_params = list(model.online_enc.parameters()) + list(model.online_proj.parameters()) + list(model.online_pred.parameters())
    optimizer = torch.optim.AdamW(online_params, lr=args.lr, weight_decay=args.weight_decay, fused=True)
    steps_per_epoch = len(ssl_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_knn = -1.0
    best_ep = 0
    history = []

    print(
        f"BYOL {args.backbone} · fold {args.val_fold} · epochs {args.epochs} · bs {args.batch_size} · "
        f"steps/ep {steps_per_epoch} · feat_dim {model.feat_dim} · lr {args.lr:g}",
        flush=True,
    )

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        std_sum = 0.0
        n_steps = 0

        for v1, v2 in ssl_loader:
            global_step += 1
            # Cosine warmup + decay LR
            if global_step <= warmup_steps:
                cur_lr = args.lr * (global_step / max(1, warmup_steps))
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                cur_lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            # Cosine EMA tau schedule
            tau = args.tau_end - (args.tau_end - args.tau_base) * 0.5 * (1.0 + math.cos(math.pi * global_step / total_steps))

            v1 = v1.to(device=device, memory_format=torch.channels_last, non_blocking=True)
            v2 = v2.to(device=device, memory_format=torch.channels_last, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                q1, z1 = model.forward_online(v1)
                q2, z2 = model.forward_online(v2)
                with torch.no_grad():
                    t1 = model.forward_target(v1)
                    t2 = model.forward_target(v2)
                loss = 0.5 * (byol_loss(q1, t2) + byol_loss(q2, t1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            model.update_target(tau)

            loss_sum += float(loss.item())
            with torch.no_grad():
                zn = F.normalize(z1.float(), dim=1)
                std_sum += float(zn.std(dim=0).mean().item())
            n_steps += 1

        avg_loss = loss_sum / max(1, n_steps)
        avg_std = std_sum / max(1, n_steps)

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            knn_ba = eval_knn_ba(model.online_enc, tr_eval_loader, va_eval_loader, device)
            improved = knn_ba > best_knn
            if improved:
                best_knn = knn_ba
                best_ep = epoch
                torch.save({
                    "backbone_state_dict": {k: v.detach().cpu() for k, v in model.online_enc.backbone.state_dict().items()},
                    "target_backbone_state_dict": {k: v.detach().cpu() for k, v in model.target_enc.backbone.state_dict().items()},
                    "epoch": epoch,
                    "knn_val_ba": knn_ba,
                    "backbone_name": args.backbone,
                    "val_fold": args.val_fold,
                }, args.output_dir / "backbone_best.pt")
            history.append({"epoch": epoch, "loss": avg_loss, "z_std": avg_std, "knn_val_ba": knn_ba, "lr": cur_lr})
            print(
                f"BYOL ep {epoch:3d}/{args.epochs} · loss {avg_loss:.4f} · z_std {avg_std:.4f} · "
                f"kNN val BA {knn_ba:.2f}% · best {best_knn:.2f}% (ep {best_ep}) · lr {cur_lr:.2e} [{time.time()-t0:.0f}s]",
                flush=True,
            )

    torch.save({
        "backbone_state_dict": {k: v.detach().cpu() for k, v in model.online_enc.backbone.state_dict().items()},
        "target_backbone_state_dict": {k: v.detach().cpu() for k, v in model.target_enc.backbone.state_dict().items()},
        "epoch": args.epochs,
        "knn_val_ba": best_knn,
        "backbone_name": args.backbone,
        "val_fold": args.val_fold,
    }, args.output_dir / "backbone_last.pt")
    (args.output_dir / "byol_history.json").write_text(json.dumps({
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "best_knn_val_ba": best_knn,
        "best_epoch": best_ep,
        "history": history,
    }, indent=2))
    print(f"Done! Best frozen kNN val BA = {best_knn:.2f}% (ep {best_ep}) -> {args.output_dir / 'backbone_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
