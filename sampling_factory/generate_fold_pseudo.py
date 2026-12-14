"""Generate leak-free per-fold pseudo-crops with cross-architecture teachers, allowed-class filtering, optional soft LA, and soft teacher probabilities."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms as T

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ansamble_experiment.experiment import PADDING
from sampling_factory.eval_3fold import load_model
from sampling_factory.train_multitask import DATA_DIR

ROOT = Path(__file__).resolve().parent


def load_fold_bouquets(data_dir: Path, val_fold: int, extra_allowed: dict[str, list[int]] | None = None):
    train = pd.read_csv(data_dir / "train.csv")
    membership = pd.read_csv(data_dir / "train_bouquet_membership_onehot.csv")
    boxes = pd.read_csv(data_dir / "train_crop_bouquets.csv", usecols=["Id", "bouquet_id"])
    classes = pd.read_csv(data_dir / "classes.csv").sort_values("Target")
    has_columns = [f"has_{name}" for name in classes.label_id]
    bouquet_columns = [name for name in membership.columns if name.startswith("bqt_")]
    onehot = membership[bouquet_columns]
    membership = membership[["Id", *has_columns]].assign(bouquet_id=onehot.idxmax(axis=1))
    examples = train.merge(membership, on="Id", validate="one_to_one")
    aligned_boxes = boxes.set_index("Id").loc[examples.Id, "bouquet_id"].tolist()
    if len(examples) != len(train) or examples.bouquet_id.tolist() != aligned_boxes:
        raise ValueError("Source bouquet IDs disagree across training metadata")

    manifests = pd.read_csv(data_dir / "train_bouquet_composition.csv").set_index("bouquet_id")
    heldout = set(examples.loc[examples.fold.eq(val_fold), "bouquet_id"])
    counts = np.bincount(examples.loc[examples.fold.ne(val_fold), "Target"].values, minlength=len(classes)).astype(np.float64)

    bouquets = {}
    for bouquet_id, group in examples.groupby("bouquet_id", sort=True):
        if bouquet_id in heldout:
            continue
        presence = group[has_columns].drop_duplicates()
        allowed = set(classes.loc[presence.iloc[0].to_numpy(dtype=bool), "Target"].tolist())
        if extra_allowed and bouquet_id in extra_allowed:
            allowed.update(int(c) for c in extra_allowed[bouquet_id])
        image_path = data_dir / manifests.at[bouquet_id, "image_path"]
        bouquets[bouquet_id] = (image_path, allowed)
    return bouquets, len(classes), counts


def random_crop_box(image_size: tuple[int, int], rng: random.Random) -> tuple[int, int, int, int]:
    width, height = image_size
    size = rng.uniform(0.07, 0.32) * min(width, height)
    aspect = rng.uniform(0.8, 1.25)
    crop_width = max(1, round(size * aspect))
    crop_height = max(1, round(size / aspect))
    left = rng.randrange(max(1, width - crop_width + 1))
    top = rng.randrange(max(1, height - crop_height + 1))
    return left, top, left + crop_width, top + crop_height


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


@torch.no_grad()
def score_crops(
    weighted_models: list[tuple[float, torch.nn.Module]],
    tensors: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
):
    n = tensors.size(0)
    per_model_probs = []
    weights = []
    for weight, model in weighted_models:
        chunks = []
        for i in range(0, n, batch_size):
            x = tensors[i : i + batch_size].to(device=device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p1 = F.softmax(model(x).float(), dim=1)
                p2 = F.softmax(model(torch.flip(x, dims=[3])).float(), dim=1)
            chunks.append(((p1 + p2) * 0.5).cpu())
        per_model_probs.append(torch.cat(chunks, dim=0))
        weights.append(weight)
    stacked = torch.stack(per_model_probs, dim=0)  # (M, N, C)
    w_tensor = torch.tensor(weights, dtype=torch.float32).view(-1, 1, 1)
    w_tensor = w_tensor / w_tensor.sum()
    mean_probs = (stacked * w_tensor).sum(dim=0)   # (N, C)
    return mean_probs, stacked


def parse_teacher_spec(raw: str) -> tuple[Path, str, float]:
    parts = raw.split(":")
    if len(parts) == 1:
        return Path(parts[0]), "resnet18", 1.0
    if len(parts) == 2:
        return Path(parts[0]), parts[1], 1.0
    if len(parts) == 3:
        return Path(parts[0]), parts[1], float(parts[2])
    raise argparse.ArgumentTypeError("Expected teacher spec: dir[:backbone[:weight]]")


def generate_for_fold(
    val_fold: int,
    teacher_specs: list[tuple[Path, str, float]],
    out_dir: Path,
    data_dir: Path,
    device: torch.device,
    *,
    image_size: int = 112,
    attempts_per_bouquet: int = 48,
    min_conf: float = 0.55,
    min_allowed_conf: float = 0.85,
    la_strength: float = 0.0,
    min_votes: int | None = None,
    max_per_bouquet: int = 6,
    max_per_class: int = 200,
    max_overlap_iou: float = 0.6,
    crop_seed: int = 100,
    extra_allowed: dict[str, list[int]] | None = None,
):
    weighted_models: list[tuple[float, torch.nn.Module]] = []
    loaded_ckpts: list[str] = []
    for t_dir, backbone, group_weight in teacher_specs:
        ckpts = sorted(t_dir.glob(f"fold_{val_fold}_seed_*/seed_*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"No teacher checkpoints for fold {val_fold} in {t_dir}")
        per_model_w = group_weight / len(ckpts)
        for cp in ckpts:
            weighted_models.append((per_model_w, load_model(cp, device, backbone=backbone)[0]))
            loaded_ckpts.append(f"{backbone}:{cp}")

    total_models = len(weighted_models)
    req_votes = total_models if min_votes is None else min_votes
    bouquets, num_classes, counts = load_fold_bouquets(data_dir, val_fold, extra_allowed=extra_allowed)
    imbalance = torch.tensor(0.25 * np.log(np.maximum(counts, 1.0)), dtype=torch.float32)

    print(
        f"[fold {val_fold}] Loaded {total_models} teacher models ({len(teacher_specs)} families), "
        f"{len(bouquets)} train bouquets (attempts/bqt={attempts_per_bouquet}, min_conf={min_conf}, "
        f"min_allowed_conf={min_allowed_conf}, la_strength={la_strength}, votes>={req_votes}/{total_models})",
        flush=True,
    )

    candidates = []
    for idx, (bouquet_id, (img_path, allowed)) in enumerate(bouquets.items(), 1):
        with Image.open(img_path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        rng = random.Random(f"{crop_seed}:{val_fold}:{bouquet_id}")
        boxes = [random_crop_box(image.size, rng) for _ in range(attempts_per_bouquet)]
        crops_pil = [
            ImageOps.pad(image.crop(box), (image_size, image_size), method=Image.Resampling.BILINEAR, color=PADDING)
            for box in boxes
        ]
        tensors = torch.stack([
            T.functional.pil_to_tensor(c).float().div_(127.5).sub_(1.0) for c in crops_pil
        ])
        mean_probs, stacked = score_crops(weighted_models, tensors, device)
        if la_strength != 0.0:
            sel_probs = F.softmax(torch.log(mean_probs.clamp(min=1e-12)) - la_strength * imbalance.unsqueeze(0), dim=1)
            model_sel = F.softmax(torch.log(stacked.clamp(min=1e-12)) - la_strength * imbalance.view(1, 1, -1), dim=2)
            model_preds = model_sel.argmax(dim=2)
        else:
            sel_probs = mean_probs
            model_preds = stacked.argmax(dim=2)

        allowed_idx = sorted(allowed)
        bqt_passed = []
        for att in range(attempts_per_bouquet):
            probs_sel = sel_probs[att]
            pred = int(probs_sel.argmax().item())
            if pred not in allowed:
                continue
            votes = int((model_preds[:, att] == pred).sum().item())
            if votes < req_votes:
                continue
            raw_conf = float(probs_sel[pred].item())
            if raw_conf < min_conf:
                continue
            allowed_sum = float(probs_sel[allowed_idx].sum().item())
            allowed_conf = raw_conf / max(allowed_sum, 1e-12)
            if allowed_conf < min_allowed_conf:
                continue
            # Store unadjusted mean_probs for clean soft distillation
            bqt_passed.append((raw_conf, att, pred, boxes[att], mean_probs[att].to(torch.float16)))

        bqt_passed.sort(key=lambda r: -r[0])
        kept_boxes = []
        for raw_conf, att, pred, box, soft_p in bqt_passed:
            if len(kept_boxes) >= max_per_bouquet:
                break
            if any(box_iou(box, kb) > max_overlap_iou for kb in kept_boxes):
                continue
            kept_boxes.append(box)
            candidates.append({
                "Id": f"p3_f{val_fold}_{bouquet_id}_{att}",
                "Target": pred,
                "fold": 3,
                "bouquet_id": bouquet_id,
                "raw_conf": raw_conf,
                "box": box,
                "img_path": img_path,
                "soft_probs": soft_p,
            })

        if idx % 200 == 0 or idx == len(bouquets):
            print(f"  [fold {val_fold}] processed {idx}/{len(bouquets)} bouquets -> {len(candidates)} candidates", flush=True)

    by_class: dict[int, list[dict]] = {}
    for c in candidates:
        by_class.setdefault(c["Target"], []).append(c)

    selected = []
    class_counts = {}
    for cls_id in range(num_classes):
        items = sorted(by_class.get(cls_id, []), key=lambda r: -r["raw_conf"])[:max_per_class]
        selected.extend(items)
        class_counts[str(cls_id)] = len(items)

    img_dir = out_dir / "new_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    by_bqt_sel: dict[str, list[dict]] = {}
    for item in selected:
        by_bqt_sel.setdefault(item["bouquet_id"], []).append(item)

    soft_probs_dict = {}
    rows = []
    for bouquet_id, items in by_bqt_sel.items():
        with Image.open(items[0]["img_path"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        for item in items:
            crop = ImageOps.pad(
                image.crop(item["box"]), (image_size, image_size),
                method=Image.Resampling.BILINEAR, color=PADDING,
            )
            crop.save(img_dir / f"{item['Id']}.jpg", quality=95, subsampling=0)
            soft_probs_dict[item["Id"]] = item["soft_probs"]
            rows.append({"Id": item["Id"], "Target": item["Target"], "fold": 3})

    pd.DataFrame(rows).to_csv(out_dir / "new_samples.csv", index=False)
    torch.save(soft_probs_dict, out_dir / "soft_probs.pt")
    meta = {
        "val_fold": val_fold,
        "teacher_ckpts": loaded_ckpts,
        "image_size": image_size,
        "attempts_per_bouquet": attempts_per_bouquet,
        "min_conf": min_conf,
        "min_allowed_conf": min_allowed_conf,
        "la_strength": la_strength,
        "min_votes": req_votes,
        "max_per_bouquet": max_per_bouquet,
        "max_per_class": max_per_class,
        "max_overlap_iou": max_overlap_iou,
        "crop_seed": crop_seed,
        "total_candidates": len(candidates),
        "total_selected": len(selected),
        "mean_conf": float(np.mean([r["raw_conf"] for r in selected])) if selected else 0.0,
        "class_counts": class_counts,
    }
    (out_dir / "generation.json").write_text(json.dumps(meta, indent=2))
    print(
        f"==> [fold {val_fold}] Saved {len(selected)} pseudo-crops (mean_conf={meta['mean_conf']:.3f}, "
        f"min_cls={min(class_counts.values())}, max_cls={max(class_counts.values())}) to {out_dir}\n",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-dir", type=Path, default=ROOT / "self_training" / "ensemble_3fold_no_pseudo")
    parser.add_argument(
        "--teacher", action="append", default=None,
        help="Repeatable cross-arch teacher spec: dir[:backbone[:weight]] (overrides --teacher-dir)",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "self_training" / "pseudo_round3")
    parser.add_argument("--folds", type=str, default="0,1,2")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--attempts", type=int, default=48)
    parser.add_argument("--min-conf", type=float, default=0.55)
    parser.add_argument("--min-allowed-conf", type=float, default=0.85)
    parser.add_argument("--la-strength", type=float, default=0.0, help="Soft Logit Adjustment for crop selection (e.g. 0.5-0.75)")
    parser.add_argument("--min-votes", type=int, default=None, help="Minimum agreeing teacher models (default: all)")
    parser.add_argument("--max-per-bouquet", type=int, default=6)
    parser.add_argument("--max-per-class", type=int, default=200)
    parser.add_argument("--crop-seed", type=int, default=200)
    parser.add_argument("--extra-allowed-json", type=Path, default=None, help="Optional JSON {bouquet_id: [target_id, ...]}")
    args = parser.parse_args()

    teacher_specs = (
        [parse_teacher_spec(spec) for spec in args.teacher]
        if args.teacher
        else [(args.teacher_dir, "resnet18", 1.0)]
    )
    extra_allowed = json.loads(args.extra_allowed_json.read_text()) if args.extra_allowed_json else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    for f in folds:
        generate_for_fold(
            f,
            teacher_specs,
            args.output_root / f"fold_{f}",
            args.data_dir,
            device,
            image_size=args.image_size,
            attempts_per_bouquet=args.attempts,
            min_conf=args.min_conf,
            min_allowed_conf=args.min_allowed_conf,
            la_strength=args.la_strength,
            min_votes=args.min_votes,
            max_per_bouquet=args.max_per_bouquet,
            max_per_class=args.max_per_class,
            crop_seed=args.crop_seed,
            extra_allowed=extra_allowed,
        )


if __name__ == "__main__":
    main()
