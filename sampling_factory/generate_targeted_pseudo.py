"""Targeted diversity-first pseudo-crop generator.

Key upgrades over generate_fold_pseudo.py:
1. Dense multi-scale sliding grid (~150 windows/bouquet) instead of sparse random boxes.
2. Teacher scoring uses 4x multi-scale TTA (112 + flip + 96 + flip) + Conf-weighted Priority Rate (object_type aux).
3. Explicitly tracks manually annotated (bouquet_id, Target) pairs and manual bboxes:
   - Skips near-duplicate overlaps with manual bboxes of the same class (IoU > max_manual_iou).
   - Gives dedicated per-bouquet slots and Round-Robin priority to UNANNOTATED (bouquet_id, Target) pairs
     present in train_bouquet_composition.csv (740+ missed pairs per fold!).
4. Diversity-first Round-Robin selection across unique bouquets per class (maximizes unique bouquets per species).
5. Saves crops at native --save-size (default 128px, ideal for multi-scale 96/112/128 training) and unadjusted
   Priority-Rate calibrated soft_probs.pt for distillation.
"""

import argparse
import json
import random
import sys
import time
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
from sampling_factory.generate_fold_pseudo import box_iou, parse_teacher_spec
from sampling_factory.train_multitask import DATA_DIR

ROOT = Path(__file__).resolve().parent


def load_fold_metadata(data_dir: Path, val_fold: int):
    train = pd.read_csv(data_dir / "train.csv")
    attr = pd.read_csv(data_dir / "train_attributes.csv")
    boxes_df = pd.read_csv(data_dir / "train_crop_bouquets.csv")
    membership = pd.read_csv(data_dir / "train_bouquet_membership_onehot.csv")
    classes = pd.read_csv(data_dir / "classes.csv").sort_values("Target")
    manifests = pd.read_csv(data_dir / "train_bouquet_composition.csv").set_index("bouquet_id")

    has_columns = [f"has_{name}" for name in classes.label_id]
    bouquet_columns = [name for name in membership.columns if name.startswith("bqt_")]
    onehot = membership[bouquet_columns]
    membership = membership[["Id", *has_columns]].assign(bouquet_id=onehot.idxmax(axis=1))

    examples = train.merge(membership, on="Id", validate="one_to_one")
    examples = examples.merge(boxes_df[["Id", "bouquet_id", "x_min", "y_min", "x_max", "y_max"]], on="Id", suffixes=("", "_box"))
    if (examples["bouquet_id"] != examples["bouquet_id_box"]).any():
        raise ValueError("Source bouquet IDs disagree across training metadata")
    examples = examples.merge(attr[["Id", "object_type"]], on="Id", how="inner")

    heldout = set(examples.loc[examples.fold.eq(val_fold), "bouquet_id"])
    fit_examples = examples.loc[~examples["bouquet_id"].isin(heldout)].reset_index(drop=True)

    # Leak-free object_type membership mask P(t | c) >= 0.05 computed strictly on fit_examples
    ot_names = sorted(attr["object_type"].dropna().unique().tolist())
    ot2id = {n: i for i, n in enumerate(ot_names)}
    mat = torch.zeros(len(classes), len(ot_names), dtype=torch.float32)
    for c, ot in zip(fit_examples["Target"].tolist(), fit_examples["object_type"].tolist()):
        if ot in ot2id:
            mat[int(c), ot2id[ot]] += 1.0
    mem_mask = (mat / mat.sum(dim=1, keepdim=True).clamp(min=1.0)) >= 0.05

    bouquets = {}
    for bouquet_id, group in fit_examples.groupby("bouquet_id", sort=True):
        presence = group[has_columns].drop_duplicates()
        allowed = set(classes.loc[presence.iloc[0].to_numpy(dtype=bool), "Target"].tolist())
        annotated = set(int(c) for c in group["Target"].tolist())
        manual_boxes: dict[int, list[tuple[int, int, int, int]]] = {}
        for row in group.itertuples(index=False):
            manual_boxes.setdefault(int(row.Target), []).append(
                (int(row.x_min), int(row.y_min), int(row.x_max), int(row.y_max))
            )
        image_path = data_dir / manifests.at[bouquet_id, "image_path"]
        bouquets[bouquet_id] = {
            "image_path": image_path,
            "allowed": allowed,
            "annotated": annotated,
            "unannotated": allowed - annotated,
            "manual_boxes": manual_boxes,
        }

    return bouquets, classes, mem_mask


def dense_multiscale_boxes(
    image_size: tuple[int, int],
    rng: random.Random,
    scales: tuple[float, ...] = (0.11, 0.17, 0.24, 0.32),
    stride_frac: float = 0.52,
    jitter_frac: float = 0.12,
    max_boxes: int = 160,
) -> list[tuple[int, int, int, int]]:
    """Generate a dense multi-scale sliding grid covering the full bouquet with mild deterministic jitter."""
    width, height = image_size
    short = min(width, height)
    boxes: list[tuple[int, int, int, int]] = []

    for sc in scales:
        side = max(16, int(round(sc * short)))
        step = max(8, int(round(side * stride_frac)))
        xs = list(range(0, max(1, width - side + 1), step))
        ys = list(range(0, max(1, height - side + 1), step))
        if xs[-1] < width - side:
            xs.append(max(0, width - side))
        if ys[-1] < height - side:
            ys.append(max(0, height - side))
        for y0 in ys:
            for x0 in xs:
                aspect = rng.uniform(0.90, 1.12)
                cw = max(16, min(width, int(round(side * aspect))))
                ch = max(16, min(height, int(round(side / aspect))))
                jx = int(round(rng.uniform(-jitter_frac, jitter_frac) * step))
                jy = int(round(rng.uniform(-jitter_frac, jitter_frac) * step))
                lx = max(0, min(width - cw, x0 + jx))
                ty = max(0, min(height - ch, y0 + jy))
                boxes.append((lx, ty, lx + cw, ty + ch))

    if len(boxes) > max_boxes:
        rng.shuffle(boxes)
        boxes = boxes[:max_boxes]
    return boxes


@torch.inference_mode()
def score_crops_4x_priority(
    weighted_models: list[tuple[float, torch.nn.Module]],
    tensors: torch.Tensor,
    mem_mask: torch.Tensor,
    device: torch.device,
    *,
    priority_alpha: float = 0.5,
    batch_size: int = 64,
):
    """Score crops with 4x multi-scale TTA (112 + flip + 96 + flip) + Priority Rate (object_type)."""
    n = tensors.size(0)
    per_model_cls = []
    per_model_aux = []
    weights = []
    use_amp = device.type == "cuda"

    for weight, model in weighted_models:
        cls_chunks = []
        aux_chunks = []
        for i in range(0, n, batch_size):
            x = tensors[i : i + batch_size].to(device=device, non_blocking=True)
            b = x.size(0)
            s96 = F.interpolate(x, size=(96, 96), mode="bilinear", align_corners=False, antialias=True)
            x112_2 = torch.cat([x, x.flip(3)], dim=0).to(memory_format=torch.channels_last)
            x96_2 = torch.cat([s96, s96.flip(3)], dim=0).to(memory_format=torch.channels_last)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                l112, a112 = model(x112_2, return_aux=True)
                l96, a96 = model(x96_2, return_aux=True)
                pc = (
                    F.softmax(l112[:b].float(), dim=1) + F.softmax(l112[b:].float(), dim=1)
                    + F.softmax(l96[:b].float(), dim=1) + F.softmax(l96[b:].float(), dim=1)
                ) * 0.25
                pa = (
                    F.softmax(a112["object_type"][:b].float(), dim=1) + F.softmax(a112["object_type"][b:].float(), dim=1)
                    + F.softmax(a96["object_type"][:b].float(), dim=1) + F.softmax(a96["object_type"][b:].float(), dim=1)
                ) * 0.25
            cls_chunks.append(pc.cpu())
            aux_chunks.append(pa.cpu())
        per_model_cls.append(torch.cat(cls_chunks, dim=0))
        per_model_aux.append(torch.cat(aux_chunks, dim=0))
        weights.append(weight)

    stacked_cls = torch.stack(per_model_cls, dim=0)  # (M, N, C)
    stacked_aux = torch.stack(per_model_aux, dim=0)  # (M, N, 6)
    w_t = torch.tensor(weights, dtype=torch.float32).view(-1, 1, 1)
    w_t = w_t / w_t.sum()

    mean_cls = (stacked_cls * w_t).sum(dim=0)
    mean_aux = (stacked_aux * w_t).sum(dim=0)

    if priority_alpha > 0.0:
        conf, t_hat = mean_aux.max(dim=1)
        boost = 1.0 + priority_alpha * conf.unsqueeze(1) * mem_mask[:, t_hat].T.float()
        fused_cls = mean_cls * boost
        fused_cls = fused_cls / fused_cls.sum(dim=1, keepdim=True)
        # Apply per-model priority boost for consistent voting
        m_conf, m_that = stacked_aux.max(dim=2)  # (M, N)
        m_fused = []
        for mi in range(stacked_cls.size(0)):
            mb = 1.0 + priority_alpha * m_conf[mi].unsqueeze(1) * mem_mask[:, m_that[mi]].T.float()
            mf = stacked_cls[mi] * mb
            m_fused.append(mf / mf.sum(dim=1, keepdim=True))
        stacked_fused = torch.stack(m_fused, dim=0)
    else:
        fused_cls = mean_cls
        stacked_fused = stacked_cls

    return fused_cls, stacked_fused


def select_diversity_round_robin(items: list[dict], max_per_class: int) -> list[dict]:
    """Select up to max_per_class crops maximizing unique bouquets, prioritizing unannotated bouquets first."""
    if len(items) <= max_per_class:
        return sorted(items, key=lambda r: (-int(r["is_unannotated"]), -r["raw_conf"]))

    by_bqt: dict[str, list[dict]] = {}
    for it in items:
        by_bqt.setdefault(it["bouquet_id"], []).append(it)
    for b_items in by_bqt.values():
        b_items.sort(key=lambda r: -r["raw_conf"])

    # Order bouquets: unannotated first (sorted by best conf), then annotated (sorted by best conf)
    unann_bqts = sorted(
        [b for b, lst in by_bqt.items() if lst[0]["is_unannotated"]],
        key=lambda b: -by_bqt[b][0]["raw_conf"],
    )
    ann_bqts = sorted(
        [b for b, lst in by_bqt.items() if not lst[0]["is_unannotated"]],
        key=lambda b: -by_bqt[b][0]["raw_conf"],
    )

    selected: list[dict] = []
    # Round 0: take top-1 from every unannotated bouquet first, then top-1 from every annotated bouquet
    # Subsequent rounds: take next crop per bouquet (still unannotated first) until max_per_class
    max_depth = max(len(v) for v in by_bqt.values())
    for depth in range(max_depth):
        for group in (unann_bqts, ann_bqts):
            for b in group:
                if len(selected) >= max_per_class:
                    return selected
                if depth < len(by_bqt[b]):
                    selected.append(by_bqt[b][depth])
    return selected


def generate_for_fold(
    val_fold: int,
    teacher_specs: list[tuple[Path, str, float]],
    out_dir: Path,
    data_dir: Path,
    device: torch.device,
    *,
    score_size: int = 112,
    save_size: int = 128,
    max_boxes: int = 160,
    priority_alpha: float = 0.5,
    min_conf: float = 0.55,
    unann_min_conf: float = 0.45,
    min_allowed_conf: float = 0.85,
    min_votes: int | None = None,
    unann_min_votes: int | None = None,
    max_per_bouquet: int = 8,
    max_unann_per_pair: int = 2,
    max_per_class: int = 250,
    max_overlap_iou: float = 0.45,
    max_manual_iou: float = 0.65,
    crop_seed: int = 400,
):
    t0 = time.time()
    weighted_models: list[tuple[float, torch.nn.Module]] = []
    loaded_ckpts: list[str] = []
    for t_dir, backbone, group_weight in teacher_specs:
        ckpts = sorted(t_dir.glob(f"fold_{val_fold}_seed_*/seed_*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"No teacher checkpoints for fold {val_fold} in {t_dir}")
        per_model_w = group_weight / len(ckpts)
        for cp in ckpts:
            m = load_model(cp, device, backbone=backbone, head_mode="parallel")[0]
            if device.type == "cuda":
                m = m.to(memory_format=torch.channels_last)
            weighted_models.append((per_model_w, m))
            loaded_ckpts.append(f"{backbone}:{cp}")

    total_models = len(weighted_models)
    req_votes = total_models if min_votes is None else min_votes
    req_unann_votes = max(1, total_models - 1) if unann_min_votes is None else unann_min_votes

    bouquets, classes, mem_mask = load_fold_metadata(data_dir, val_fold)
    num_classes = len(classes)
    total_unann_possible = sum(len(info["unannotated"]) for info in bouquets.values())

    print(
        f"[fold {val_fold}] Targeted generator: {total_models} teachers, {len(bouquets)} bouquets, "
        f"{total_unann_possible} unannotated (bqt, cls) pairs | max_boxes={max_boxes}, pri_alpha={priority_alpha}, "
        f"conf={min_conf}/unann={unann_min_conf}, votes={req_votes}/unann={req_unann_votes}, save={save_size}px",
        flush=True,
    )

    candidates: list[dict] = []
    for idx, (bouquet_id, info) in enumerate(bouquets.items(), 1):
        img_path = info["image_path"]
        allowed = info["allowed"]
        unannotated = info["unannotated"]
        manual_boxes = info["manual_boxes"]

        with Image.open(img_path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        rng = random.Random(f"{crop_seed}:{val_fold}:{bouquet_id}")
        boxes = dense_multiscale_boxes(image.size, rng, max_boxes=max_boxes)
        crops_pil = [
            ImageOps.pad(image.crop(box), (score_size, score_size), method=Image.Resampling.BILINEAR, color=PADDING)
            for box in boxes
        ]
        tensors = torch.stack([
            T.functional.pil_to_tensor(c).float().div_(127.5).sub_(1.0) for c in crops_pil
        ])
        fused_probs, stacked_probs = score_crops_4x_priority(
            weighted_models, tensors, mem_mask, device, priority_alpha=priority_alpha, batch_size=160,
        )
        model_preds = stacked_probs.argmax(dim=2)
        allowed_idx = sorted(allowed)

        unann_by_cls: dict[int, list[tuple]] = {}
        ann_passed: list[tuple] = []

        for att, box in enumerate(boxes):
            probs = fused_probs[att]
            pred = int(probs.argmax().item())
            if pred not in allowed:
                continue
            is_unann = pred in unannotated
            votes = int((model_preds[:, att] == pred).sum().item())
            if votes < (req_unann_votes if is_unann else req_votes):
                continue
            raw_conf = float(probs[pred].item())
            if raw_conf < (unann_min_conf if is_unann else min_conf):
                continue
            allowed_sum = float(probs[allowed_idx].sum().item())
            allowed_conf = raw_conf / max(allowed_sum, 1e-12)
            if allowed_conf < min_allowed_conf:
                continue
            # Skip near-duplicates of manually annotated boxes for the same class
            if any(box_iou(box, mb) > max_manual_iou for mb in manual_boxes.get(pred, [])):
                continue

            entry = (raw_conf, att, pred, box, probs.to(torch.float16), is_unann)
            if is_unann:
                unann_by_cls.setdefault(pred, []).append(entry)
            else:
                ann_passed.append(entry)

        kept_boxes: list[tuple[int, int, int, int]] = []

        # Phase 1: Dedicated slots for every unannotated species in this bouquet
        for cls_id, entries in sorted(unann_by_cls.items()):
            entries.sort(key=lambda r: -r[0])
            taken_cls = 0
            for raw_conf, att, pred, box, soft_p, is_unann in entries:
                if taken_cls >= max_unann_per_pair:
                    break
                if any(box_iou(box, kb) > max_overlap_iou for kb in kept_boxes):
                    continue
                kept_boxes.append(box)
                taken_cls += 1
                candidates.append({
                    "Id": f"pt_f{val_fold}_{bouquet_id}_{att}",
                    "Target": pred,
                    "fold": 3,
                    "bouquet_id": bouquet_id,
                    "raw_conf": raw_conf,
                    "is_unannotated": True,
                    "box": box,
                    "img_path": img_path,
                    "soft_probs": soft_p,
                })

        # Phase 2: Fill annotated species slots up to max_per_bouquet (diversified across species in bouquet)
        ann_passed.sort(key=lambda r: -r[0])
        ann_taken = 0
        for raw_conf, att, pred, box, soft_p, is_unann in ann_passed:
            if ann_taken >= max_per_bouquet:
                break
            if any(box_iou(box, kb) > max_overlap_iou for kb in kept_boxes):
                continue
            kept_boxes.append(box)
            ann_taken += 1
            candidates.append({
                "Id": f"pt_f{val_fold}_{bouquet_id}_{att}",
                "Target": pred,
                "fold": 3,
                "bouquet_id": bouquet_id,
                "raw_conf": raw_conf,
                "is_unannotated": False,
                "box": box,
                "img_path": img_path,
                "soft_probs": soft_p,
            })

        if idx == 1 or idx % 25 == 0 or idx == len(bouquets):
            unann_pairs_so_far = len({(c["bouquet_id"], c["Target"]) for c in candidates if c["is_unannotated"]})
            elapsed = time.time() - t0
            eta = elapsed / idx * (len(bouquets) - idx)
            print(
                f"  [fold {val_fold}] {idx:3d}/{len(bouquets)} bouquets -> {len(candidates):5d} cands "
                f"(new unann pairs: {unann_pairs_so_far:3d}/{total_unann_possible}) [{elapsed:.0f}s, ETA {eta:.0f}s]",
                flush=True,
            )

    by_class: dict[int, list[dict]] = {}
    for c in candidates:
        by_class.setdefault(c["Target"], []).append(c)

    selected: list[dict] = []
    class_counts = {}
    new_pairs_by_class = {}
    for cls_id in range(num_classes):
        items = select_diversity_round_robin(by_class.get(cls_id, []), max_per_class)
        selected.extend(items)
        class_counts[str(cls_id)] = len(items)
        new_pairs_by_class[str(cls_id)] = len({it["bouquet_id"] for it in items if it["is_unannotated"]})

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
                image.crop(item["box"]), (save_size, save_size),
                method=Image.Resampling.BILINEAR, color=PADDING,
            )
            crop.save(img_dir / f"{item['Id']}.jpg", quality=95, subsampling=0)
            soft_probs_dict[item["Id"]] = item["soft_probs"]
            rows.append({"Id": item["Id"], "Target": item["Target"], "fold": 3})

    pd.DataFrame(rows).to_csv(out_dir / "new_samples.csv", index=False)
    torch.save(soft_probs_dict, out_dir / "soft_probs.pt")

    unann_sel = [r for r in selected if r["is_unannotated"]]
    ann_sel = [r for r in selected if not r["is_unannotated"]]
    new_pairs_total = len({(r["bouquet_id"], r["Target"]) for r in unann_sel})
    meta = {
        "val_fold": val_fold,
        "teacher_ckpts": loaded_ckpts,
        "score_size": score_size,
        "save_size": save_size,
        "max_boxes": max_boxes,
        "priority_alpha": priority_alpha,
        "min_conf": min_conf,
        "unann_min_conf": unann_min_conf,
        "min_allowed_conf": min_allowed_conf,
        "min_votes": req_votes,
        "unann_min_votes": req_unann_votes,
        "max_per_bouquet": max_per_bouquet,
        "max_unann_per_pair": max_unann_per_pair,
        "max_per_class": max_per_class,
        "max_overlap_iou": max_overlap_iou,
        "max_manual_iou": max_manual_iou,
        "crop_seed": crop_seed,
        "total_candidates": len(candidates),
        "total_selected": len(selected),
        "selected_unannotated_crops": len(unann_sel),
        "new_unannotated_pairs": new_pairs_total,
        "total_unannotated_pairs_possible": total_unann_possible,
        "mean_conf": float(np.mean([r["raw_conf"] for r in selected])) if selected else 0.0,
        "mean_conf_unannotated": float(np.mean([r["raw_conf"] for r in unann_sel])) if unann_sel else 0.0,
        "mean_conf_annotated": float(np.mean([r["raw_conf"] for r in ann_sel])) if ann_sel else 0.0,
        "class_counts": class_counts,
        "new_pairs_by_class": new_pairs_by_class,
    }
    (out_dir / "generation.json").write_text(json.dumps(meta, indent=2))
    print(
        f"==> [fold {val_fold}] Saved {len(selected)} pseudo-crops in {time.time()-t0:.1f}s | "
        f"NEW unannotated (bqt,cls) pairs: {new_pairs_total}/{total_unann_possible} ({len(unann_sel)} crops) | "
        f"mean_conf={meta['mean_conf']:.3f} (unann={meta['mean_conf_unannotated']:.3f}, ann={meta['mean_conf_annotated']:.3f}) | "
        f"min_cls={min(class_counts.values())}, max_cls={max(class_counts.values())} -> {out_dir}\n",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher", action="append", required=True,
        help="Repeatable cross-arch teacher spec: dir[:backbone[:weight]]",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "self_training" / "pseudo_targeted_r2")
    parser.add_argument("--folds", type=str, default="0")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--score-size", type=int, default=112)
    parser.add_argument("--save-size", type=int, default=128)
    parser.add_argument("--max-boxes", type=int, default=160)
    parser.add_argument("--priority-alpha", type=float, default=0.5)
    parser.add_argument("--min-conf", type=float, default=0.55)
    parser.add_argument("--unann-min-conf", type=float, default=0.45)
    parser.add_argument("--min-allowed-conf", type=float, default=0.85)
    parser.add_argument("--min-votes", type=int, default=None)
    parser.add_argument("--unann-min-votes", type=int, default=None)
    parser.add_argument("--max-per-bouquet", type=int, default=8)
    parser.add_argument("--max-unann-per-pair", type=int, default=2)
    parser.add_argument("--max-per-class", type=int, default=250)
    parser.add_argument("--max-overlap-iou", type=float, default=0.45)
    parser.add_argument("--max-manual-iou", type=float, default=0.65)
    parser.add_argument("--crop-seed", type=int, default=400)
    args = parser.parse_args()

    teacher_specs = [parse_teacher_spec(spec) for spec in args.teacher]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    for f in folds:
        generate_for_fold(
            f,
            teacher_specs,
            args.output_root / f"fold_{f}",
            args.data_dir,
            device,
            score_size=args.score_size,
            save_size=args.save_size,
            max_boxes=args.max_boxes,
            priority_alpha=args.priority_alpha,
            min_conf=args.min_conf,
            unann_min_conf=args.unann_min_conf,
            min_allowed_conf=args.min_allowed_conf,
            min_votes=args.min_votes,
            unann_min_votes=args.unann_min_votes,
            max_per_bouquet=args.max_per_bouquet,
            max_unann_per_pair=args.max_unann_per_pair,
            max_per_class=args.max_per_class,
            max_overlap_iou=args.max_overlap_iou,
            max_manual_iou=args.max_manual_iou,
            crop_seed=args.crop_seed,
        )


if __name__ == "__main__":
    main()
