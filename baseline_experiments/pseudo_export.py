"""Export one full-training pseudo dataset and three isolated validation manifests."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fusion import DEVICE, network, pad, tensor
from PIL import Image, ImageOps
from pseudo_boxes import BOX, metadata, overlap

P = [f"p_{i}" for i in range(30)]


def colors(image):
    # Separate nearly grey pixels, where hue is unstable.
    hsv = np.asarray(image.resize((64, 64)).convert("HSV"), dtype=int)[8:56, 8:56]
    h, s, v = hsv.transpose(2, 0, 1)
    codes = np.where(s < 32, 24 + v // 64, (h // 22) * 2 + s // 128)
    counts = np.bincount(codes.ravel(), minlength=28)
    return counts / counts.sum()


@torch.inference_mode()
def check_references(root, train, meta, rows):
    """Compare proposals to trusted boxes of the same species in the same bouquet."""
    torch.set_num_threads(4)
    encoders = {}
    for f in range(3):
        path = Path(__file__).parent / "residual_runs" / f"pair_{f}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net = network("compact", 30 + len(set(saved["group"])))
        net.load_state_dict(saved["a"])
        encoders[f] = net[:-1].eval().to(DEVICE)
    refs = {key: part for key, part in train.groupby("bouquet_id")}
    hashes = {}
    checks = []
    for key, part in rows.groupby("bouquet_id"):
        with Image.open(root / meta.loc[key, "image_path"]) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
        trusted = refs[key]
        boxes = pd.concat([trusted, part.drop_duplicates("Id")], ignore_index=True)
        crops = [im.crop(tuple(box)) for box in boxes[BOX].to_numpy()]
        hist = np.stack([colors(c) for c in crops])
        sizes = np.sqrt([c.width * c.height for c in crops])
        index = dict(zip(boxes.Id, range(len(boxes))))
        hashes.update({i: fingerprint(crops[index[i]]) for i in part.Id.unique()})
        x = tensor([pad(c) for c in crops])
        for f, subset in part.groupby("held_out"):
            features = torch.nn.functional.normalize(encoders[f](x)).cpu().numpy()
            for r in subset.itertuples():
                i = index[r.Id]
                matches = np.flatnonzero(trusted.Target.to_numpy() == r.Target)
                if not len(matches):
                    checks.append((r.Index, "", 0.0, 0.0, 0.0, False))
                    continue
                sim = features[matches] @ features[i]
                color = np.minimum(hist[matches], hist[i]).sum(1)
                ratio = sizes[i] / sizes[matches]
                ok = (sim >= 0.70) & (color >= 0.35) & (ratio >= 0.48) & (ratio <= 1.85)
                best = np.argmax(ok.astype(float) * 3 + sim + color)
                checks.append(
                    (
                        r.Index,
                        trusted.iloc[matches[best]].Id,
                        sim[best],
                        color[best],
                        ratio[best],
                        ok[best],
                    )
                )
    metrics = pd.DataFrame(
        checks,
        columns=[
            "index",
            "reference_id",
            "similarity",
            "color_overlap",
            "size_ratio",
            "reference_ok",
        ],
    ).set_index("index")
    rows = rows.join(metrics, validate="1:1")
    rows["hash64"] = rows.Id.map(hashes)
    rows["strict"] &= rows.reference_ok
    rows.loc[~rows.strict, "weight"] = 0.0
    return rows


def fingerprint(im):
    gray = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    return int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")


def select(rows):
    # Prioritize the strongest detection before suppressing adjacent views.
    ordered = rows.sort_values(
        ["strict", "confidence", "center_score", "Id"],
        ascending=[False, False, False, True],
    )
    boxes = defaultdict(list)
    hashes = defaultdict(list)
    keep = []
    for r in ordered.itertuples():
        box = np.array([getattr(r, k) for k in BOX])
        prev = boxes[r.bouquet_id]
        if prev and overlap(box[None, :], np.array(prev)).max() >= 0.45:
            continue
        if any((r.hash64 ^ h).bit_count() <= 4 for h in hashes[r.Target]):
            continue
        prev.append(box)
        hashes[r.Target].append(r.hash64)
        keep.append(r.Index)
    unique = ordered.loc[keep].copy()
    # Distribute slots across species and bouquets before taking extra views.
    unique["rank"] = unique.groupby(["Target", "bouquet_id", "strict"]).cumcount()
    unique = unique.sort_values(
        ["strict", "rank", "confidence", "Id"], ascending=[False, True, False, True]
    )
    classes = Counter()
    bouquets = Counter()
    tiers = []
    for r in unique.itertuples():
        if not r.strict:
            tiers.append("review")
        elif classes[r.Target] >= 180 or bouquets[r.bouquet_id] >= 6:
            tiers.append("reserve")
        else:
            tiers.append("selected")
            classes[r.Target] += 1
            bouquets[r.bouquet_id] += 1
    unique["tier"] = tiers
    return unique.drop(columns=["rank", "hash64"])


def load_scores(cache, folds, meta, names, legacy_keys):
    parts = []
    for f in range(3):
        for key in folds.index:
            legacy = folds[key] == f
            if legacy and key not in legacy_keys:
                continue
            path = cache / ("legacy" if legacy else f"scores_{f}") / (key + ".csv")
            if path.stat().st_size <= 2:
                continue
            t = pd.read_csv(path)
            t["source"] = "legacy" if legacy else "fresh"
            assert (
                (t.bouquet_id == key).all()
                and (t.fold == folds[key]).all()
                and (t.held_out == f).all()
            )
            assert np.allclose(t[P].sum(axis=1), 1) and np.array_equal(
                t[P].values.argmax(1), t.Target
            )
            annotated = set(str(meta.loc[key, "annotated_labels"]).split("|"))
            t["catalog_only"] = [names[c] not in annotated for c in t.Target]
            parts.append(t)
    return pd.concat(parts, ignore_index=True)


def main(root, cache, out, include_legacy):
    train, meta, names = metadata(root)
    folds = train.groupby("bouquet_id").fold.first()
    legacy_keys = (
        set(pd.read_csv(root / "all_mined.csv").bouquet_id) if include_legacy else set()
    )
    rows = load_scores(cache, folds, meta, names, legacy_keys)
    out.mkdir(parents=True, exist_ok=True)
    rows = check_references(root, train, meta, rows)
    fresh = rows[rows.source == "fresh"]
    sets = {f"exclude_{f}": select(fresh[fresh.held_out == f]) for f in range(3)}
    # Full-data labels may use either teacher set. Reject conflicting labels for the same box.
    consistent = rows.groupby("Id").Target.transform("nunique") == 1
    full = (
        rows[consistent]
        .sort_values(["strict", "confidence"], ascending=False)
        .drop_duplicates("Id")
    )
    sets["full"] = select(full)
    all_rows = pd.concat(sets.values()).drop_duplicates("Id")
    images = out / "images"
    images.mkdir(exist_ok=True)
    for key, part in all_rows.groupby("bouquet_id"):
        with Image.open(root / meta.loc[key, "image_path"]) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
        for r in part.itertuples():
            im.crop(tuple(getattr(r, k) for k in BOX)).save(
                images / (r.Id + ".jpg"), quality=95
            )
    stats = []
    for name, part in sets.items():
        part = part.copy()
        part["image_path"] = (
            (images.relative_to(root).as_posix() + "/") + part.Id + ".jpg"
        )
        part["label_id"] = [names[t] for t in part.Target]
        for tier in ("selected", "reserve", "review"):
            sub = part[part.tier == tier]
            sub.to_csv(out / f"{name}_{tier}.csv", index=False, float_format="%.8g")
            if name == "full" and tier == "selected":
                for item in sub.itertuples():
                    folder = out / "by_class" / item.label_id
                    folder.mkdir(parents=True, exist_ok=True)
                    dest = folder / (item.Id + ".jpg")
                    if not dest.exists():
                        dest.hardlink_to(root / item.image_path)
            print(name, tier, len(sub), sub.bouquet_id.nunique(), sub.Target.nunique())
            for i, label in enumerate(names):
                group = sub[sub.Target == i]
                stats.append(
                    {
                        "split": name,
                        "tier": tier,
                        "Target": i,
                        "label_id": label,
                        "crops": len(group),
                        "bouquets": group.bouquet_id.nunique(),
                    }
                )
    pd.DataFrame(stats).to_csv(out / "counts.csv", index=False)
    print("unique exported images", len(all_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--include-legacy", action="store_true")
    args = parser.parse_args()
    main(args.data, args.cache, args.out, args.include_legacy)
