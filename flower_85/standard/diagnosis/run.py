"""Descriptive audit of the archived control. No fitting or model selection."""

import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path("flower-atlas-train")
VALIDATION = Path(
    "baseline_experiments/rethink_ssl_paired/Round5_fixed_f0/validation.csv"
)
CONTROL = "Patch80_3models_24views_w010"
SIGNATURE = "4194a25f1fca07fa0902d2de31fedc90d08d41ee027c99b81c19057025c4ac7e"


def read(path, key="Id", fields=None):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row[key] in rows:
                raise ValueError(f"{path}: duplicate {row[key]}")
            rows[row[key]] = {k: row[k] for k in fields} if fields else row
    return rows


def load():
    train = read(DATA / "train.csv")
    tags = read(DATA / "train_attributes.csv")
    boxes = read(DATA / "train_crop_bouquets.csv")
    photos = read(
        DATA / "train_bouquet_composition.csv",
        "bouquet_id",
        ["width", "height", "image_path"],
    )
    val = read(VALIDATION, fields=["Target", "dataset_tag", "bouquet_id", CONTROL])
    ids = [k for k in train if train[k]["fold"] == "0"]
    signature = "".join(f"{k},{r[CONTROL]}\n" for k, r in val.items())
    if (
        ids != list(val)
        or len(ids) != 1144
        or hashlib.sha256(signature.encode()).hexdigest() != SIGNATURE
    ):
        raise ValueError("Unexpected fold or reference predictions")
    other = {boxes[k]["bouquet_id"] for k in train if k not in val}
    held = {boxes[k]["bouquet_id"] for k in val}
    if (
        len(held) != 439
        or held & other
        or {photos[b]["image_path"] for b in held}
        & {photos[b]["image_path"] for b in other}
    ):
        raise ValueError("Unexpected or shared source bouquets")
    by_bouquet = defaultdict(list)
    for key, row in val.items():
        b = boxes[key]["bouquet_id"]
        if (row["bouquet_id"], row["Target"], row["dataset_tag"]) != (
            b,
            train[key]["Target"],
            tags[key]["dataset_tag"],
        ):
            raise ValueError(f"Mismatch for {key}")
        x, y, u, v = (int(boxes[key][c]) for c in ("x_min", "y_min", "x_max", "y_max"))
        w, h = int(photos[b]["width"]), int(photos[b]["height"])
        if not (0 <= x < u <= w and 0 <= y < v <= h):
            raise ValueError(f"Invalid frame for {key}")
        by_bouquet[b].append((key, int(row["Target"]), (x, y, u, v)))
    rows = []
    for b, group in by_bouquet.items():
        for key, label, (x, y, u, v) in group:
            if tags[key]["dataset_tag"] != "standard":
                continue
            pred = int(val[key][CONTROL])
            touching = {
                cls
                for k, cls, (a, c, d, e) in group
                if k != key and min(u, d) > max(x, a) and min(v, e) > max(y, c)
            }
            short = min(u - x, v - y)
            area = (
                (u - x) * (v - y) / (int(photos[b]["width"]) * int(photos[b]["height"]))
            )
            size = (
                "under56" if short < 56 else ("56to111" if short < 112 else "112plus")
            )
            overlap = (
                "different"
                if touching - {label}
                else ("same_only" if touching else "none")
            )
            rows.append(
                {
                    "Target": label,
                    "bouquet": b,
                    "miss": pred != label,
                    "pred_at_overlap": pred in touching,
                    "pred_in_bouquet": any(cls == pred for _, cls, _ in group),
                    "difficulty": tags[key]["difficulty"],
                    "object_type": tags[key]["object_type"],
                    "short_px": size,
                    "overlap": overlap,
                    "area_pct": "under1"
                    if area < 0.01
                    else ("1to4" if area < 0.04 else "4plus"),
                    "difficulty_size": tags[key]["difficulty"] + "_" + size,
                }
            )
    if len(rows) != 477 or len({r["bouquet"] for r in rows}) != 111:
        raise ValueError("Wrong standard subset")
    fold = Counter(int(r["Target"]) for r in val.values())
    wrong = Counter(int(r["Target"]) for r in val.values() if r[CONTROL] != r["Target"])
    return rows, fold, wrong


def describe(group, standard, fold):
    support = Counter(r["Target"] for r in group)
    errors = [r for r in group if r["miss"]]
    lost = Counter(r["Target"] for r in errors)

    def deficit(total):
        return 100 * math.fsum(lost[k] / n for k, n in total.items()) / len(total)

    return {
        "support": len(group),
        "classes": len(support),
        "bouquets": len({r["bouquet"] for r in group}),
        "correct": len(group) - len(errors),
        "errors": len(errors),
        "error_bouquets": len({r["bouquet"] for r in errors}),
        "error_pct": 100 * len(errors) / len(group),
        "recall_macro_pct": 100 - deficit(support),
        "loss_standard_pp": deficit(standard),
        "loss_fold0_pp": deficit(fold),
        "errors_predicting_neighbor": sum(r["pred_at_overlap"] for r in errors),
        "errors_predicting_same_bouquet_species": sum(
            r["pred_in_bouquet"] for r in errors
        ),
    }


def save(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        for row in records:
            out.writerow(
                {k: f"{v:.8f}" if isinstance(v, float) else v for k, v in row.items()}
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, fold, wrong = load()
    standard = Counter(r["Target"] for r in rows)
    if set(standard) != set(range(30)) or set(fold) != set(standard):
        raise ValueError("Missing classes")
    names = read(DATA / "classes.csv", "Target")
    total = describe(rows, standard, fold)
    deficit = 100 * math.fsum(wrong[c] / fold[c] for c in fold) / len(fold)
    print("Fold 0 BA (%)", 100 - deficit)
    print("Standard share of BA loss (%)", 100 * total["loss_fold0_pp"] / deficit)
    species = []
    slices = [{"axis": "all", "value": "standard", **total}]
    for axis in [
        "Target",
        "difficulty",
        "object_type",
        "short_px",
        "area_pct",
        "overlap",
        "difficulty_size",
    ]:
        groups = defaultdict(list)
        for row in rows:
            groups[row[axis]].append(row)
        parts = []
        for value, group in sorted(groups.items()):
            info = describe(group, standard, fold)
            parts.append(info)
            if axis == "Target":
                species.append(
                    {
                        "Target": value,
                        "label_ru": names[str(value)]["label_ru"],
                        "fold0_support": fold[value],
                        **info,
                    }
                )
            else:
                slices.append({"axis": axis, "value": value, **info})
        for key in ["support", "errors", "loss_standard_pp", "loss_fold0_pp"]:
            if not math.isclose(math.fsum(r[key] for r in parts), total[key]):
                raise ValueError(f"{axis} does not partition {key}")
    args.out.mkdir(exist_ok=False, parents=True)
    save(args.out / "species.csv", species)
    save(args.out / "slices.csv", slices)
    print(total)


if __name__ == "__main__":
    main()
