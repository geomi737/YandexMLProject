"""Verify whole-image search and shortlist new regions. No validation-fold inputs."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits

from ..audit.run import DATA
from .extract import BOX, ROOT, sources
from .match import MAX_SECOND, THRESHOLD, features, fit, pairs
from .search import best, intersection, iou


def load(pixels, search):
    rows = sources()
    tr = rows[rows.Target >= 0].copy()
    candidates = pd.read_csv(search / "boxes.csv")
    if (
        not candidates.Id.is_unique
        or not candidates.Id.eq(
            "repeat_" + candidates.template + "_" + candidates["rank"].astype(str)
        ).all()
    ):
        raise ValueError("Malformed dense search")
    original = tr.set_index("Id", verify_integrity=True).loc[candidates.template]
    for k in ("fold", "bouquet_id", "image_path"):
        np.testing.assert_array_equal(original[k], candidates[k])
    candidates["suggestion"] = original.Target.to_numpy()
    candidates["Target"] = -1
    with np.load(pixels / "features.npz") as a, np.load(search / "proposals.npz") as b:
        np.testing.assert_array_equal(a["ids"], rows.Id)
        np.testing.assert_array_equal(b["ids"], candidates.Id)
        desc = {
            k: np.concatenate([a[k][: len(tr)], b[k]]) for k in a.files if k != "ids"
        }
    return tr, candidates, desc


def score(tr, candidates, desc):
    exact = pairs(tr, False)
    queries = pd.concat([tr, candidates], ignore_index=True)
    ix = tr.reset_index(names="i")[["i", "Id", "fold", "bouquet_id", "Target"]]
    windows = queries[queries.Target < 0].reset_index(names="j")
    links = windows[["j", "fold", "bouquet_id", "template"]].merge(
        ix, on=["bouquet_id", "fold"]
    )
    x = features(tr, exact, desc)
    y = (exact.Target_a == exact.Target_b).to_numpy()
    links["score"] = np.nan
    for k in (1, 2):
        used = exact.fold.ne(k).to_numpy()
        held = links.loc[links.fold == k]
        if set(held.bouquet_id) & set(exact.loc[used, "bouquet_id"]):
            raise ValueError("Overlapping train/verify parents")
        verifier = fit(x[used], y[used])
        for i in range(0, len(held), 2048):
            chunk = held.iloc[i : i + 2048]
            links.loc[chunk.index, "score"] = verifier.predict_proba(
                features(queries, chunk, desc)
            )[:, 1]
    if not np.isfinite(links.score).all():
        raise ValueError("Missing or non-finite score")
    scored = windows.set_index("j")[candidates.columns].copy()
    scored["suggestion"] = scored.suggestion.astype(int)
    scored["score"] = (
        links[links.template == links.Id].set_index("j", verify_integrity=True).score
    )
    other = links.Target.to_numpy() != scored.suggestion.loc[links.j].to_numpy()
    scored["competitor"] = (
        links[other].groupby("j").score.max().reindex(scored.index, fill_value=0)
    )
    scored["passes"] = (scored.score >= THRESHOLD) & (scored.competitor <= MAX_SECOND)
    return scored.reset_index(drop=True)


def assess(tr, scored):
    findings = []
    for group, part in scored.groupby("bouquet_id"):
        known = tr[tr.bouquet_id == group]
        box = part[BOX].to_numpy()
        annotations = known[BOX].to_numpy()
        if (
            (intersection(box, annotations) > 0)
            & (part.template.to_numpy()[:, None] == known.Id.to_numpy())
        ).any():
            raise ValueError("Template included in proposed window")
        quality = iou(box, annotations)
        same = part.suggestion.to_numpy()[:, None] == known.Target.to_numpy()
        scored.loc[part.index, "iou_same"] = (quality * same).max(1)
        scored.loc[part.index, "iou_other"] = (quality * ~same).max(1)
        scored.loc[part.index, "separate"] = intersection(box, annotations).max(1) == 0
    linked = pairs(tr, False)
    positive = linked[linked.Target_a == linked.Target_b]
    # Each nonoverlapping annotated twin serves once as the hidden second crop.
    for ids in [positive.i, positive.j]:
        findings.extend(tr.loc[ids, "Id"].tolist())
    matched = scored[scored.template.isin(findings)]
    shortlist = matched[matched.passes]
    counts = []
    for name, q in [
        ("color_first", matched[matched["rank"] == 0]),
        (
            "boost_first",
            matched.sort_values("score", ascending=False).drop_duplicates("template"),
        ),
        ("all_windows", matched),
        ("threshold", shortlist),
    ]:
        found = q[q.iou_same >= 0.40].template.nunique()
        counts.append([name, len(findings), len(q), found, found / len(findings)])
    return pd.DataFrame(
        counts, columns=["method", "eligible", "windows", "recovered", "recall"]
    )


def save_crops(out, scored):
    destination = out / "new_images"
    destination.mkdir()
    selected = []
    seen = set()
    for _, part in scored[scored.passes & scored.separate.eq(True)].groupby(
        "bouquet_id"
    ):
        ids = best(part.score.to_numpy(), part[BOX].to_numpy(), 6)
        with Image.open(DATA / part.image_path.iloc[0]) as im:
            for idx in ids:
                row = part.iloc[idx].copy()
                bounds = tuple(int(row[k]) for k in BOX)
                if not (
                    0 <= bounds[0] < bounds[2] <= im.width
                    and 0 <= bounds[1] < bounds[3] <= im.height
                ):
                    raise ValueError("Invalid image coordinates")
                rgb = im.crop(bounds).convert("RGB")
                rgb.thumbnail((256, 256))
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=95)
                sha = hashlib.sha256(buf.getvalue()).hexdigest()
                if sha in seen:
                    continue
                seen.add(sha)
                with (destination / (row.Id + ".jpg")).open("xb") as f:
                    f.write(buf.getvalue())
                row["sha256"] = sha
                selected.append(row)
    df = pd.DataFrame(selected, columns=[*scored.columns, "sha256"]).drop(
        columns=["Target", "separate", "passes", "iou_same", "iou_other"]
    )
    df["suggestion"] = df.suggestion.astype(int)
    df.to_csv(out / "shortlist.csv", index=False, mode="x")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", type=Path, default=ROOT / "f85_repeat_pixels")
    parser.add_argument("--search", type=Path, default=ROOT / "f85_repeat_search")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    tr, windows, desc = load(args.pixels, args.search)
    results = score(tr, windows, desc)
    table = assess(tr, results)
    print(table.to_string(index=False), flush=True)
    table.to_csv(args.out / "recovery.csv", index=False, mode="x")
    results.to_csv(args.out / "scored.csv", index=False, mode="x")
    chosen = save_crops(args.out, results)
    print(
        "New windows",
        len(chosen),
        "bouquets",
        chosen.bouquet_id.nunique(),
        "species",
        chosen.suggestion.nunique(),
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
