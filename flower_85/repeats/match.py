"""Learn a same-species verifier on non-overlapping pairs from training bouquets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from .extract import BOX, ROOT, sources

THRESHOLD = 0.90
MAX_SECOND = 0.30


def pairs(rows, fresh):
    real = rows[rows.Target >= 0].reset_index(names="i")
    other = (rows[rows.Target < 0] if fresh else rows[rows.Target >= 0]).reset_index(
        names="j"
    )
    links = real.merge(other, on=["fold", "bouquet_id"], suffixes=("_a", "_b"))
    if not fresh:
        links = links[links.i < links.j]
    boxes = rows[BOX].to_numpy()
    a, b = boxes[links.i], boxes[links.j]
    overlap = (
        (np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]))
        .clip(min=0)
        .prod(1)
    )
    if fresh:
        # Reject any window that could obtain a strong match by copying a known box.
        bad = links.loc[overlap > 0, "j"]
        links = links[~links.j.isin(bad)]
    else:
        links = links[overlap == 0]
    return links[["fold", "bouquet_id", "i", "j", "Target_a", "Target_b"]].reset_index(
        drop=True
    )


def features(rows, links, desc):
    i, j = links.i.to_numpy(), links.j.to_numpy()
    width = (rows.right - rows.left).to_numpy()
    height = (rows.bottom - rows.top).to_numpy()
    # All comparisons are symmetric. The species and bouquet identity are excluded.
    output = []
    for stats in (width * height, width / height):
        output.append(np.abs(np.log(stats[i] / stats[j]))[:, None])
    for key, bank in desc.items():
        a, b = bank[i], bank[j]
        if key == "stats":
            output.extend([abs(a - b), abs(a - b) / (abs(a) + abs(b) + 0.01)])
        else:
            output.extend(
                [
                    np.minimum(a, b).sum(1, keepdims=True),
                    np.sqrt(a * b).sum(1, keepdims=True),
                    (abs(a - b)).max(1, keepdims=True),
                ]
            )
    result = np.hstack(output)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite similarities")
    return result


def fit(x, y):
    return HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.055,
        max_leaf_nodes=7,
        min_samples_leaf=15,
        l2_regularization=2,
        early_stopping=False,
        random_state=202612,
    ).fit(x, y)


def retrieval(links, score):
    x = links.assign(score=score)
    # Either crop can act as a query for annotated pairs.
    if (x.Target_b >= 0).all():
        x = pd.concat(
            [
                x,
                x.rename(
                    columns={
                        "i": "j",
                        "j": "i",
                        "Target_a": "Target_b",
                        "Target_b": "Target_a",
                    }
                ),
            ]
        )
    ranks = x.sort_values(["score", "i"], ascending=[False, True]).drop_duplicates(
        ["j", "Target_a"]
    )
    ranks = ranks.assign(is_match=ranks.Target_a == ranks.Target_b)
    by_query = ranks.groupby("j", sort=False)
    top = by_query.head(1).set_index("j")
    top["has_match"] = by_query.is_match.max()
    top["choices"] = by_query.size()
    top["runner_up"] = (
        by_query.nth(1).set_index("j").score.reindex(top.index, fill_value=0)
    )
    top["accept"] = (top.score >= THRESHOLD) & (top.runner_up <= MAX_SECOND)
    return top


def evaluate(links, score, method, fold):
    same = links.Target_a == links.Target_b
    top = retrieval(links, score)
    hard = top[top.has_match & (top.choices >= 2)]
    allowed = top[top.accept]
    return {
        "method": method,
        "fold": fold,
        "pairs": len(links),
        "positive": same.sum(),
        "auc": roc_auc_score(same, score),
        "average_precision": average_precision_score(same, score),
        "with_distractors": len(hard),
        "top1_correct": hard.is_match.sum(),
        "top1": hard.is_match.mean(),
        "queries": len(top),
        "accepted": len(allowed),
        "accepted_correct": allowed.is_match.sum(),
        "precision": allowed.is_match.mean(),
        "recall": allowed.is_match.sum() / top.has_match.sum(),
    }


def run(folder, out):
    rows = pd.read_csv(folder / "sources.csv")
    original = sources()
    pd.testing.assert_frame_equal(
        rows.drop(columns="sha256"), original.drop(columns="sha256")
    )
    if not rows.sha256[rows.Target < 0].equals(original.sha256[rows.Target < 0]):
        raise ValueError("Different proposal images")
    with np.load(folder / "features.npz") as data:
        np.testing.assert_array_equal(rows.Id, data["ids"])
        desc = {k: data[k] for k in data.files if k != "ids"}
    verify = pairs(rows, False)
    x = features(rows, verify, desc)
    y = (verify.Target_a == verify.Target_b).to_numpy()
    scores = np.zeros(len(y))
    for k in (1, 2):
        test = verify.fold.eq(k).to_numpy()
        if set(verify.loc[test, "bouquet_id"]) & set(verify.loc[~test, "bouquet_id"]):
            raise ValueError("Leaked bouquet")
        scores[test] = fit(x[~test], y[~test]).predict_proba(x[test])[:, 1]
    center = desc["rgb1"]
    similarity = np.sqrt(center[verify.i] * center[verify.j]).sum(1)
    summary = []
    for name, p in [("color", similarity), ("boost", scores)]:
        for k in (1, 2, -1):
            keep = verify.fold.eq(k).to_numpy() if k >= 0 else np.ones(len(y), bool)
            summary.append(evaluate(verify[keep], p[keep], name, k))
    table = pd.DataFrame(summary)
    print(table.round(4).to_string(index=False), flush=True)
    out.mkdir(exist_ok=False, parents=True)
    table.to_csv(out / "inner.csv", index=False, mode="x", float_format="%.8f")
    retrieval(verify, scores).reset_index().to_csv(
        out / "held_out_pairs.csv", index=False, mode="x"
    )
    proposed = pairs(rows, True)
    extra = features(rows, proposed, desc)
    values = fit(x, y).predict_proba(extra)[:, 1]
    result = retrieval(proposed, values)
    result["Id"] = rows.Id.loc[result.index]
    result["template"] = rows.Id.to_numpy()[result.i]
    result = result.rename(columns={"Target_a": "suggestion"}).drop(
        columns=["i", "Target_b", "is_match", "has_match"]
    )
    result.to_csv(out / "proposal_scores.csv", index=False, mode="x")
    chosen = result[result.accept]
    print(
        "Non-overlapping windows",
        len(result),
        "shortlist",
        len(chosen),
        "bouquets",
        chosen.bouquet_id.nunique(),
        "species",
        chosen.suggestion.nunique(),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "f85_repeat_pixels")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.folder, args.out)


if __name__ == "__main__":
    main()
