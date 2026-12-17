"""Balanced accuracy and paired comparisons for one flower holdout at a time."""

import numpy as np
import pandas as pd

LABELS = np.arange(30)
TAGS = ("standard", "new_bouquet")
BOOTSTRAP_SEED = 202612
BOOTSTRAP_TRIALS = 5000


def _subsets(frame, predictions):
    if not frame["dataset_tag"].isin(TAGS).all():
        raise ValueError("Missing or unexpected dataset_tag")
    for column in ("Target", *predictions):
        if not frame[column].isin(LABELS).all():
            raise ValueError(f"{column} must contain class IDs in [0, 29]")
    yield "all", frame
    for tag in TAGS:
        yield tag, frame.loc[frame["dataset_tag"] == tag]


def _recall(correct, support):
    return np.divide(
        correct, support, out=np.full(support.shape, np.nan), where=support > 0
    )


def summarize(frame, prediction_col, model):
    """Return BA in [0, 1] over observed targets and all 30 class rows per slice."""
    summary, classes = [], []
    for name, part in _subsets(frame, [prediction_col]):
        target = part["Target"].to_numpy(dtype=int)
        hit = target == part[prediction_col].to_numpy(dtype=int)
        support = np.bincount(target, minlength=len(LABELS))
        correct = np.bincount(target[hit], minlength=len(LABELS))
        recall = _recall(correct, support)
        summary.append(
            {
                "model": model,
                "subset": name,
                "n": len(part),
                "correct": hit.sum(),
                "errors": (~hit).sum(),
                "classes": np.count_nonzero(support),
                "ba": np.nanmean(recall) if len(part) else np.nan,
            }
        )
        classes.append(
            pd.DataFrame(
                {
                    "Target": LABELS,
                    "support": support,
                    "correct": correct,
                    "recall": recall,
                    "model": model,
                    "subset": name,
                }
            )
        )
    return pd.DataFrame(summary), pd.concat(classes, ignore_index=True)


def _interval(part):
    """Paired percentile CI for BA(B) - BA(A), conditional on trained models.

    Draw independent bouquets with replacement within this slice, keeping all
    their crops together. Each draw averages over the target classes present
    in that draw for both models. No CI is defined for fewer than two groups.
    """
    group, ids = pd.factorize(part["bouquet_id"], sort=True)
    if not len(ids):
        return np.nan, np.nan, np.nan
    target = part["Target"].to_numpy(dtype=int)
    support = np.zeros((len(ids), len(LABELS)), dtype=np.int64)
    delta = np.zeros_like(support)
    np.add.at(support, (group, target), 1)
    np.add.at(delta, (group, target), part["delta"].to_numpy())
    gain = np.nanmean(_recall(delta.sum(axis=0), support.sum(axis=0)))
    if len(ids) == 1:
        return gain, np.nan, np.nan

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    probability = np.full(len(ids), 1 / len(ids))
    samples = np.empty(BOOTSTRAP_TRIALS)
    for start in range(0, len(samples), 100):
        batch = samples[start : start + 100]
        weights = rng.multinomial(len(ids), probability, size=len(batch))
        batch[:] = np.nanmean(_recall(weights @ delta, weights @ support), axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return gain, lo, hi


def paired(frame):
    """Return per-slice gains in BA units and the IDs whose correctness flipped."""
    columns = ["fold", "Id", "bouquet_id", "dataset_tag", "Target", "pred_a", "pred_b"]
    data = frame[columns].copy()
    if data.isna().any().any() or data["Id"].duplicated().any():
        raise ValueError("Paired rows require unique IDs and complete values")
    if data["fold"].nunique() > 1:
        raise ValueError("Pass one holdout fold at a time")
    hit_a = data["pred_a"].eq(data["Target"])
    hit_b = data["pred_b"].eq(data["Target"])
    data["delta"] = hit_b.astype(int) - hit_a.astype(int)
    comparison = []
    for name, part in _subsets(data, ["pred_a", "pred_b"]):
        gain, lo, hi = _interval(part)
        comparison.append(
            {
                "subset": name,
                "n": len(part),
                "groups": part["bouquet_id"].nunique(),
                "fixed": part["delta"].eq(1).sum(),
                "lost": part["delta"].eq(-1).sum(),
                "gain": gain,
                "lo": lo,
                "hi": hi,
            }
        )
    changes = data.loc[data["delta"] != 0].copy()
    changes["change"] = changes.pop("delta").map({1: "fixed", -1: "lost"})
    return pd.DataFrame(comparison), changes


def overlap_diagnostics(frame, prediction_cols):
    """Describe standard crops after inference, using annotations for one whole fold.

    Coverage is the largest intersection divided by the focal box area. A
    neighbor hit can match any intersecting other class, even one whose box
    has less than maximum coverage. Boxes are not masks or proof of confusion.
    """
    if frame["fold"].isna().any() or frame["fold"].nunique() != 1:
        raise ValueError("Pass one complete fold at a time")
    data = frame.loc[frame["dataset_tag"] == "standard"].reset_index(drop=True)
    if data["Id"].duplicated().any() or data[["Id", "bouquet_id"]].isna().any().any():
        raise ValueError("Missing or duplicate crop ID, or missing bouquet")
    coords = data[["x_min", "y_min", "x_max", "y_max"]].to_numpy(dtype=float)
    if not np.isfinite(coords).all() or (coords[:, 2:] <= coords[:, :2]).any():
        raise ValueError("Expected finite boxes of positive area")
    if not data[["Target", *prediction_cols]].isin(LABELS).all().all():
        raise ValueError("Expected class IDs in [0, 29]")
    target = data["Target"].to_numpy(dtype=int)
    predictions = data[prediction_cols].to_numpy(dtype=int)
    coverage = np.zeros(len(data))
    hits = np.zeros_like(predictions, dtype=bool)
    for rows in data.groupby("bouquet_id", observed=True).indices.values():
        lo, hi = coords[rows, :2], coords[rows, 2:]
        extent = np.minimum(hi[:, None], hi) - np.maximum(lo[:, None], lo)
        areas = np.maximum(extent, 0).prod(axis=2)
        labels = target[rows]
        areas[labels[:, None] == labels] = 0
        coverage[rows] = areas.max(axis=1) / (hi - lo).prod(axis=1)
        matches = predictions[rows, :, None] == labels
        hits[rows] = (matches & (areas[:, None, :] > 0)).any(axis=2)

    details = data[["Id", "bouquet_id", "Target", "fold"]].copy()
    details["overlap"] = coverage
    bins = ["zero", "(0,0.15]", "(0.15,1]"]
    details["bin"] = np.select(
        [coverage == 0, coverage <= 0.15], bins[:2], default=bins[2]
    )
    details[prediction_cols] = predictions
    summary = []
    for i, model in enumerate(prediction_cols):
        for name in bins:
            mask = details["bin"].eq(name).to_numpy()
            y = target[mask]
            correct = predictions[mask, i] == y
            support = np.bincount(y, minlength=len(LABELS))
            recall = _recall(np.bincount(y[correct], minlength=len(LABELS)), support)
            summary.append(
                {
                    "model": model,
                    "bin": name,
                    "n": len(y),
                    "errors": (~correct).sum(),
                    "hits_neighbor": hits[mask, i].sum(),
                    "ba": np.nanmean(recall) if len(y) else np.nan,
                    "classes": np.count_nonzero(support),
                }
            )
    return details, pd.DataFrame(summary)
