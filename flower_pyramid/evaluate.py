"""Evaluate one bouquet holdout using only its crop labels and predictions."""

import numpy as np
import pandas as pd

LABELS = np.arange(30)
TAGS = ("standard", "new_bouquet")
META = ["fold", "Id", "Target", "dataset_tag", "bouquet_id"]
FILES = ("scores.csv", "per_class.csv", "paired.csv", "changed_ids.csv")
BOOTSTRAP_SEED = 202612
BOOTSTRAP_TRIALS = 5000


def _recall(correct, support):
    return np.divide(
        correct, support, out=np.full(correct.shape, np.nan), where=support > 0
    )


def _interval(group, n_groups, target, delta):
    """Paired percentile CI for BA(model) - BA(control), given fixed predictions.

    Sample whole bouquets with replacement. Average only over classes that
    occur in each draw, shared by both models. Group order is deterministic.
    """
    if n_groups < 2:
        return np.nan, np.nan
    support = np.zeros((n_groups, len(LABELS)), dtype=np.int64)
    diff = np.zeros_like(support)
    np.add.at(support, (group, target), 1)
    np.add.at(diff, (group, target), delta)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    probability = np.full(n_groups, 1 / n_groups)
    gains = np.empty(BOOTSTRAP_TRIALS)
    for offset in range(0, len(gains), 100):
        batch = gains[offset : offset + 100]
        weights = rng.multinomial(n_groups, probability, size=len(batch))
        batch[:] = np.nanmean(_recall(weights @ diff, weights @ support), axis=1)
    return np.quantile(gains, [0.025, 0.975])


def evaluate(frame, models, out):
    """Save four new CSVs in out, comparing each model to the first in models.

    BA and paired differences are fractions. Changed IDs appear once per
    comparison, with pred_a from the control and pred_b from the challenger.
    """
    for name in FILES:
        if (out / name).exists():
            raise FileExistsError(out / name)
    models = list(models)
    if not models or len(set(models)) != len(models) or set(models).intersection(META):
        raise ValueError("Expected distinct prediction column names")
    if frame[META].isna().any().any() or frame["Id"].duplicated().any():
        raise ValueError("Missing metadata or duplicate crop IDs")
    if frame["fold"].nunique() != 1 or not frame["dataset_tag"].isin(TAGS).all():
        raise ValueError("Expected one nonempty fold with known dataset tags")
    if not frame[["Target", *models]].isin(LABELS).all().all():
        raise ValueError("Targets and predictions must be class IDs in [0, 29]")

    control = models[0]
    fold = frame["fold"].iloc[0]
    scores, classes, pairs, changes = [], [], [], []
    for subset in ("all", *TAGS):
        part = frame if subset == "all" else frame.loc[frame["dataset_tag"] == subset]
        y = part["Target"].to_numpy(dtype=int)
        support = np.bincount(y, minlength=len(LABELS))
        groups, ids = pd.factorize(part["bouquet_id"], sort=True)
        for model in models:
            keys = {"fold": fold, "model": model, "control": control, "subset": subset}
            pred = part[model].to_numpy(dtype=int)
            hit = (pred == y).astype(int)
            correct = np.bincount(y[hit == 1], minlength=len(LABELS))
            recall = _recall(correct, support)
            ba = np.nanmean(recall) if len(y) else np.nan
            scores.append(
                {
                    **keys,
                    "n": len(y),
                    "correct": hit.sum(),
                    "errors": len(y) - hit.sum(),
                    "classes": np.count_nonzero(support),
                    "ba": ba,
                }
            )
            classes.append(
                pd.DataFrame(
                    {
                        **keys,
                        "Target": LABELS,
                        "support": support,
                        "correct": correct,
                        "recall": recall,
                    }
                )
            )
            if model == control:
                base_hit, base_ba = hit, ba
                continue
            delta = hit - base_hit
            lo, hi = _interval(groups, len(ids), y, delta)
            pairs.append(
                {
                    **keys,
                    "n": len(y),
                    "groups": len(ids),
                    "fixed": (delta == 1).sum(),
                    "lost": (delta == -1).sum(),
                    "gain": ba - base_ba,
                    "lo": lo,
                    "hi": hi,
                }
            )
            if subset == "all":
                mask = delta != 0
                changed = part.loc[mask, META].copy()
                changed["model"] = model
                changed["control"] = control
                changed["pred_a"] = part[control].to_numpy()[mask]
                changed["pred_b"] = pred[mask]
                changed["change"] = np.where(delta[mask] > 0, "fixed", "lost")
                changes.append(changed)

    summary = pd.DataFrame(scores)
    paired = pd.DataFrame(
        pairs,
        columns=[
            "fold",
            "model",
            "control",
            "subset",
            "n",
            "groups",
            "fixed",
            "lost",
            "gain",
            "lo",
            "hi",
        ],
    )
    changed_ids = (
        pd.concat(changes, ignore_index=True)
        if changes
        else pd.DataFrame(
            columns=[*META, "model", "control", "pred_a", "pred_b", "change"]
        )
    )
    tables = [summary, pd.concat(classes, ignore_index=True), paired, changed_ids]
    for table, name in zip(tables, FILES, strict=True):
        table.to_csv(out / name, index=False, mode="x")
    return summary, paired
