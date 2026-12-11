"""Compare aggregation and class-prior correction without fitting on validation data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

BASE = Path("baseline_experiments/team_800")
OUT = Path("baseline_experiments/sweep_v2")
D = Path("flower-atlas-train")


def frames(fold):
    df = pd.read_csv(D / "train.csv").merge(
        pd.read_csv(D / "train_attributes.csv"), on="Id", validate="1:1"
    )
    return (
        df[df.fold != fold],
        df[df.fold == fold].reset_index(drop=True),
        pd.read_csv(D / "kaggle_test/sample_submission.csv"),
    )


def aggregate(z, prior, pool, power):
    if pool == "prob":
        return softmax(z - power * prior, axis=2).mean(1)
    center = {"mean": np.mean, "median": np.median}[pool](z, axis=1)
    return softmax(center - power * prior, axis=1)


def team_logits(arch, kind, ids):
    paths = sorted((BASE / "evaluation").glob(f"{arch}_{kind}_*.npz"))
    if len(paths) != 3:
        raise ValueError(paths)
    parts = []
    for path in paths:
        with np.load(path) as a:
            assert np.array_equal(a["ids"], ids)
            parts.append(a["logits"])
    return np.concatenate(parts, axis=1)


def report(out, fold, scores, control="control"):
    _, v, t = frames(fold)
    out.mkdir(exist_ok=True, parents=True)
    actual = v.Target.to_numpy()
    rows = []
    for key, p in scores.items():
        assert (
            p.shape == (len(v) + len(t), 30)
            and np.isfinite(p).all()
            and np.allclose(p.sum(1), 1, atol=1e-5)
        )
        ok = pd.Series(actual == p[: len(v)].argmax(1))
        standard = v.dataset_tag.eq("standard")
        rows.append(
            {
                "recipe": key,
                "ba": ok.groupby(v.Target).mean().mean(),
                "standard": ok[standard].groupby(v.Target).mean().mean(),
                "accuracy": ok.mean(),
            }
        )
    table = pd.DataFrame(rows).sort_values("ba", ascending=False, kind="stable")
    table.to_csv(out / "scores.csv", index=False)
    print(table.head(8).to_string(index=False))
    winner = table.iloc[0].recipe
    pred = scores[winner]
    base = scores[control][: len(v)].argmax(1)
    v["prediction"] = pred[: len(v)].argmax(1)
    v["control"] = base
    v.to_csv(out / "validation.csv", index=False)
    t["Target"] = pred[len(v) :].argmax(1)
    assert t.Id.is_unique and len(t) == 676 and t.Target.between(0, 29).all()
    t[["Id", "Target"]].to_csv(out / "submission_local.csv", index=False)
    np.savez_compressed(
        out / "winner.npz",
        recipe=winner,
        validation=pred[: len(v)],
        test=pred[len(v) :],
    )
    np.savez_compressed(out / "predictions.npz", **scores)
    # Paired stratified bootstrap is descriptive after selecting on this same fold.
    delta = (v.prediction == actual).astype(int).to_numpy() - (base == actual).astype(
        int
    )
    rng = np.random.default_rng(42)
    samples = np.zeros(5000)
    for c in range(30):
        d = delta[actual == c]
        samples += rng.choice(d, (len(samples), len(d))).mean(1) / 30
    summary = {
        "recipe": winner,
        "candidates": len(scores),
        "fixed": int((delta > 0).sum()),
        "lost": int((delta < 0).sum()),
        "changed_test": int((t.Target != scores[control][len(v) :].argmax(1)).sum()),
        "delta_interval": np.quantile(samples, [0.025, 0.975]).tolist(),
    }
    print(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    names = pd.read_csv(D / "classes.csv").set_index("Target").label_id
    errors = (
        v[v.prediction != v.Target]
        .groupby(["Target", "prediction"])
        .size()
        .reset_index(name="count")
    )
    errors["actual_flower"] = errors.Target.map(names)
    errors["predicted_flower"] = errors.prediction.map(names)
    errors.sort_values("count", ascending=False).to_csv(out / "errors.csv", index=False)


def original():
    tr, v, t = frames(0)
    prior = np.log(np.bincount(tr.Target))
    ids = np.concatenate([v.Id, t.Id])
    w = np.load(BASE / "evaluation/winner.npz")
    scores = {"control": np.concatenate([w["validation"], w["test"]])}
    raw = {
        a: [team_logits(a, k, ids) for k in ("best", "last")]
        for a in ("parallel", "residual")
    }
    for pool in ("mean", "median", "prob"):
        for power in (0, 0.25, 0.5, 0.75):
            p, r = [
                np.mean([aggregate(z, prior, pool, power) for z in raw[a]], 0)
                for a in ("parallel", "residual")
            ]
            tag = f"{pool}_{power}"
            scores[tag] = p
            scores[tag + "_quarter_residual"] = 0.75 * p + 0.25 * r
            scores[tag + "_half_residual"] = (p + r) / 2
    assert np.allclose(scores["mean_0.25"], scores["control"], atol=2e-6)
    report(OUT / "aggregation", 0, scores)


if __name__ == "__main__":
    original()
