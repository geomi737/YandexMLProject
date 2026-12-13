"""Class-conditional calibration using crop geometry and predicted image attributes."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .flower_compare import interval, validate_groups
from .flower_pool import views
from .flower_repeat import SEEDS
from .flower_stacking import predictions
from .flower_sweep import ba
from .sweep_report import D, frames, report

ROOT = Path("baseline_experiments")
WORK = ROOT / "flower_domain5"


def gradient(x):
    horizontal = np.abs(np.diff(x, axis=1))
    vertical = np.abs(np.diff(x, axis=0))
    return np.array(
        [horizontal.mean(), vertical.mean(), horizontal.std(), vertical.std()]
    )


def describe(path):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        w, h = rgb.size
        gray = np.asarray(rgb.convert("L"), dtype=float) / 255
        compact = rgb.resize((64, 64), Image.Resampling.BILINEAR)
        colors = np.asarray(compact.convert("HSV"), dtype=float) / 255
        luminance = np.asarray(compact.convert("L"), dtype=float) / 255

    # Distinguish small crops enlarged before compression from detailed large crops.
    full = gradient(gray)
    normalized = gradient(luminance)
    high = np.abs(
        gray[1:-1, 1:-1]
        - (gray[2:, 1:-1] + gray[:-2, 1:-1] + gray[1:-1, 2:] + gray[1:-1, :-2]) / 4
    )
    shape = np.array([np.log(w * h), np.log(w / h), abs(np.log(w / h))])
    detail = [
        full,
        normalized,
        full / (normalized + 1e-4),
        gradient(luminance[16:48, 16:48]),
        np.array([gray.std(), high.mean(), high.std(), (high < 0.005).mean()]),
    ]
    for x in (colors, colors[16:48, 16:48]):
        for i, bins in enumerate((16, 6, 6)):
            hist = np.histogram(x[:, :, i], bins=bins, range=(0, 1))[0]
            detail.append(np.sqrt(hist / hist.sum()))
    return np.concatenate([shape, *detail])


def features(tr, v, t):
    WORK.mkdir(exist_ok=True, parents=True)
    cache = WORK / "descriptors.npz"
    ids = np.concatenate([tr.Id, v.Id, t.Id]).astype(str)
    if cache.exists():
        with np.load(cache) as data:
            # Different held-out folds use the same descriptors in different orders.
            index = pd.Index(data["ids"])
            if not index.is_unique or len(index) != len(ids):
                raise ValueError("Descriptor identifiers differ")
            positions = index.get_indexer(ids)
            if (positions < 0).any():
                raise ValueError("Missing descriptor")
            return data["values"][positions]
    values = np.stack(
        [
            describe(D / folder / f"{name}.jpg")
            for frame, folder in [(tr, "train"), (v, "train"), (t, "kaggle_test")]
            for name in frame.Id
        ]
    )
    temp = cache.with_suffix(".tmp.npz")
    np.savez(temp, ids=ids, values=values)
    temp.replace(cache)
    return values


def conditional_attributes(tr, x):
    """Infer attributes only from pixels. Class-conditional frequencies use the training split."""
    n = len(tr)
    target = np.eye(30)[tr.Target]
    priors = {}
    probs = []
    known = {}
    for label in ["object_type", "dataset_tag", "difficulty", "arrangement_type"]:
        model = LogisticRegression(C=0.08, max_iter=400).fit(x[:n], tr[label])
        prob = model.predict_proba(x[n:])
        obs = pd.get_dummies(tr[label])[model.classes_].values.astype(float)
        # Shrink conditional attribute frequencies towards the population frequencies.
        freq = obs.mean(0)
        conditional = (target.T @ obs + 10 * freq) / (target.sum(0)[:, None] + 10)
        priors[label] = np.log((prob / freq) @ conditional.T)
        probs.append(prob)
        if label == "dataset_tag":
            known["standard"] = prob[:, list(model.classes_).index("standard")]
    return priors, np.concatenate(probs, axis=1), known


def metadata(tr, v, t):
    raw = features(tr, v, t)
    n = len(tr)
    x = StandardScaler().fit(raw[:n]).transform(raw).clip(-4, 4)
    shape = x[:, :3]
    quadratic = np.column_stack([shape, shape[:, 0] ** 2, shape[:, 0] * shape[:, 2]])
    priors, inferred, known = conditional_attributes(tr, x)
    geometry = LogisticRegression(C=0.1, max_iter=400).fit(quadratic[:n], tr.Target)
    geometry_odds = geometry.predict_log_proba(quadratic[n:]) - np.log(
        np.bincount(tr.Target) / n
    )
    priors["geometry"] = geometry_odds
    priors["combined"] = geometry_odds + priors["object_type"] + priors["difficulty"]
    return priors, quadratic[n:], inferred, known


def adjust(anchor, delta, w):
    return softmax(np.log(anchor.clip(min=1e-8)) + w * delta, axis=1)


def prior_scores(anchor, priors):
    result = {"control": anchor}
    for key, delta in priors.items():
        for w in (0.25, 0.5):
            result[f"{key}_{w}"] = adjust(anchor, delta, w)
    return result


def estimate(z, features, fit, query, y):
    """Regularized residual logit model with fixed visual logits as an offset."""
    labels = y[fit]
    # Convert balanced scores to the class prior observed in the fitting bouquets.
    offset = 1.65 * z[fit] + np.log(np.bincount(labels, minlength=30).clip(min=1))
    inputs = features[fit]
    truth = np.eye(30)[labels]

    def objective(flat):
        coeff = flat.reshape(-1, 30)
        logits = offset + inputs @ coeff
        prob = softmax(logits, axis=1)
        loss = -np.log(prob[np.arange(len(fit)), labels].clip(min=1e-16)).sum()
        gradient = inputs.T @ (prob - truth)
        penalty = 50
        return loss + penalty * (flat @ flat) / 2, gradient.ravel() + penalty * flat

    res = minimize(
        objective, np.zeros(30 * inputs.shape[1]), method="L-BFGS-B", jac=True
    )
    if not res.success:
        raise RuntimeError(res.message)
    return features[query] @ res.x.reshape(-1, 30)


def grouped_correction(v, anchor, groups, geometry, attributes):
    m = len(v)
    y = v.Target.to_numpy()
    z = np.log(anchor.clip(min=1e-8))
    # Strength of network evidence is a proxy for crop difficulty.
    top = np.sort(z, axis=1)[:, -2:]
    margin = top[:, 1] - top[:, 0]
    difficulty = np.exp(-margin)
    side = {
        "shape": geometry,
        "inferred": np.column_stack([geometry, attributes, difficulty]),
    }
    parts = v[["Id"]].assign(source=groups)
    effects = {k: np.zeros_like(z) for k in side}

    def evaluate(fit, q, scale):
        for key, data in side.items():
            features = StandardScaler().fit(data[fit]).transform(data).clip(-3, 3)
            features = np.column_stack([np.ones(len(features)), features])
            effects[key][q] += scale * estimate(z, features, fit, q, y)

    for seed in SEEDS:
        split = np.full(m, -1)
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for i, (fit, q) in enumerate(cv.split(v, y, groups)):
            assert set(groups[fit]).isdisjoint(groups[q]) and (split[q] == -1).all()
            split[q] = i
            evaluate(fit, q, 1 / len(SEEDS))
        assert (split >= 0).all()
        parts[str(seed)] = split
    evaluate(np.arange(m), np.arange(m, len(anchor)), 1)
    validate_groups(v, parts, parts.columns[2:])
    parts.to_csv(WORK / "partitions.csv", index=False)
    return effects


def view_differences(tr, v, t):
    """Compare global and local predictions and different crop geometries."""
    z = views(0, np.concatenate([v.Id, t.Id]))[:, :, :, [0, 1, 6, 7]]
    z = z - z.mean(-1, keepdims=True)
    prior = np.log(np.bincount(tr.Target))

    def classify(block, power=0.75):
        logits = np.median(block.reshape(len(z), 2, -1, 30), axis=2)
        return softmax(logits - power * prior, axis=2).mean(1)

    with predictions(ROOT / "sweep_v2" / "final", v, t) as p:
        global_scores = p["half_se800_prior_only"]
    local_scores = classify(z)
    pairs = {
        "texture": (global_scores, local_scores),
        "zoom": (classify(z[:, :, :, :2]), classify(z[:, :, :, 2:])),
        "prior": (local_scores, classify(z, 0.25)),
        "scale": (classify(z[:, :, 2]), classify(z[:, :, 0])),
    }
    return {name: positive - negative for name, (positive, negative) in pairs.items()}


def source_gate(standard):
    return expit(4 * (standard[:, None] - 0.5)) - 0.5


def sensitivity(v, t, previous, shift):
    """Vary the calibration split while keeping the other round-four components fixed."""
    folder = ROOT / "flower_repeat" / "extended_0"
    parts = pd.read_csv(folder / "partitions.csv")
    validate_groups(v, parts, parts.columns[2:])
    assert np.array_equal(parts.Id, v.Id)
    with np.load(folder / "repeats.npz") as p:
        repeats = (p["matrix"] + p["visual"]) / 2
    with predictions(folder, v, t) as p:
        np.testing.assert_allclose(repeats.mean(0), p["average"][: len(v)], atol=1e-6)
    rows = []
    for seed, delta in zip(parts.columns[2:], repeats - repeats.mean(0), strict=True):
        # The calibration ensemble contributes 51% of the previous blend.
        prior = previous[: len(v)] + 0.51 * delta
        old = ba(v.Target, prior.argmax(1))
        new = ba(v.Target, (prior + shift[: len(v)]).argmax(1))
        rows.append({"seed": seed, "old": old, "new": new, "gain": new - old})
    pd.DataFrame(rows).to_csv(WORK / "sensitivity.csv", index=False)


def run():
    tr, v, t = frames(0)
    parents = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    groups = parents.loc[v.Id].to_numpy()
    assert set(groups).isdisjoint(parents.loc[tr.Id])
    with predictions(ROOT / "flower_local" / "pool_f0", v, t) as p:
        fixed = p["zoom_median_0.75"]
    with predictions(ROOT / "flower_local" / "blend", v, t) as p:
        previous = p["refit_0.15"]
    priors, geometry, attributes, known = metadata(tr, v, t)
    hold = prior_scores(fixed, priors)
    extra = prior_scores(previous, priors)
    gate = source_gate(known["standard"])
    shifts = {name: gate * diff for name, diff in view_differences(tr, v, t).items()}
    sensitivity(v, t, previous, shifts["texture"])
    for key, shift in shifts.items():
        for scores in [hold, extra]:
            for strength in [0.5, 1.0]:
                corrected = (scores["control"] + strength * shift).clip(min=1e-8)
                scores[f"source_{key}_{strength}"] = corrected / corrected.sum(
                    1, keepdims=True
                )
    residual = grouped_correction(v, fixed, groups, geometry, attributes)
    for name, delta in residual.items():
        for weight in (0.5, 1.0):
            extra[f"{name}_grouped_{weight}"] = adjust(previous, delta, weight)
    for protocol, scores in [("fixed", hold), ("crossfit", extra)]:
        out = WORK / protocol
        report(out, 0, scores)
        top = pd.read_csv(out / "scores.csv").recipe.iloc[0]
        paired = interval(v, scores[top], scores["control"])
        pd.DataFrame([dict(recipe=top, **paired)]).to_csv(
            out / "paired.csv", index=False
        )
        print(protocol, top, paired, flush=True)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=2):
        run()
