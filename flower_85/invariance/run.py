"""Fit two training-only adjustments from frozen non-target logits and image quality."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

ROOT = Path("baseline_experiments")
DATA = Path("flower-atlas-train")
MODES = ("raw", "residual")
SHRINK = (0.25, 0.75, 1.0)
LIMIT = 0.20


def load():
    df = pd.read_csv(DATA / "train.csv")
    for stem in ("train_attributes", "train_crop_bouquets"):
        df = df.merge(
            pd.read_csv(DATA / f"{stem}.csv"), how="left", validate="1:1", on="Id"
        )
    df = df.merge(
        pd.read_csv(
            DATA / "train_bouquet_composition.csv", usecols=["bouquet_id", "image_path"]
        ),
        how="left",
        validate="m:1",
        on="bouquet_id",
    )
    if df.isna().any().any() or any(
        df.groupby(key).fold.nunique().max() != 1
        for key in ["bouquet_id", "image_path"]
    ):
        raise ValueError("Invalid source partition")
    tr, va = (df.loc[q].reset_index(drop=True) for q in (df.fold != 0, df.fold == 0))
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    ids = np.r_[tr.Id, va.Id, te.Id]
    if not pd.Index(ids).is_unique or (len(tr), len(va), len(te)) != (2287, 1144, 676):
        raise ValueError("Unexpected split")
    rows = []
    for arch in ("parallel", "se800"):
        with np.load(ROOT / f"flower_local/{arch}_f0.npz") as p:
            np.testing.assert_array_equal(p["ids"], ids)
            rows.append(p["logits"])
    z = np.stack(rows, axis=1).astype(float)
    with np.load(ROOT / "flower_domain5/descriptors.npz") as p:
        np.testing.assert_array_equal(p["ids"], ids)
        raw = p["values"]
    # log area, gradients, Laplacian statistics and luminance histograms from the two windows.
    quality = np.column_stack([raw[:, 0], raw[:, 3:23], raw[:, 45:51], raw[:, 73:79]])
    if raw.shape[1] != 79 or not np.isfinite(quality).all() or not np.isfinite(z).all():
        raise ValueError("Unexpected descriptors")
    return tr, va, te, z, quality


def fit_drift(z, x, y, query):
    """Estimate within-species variation only, never using a true species' own logit."""
    m, s = x.mean(0), x.std(0).clip(min=1e-8)
    x, query = (((a - m) / s).clip(-4, 4) for a in (x, query))
    labels = np.eye(30)[y]
    average = labels.T / labels.sum(0)[:, None]
    if not np.isfinite(average).all():
        raise ValueError("Missing classes")
    dx = x - (average @ x)[y]
    masked = z * (1 - labels[:, None, :])
    centered = masked - masked.sum(-1, keepdims=True) / 29
    drift = np.empty((len(query), z.shape[1], 30))
    for k in range(30):
        d = centered[:, :, k]
        residual = d - (average @ d)[y]
        use = y != k
        mat = dx[use]
        penalty = 0.10 * len(mat) * np.eye(mat.shape[1])
        beta = np.linalg.solve(mat.T @ mat + penalty, mat.T @ residual[use])
        drift[:, :, k] = (query - x.mean(0)) @ beta
    return drift


def masked_features(z, a, b):
    keep = (np.arange(30) != a) & (np.arange(30) != b)
    x = z[:, :, keep]
    x = x - x.mean(-1, keepdims=True)
    x /= x.std(-1, keepdims=True).clip(min=1e-5)
    return x.reshape(len(x), -1)


def pair_margins(z, y, query, first, second):
    """Positive value favors 'second'. Each unordered pair has its own two hidden columns."""
    codes = np.minimum(first, second) * 30 + np.maximum(first, second)
    scores = np.full((len(SHRINK), len(query)), np.nan)
    for code in np.unique(codes):
        a, b = divmod(int(code), 30)
        if a == b:
            raise ValueError("Identical candidates")
        u = np.flatnonzero(codes == code)
        left, right = (masked_features(z[y == k], a, b) for k in [a, b])
        eval_x = masked_features(query[u], a, b)
        mu, nu = left.mean(0), right.mean(0)
        l, r = left - mu, right - nu
        cov = (l.T @ l / len(l) + r.T @ r / len(r)) * 0.5
        eye = np.eye(len(mu)) * np.trace(cov) / len(mu)
        for i, k in enumerate(SHRINK):
            w = np.linalg.solve((1 - k) * cov + k * eye, nu - mu)
            scale = np.sqrt(max(w @ cov @ w, 1e-10))
            scores[i, u] = (
                ((eval_x - (mu + nu) / 2) @ w) / scale * np.where(first[u] == a, 1, -1)
            )
    if not np.isfinite(scores).all():
        raise ValueError("Invalid margin")
    return scores


def tune(tr, z, x):
    """On train-only pairs, predict the real species against its strongest false alternative."""
    y = tr.Target.to_numpy()
    if len(y) != len(z) or len(y) != len(x) or set(tr.fold) != {1, 2}:
        raise ValueError("Inner evaluation must stay inside the training set")
    margin = {mode: np.zeros((len(SHRINK), len(y))) for mode in MODES}
    for f in (1, 2):
        hold = tr.fold.to_numpy() == f
        fit = ~hold
        idx = np.r_[np.flatnonzero(fit), np.flatnonzero(hold)]
        drift = fit_drift(z[fit], x[fit], y[fit], x[idx])
        rivals = z[hold].mean(1)
        rivals[np.arange(len(rivals)), y[hold]] = -np.inf
        opponent = rivals.argmax(1)
        for mode in MODES:
            adjusted = z[idx] - drift if mode == "residual" else z[idx]
            margin[mode][:, hold] = pair_margins(
                adjusted[: fit.sum()], y[fit], adjusted[fit.sum() :], opponent, y[hold]
            )
    w = 1 / np.bincount(y)[y]
    results = []
    for mode in MODES:
        for k, r in zip(SHRINK, margin[mode], strict=True):
            results.append(
                [
                    mode,
                    k,
                    np.average(r > 0, weights=w),
                    np.average(np.logaddexp(0, -r), weights=w),
                ]
            )
    table = pd.DataFrame(
        results, columns=["mode", "shrink", "paired_ba", "binary_loss"]
    )
    return table, table.sort_values("binary_loss").iloc[0]


def adjust(p, first, second, delta):
    z = np.log(p.clip(min=1e-12))
    rows = np.arange(len(p))
    effect = np.clip(delta, -LIMIT, LIMIT) * 0.5
    z[rows, first] -= effect
    z[rows, second] += effect
    return softmax(z, axis=1)


def predict(tr, z, x, base, chosen):
    n = len(tr)
    y = tr.Target.to_numpy()
    first, second = np.argsort(-base, axis=1, kind="stable")[:, :2].T
    drift = fit_drift(z[:n], x[:n], y, x)
    result = {"control": base}
    for mode in MODES:
        adjusted = z - drift if mode == "residual" else z
        margins = pair_margins(adjusted[:n], y, adjusted[n:], first, second)
        selected = margins[SHRINK.index(chosen.shrink)]
        result[mode] = adjust(base, first, second, LIMIT * np.tanh(selected))
    nuisance = drift[n:].mean(1)
    rows = np.arange(len(base))
    result["remove_drift"] = adjust(
        base, first, second, 0.5 * (nuisance[rows, first] - nuisance[rows, second])
    )
    return result


def anchors(va, te):
    folder = ROOT / "flower_round5/fixed"
    v = pd.read_csv(folder / "validation.csv")
    t = pd.read_csv(folder / "submission_local.csv")
    np.testing.assert_array_equal(v[["Id", "Target"]], va[["Id", "Target"]])
    np.testing.assert_array_equal(t.Id, te.Id)
    with np.load(folder / "winner.npz") as p:
        baseline = np.r_[p["validation"], p["test"]]
    np.testing.assert_array_equal(baseline.argmax(1), np.r_[v.prediction, t.Target])
    with np.load(ROOT / "rethink_ssl_paired/Round5_fixed_f0/predictions.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, te.Id])
        np.testing.assert_allclose(pack["control"], baseline, rtol=0, atol=1e-8)
        blend = pack["Patch80_3models_24views_w010"]
    ref = pd.read_csv(
        "flower_rethink/pretrain/results/submission_Round5fixed90_Patch80_10_flat12288_bags6144_deep6144_24views_F0_BA83.13.csv"
    )
    np.testing.assert_array_equal(ref.Id, te.Id)
    np.testing.assert_array_equal(ref.Target, blend[len(va) :].argmax(1))
    return {"round5": baseline, "plus_patch": blend}


def summarize(v, name, predictions, primary, out):
    from flower_85.evaluate import paired_reports

    labels = v.copy()
    for k, p in predictions.items():
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
        labels[k] = p[: len(v)].argmax(1)
    folder = out / name
    folder.mkdir()
    scores, paired = paired_reports(labels, list(predictions), folder)
    merged = scores.merge(paired, how="left", validate="1:1")
    merged["anchor"] = name
    merged["train_choice"] = merged.model.eq(primary)
    print(
        merged[merged.subset == "all"][
            ["anchor", "model", "ba", "fixed", "lost", "gain", "lo", "hi"]
        ].to_string(index=False),
        flush=True,
    )
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    tr, v, te, z, x = load()
    table, chosen = tune(tr, z[: len(tr)], x[: len(tr)])
    table.to_csv(args.out / "inner.csv", index=False, mode="x")
    print(table.to_string(index=False), flush=True)
    print("Selected", chosen["mode"], chosen.shrink, flush=True)
    scores = []
    for name, p in anchors(v, te).items():
        models = predict(tr, z, x, p, chosen)
        score = summarize(v, name, models, chosen["mode"], args.out)
        scores.append(score)
        np.savez_compressed(
            args.out / name / "predictions.npz",
            ids=np.r_[v.Id, te.Id].astype(str),
            **models,
        )
        for mode in [chosen["mode"], "remove_drift"]:
            measured = score[(score.model == mode) & (score.subset == "all")]
            if measured.gain.item() > 0:
                te.assign(Target=models[mode][len(v) :].argmax(1)).to_csv(
                    args.out / f"submission_{name}_f0_nontarget_{mode}_cap020.csv",
                    index=False,
                    mode="x",
                )
    pd.concat(scores, ignore_index=True).to_csv(
        args.out / "comparison.csv", index=False, mode="x", float_format="%.8f"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
