"""Learn a symmetric tie-breaker using weak bouquet labels from training only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

ROOT = Path("baseline_experiments")
DATA = Path("flower-atlas-train")
SWEEP = ROOT / "sweep_v2"
TEACHERS = {"parallel": "fa6247d79d30dc44", "residual": "4483fc60a6c07c5d"}
CAP = 0.50


def sources():
    # No crop Targets or holdout bouquet compositions needed for the ranker.
    ids = pd.read_csv(DATA / "train.csv", usecols=["Id", "fold"])
    boxes = pd.read_csv(DATA / "train_crop_bouquets.csv", usecols=["Id", "bouquet_id"])
    catalog = pd.read_csv(DATA / "train_bouquet_composition.csv").set_index(
        "bouquet_id", verify_integrity=True
    )
    ids = ids.merge(boxes, on="Id", how="left", validate="1:1")
    ids["image_path"] = ids.bouquet_id.map(catalog.image_path)
    if (
        ids.isna().any().any()
        or set(ids.fold) != {0, 1, 2}
        or any(
            ids.groupby(k).fold.nunique().max() != 1
            for k in ("bouquet_id", "image_path")
        )
    ):
        raise ValueError("Invalid bouquet split")
    tr = ids[ids.fold != 0].drop_duplicates("bouquet_id").set_index("bouquet_id")
    if len(tr) != 892 or len(ids[ids.fold == 0]) != 1144:
        raise ValueError("Unexpected split")
    return tr, catalog.loc[tr.index]


def fresh():
    tr, catalog = sources()
    candidates = pd.read_csv(SWEEP / "candidates.csv")
    h = pd.read_csv(ROOT / "rethink_harvest/rebuilt_from_bouquets.csv")
    idx = np.flatnonzero(candidates.source == "fresh")
    pd.testing.assert_frame_equal(
        h[candidates.columns], candidates.iloc[idx].reset_index(drop=True)
    )
    if (
        not candidates.Id.is_unique
        or not h.fold.isin([1, 2]).all()
        or set(h.bouquet_id) != set(tr.index)
        or h.sha256.isna().any()
    ):
        raise ValueError("Invalid training windows")
    for key in ["fold", "image_path"]:
        np.testing.assert_array_equal(h[key], tr.loc[h.bouquet_id, key])
    pseudo = Path("best_current/latest_pseudo/new_samples.csv")
    ids = pd.read_csv(pseudo).Id
    parents = ids.str.extract(r"^sf_(bqt_[0-9a-f]+)_\d+_\d+$", expand=False)
    if not parents.isin(tr.index).all():
        raise ValueError("Teacher pseudo images outside training")
    for row in h.itertuples():
        path = SWEEP / "pseudo_images" / f"{row.Id}.jpg"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f"Different source JPEG: {row.Id}")
    h = h.drop_duplicates("sha256")
    idx = idx[h.index]
    h = h.reset_index(drop=True)
    if len(h) != 9866 or h.bouquet_id.nunique() != 892:
        raise ValueError("Unexpected number of distinct windows")
    cols = (
        pd.read_csv(DATA / "classes.csv").set_index("Target").loc[range(30), "label_id"]
    )
    allowed = catalog.loc[h.bouquet_id, cols].to_numpy()
    if not np.isin(allowed, [0, 1]).all() or not allowed.any(1).all():
        raise ValueError("Invalid composition matrix")
    z = []
    for name in TEACHERS:
        cfg = json.loads((ROOT / "team_800" / name / "results.json").read_text())[
            "config"
        ]
        if cfg["validation_fold"] != 0 or cfg["original_samples"] != 2287:
            raise ValueError("Wrong teacher split")
        for key, path in (
            ("train", DATA / "train.csv"),
            ("pseudo", pseudo),
            ("attributes", DATA / "train_attributes.csv"),
        ):
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != cfg[key + "_csv_sha256"]
            ):
                raise ValueError(f"Different teacher input: {path}")
        with np.load(SWEEP / f"teacher_{name}.npz") as pack:
            np.testing.assert_array_equal(pack["ids"], candidates.Id)
            p = pack["p"][idx]
        if p.shape != (len(h), 4, 30) or not np.isfinite(p).all() or p.min() <= 0:
            raise ValueError("Invalid teacher probabilities")
        np.testing.assert_allclose(p.sum(2), 1.0, atol=1e-6)
        # sweep_pseudo saved softmax(logits / 0.65). Only differences matter.
        z.append(0.65 * np.log(p))
    return h, allowed.astype(bool), np.stack(z, 1)


def shortlist(z):
    return np.argsort(-z.mean((1, 2)), axis=1, kind="stable")[:, :2]


def contrasts(z, pair):
    """Teacher and transformation responses. Each column negates on a swap."""
    if (
        z.shape != (len(pair), 2, 4, 30)
        or pair.shape != (len(z), 2)
        or not np.isfinite(z).all()
    ):
        raise ValueError("Expected two models by four views by thirty scores")
    if (pair[:, 0] == pair[:, 1]).any() or pair.min() < 0 or pair.max() >= 30:
        raise ValueError("Invalid candidate pair")
    z = z - z.mean(3, keepdims=True)
    p = softmax(z / 0.65, axis=3)
    model_entropy = -(p * np.log(p.clip(min=1e-8))).sum(3).mean(2)
    j = pair[:, None, None, :]
    logits = np.take_along_axis(z, j, axis=3)
    prob = np.take_along_axis(p, j, axis=3)
    gap = logits[:, :, :, 0] - logits[:, :, :, 1]
    average = gap.mean(2)
    plain = gap[:, :, :2].mean(2)
    zoom = gap[:, :, 2:].mean(2)
    spread = logits.std(2)
    flip = np.abs(logits[:, :, ::2] - logits[:, :, 1::2]).mean(2)
    votes = (z.argmax(3)[:, :, :, None] == j).mean(2)
    confidence = prob.mean(2)
    feats = [
        average.mean(1, keepdims=True),
        (average[:, 0] - average[:, 1])[:, None],
        zoom - plain,
        spread[:, :, 0] - spread[:, :, 1],
        flip[:, :, 0] - flip[:, :, 1],
        votes[:, :, 0] - votes[:, :, 1],
        confidence[:, :, 0] - confidence[:, :, 1],
        average * model_entropy,
        average * np.abs(average),
        average * np.abs(average[:, 0] - average[:, 1])[:, None],
    ]
    return np.column_stack(feats).astype(float)


def informative(h, allowed, z):
    pair = shortlist(z)
    support = np.take_along_axis(allowed, pair, 1)
    keep = support.sum(1) == 1
    df = h.loc[keep, ["Id", "bouquet_id", "image_path", "sha256", "fold"]].copy()
    df["left"], df["right"] = pair[keep].T
    df["species"] = np.where(support[keep, 0], df.left, df.right)
    teachers = z[keep].mean(2).argmax(2)
    df["disagree"] = teachers[:, 0] != teachers[:, 1]
    return df.reset_index(drop=True), contrasts(z[keep], pair[keep])


def weights(df):
    # Equal weight per species and per source bouquet within that species.
    groups = df.groupby("species").bouquet_id.transform("nunique")
    sizes = df.groupby(["species", "bouquet_id"]).Id.transform("size")
    w = 1.0 / (groups * sizes).to_numpy()
    return w / w.sum()


def fit(df, x, penalty):
    w = weights(df)
    scale = np.sqrt(w @ (x * x)).clip(min=1e-7)
    sign = np.where(df.left == df.species, 1, -1)
    design = sign[:, None] * x / scale

    def loss(beta):
        gap = design @ beta
        return (
            w @ np.logaddexp(0, -gap) + penalty * (beta @ beta) / 2,
            penalty * beta - design.T @ (w * expit(-gap)),
        )

    result = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x / scale


def select(df, x):
    if set(df.fold) != {1, 2} or any(
        df.groupby(k).fold.nunique().max() != 1
        for k in ("Id", "image_path", "bouquet_id", "sha256")
    ):
        raise ValueError("Invalid training-only split")
    trials = [(1, 0.0), *((x.shape[1], k) for k in (0.1, 0.01, 0.001, 0.0001))]
    results = []
    for d, penalty in trials:
        risk = np.empty(len(df))
        for f in (1, 2):
            test = df.fold.to_numpy() == f
            coef = fit(df[~test], x[~test, :d], penalty)
            risk[test] = x[test, :d] @ coef
        margin = risk * np.where(df.left == df.species, 1, -1)
        record = {"dimension": d, "penalty": penalty}
        for name, subset in [
            ("all", np.ones(len(df), bool)),
            ("disagreement", df.disagree.to_numpy()),
        ]:
            w = weights(df[subset])
            record[name + "_loss"] = w @ np.logaddexp(0, -margin[subset])
            record[name + "_accuracy"] = w @ (margin[subset] >= 0)
        results.append(record)
    table = pd.DataFrame(results)
    selected = table.all_loss.idxmin()
    table["selected"] = table.index == selected
    d, penalty = trials[selected]
    return table, {
        "coef": fit(df, x[:, :d], penalty).tolist(),
        "base": fit(df, x[:, :1], 0.0).item(),
        "cap": CAP,
        "teachers": TEACHERS,
        "views": [0, 1, 6, 7],
        "transfer": "matching_top_two_only",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    h, allowed, z = fresh()
    df, x = informative(h, allowed, z)
    table, rule = select(df, x)
    args.out.mkdir(parents=True, exist_ok=False)
    df.to_csv(args.out / "pairs.csv", index=False, mode="x")
    table.to_csv(args.out / "inner.csv", index=False, mode="x")
    rule.update(
        pairs=len(df),
        bouquets=df.bouquet_id.nunique(),
        disagreements=int(df.disagree.sum()),
    )
    (args.out / "rule.json").write_text(json.dumps(rule, indent=2) + "\n")
    print(table.to_string(index=False), rule)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
