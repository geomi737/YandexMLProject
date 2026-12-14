"""Train binary species checks on frozen features, then verify the two leading classes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from flower_pyramid.evaluate import evaluate

from ..blend import ba, read_data
from ..score import DATA, ROOT, saved


def checked(folder, va, te, key):
    val = pd.read_csv(folder / "validation.csv")
    test = pd.read_csv(folder / "submission_local.csv")
    if (
        not val.Id.equals(va.Id)
        or not val.Target.equals(va.Target)
        or not test.Id.equals(te.Id)
    ):
        raise ValueError(f"Bad IDs in {folder}")
    with np.load(folder / "predictions.npz") as p:
        return p[key]


def align(pack, ids):
    index = pd.Index(pack["ids"])
    pos = index.get_indexer(ids)
    if (
        not index.is_unique
        or len(ids) != len(index)
        or min(pos) < 0
        or not pd.Index(ids).is_unique
    ):
        raise ValueError("Incomplete feature table")
    return pos


def reference(fold, tr, va, te):
    if fold == 0:
        return saved("flower_round5/fixed", va, te)
    # Replay the exact fixed Round 5 recipe using the saved components.
    whole = checked(ROOT / f"flower_views3/fold{fold}", va, te, "control")
    folder = ROOT / f"flower_color/transfer_f{fold}"
    mid = checked(folder, va, te, "control")
    zoom = 2 * mid - whole
    color = 4 * checked(folder, va, te, "all_mix") - 3 * mid
    with np.load(ROOT / "flower_domain5/descriptors.npz") as meta:
        x = meta["values"][align(meta, np.r_[tr.Id, va.Id, te.Id])]
    n = len(tr)
    x = StandardScaler().fit(x[:n]).transform(x).clip(-4, 4)
    lr = LogisticRegression(C=0.08, max_iter=400).fit(x[:n], tr.dataset_tag)
    domain = lr.predict_proba(x[n:])[:, list(lr.classes_).index("standard")]
    delta = (expit(4 * (domain[:, None] - 0.5)) - 0.5) * (whole - zoom)

    def norm(a):
        a = a.clip(min=1e-8)
        return a / a.sum(1, keepdims=True)

    shift = norm(mid + delta) - mid
    blend = sum(
        w * norm(p.clip(min=1.0e-8) ** 1.4)
        for w, p in zip([0.375, 0.375, 0.25], [whole, zoom, color], strict=True)
    )
    return norm(blend + shift)


def feature_kernel(fold, tr, va, te, folder):
    """No query-to-query similarities. Only train determines centering/scaling."""
    archs = ("wide",) if fold else ("parallel", "se800")
    n = len(tr)
    ids = np.r_[tr.Id, va.Id, te.Id]
    evidence = []
    gram = np.zeros((len(ids), n), dtype=np.float32)
    for arch in archs:
        name = f"{arch}_f{fold}"
        with np.load(ROOT / f"flower_local/{name}.npz") as pack:
            pos = align(pack, ids)
            blocks = [pack[k][pos] for k in ("early", "middle", "late")]
        with (
            np.load(folder / f"{name}.npz") as tuned,
            np.load(ROOT / f"r2_tune/{name}/sharp.npz") as cache,
        ):
            pos = align(tuned, ids)
            blocks.append(0.5 * (tuned["raw"][pos] + tuned["soft"][pos]))
            np.testing.assert_array_equal(tuned["parent"], cache["checkpoint"])
            np.testing.assert_array_equal(cache["ids"], ids[n:])
            np.testing.assert_array_equal(np.sort(cache["train_ids"]), np.sort(ids[:n]))
            np.testing.assert_array_equal(tuned["ids"][n:], cache["ids"])
            z = np.concatenate((cache["logits"][:, :6], tuned["z"]), axis=1)
            evidence.append(
                softmax(
                    z.mean(1) - (0.25 if fold else 0.75) * cache["log_counts"], axis=1
                )
            )
        for weight, x in zip([0.10, 0.25, 0.35, 0.30], blocks, strict=True):
            x = normalize(x - x[:n].mean(0))
            gram += weight / len(archs) * (x @ x[:n].T)
    # Mix linear and radial similarities to keep both broad and local evidence.
    return 0.5 * gram + 0.5 * np.exp(2 * (gram - 1)), np.mean(evidence, axis=0)


def margins(tr, gram, first, second):
    """Fit once per requested unordered pair. Positive margins favor the runner-up."""
    y = tr.Target.to_numpy()
    # Downweight repeated observations of a species in a single bouquet.
    duplicates = tr.groupby(["Target", "bouquet_id"]).Id.transform("count").to_numpy()
    weight = duplicates ** (-0.5)
    keys = np.minimum(first, second) * 30 + np.maximum(first, second)
    out = np.full(len(first), np.nan)
    for key in np.unique(keys):
        a, b = divmod(key, 30)
        idx = np.flatnonzero((y == a) | (y == b))
        query = np.flatnonzero(keys == key)
        if len(np.unique(y[idx])) != 2:
            raise ValueError("Missing training class")
        w = weight[idx].copy()
        for cls in (a, b):
            use = y[idx] == cls
            w[use] *= 0.5 * len(idx) / w[use].sum()
        clf = SVC(C=4, kernel="precomputed")
        clf.fit(gram[np.ix_(idx, idx)], y[idx], sample_weight=w)
        score = clf.decision_function(gram[np.ix_(len(y) + query, idx)])
        out[query] = np.where(second[query] == b, score, -score)
    if not np.isfinite(out).all():
        raise ValueError("Invalid pairwise score")
    return out


def choices(base, expert, units):
    a, b = np.argsort(-base, axis=1, kind="stable")[:, :2].T
    i = np.arange(len(a))

    def odds(p):
        return np.log(p[i, a].clip(min=1e-8)) - np.log(p[i, b].clip(min=1e-8))

    gap = odds(base)
    opinion = odds(expert)
    merged = gap + 0.25 * opinion
    picks = {
        "round5": a,
        "pair_svm": np.where(units > gap, b, a),
        "soft_expert": np.where(merged < 0, b, a),
        "agreement": np.where((units > gap) & (opinion < 0), b, a),
        "joint": np.where(merged < units, b, a),
    }
    return picks, pd.DataFrame(
        {
            "first": a,
            "second": b,
            "base_log_odds": gap,
            "soft_log_odds": opinion,
            "svm_for_second": units,
        }
    )


def run(fold, train, test, folder, out):
    tr = train[train.fold != fold].reset_index(drop=True)
    va = train[train.fold == fold].reset_index(drop=True)
    if set(tr.bouquet_id) & set(va.bouquet_id):
        raise ValueError("Group leakage")
    base = reference(fold, tr, va, test)
    ref = pd.read_csv(ROOT / "flower_round5/transfer.csv").set_index("fold").loc[fold]
    np.testing.assert_allclose(
        ba(va.Target.to_numpy(), base[: len(va)].argmax(1)),
        ref.updated,
        atol=1e-10,
        rtol=0.0,
    )
    gram, expert = feature_kernel(fold, tr, va, test, folder)
    a, b = np.argsort(-base, axis=1, kind="stable")[:, :2].T
    units = margins(tr, gram, a, b)
    picks, review = choices(base, expert, units)
    review["Id"] = np.r_[va.Id, test.Id]
    review["split"] = np.where(np.arange(len(review)) < len(va), "validation", "test")
    for name, p in picks.items():
        va[name] = p[: len(va)]
        review[name] = p
    out.mkdir(parents=True, exist_ok=False)
    review.to_csv(out / "evidence.csv", index=False, mode="x")
    scores, pairs = evaluate(va, list(picks), out)
    print("fold", fold, flush=True)
    print(
        scores.pivot(index="model", columns="subset", values="ba").round(5).to_string(),
        flush=True,
    )
    print(
        pairs.query("subset=='all'")[["model", "fixed", "lost", "gain", "lo", "hi"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    if fold == 0:
        for name, p in picks.items():
            if name == "round5":
                continue
            score = ba(va.Target.to_numpy(), p[: len(va)])
            test.assign(Target=p[len(va) :]).to_csv(
                out / f"submission_local_R5_top2_{name}_f0_BA{100 * score:.2f}.csv",
                index=False,
                mode="x",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, default=ROOT / "r2_duel_vectors")
    parser.add_argument(
        "--folds", nargs="+", type=int, choices=(0, 1, 2), default=(0, 1, 2)
    )
    args = parser.parse_args()
    train, test = read_data(DATA)
    train = train.merge(
        pd.read_csv(DATA / "train_attributes.csv", usecols=["Id", "dataset_tag"]),
        validate="1:1",
        on="Id",
        how="left",
    )
    if train.dataset_tag.isna().any():
        raise ValueError("Incomplete metadata")
    with threadpool_limits(limits=3):
        for fold in args.folds:
            run(fold, train, test, args.vectors, args.out / f"fold{fold}")


if __name__ == "__main__":
    main()
