"""Separate changes due to mild smoothing from adding another model to the ensemble."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from .run import DATA, ROOT, ba, checked, evaluate, read_data, saved


def normalize(p):
    p = p.clip(min=1e-8)
    return p / p.sum(1, keepdims=True)


def variants(p, regular, smooth):
    # All arrays below represent the same ordered queries. Both members share weights.
    def pool(z):
        return np.mean(z, axis=0)

    identity = pool(regular)
    soft = pool(smooth)
    return {
        "control": p,
        "soft_blend": 0.75 * p + 0.25 * soft,
        "soft_delta": normalize(p + 0.25 * (soft - identity)),
        "soft_ratio": normalize(p * ((soft + 1e-8) / (identity + 1e-8)) ** 0.25),
        "soft_disagreement": normalize(
            p
            + 0.25 * (soft - identity) * (identity.argmax(1) != soft.argmax(1))[:, None]
        ),
    }


def evaluate_group(name, va, test, scores, out):
    out = out / name
    out.mkdir(parents=True, exist_ok=False)
    valid = va.copy()
    for model, p in scores.items():
        np.testing.assert_allclose(p.sum(1), 1.0, atol=2e-6)
        if (
            p.shape != (len(va) + len(test), 30)
            or not np.isfinite(p).all()
            or p.min() < 0
        ):
            raise ValueError("Invalid probabilities")
        valid[model] = p[: len(va)].argmax(1)
    summary, paired = evaluate(valid, list(scores), out)
    print(
        name,
        summary.pivot(index="model", columns="subset", values="ba")
        .round(6)
        .to_string(),
        sep="\n",
        flush=True,
    )
    print(
        paired.query("subset=='all'")[["model", "fixed", "lost", "gain", "lo", "hi"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    np.savez(out / "predictions.npz", ids=np.r_[va.Id, test.Id].astype(str), **scores)
    for model, p in scores.items():
        score = ba(valid.Target.to_numpy(), valid[model].to_numpy())
        if score > ba(valid.Target.to_numpy(), valid.control.to_numpy()):
            pred = p[len(va) :].argmax(1)
            if np.array_equal(pred, scores["control"][len(va) :].argmax(1)):
                continue
            test.assign(Target=pred).to_csv(
                out / f"submission_local_{name}_{model}_BA{100 * score:.2f}.csv",
                index=False,
                mode="x",
            )


def run(fold, train, test, args):
    va = train[train.fold == fold].reset_index(drop=True)
    tr = train[train.fold != fold]
    ids = np.r_[va.Id, test.Id]
    regular = []
    smooth = []
    for arch in ["wide"] if fold else ["parallel", "se800"]:
        name = f"{arch}_f{fold}"
        folder = args.wide_vectors if fold else args.vectors
        with (
            np.load(folder / f"{name}.npz") as pack,
            np.load(ROOT / f"r2_tune/{name}/sharp.npz") as orig,
        ):
            np.testing.assert_array_equal(pack["ids"][len(tr) :], ids)
            np.testing.assert_array_equal(orig["ids"], ids)
            np.testing.assert_array_equal(np.sort(orig["train_ids"]), np.sort(tr.Id))
            np.testing.assert_array_equal(pack["parent"], orig["checkpoint"])
            prior = orig["log_counts"] * (0.25 if fold else 0.75)
            regular.append(softmax(orig["logits"][:, :2].mean(1) - prior, axis=1))
            smooth.append(softmax(pack["z"].mean(1) - prior, axis=1))
    with np.load(args.multi / f"fold{fold}/predictions.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], ids)
        p = pack["round5"]
        ridge = pack["ridge_only"]
    evaluate_group(
        f"R5_fixed_f{fold}", va, test, variants(p, regular, smooth), args.out
    )
    if fold == 0:
        q = saved("flower_round5/crossfit", va, test)
        evaluate_group(
            "R5_crossfit_f0", va, test, variants(q, regular, smooth), args.out
        )
    c = checked(ROOT / f"flower_local/fixed_f{fold}", va, test, "centre_blend")
    scores = {
        "control": c,
        "centre75_ridge25": 0.75 * c + 0.25 * ridge,
        "equal": (c + ridge) / 2,
        "product": normalize(c * ridge),
        "with_round5": (p + c + ridge) / 3,
    }
    evaluate_group(f"centre_f{fold}", va, test, scores, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--multi", type=Path, default=ROOT / "r2_duel_all")
    parser.add_argument("--vectors", type=Path, default=ROOT / "r2_duel_vectors")
    parser.add_argument(
        "--wide-vectors", type=Path, default=ROOT / "r2_duel_vectors_wide"
    )
    args = parser.parse_args()
    train, test = read_data(DATA)
    train = train.merge(
        pd.read_csv(DATA / "train_attributes.csv", usecols=["Id", "dataset_tag"]),
        validate="1:1",
        on="Id",
        how="left",
    )
    for fold in (0, 1, 2):
        run(fold, train, test, args)


if __name__ == "__main__":
    main()
