"""Paired sharpness checks, local holdout blends and optional three-fold OOF export."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from flower_pyramid.data import split
from flower_pyramid.evaluate import _interval, evaluate

from .blend import ba

ROOT = Path("baseline_experiments")
DATA = Path("flower-atlas-train")


def low_detail(tr, va, te):
    """Bottom quartile by Laplacian / gradient ratio, split point from train only."""
    with np.load(ROOT / "flower_domain5/descriptors.npz") as data:
        # Column layout is defined in sampling_factory.flower_domain5.describe.
        index = pd.Index(data["ids"])
        pos = index.get_indexer(np.r_[tr.Id, va.Id, te.Id])
        if (pos < 0).any():
            raise ValueError("Incomplete image descriptors")
        x = data["values"][pos]
    ratio = x[:, 20] / (x[:, 3] + x[:, 4] + 1e-6)
    return ratio[len(tr) :] <= np.quantile(ratio[: len(tr)], 0.25)


def read_trial(root, arch, fold, tr, va, te):
    models = {}
    weak = low_detail(tr, va, te)
    signature = None
    pseudo = pd.read_csv(ROOT / f"r2_pseudo_restored/fold_{fold}/restored_boxes.csv")
    if (
        not pseudo.bouquet_id.isin(tr.bouquet_id).all()
        or pseudo.bouquet_id.isin(va.bouquet_id).any()
    ):
        raise ValueError("Pseudo bouquet leakage")
    for mode in ("plain", "sharp", "parent"):
        with np.load(root / f"{arch}_f{fold}" / f"{mode}.npz") as pack:
            if (
                not np.array_equal(pack["ids"], np.r_[va.Id, te.Id])
                or not np.array_equal(pack["train_ids"], tr.Id)
                or not np.array_equal(pack["pseudo_ids"], pseudo.Id)
            ):
                raise ValueError("Misaligned IDs")
            run = tuple(
                pack[key].item()
                for key in ["sample_hash", "checkpoint", "steps", "seed"]
            )
            if signature is not None and signature != run:
                raise ValueError("Unpaired experiment")
            signature = run
            z = pack["logits"]
            if z.shape != (len(va) + len(te), 8, 30) or not np.isfinite(z).all():
                raise ValueError("Bad logits")
            counts = np.log(np.bincount(tr.Target, minlength=30))
            np.testing.assert_allclose(pack["log_counts"], counts)
            prior = counts * (0.25 if arch == "wide" else 0.75)
            for suffix, view in [
                ("6tta", slice(0, 6)),
                ("base", slice(0, 2)),
                ("boost", slice(6, 8)),
                ("8tta", slice(0, 8)),
            ]:
                models[f"{mode}_{suffix}"] = softmax(
                    z[:, view, :].mean(1) - prior, axis=1
                )
        models[f"{mode}_selective"] = np.where(
            weak[:, None], models[f"{mode}_8tta"], models[f"{mode}_6tta"]
        )
    return models


def saved(folder, va, te):
    folder = ROOT / folder
    valid = pd.read_csv(folder / "validation.csv")
    test = pd.read_csv(folder / "submission_local.csv")
    with np.load(folder / "winner.npz") as pack:
        p = np.concatenate([pack["validation"], pack["test"]])
    if (
        not valid.Id.equals(va.Id)
        or not valid.Target.equals(va.Target)
        or not test.Id.equals(te.Id)
    ):
        raise ValueError("Mismatched reference")
    np.testing.assert_array_equal(p.argmax(1), np.r_[valid.prediction, test.Target])
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
    return p


def compare(frame, probs, out):
    frame = frame.copy()
    for name, p in probs.items():
        frame[name] = p[: len(frame)].argmax(1)
    out.mkdir()
    scores, _ = evaluate(frame, list(probs), out)
    print(
        out.name,
        scores.pivot(index="model", columns="subset", values="ba").round(5).to_string(),
        sep="\n",
    )


def ablations(frame, probs, label):
    comparisons = [
        ("plain_6tta", "sharp_6tta"),
        ("parent_6tta", "plain_6tta"),
        ("plain_base", "plain_boost"),
        ("sharp_base", "sharp_boost"),
        ("plain_6tta", "plain_8tta"),
        ("sharp_6tta", "sharp_8tta"),
        ("plain_6tta", "plain_selective"),
        ("sharp_6tta", "sharp_selective"),
    ]
    rows = []
    for tag in ["all", "standard", "new_bouquet"]:
        use = (
            np.ones(len(frame), bool)
            if tag == "all"
            else frame.dataset_tag.eq(tag).to_numpy()
        )
        part = frame[use]
        group, groups = pd.factorize(part.bouquet_id, sort=True)
        y = part.Target.to_numpy()
        for a, b in comparisons:
            pa, pb = [probs[k][: len(frame)][use].argmax(1) for k in (a, b)]
            delta = (pb == y).astype(int) - (pa == y).astype(int)
            lo, hi = _interval(group, len(groups), y, delta)
            rows.append(
                [
                    label,
                    tag,
                    a,
                    b,
                    len(y),
                    len(groups),
                    ba(y, pa),
                    ba(y, pb),
                    ba(y, pb) - ba(y, pa),
                    sum(delta == 1),
                    sum(delta == -1),
                    lo,
                    hi,
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "subset",
            "a",
            "b",
            "n",
            "groups",
            "ba_a",
            "ba_b",
            "gain",
            "fixed",
            "lost",
            "lo",
            "hi",
        ],
    )


def r18(root, out, te):
    tr, va = split(DATA, 0)
    nets = [read_trial(root, arch, 0, tr, va, te) for arch in ("parallel", "se800")]
    mean = {k: (nets[0][k] + nets[1][k]) / 2 for k in nets[0]}
    compare(va, mean, out / "R18")
    ablations(va, mean, "R18_f0").to_csv(out / "ablation.csv", index=False, mode="x")
    fixed = saved("flower_round5/fixed", va, te)
    tuned = (mean["plain_6tta"] + mean["sharp_6tta"]) / 2
    contestants = {"fixed": fixed}
    for label, model in [
        ("parent", mean["parent_6tta"]),
        ("plain", mean["plain_6tta"]),
        ("sharp", mean["sharp_6tta"]),
        ("both", tuned),
    ]:
        contestants[f"fixed75_{label}25"] = 0.75 * fixed + 0.25 * model
    delta = np.maximum(1e-9, fixed + 0.25 * (tuned - mean["parent_6tta"]))
    contestants["fixed_delta25"] = delta / delta.sum(1, keepdims=True)
    compare(va, contestants, out / "fixed")
    np.savez(
        out / "r18.npz",
        ids=np.array(va.Id.tolist() + te.Id.tolist()),
        **mean,
        **contestants,
    )
    table = te[["Id"]].copy()
    table["Target"] = contestants["fixed75_both25"][len(va) :].argmax(1)
    table.to_csv(
        out
        / "submission_local_f0_Round5fixed75_twoR18_pseudoR2_plain_sharp_6tta25.csv",
        index=False,
        mode="x",
    )


def wide(root, out, te):
    frames = []
    predictions = []
    for fold in (0, 1, 2):
        tr, va = split(DATA, fold)
        probs = read_trial(root, "wide", fold, tr, va, te)
        compare(va, probs, out / f"wide_f{fold}")
        frames.append(va)
        predictions.append(probs)
    frame = pd.concat(frames, ignore_index=True)
    pooled = {
        k: np.concatenate([p[k][: -len(te)] for p in predictions])
        for k in predictions[0]
    }
    results = ablations(frame, pooled, "wide_oof")
    print(results[results.subset == "all"].round(5).to_string(index=False))
    results.to_csv(out / "ablation.csv", index=False, mode="x")
    for key in ("plain_6tta", "sharp_6tta", "parent_6tta"):
        test_probs = np.mean([p[key][-len(te) :] for p in predictions], axis=0)
        np.savez(
            out / f"wide_{key}.npz",
            ids=np.array(frame.Id.tolist()),
            probs=pooled[key],
            fold=frame.fold.to_numpy(),
            test_ids=np.array(te.Id.tolist()),
            test_probs=test_probs,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["r18", "wide"])
    parser.add_argument("--root", type=Path, default=ROOT / "r2_tune")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    (r18 if args.family == "r18" else wide)(args.root, args.out, te)


if __name__ == "__main__":
    main()
