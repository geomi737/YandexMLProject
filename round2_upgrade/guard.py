"""Audit conservative hard-label changes. Team CSVs have no known test labels."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .restore_pseudo import blob

R2 = "ensemble_3fold_densenet121_112_round2/"
ORIGINAL = R2 + "submission_r2_60_40_6x_priority_a05_s35.csv"
ALTERNATE = R2 + "submission_r2_50_50_6x_priority_a05_s30.csv"
R3 = "ensemble_3fold_dn121_round3/submission_equal_best_s20.csv"
SHA = "f29507f57da6607c70ea234f0bedd669fc0c309fb2752418cb5fabe9e4495911"


def team(path, te):
    raw = blob(path)
    if path == ORIGINAL and hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Wrong baseline")
    table = pd.read_csv(io.BytesIO(raw))
    if (
        list(table.columns) != ["Id", "Target"]
        or not table.Id.equals(te.Id)
        or not table.Id.is_unique
        or not table.Target.isin(range(30)).all()
    ):
        raise ValueError(f"Incorrect submission: {path}")
    return table.Target.to_numpy()


def propose(ids, old, experts):
    row = np.arange(len(old))
    new = experts["fixed"].argmax(axis=1)
    agree = new != old
    changes = pd.DataFrame({"Id": ids, "original": old, "proposed": new})
    for name, p in experts.items():
        if p.shape != (len(row), 30) or (p < 0).any() or not np.isfinite(p).all():
            raise ValueError("Invalid probabilities")
        np.testing.assert_allclose(p.sum(1), 1, atol=1.0e-6)
        top = p.argmax(1)
        p0 = p[row, old]
        p1 = p[row, new]
        agree &= (new == top) & (p1 >= 2 * p0) & (p1 >= 0.3)
        changes[name + "_top"] = top
        changes[name + "_old"] = p0
        changes[name + "_new"] = p1
    changes["local_consensus"] = agree
    return changes


def main():
    from flower_pyramid.evaluate import evaluate

    from .score import DATA, ROOT, saved, split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path, default=ROOT / "r2_score_r18/r18.npz"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _, va = split(DATA, 0)
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    with np.load(args.predictions) as pack:
        np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, te.Id])
        experts = {key: pack[key] for key in ["fixed", "plain_6tta", "sharp_6tta"]}
    np.testing.assert_allclose(experts["fixed"], saved("flower_round5/fixed", va, te))
    args.out.mkdir(exist_ok=False, parents=True)
    for name, path in [("team800", "team_800/evaluation"), ("sweep", "sweep_v2/final")]:
        proxy = saved(path, va, te)[: len(va)].argmax(1)
        review = propose(
            va.Id, proxy, {key: p[: len(va)] for key, p in experts.items()}
        )
        frame = va.assign(
            proxy=proxy, guard=np.where(review.local_consensus, review.proposed, proxy)
        )
        folder = args.out / name
        folder.mkdir()
        scores, paired = evaluate(frame, ["proxy", "guard"], folder)
        print(
            name,
            scores.query("subset=='all'")[["model", "ba"]].to_string(index=False),
            paired.head(1).to_string(index=False),
            sep="\n",
        )
    old = team(ORIGINAL, te)
    check = propose(te.Id, old, {k: p[len(va) :] for k, p in experts.items()})
    check["R2_alt"] = team(ALTERNATE, te)
    check["R3"] = team(R3, te)
    # Test-only extra veto. There are no matching OOF predictions for these two submissions.
    keep = check.local_consensus & (
        (check.R2_alt == check.proposed) | (check.R3 == check.proposed)
    )
    check["changed"] = keep
    check.to_csv(args.out / "test_audit.csv", index=False, mode="x")
    check[keep].to_csv(args.out / "test_changes.csv", index=False, mode="x")
    target = np.where(keep, check.proposed, old)
    print("Local proposals", sum(check.local_consensus), "after veto", sum(keep))
    if keep.any():
        name = f"submission_R2_R18x6_DN121x6_6040_6tta_a05_s35_R5_pseudoR2_plain_sharp_consensus_{sum(keep)}changes.csv"
        te.assign(Target=target).to_csv(args.out / name, index=False, mode="x")


if __name__ == "__main__":
    main()
