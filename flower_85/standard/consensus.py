"""Use agreement of two frozen architectures across views on ambiguous crops."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from flower_rethink.train import ROOT, frames
from round2_upgrade.team.priority import correct, membership

from ..dneval import candidates
from ..evaluate import baseline
from .score import report, source_gate


def inputs(path, ids, keys):
    with np.load(ROOT / path) as pack:
        np.testing.assert_array_equal(pack["ids"], ids)
        return [pack[key] for key in keys]


def read_votes(tr, ids, reference):
    (dn,) = inputs("f85_dn_scores/logits.npz", ids, ["z"])
    cache = "f85_pair_scores/logits.npz"
    original = inputs(cache, ids, ["global", "region"])
    adapted = inputs(
        "f85_repadapt_scores/logits.npz", ids, ["repeat_global", "repeat_region"]
    )
    if dn.shape != (len(ids), 6, 36) or any(
        t.shape != (len(ids), 12, 30) for t in original + adapted
    ):
        raise ValueError("Wrong number of views")
    dense = candidates(tr, dn, reference)["priority05_s35"]
    stats = membership(tr.assign(type_id=pd.factorize(tr.object_type, sort=True)[0]))
    z = dn.reshape(-1, 36)
    each = correct(
        softmax(z[:, :30].astype(float), axis=1),
        softmax(z[:, 30:], axis=1),
        stats,
        alpha=0.5,
        s=3.5,
    )
    counts = np.log(np.bincount(tr.Target, minlength=30))
    per_view = []
    pooled = []
    for pair, coefficient in [(original, 0.25), (adapted, 0.5)]:
        for z in pair:
            scores = 1.4 * (z.astype(float) - coefficient * counts)
            per_view.append(softmax(scores, axis=2))
            pooled.append(softmax(scores.mean(1), axis=1))
    residual = np.mean(pooled, axis=0)
    (saved,) = inputs(
        "f85_repadapt_scores/original/predictions.npz", ids, ["pair50_repeat50"]
    )
    np.testing.assert_allclose(residual, saved, rtol=0, atol=1e-12)
    (prior,) = inputs("f85_dn_scores/predictions.npz", ids, ["priority05_s35"])
    np.testing.assert_allclose(dense, prior, rtol=0, atol=1e-12)
    return (
        dense,
        residual,
        each.reshape(len(ids), 6, 30).argmax(2),
        np.mean(per_view, axis=0).argmax(2),
    )


def decide(reference, dense, residual, dvotes, rvotes, likely_standard):
    n = len(reference)
    proposed = dense.argmax(1)
    first = reference.argmax(1)
    support_dn = (dvotes == proposed[:, None]).sum(1)
    support_rn = (rvotes == proposed[:, None]).sum(1)
    p = reference[np.arange(n), proposed]
    ratio = reference.max(1) / p.clip(min=1e-12)
    # Require at least 5/6 views from both architectures and no more than 2:1
    # reference odds against the proposal. No thresholds depend on validation.
    accepted = (
        (proposed != first)
        & (proposed == residual.argmax(1))
        & (support_dn >= 5)
        & (support_rn >= 10)
        & (ratio <= 2.0)
    )
    use = accepted & likely_standard
    prediction = 0.5 * (dense + residual)
    models = {
        "reference": reference,
        "standard_consensus": np.where(use[:, None], prediction, reference),
        "all_consensus": np.where(accepted[:, None], prediction, reference),
    }
    details = pd.DataFrame(
        {
            "first": first,
            "proposal": proposed,
            "dense_votes": support_dn,
            "resnet_votes": support_rn,
            "odds": ratio,
            "accepted": accepted,
            "gated": use,
        }
    )
    return models, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    tr, va, te = frames(0)
    ref = baseline(va, te)
    ids = np.r_[va.Id, te.Id].astype(str)
    gate, _ = source_gate(tr, ids)
    models, details = decide(
        ref, *read_votes(tr, ids, ref), gate > tr.dataset_tag.eq("standard").mean()
    )
    report(args.out, va, te, "R5Patch_DN6_R18x4_12views_agree5of6_odds2", models)
    details.insert(0, "Id", ids)
    details["estimated_standard"] = gate
    details.to_csv(args.out / "decisions.csv", index=False, mode="x")
    print(
        "Test changes", details.iloc[len(va) :][["gated", "accepted"]].sum().to_dict()
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
