"""Use capacity-constrained patch matching on frozen, training-only references."""

import argparse
import hashlib
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from flower_pyramid.data import split
from flower_pyramid.evaluate import evaluate
from round2_upgrade.score import DATA, ROOT, saved

MAPS = ROOT / "r2_maps"
OUT = ROOT / "rethink_transport" / "density"
MODES = ("global", "patch_max", "sinkhorn", "global_csls", "sinkhorn_csls")
N_CLASS = 30


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def project(train, query):
    """Train-only spatial centering and PCA. Align reflected query grids."""
    n, patches, channels = train.shape
    if patches != 49 or query.shape[2:] != (patches, channels) or query.shape[0] != 2:
        raise ValueError("Expected 7x7 patch grids and two query orientations")
    # Avoid allocating the full training cache as float32.
    center = np.zeros((patches, channels), np.float64)
    for i in range(0, n, 64):
        center += train[i : i + 64].astype(np.float32).sum(0, dtype=np.float64)
    center = (center / n).astype(np.float32)
    cov = np.zeros((channels, channels), np.float64)
    for i in range(0, n, 64):
        a = (train[i : i + 64] - center).reshape(-1, channels)
        cov += a.T @ a
    eig, axes = np.linalg.eigh(cov)
    basis = np.ascontiguousarray(axes[:, -48:], dtype=np.float32)
    print("PCA retained", round(eig[-48:].sum() / eig.sum(), 4), flush=True)
    features = np.empty((n + query.shape[1], patches, basis.shape[1]), np.float32)
    for i in range(0, n, 64):
        features[i : min(i + 64, n)] = unit((train[i : i + 64] - center) @ basis)
    mirror = np.arange(49).reshape(7, 7)[:, ::-1].ravel()
    for i in range(0, query.shape[1], 64):
        x = query[0, i : i + 64].astype(np.float32)
        x += query[1, i : i + 64][:, mirror]
        features[n + i : n + i + 64] = unit((x * 0.5 - center) @ basis)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite descriptors")
    return features


def load(arch, tr, ids):
    import torch

    def read(which):
        item = torch.load(
            MAPS / f"{arch}_{which}.pt",
            mmap=True,
            weights_only=True,
            map_location="cpu",
        )
        if (
            item["train_ids"] != tr.Id.tolist()
            or item["ids"] != ids.tolist()
            or item["checkpoint"] != digest
        ):
            raise ValueError(f"Incorrect checkpoint or IDs in {arch} {which}")
        return item["maps"].numpy()

    torch.set_num_threads(2)
    with (ROOT / "flower_bilinear" / arch / "epoch_24.pt").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    # The second half of plain.pt contains enlarged training crops. Exclude it.
    train = read("plain")
    query = read("base_query")
    if train.shape[0] != 2 * len(tr) or query.shape[1] != len(ids):
        raise ValueError("Incomplete feature cache")
    print(arch, "train", len(tr), "query", len(ids), flush=True)
    return project(train[: len(tr)], query)


def shortlist(global_scores, y, groups):
    """Each class receives two votes from distinct original training bouquets."""
    picks = np.empty((len(global_scores), N_CLASS, 2), dtype=np.int32)
    for c in range(N_CLASS):
        pool = np.flatnonzero(y == c)
        if len(np.unique(groups[pool])) < 2:
            raise ValueError("A species lacks two distinct training bouquets")
        s = global_scores[:, pool]
        a = pool[s.argmax(1)]
        s[groups[a, None] == groups[None, pool]] = -np.inf
        b = pool[s.argmax(1)]
        picks[:, c, 0] = a
        picks[:, c, 1] = b
    return picks


def coupling(sim, epsilon=0.075, steps=40):
    """Approximate entropy-regularized transport, rounded to exact margins."""
    if epsilon <= 0 or steps < 1:
        raise ValueError("Positive epsilon and iteration count required")
    n, m = sim.shape[-2:]
    kernel = np.exp(sim / epsilon)
    col = np.ones((*sim.shape[:-2], m), dtype=sim.dtype)
    for _ in range(steps):
        row = (1 / n) / np.einsum("...ij,...j->...i", kernel, col)
        col = (1 / m) / np.einsum("...ij,...i->...j", kernel, row)
    plan = kernel * row[..., :, None] * col[..., None, :]
    # Cap excess rows and columns. Match the remaining mass with a rank-one plan.
    plan *= np.minimum(1, (1 / n) / plan.sum(-1))[..., :, None]
    plan *= np.minimum(1, (1 / m) / plan.sum(-2))[..., None, :]
    row_gap = (1 / n - plan.sum(-1)).clip(min=0)
    col_gap = (1 / m - plan.sum(-2)).clip(min=0)
    col_gap /= col_gap.sum(-1, keepdims=True).clip(min=1e-12)
    plan += row_gap[..., :, None] * col_gap[..., None, :]
    return plan


def transport(sim):
    plan = coupling(sim)
    error = np.maximum(
        np.abs(plan.sum(-1) - 1 / sim.shape[-2]).sum(-1),
        np.abs(plan.sum(-2) - 1 / sim.shape[-1]).sum(-1),
    )
    if error.max() > 1e-5 or not np.isfinite(plan).all():
        raise ValueError("Invalid transport marginals")
    return np.einsum("...ij,...ij->...", plan, sim), error


def neighbors(vectors, groups, k=5):
    """Nearest exemplars of k distinct other training bouquets."""
    if len(np.unique(groups)) <= k:
        raise ValueError("Insufficient independent bouquets for local density")
    sim = vectors @ vectors.T
    sim[groups[:, None] == groups[None, :]] = -np.inf
    pick = np.empty((len(sim), k), np.int32)
    for j in range(k):
        chosen = sim.argmax(1)
        pick[:, j] = chosen
        sim[groups[chosen, None] == groups[None, :]] = -np.inf
    return pick


def density(train, means, groups):
    """Estimate each reference crop's hubness from training images only."""
    pick = neighbors(means, groups)
    global_density = np.einsum("ic,ikc->ik", means, means[pick]).mean(1)
    local_density = []
    for i in range(0, len(train), 64):
        refs = train[pick[i : i + 64]]
        sim = train[i : i + 64, None] @ refs.swapaxes(-1, -2)
        local_density.append(transport(sim)[0].mean(-1))
    return global_density, np.concatenate(local_density)


def match(features, tr):
    n = len(tr)
    means = unit(features.mean(1))
    global_scores = means[n:] @ means[:n].T
    groups = pd.factorize(tr.bouquet_id, sort=True)[0]
    picks = shortlist(global_scores, tr.Target.to_numpy(), groups)
    if np.any(groups[picks[:, :, 0]] == groups[picks[:, :, 1]]):
        raise ValueError("Repeated training bouquet")
    scores = np.empty((len(picks), len(MODES), N_CLASS), np.float32)
    scores[:, 0] = global_scores[np.arange(len(picks))[:, None, None], picks].mean(2)
    global_density, local_density = density(features[:n], means[:n], groups)
    errors = []
    start = monotonic()
    for i in range(0, len(picks), 12):
        selected = picks[i : i + 12]
        candidates = features[selected]
        queries = features[n + i : n + i + 12, None, None]
        sim = queries @ candidates.swapaxes(-1, -2)
        scores[i : i + 12, 1] = sim.max(-1).mean((-1, -2))
        value, error = transport(sim)
        scores[i : i + 12, 2] = value.mean(-1)
        errors.append(error.ravel())
        if i % 300 == 0:
            print(
                "Matched",
                i + len(selected),
                "elapsed",
                round(monotonic() - start, 1),
                flush=True,
            )
    # CSLS. The omitted query penalty is constant across the 30 species.
    scores[:, 3] = 2 * scores[:, 0] - global_density[picks].mean(-1)
    scores[:, 4] = 2 * scores[:, 2] - local_density[picks].mean(-1)
    return scores, picks, np.concatenate(errors)


def tables(validation, test, scores, ref, out):
    z = (scores - scores.mean(-1, keepdims=True)) / scores.std(-1, keepdims=True).clip(
        min=1e-5
    )
    p = {mode: softmax(1.6 * z[:, i], axis=1) for i, mode in enumerate(MODES)}
    p["fixed"] = ref
    for i, mode in enumerate(MODES):
        p[f"fixed_{mode}"] = softmax(
            np.log(ref.clip(min=1e-8)) + 0.25 * z[:, i], axis=1
        )
    # A probe for local agreement beyond the already strong global prior.
    for mode in ("global", "patch_max"):
        delta = z[:, MODES.index("sinkhorn")] - z[:, MODES.index(mode)]
        p[f"fixed_delta_{mode}"] = softmax(
            np.log(ref.clip(min=1e-8)) + 0.25 * delta, axis=1
        )
    v = validation.copy()
    for name, prob in p.items():
        np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
        v[name] = prob[: len(v)].argmax(1)
    report = []
    for group, models in (
        ("direct", ("patch_max", "global", "sinkhorn", "global_csls", "sinkhorn_csls")),
        ("against_global", ("global", "sinkhorn")),
        (
            "recipe",
            (
                "fixed",
                "fixed_global",
                "fixed_patch_max",
                "fixed_sinkhorn",
                "fixed_global_csls",
                "fixed_sinkhorn_csls",
                "fixed_delta_global",
                "fixed_delta_patch_max",
            ),
        ),
    ):
        folder = out / group
        folder.mkdir()
        scores_df, paired = evaluate(v, models, folder)
        report.append(scores_df.merge(paired, how="left", validate="1:1"))
    results = pd.concat(report, ignore_index=True)
    results.to_csv(out / "comparison.csv", mode="x", index=False, float_format="%.8f")
    print(results.query("subset == 'all'").round(6).to_string(index=False), flush=True)
    np.savez_compressed(
        out / "predictions.npz", ids=np.r_[v.Id, test.Id].astype(str), **p
    )
    for trial in results.query(
        "subset == 'all' and control == 'fixed' and gain > 0"
    ).itertuples():
        test.assign(Target=p[trial.model][len(v) :].argmax(1)).to_csv(
            out
            / f"submission_f0_7x7_{trial.model}_2bouquets_log025_BA{100 * trial.ba:.2f}.csv",
            index=False,
            mode="x",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cached", type=Path)
    args = parser.parse_args()
    tr, va = split(DATA, 0)
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    ids = np.r_[va.Id, te.Id].astype(str)
    if not pd.Index(ids).is_unique or tr.Id.isin(ids).any():
        raise ValueError("Repeated crop IDs")
    if (
        tr.bouquet_id.isin(va.bouquet_id).any()
        or tr.image_path.isin(va.image_path).any()
    ):
        raise ValueError("Shared training and validation source")
    boxes = pd.read_csv(MAPS / "train_boxes.csv")
    for key in ["Id", "Target", "fold", "image_path", "bouquet_id"]:
        np.testing.assert_array_equal(boxes[key], tr[key])
    ref = saved("flower_round5/fixed", va, te)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.cached:
        with np.load(args.cached) as raw:
            np.testing.assert_array_equal(raw["train_ids"], tr.Id)
            np.testing.assert_array_equal(raw["ids"], ids)
            scores = raw["scores"]
            picks = raw["picks"]
            err = raw["error"]
            if (
                scores.shape != (len(ids), len(MODES), N_CLASS)
                or not np.isfinite(scores).all()
                or picks.shape != (len(ids), N_CLASS, 2)
                or picks.min() < 0
                or picks.max() >= len(tr)
                or not np.isfinite(err).all()
                or err.shape != (picks.size,)
                or err.max() > 1e-5
            ):
                raise ValueError("Stale transport cache")
            groups = tr.bouquet_id.to_numpy()[picks]
            labels = tr.Target.to_numpy()[picks]
            if np.any(groups[:, :, 0] == groups[:, :, 1]) or np.any(
                labels != np.arange(N_CLASS)[None, :, None]
            ):
                raise ValueError("Cached candidate label or bouquet mismatch")
    else:
        features = np.concatenate(
            [load(a, tr, ids) for a in ("parallel", "se800")], axis=-1
        )
        features *= np.float32(2**-0.5)
        scores, picks, error = match(features, tr)
        print(
            "Marginal L1 error (median / 99% / max)",
            np.quantile(error, [0.5, 0.99, 1]),
            flush=True,
        )
        np.savez_compressed(
            args.out / "scores.npz",
            train_ids=tr.Id.to_numpy(str),
            ids=ids,
            scores=scores,
            picks=picks,
            error=error,
        )
    tables(va, te, scores, ref, args.out)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    with threadpool_limits(limits=2):
        main()
