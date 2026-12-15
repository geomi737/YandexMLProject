"""Use crop sets with weak bouquet-level labels, no teacher or crop pseudo-labels."""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def build_groups(tr, candidates, catalog, species):
    rows = candidates.loc[candidates.source == "fresh"].reset_index(drop=True)
    train_groups = tr[["bouquet_id", "fold"]].drop_duplicates().set_index("bouquet_id")
    if not train_groups.index.is_unique or set(rows.bouquet_id) != set(
        train_groups.index
    ):
        raise ValueError("Candidate bouquets differ from training")
    expected_fold = rows.bouquet_id.map(train_groups.fold)
    expected_id = "new_" + rows.bouquet_id + "_"
    if (
        not rows.Id.is_unique
        or not rows.fold.eq(expected_fold).all()
        or not all(
            i.startswith(p) and i[len(p) :].isdigit()
            for i, p in zip(rows.Id, expected_id, strict=True)
        )
    ):
        raise ValueError("Invalid candidate fold or ID")
    groups = rows.groupby("bouquet_id", sort=True).indices
    names = pd.Index(groups.keys())
    catalog = catalog.set_index("bouquet_id", verify_integrity=True).loc[names]
    cols = species.set_index("Target", verify_integrity=True).loc[range(30), "label_id"]
    annotated = (
        pd.crosstab(tr.bouquet_id, tr.Target)
        .reindex(index=names, columns=range(30), fill_value=0)
        .to_numpy()
        > 0
    )
    mentions = catalog[cols].to_numpy()
    if not np.isin(mentions, [0, 1]).all() or not annotated.any(1).all():
        raise ValueError("Invalid bouquet targets")
    # Catalog entries that have no boxed example are weaker evidence.
    weight = np.where(annotated, 1.0, 0.35 * mentions)
    return rows, list(groups.values()), weight.astype(np.float32)


def load_bags(tr, data, root, loader, seed, steps, out):
    folder = root / "sweep_v2"
    rows, pools, weight = build_groups(
        tr,
        pd.read_csv(folder / "candidates.csv"),
        pd.read_csv(data / "train_bouquet_composition.csv"),
        pd.read_csv(data / "classes.csv"),
    )
    rng = np.random.default_rng(seed + 11)
    batches = rng.integers(len(pools), size=(steps // 3 + 1, 4))
    chosen = np.stack(
        [
            rng.choice(pools[k], size=8, replace=len(pools[k]) < 8)
            for k in batches.ravel()
        ]
    ).reshape(-1, 32)
    target = weight / weight.sum(axis=1, keepdims=True)
    noise = rng.uniform(-1, 1, (len(batches), 32, 10)).astype(np.float32)
    rows.to_csv(out / "candidate_ids.csv", index=False, mode="x")
    print(
        "Bags: crops, groups, annotated, weak",
        len(rows),
        len(pools),
        (weight == 1).sum(),
        (weight == 0.35).sum(),
        flush=True,
    )
    # Load in chunks to avoid a second large contiguous bank in system memory.
    chunks = [
        loader(rows.Id.iloc[i : i + 512], (folder / "pseudo_images").resolve())
        for i in range(0, len(rows), 512)
    ]
    images, ratios = (torch.cat(v) for v in zip(*chunks, strict=True))
    return (
        images,
        ratios,
        torch.tensor(chosen, device="cuda"),
        torch.tensor(noise, device="cuda"),
        torch.tensor(target[batches], device="cuda"),
    )


def bag_loss(z, target):
    # A species can occur on one or several fragments. The logit offset of a
    # fragment must not change its importance relative to other fragments.
    lp = z.float().log_softmax(-1).reshape(len(target), -1, 30)
    pooled = torch.logsumexp(2 * lp, dim=1) / 2
    return F.cross_entropy(pooled, target)


def load_selected(tr, root, loader, seed, steps, folder):
    rows = pd.read_csv(folder / "selected.csv")
    known = pd.read_csv(root / "sweep_v2/candidates.csv").set_index(
        "Id", verify_integrity=True
    )
    if not rows.Id.is_unique or not rows.bouquet_id.isin(tr.bouquet_id).all():
        raise ValueError("Invalid harvested IDs or bouquets")
    for col in ("bouquet_id", "fold", "source"):
        np.testing.assert_array_equal(rows[col], known.loc[rows.Id, col])
    if not rows.source.eq("fresh").all() or not rows.fold.isin(tr.fold).all():
        raise ValueError("Contaminated selection")
    with np.load(folder / "labels.npz") as pack:
        np.testing.assert_array_equal(pack["train_ids"], tr.Id)
        np.testing.assert_array_equal(pack["ids"], rows.Id)
        targets = pack["target"]
        np.testing.assert_array_equal(targets.argmax(1), rows.Target)
        np.testing.assert_allclose(targets.sum(1), 1.0, atol=1e-5)
        np.testing.assert_allclose(targets.max(1), rows.confidence, atol=1e-6)
    rgb, ratios = loader(rows.Id, (root / "sweep_v2/pseudo_images").resolve())
    rng = np.random.default_rng(seed + 11)
    idx = rng.integers(len(rows), size=(steps // 3 + 1, 32))
    r = rng.uniform(-1, 1, (*idx.shape, 10)).astype(np.float32)
    return (
        rgb,
        ratios,
        torch.tensor(idx, device="cuda"),
        torch.tensor(r, device="cuda"),
        torch.tensor(targets[idx], device="cuda"),
    )
