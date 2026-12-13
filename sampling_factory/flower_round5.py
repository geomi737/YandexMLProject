"""Audit fifth-round fixed and grouped flower predictions against their previous controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .flower_color import NAMES
from .flower_color import WORK as COLOR
from .flower_compare import ROOT, interval, validate_groups
from .flower_domain5 import metadata, source_gate
from .flower_local import WORK as PREVIOUS
from .flower_pool import views
from .flower_route5 import corrected
from .flower_stacking import predictions
from .flower_sweep import OUT, D, ba, frames
from .sweep_report import report

WORK = ROOT / "flower_round5"
EXPERIMENTS = {
    "fixed": "resnet18_zoom_color_tta_source_gate_fixed",
    "crossfit": "resnet18_source_gated_texture_blend_bouquet_crossfit",
}


def validate_fit_ids(folder, tr, v, t):
    """Check every cached fit and prediction against the actual parent bouquets."""
    parents = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    partition = pd.read_csv(folder / "partitions.csv")
    validate_groups(v, partition, ["split"])
    assert partition.Id.equals(v.Id)
    assert np.array_equal(partition.source, parents.loc[v.Id])
    for split in range(6):
        hold = partition.split.eq(split)
        query = v.loc[hold, "Id"] if split < 5 else t.Id
        fit = np.concatenate([tr.Id, v.loc[~hold, "Id"]])
        with np.load(folder / f"split_{split}.npz") as data:
            assert np.array_equal(data["fit"], fit) and np.array_equal(
                data["ids"], query
            )
            if split < 5:
                assert set(parents.loc[fit]).isdisjoint(parents.loc[query])


def mixtures(protocol, v, t, control):
    def get(family, key):
        with predictions(ROOT / f"flower_{family}" / protocol, v, t) as p:
            return p[key]

    fixed = protocol == "fixed"
    color = get("color", "all_mix" if fixed else "all_delta")
    texture = get("domain5", "source_texture_1.0")
    zoom = get("domain5", "source_zoom_1.0")
    scale = get("domain5", "source_scale_1.0")
    prior = get("domain5", "source_prior_1.0")
    local = get("route5", "middle_local")
    early = get("route5", "early_texture")
    patches = get("patches", "species_whole_nearest_log")
    delta = texture - control
    scores = {
        "control": control,
        "color_patch": (color + patches) / 2,
        "color_local": (color + local) / 2,
        "color_local_delta": corrected(color, 0.5 * (local - control)),
        "texture_zoom": (texture + zoom) / 2,
        "texture_zoom_delta": corrected(zoom, delta),
        "texture_scale": (texture + scale) / 2,
        "texture_prior": (texture + prior) / 2,
        "three_gates": (texture + zoom + scale) / 3,
        "four_gates": (texture + zoom + scale + prior) / 4,
        "two_sources": (texture + early) / 2,
        "color_texture": (color + texture) / 2,
        "color_texture_delta": corrected(color, delta),
        "color_zoom": corrected(color, 0.5 * (zoom - control)),
        "color_prior": corrected(color, 0.5 * (prior - control)),
        "local_texture": corrected(local, 0.5 * delta),
        "median": corrected(np.median([color, texture, zoom, scale, prior], 0), 0),
    }
    if fixed:
        with predictions(OUT / "final", v, t) as p:
            original = p["half_se800_prior_only"]
        blocks = [original, 2 * control - original, get("color", "all")]
        weights = [0.375, 0.375, 0.25]
    else:
        with predictions(ROOT / "flower_round3" / "crossfit", v, t) as p:
            refit = p["both_refitted"]
        with predictions(PREVIOUS / "same_split", v, t) as p:
            attr = p["pair"]
        with predictions(ROOT / "flower_repeat" / "extended_0", v, t) as p:
            stack = p["average"]
        weights = [0.51, 0.32, 0.17]
        blocks = [stack, refit, attr]
        np.testing.assert_allclose(
            sum(w * p for w, p in zip(weights, blocks)), control, atol=1e-6
        )
        for power in (0.25, 0.5, 0.75):
            members = []
            for name in ("parallel", "se800"):
                with predictions(ROOT / "flower_tail" / f"{name}_1933", v, t) as p:
                    members.append(p[f"tail_{power}"])
            tail = np.mean(members, axis=0)
            scores[f"tail_{power}"] = tail
            for w in (0.1, 0.2, 0.5):
                scores[f"tail_{power}_mix_{w}"] = (1 - w) * control + w * tail
            scores[f"tail_{power}_replace"] = corrected(control, 0.32 * (tail - refit))
            scores[f"tail_{power}_stack"] = (stack + tail) / 2
            scores[f"tail_{power}_adapted"] = (refit + tail) / 2
        scores["tail_routed"] = 0.9 * texture + 0.1 * scores["tail_0.75"]
        scores["tail_delta"] = corrected(texture, 0.15 * (scores["tail_0.75"] - refit))
    for power in (0.5, 0.7, 1.4, 2.0):
        calibrated = [corrected(p.clip(min=1e-8) ** power, 0) for p in blocks]
        for j in ("all", 0, 1, 2):
            mix = sum(
                w * (calibrated[i] if j in ("all", i) else blocks[i])
                for i, w in enumerate(weights)
            )
            scores[f"sharp_{j}_{power}"] = mix
            scores[f"sharp_{j}_{power}_source"] = corrected(mix, delta)
    return scores


def analyze(protocol, v, t):
    fixed = protocol == "fixed"
    with predictions(PREVIOUS / ("pool_f0" if fixed else "blend"), v, t) as p:
        control = p["zoom_median_0.75" if fixed else "refit_0.15"]
    prev = pd.read_csv(
        Path("sampling_factory/round4_results") / f"submission_{protocol}.csv"
    )
    assert prev.Id.equals(t.Id) and np.array_equal(
        prev.Target, control[len(v) :].argmax(1)
    )
    candidates = {"control": control}
    folders = {
        name: ROOT / f"flower_{name}" / protocol
        for name in ("domain5", "route5", "patches", "color")
    }
    if not fixed:
        folders.update(
            {"rerank": ROOT / "flower_rerank", "attr": ROOT / "flower_attr_refit"}
        )
        for arch in ("se800", "parallel"):
            folders[arch] = ROOT / "flower_tail" / f"{arch}_1933"
    for family, folder in folders.items():
        with predictions(folder, v, t) as p:
            np.testing.assert_allclose(p["control"], control, atol=1e-6)
            for key in p.files:
                if key != "control":
                    candidates[family + "_" + key] = p[key]
    # Prefer the simpler individual experiments when several blends tie.
    candidates.update(mixtures(protocol, v, t, control))
    folder = WORK / protocol
    report(folder, 0, candidates)
    table = pd.read_csv(folder / "scores.csv")
    name = table.recipe.iloc[0]
    best = candidates[name]
    assert (best >= 0).all() and len(t) == 676 and t.Id.is_unique
    assert np.array_equal(
        pd.read_csv(folder / "submission_local.csv").Target, best[len(v) :].argmax(1)
    )
    score = ba(v.Target, best[: len(v)].argmax(1))
    assert np.isclose(score, table.ba.iloc[0])
    details = {
        "protocol": protocol,
        "recipe": name,
        "ba": score,
        "gain": score - ba(v.Target, control[: len(v)].argmax(1)),
        "standard": table.standard.iloc[0],
        "changed_test": int((prev.Target != best[len(v) :].argmax(1)).sum()),
        **interval(v, best, control),
    }
    print(details, flush=True)
    return table.assign(protocol=protocol), details


def replay(fold):
    """Reconstruct the selected formulas from model outputs and measure transfer."""
    tr, v, t = frames(fold)
    ids = np.concatenate([v.Id, t.Id])
    counts = np.log(np.bincount(tr.Target))
    with predictions(ROOT / "flower_views3" / f"fold{fold}", v, t) as p:
        global_p = p["control"]
    raw = views(fold, ids)[:, :, :, [0, 1, 6, 7]]
    raw -= raw.mean(-1, keepdims=True)
    centre = np.median(raw.reshape(len(ids), raw.shape[1], -1, 30), axis=2)
    zoom = softmax(centre - 0.75 * counts, axis=2).mean(1)
    fixed = (global_p + zoom) / 2
    _, _, _, known = metadata(tr, v, t)
    shift = source_gate(known["standard"]) * (global_p - zoom)
    gated = corrected(fixed, shift)
    models = [f"wide_f{fold}"] if fold else ["parallel", "se800"]
    color = []
    for model in models:
        scales = []
        for size in (96, 128):
            with np.load(COLOR / f"{model}_{size}.npz") as data:
                assert np.array_equal(data["ids"], ids) and list(data["names"]) == list(
                    NAMES
                )
                scales.append(data["logits"])
        z = np.mean(scales, axis=0).mean(1)
        color.append(softmax(z - 0.75 * counts, axis=1))
    light = np.mean(color, axis=0)
    components = [global_p, zoom, light]
    weights = [0.375, 0.375, 0.25]
    mix = sum(
        w * corrected(p.clip(min=1e-8) ** 1.4, 0) for w, p in zip(weights, components)
    )
    new = corrected(mix, gated - fixed)
    with predictions(PREVIOUS / f"pool_f{fold}", v, t) as data:
        np.testing.assert_allclose(fixed, data["zoom_median_0.75"], atol=2e-6)
    check_color = COLOR / (f"transfer_f{fold}" if fold else "fixed")
    with predictions(check_color, v, t) as data:
        np.testing.assert_allclose(
            0.75 * fixed + 0.25 * light, data["all_mix"], atol=2e-6
        )
    if fold == 0:
        with predictions(PREVIOUS / "blend", v, t) as p:
            grouped = corrected(p["refit_0.15"], shift)
        for protocol, prob, recipe in [
            ("fixed", new, "sharp_all_1.4_source"),
            ("crossfit", grouped, "domain5_source_texture_1.0"),
        ]:
            assert np.isfinite(prob).all() and (prob >= 0).all()
            np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
            if (WORK / protocol / "predictions.npz").exists():
                with predictions(WORK / protocol, v, t) as p:
                    saved = p[recipe]
                np.testing.assert_allclose(saved, prob, atol=2e-6)
                assert np.array_equal(saved.argmax(1), prob.argmax(1))
            submission = t[["Id"]].assign(Target=prob[len(v) :].argmax(1))
            assert (
                len(t) == 676
                and t.Id.is_unique
                and submission.Target.between(0, 29).all()
            )
            val_ba = 100 * ba(v.Target, prob[: len(v)].argmax(1))
            filename = f"submission_{EXPERIMENTS[protocol]}_valBA{val_ba:.2f}.csv"
            submission.to_csv(WORK / filename, index=False)
    baseline = ba(v.Target, fixed[: len(v)].argmax(1))
    score = ba(v.Target, new[: len(v)].argmax(1))
    return {
        "fold": fold,
        "previous": baseline,
        "updated": score,
        "gain": score - baseline,
        **interval(v, new, fixed),
    }


def run():
    tr, v, t = frames(0)
    for folder in [
        ROOT / "flower_attr_refit",
        ROOT / "flower_tail" / "se800_1933",
        ROOT / "flower_tail" / "parallel_1933",
    ]:
        validate_fit_ids(folder, tr, v, t)
    for folder in [ROOT / "flower_domain5", ROOT / "flower_rerank"]:
        parts = pd.read_csv(folder / "partitions.csv")
        validate_groups(v, parts, parts.columns[2:])
    tables, paired = zip(
        *(analyze(protocol, v, t) for protocol in ("fixed", "crossfit"))
    )
    pd.concat(tables, ignore_index=True).to_csv(WORK / "comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(WORK / "paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    with threadpool_limits(limits=2):
        if parser.parse_args().replay:
            WORK.mkdir(exist_ok=True, parents=True)
            transfers = pd.DataFrame([replay(fold) for fold in (0, 1, 2)])
            print(transfers.to_string(index=False))
            transfers.to_csv(WORK / "transfer.csv", index=False)
        else:
            run()
