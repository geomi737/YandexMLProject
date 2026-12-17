"""Compare standard-aware and ordinary heads, then transfer just their difference."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from flower_rethink.train import DATA, ROOT
from sampling_factory.multitask_support import Flowers

from ..dneval import candidates, representations
from ..dntrain import validate
from ..evaluate import baseline, evaluate
from .train import BATCH, DIGEST, MASS, SEED, STEPS, network, schedule, weights


def source_gate(tr, ids):
    """Source is observed in training only. At inference use image descriptors."""
    with np.load(ROOT / "flower_domain5/descriptors.npz") as pack:
        idx = pd.Index(pack["ids"])
        pos = idx.get_indexer(np.r_[tr.Id, ids])
        if (pos < 0).any() or not idx.is_unique or len(idx) != len(pos):
            raise ValueError("Mismatched descriptor IDs")
        x = pack["values"][pos]
    if not np.isfinite(x).all() or x.shape != (len(pos), 79):
        raise ValueError("Invalid image descriptors")
    y = tr.dataset_tag.eq("standard").to_numpy().astype(int)

    def estimate(fit, q):
        scale = StandardScaler().fit(x[fit])
        model = LogisticRegression(C=0.08, max_iter=400)
        model.fit(scale.transform(x[fit]).clip(-4, 4), y[fit])
        return model.predict_proba(scale.transform(x[q]).clip(-4, 4))[:, 1]

    inner = np.zeros(len(tr))
    for k in (1, 2):
        held = tr.index[tr.fold == k]
        fit = tr.index[tr.fold != k]
        for key in ["bouquet_id", "image_path"]:
            if set(tr.loc[fit, key]) & set(tr.loc[held, key]):
                raise ValueError("Internal group overlap")
        inner[held] = estimate(fit, held)
    return estimate(np.arange(len(tr)), np.arange(len(tr), len(pos))), roc_auc_score(
        y, inner
    )


def load_heads(folder, tr):
    ckpt = torch.load(folder / "heads.pt", map_location="cpu", weights_only=True)
    cfg = json.loads((folder / "config.json").read_text())
    ix, params = schedule(tr, STEPS)
    signature = hashlib.sha256(
        ix.numpy().tobytes() + params.numpy().tobytes()
    ).hexdigest()
    expected = {
        "seed": SEED,
        "steps": STEPS,
        "batch": BATCH,
        "mass": MASS,
        "smoke": False,
        "parent": DIGEST,
        "schedule": signature,
    }
    if cfg != ckpt["config"] or any(cfg[k] != v for k, v in expected.items()):
        raise ValueError("Wrong checkpoint or schedule")
    original = tr[
        ["Id", "Target", "fold", "dataset_tag", "bouquet_id", "image_path"]
    ].assign(weight=weights(tr))
    pd.testing.assert_frame_equal(
        pd.read_csv(folder / "sources.csv"), original, rtol=1e-6
    )
    trunk, base = network()
    heads = [base]
    for name in ("common", "specialized"):
        h = copy.deepcopy(base)
        h.load_state_dict(ckpt[name])
        heads.append(h.eval())
    return trunk, heads


@torch.inference_mode()
def predict(trunk, heads, frame, folder):
    ds = Flowers(frame[["Id"]], DATA / folder, image_size=112)
    result = []
    for x, _ in DataLoader(ds, batch_size=BATCH):
        scores = []
        for view in representations(x.cuda()):
            shared = trunk(view.contiguous(memory_format=torch.channels_last))
            scores.append(torch.stack([head(shared) for head in heads], 1))
        result.append(torch.stack(scores, 2).cpu().numpy())
    return np.concatenate(result)


def corrections(tr, control, common, specialized, gate):
    safe = np.log(control.clip(min=1e-12))
    effect = np.log(specialized.clip(min=1e-12)) - np.log(common.clip(min=1e-12))
    # A relative change keeps the original votes when both heads agree.
    transferred = softmax(safe + gate[:, None] * effect, axis=1)
    # Separate analytic control. For macro recall within standard, correct for
    # uneven representation of the source within each species, using training only.
    count = np.bincount(tr.Target, minlength=30)
    standard = np.bincount(tr.Target[tr.dataset_tag == "standard"], minlength=30)
    fraction = (standard + 10 * standard.sum() / count.sum()) / (count + 10)
    return {
        "reference": control,
        "source_delta": transferred,
        "source_prior": softmax(safe - gate[:, None] * np.log(fraction), axis=1),
    }


def report(out, va, te, tag, models):
    table = evaluate(out, va, te, tag, models)
    cols = ["model", "ba", "errors", "fixed", "lost", "gain", "lo", "hi"]
    print(table.query("subset == 'standard'")[cols].to_string(index=False), flush=True)
    # Include the experiment and both metrics, even if the primary trial lost.
    primary = list(models)[1]
    rows = table.query("model == @primary").set_index("subset")
    file = (
        out
        / f"trial_{tag}_{primary}_F0_std{100 * rows.at['standard', 'ba']:.2f}_all{100 * rows.at['all', 'ba']:.2f}.csv"
    )
    sub = te.assign(Target=models[primary][len(va) :].argmax(1))
    sub.to_csv(file, mode="x", index=False)
    pd.testing.assert_frame_equal(pd.read_csv(file), sub)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "f85_std_dn817")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    tr, _, va, te = validate()
    ids = np.r_[va.Id, te.Id].astype(str)
    gate, auc = source_gate(tr, ids)
    print("Train source ROC AUC, 1 <-> 2", auc, flush=True)
    trunk, heads = load_heads(args.folder, tr)
    z = np.concatenate(
        (predict(trunk, heads, va, "train"), predict(trunk, heads, te, "kaggle_test"))
    )
    with np.load(ROOT / "f85_dn_scores/logits.npz") as orig:
        np.testing.assert_array_equal(orig["ids"], ids)
        np.testing.assert_array_equal(orig["sha256"], DIGEST)
        np.testing.assert_allclose(z[:, 0], orig["z"], atol=1e-5, rtol=0)
    cache = {
        "ids": ids,
        "train_ids": tr.Id.to_numpy(str),
        "z": z,
        "gate": gate,
        "sha256": hashlib.sha256((args.folder / "heads.pt").read_bytes()).hexdigest(),
    }
    if args.check:
        with np.load(args.check / "logits.npz") as prev:
            for name, value in cache.items():
                np.testing.assert_array_equal(prev[name], value)
        print("Exact replay", flush=True)
    ref = baseline(va, te)
    original, a, b = [
        candidates(tr, m, ref)["priority05_s35"] for m in z.transpose(1, 0, 2, 3)
    ]
    with np.load(ROOT / "f85_dn_scores/predictions.npz") as orig:
        np.testing.assert_array_equal(orig["ids"], ids)
        np.testing.assert_array_equal(
            orig["priority05_s35"].argmax(1), original.argmax(1)
        )
    tag = "DN121_lastblock384_std80_s817_TTA6"
    report(args.out, va, te, tag, {"common": a, "specialized": b, "before": original})
    np.savez_compressed(args.out / "logits.npz", **cache)
    (args.out / "gate.json").write_text(json.dumps({"inner_auc": auc}))
    report(
        args.out / "transfer",
        va,
        te,
        "R5Patch_" + tag,
        corrections(tr, ref, a, b, gate),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
