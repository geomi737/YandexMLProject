"""CPU contract check using real Round 2 logs and clearly synthetic checkpoint data.

Run directly: python -B round2_upgrade/team/test_export.py
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

if __package__:
    from . import export as ex
    from . import smoke
else:
    import export as ex
    import smoke


def historic(path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{smoke.REV}:{path}"], cwd=smoke.ROOT
    )


def fixture(root):
    trainer = smoke.export(root)
    shutil.copyfile(trainer.with_name("original.py"), trainer)
    (trainer.parent / "eval_3fold.py").write_bytes(
        historic("sampling_factory/eval_3fold.py")
    )
    sys.path.insert(0, str(root))
    factory = root / "sampling_factory/self_training"
    for fold in ex.FOLDS:
        csv = factory / f"pseudo_round2/fold_{fold}/new_samples.csv"
        csv.parent.mkdir(parents=True)
        csv.write_bytes(historic(csv.relative_to(root).as_posix()))
        for i, (_, folder) in enumerate(ex.ARCHS.values()):
            for seed in ex.SEEDS:
                path = factory / folder / f"fold_{fold}_seed_{seed}"
                path.mkdir(parents=True)
                log = path / "results.json"
                log.write_bytes(historic(log.relative_to(root).as_posix()))
                best = json.loads(log.read_bytes())["stages"][-1]["best"]
                code = torch.tensor(i * 6 + 2 * fold + seed - 42)
                torch.save(
                    {
                        "best": {
                            "epoch": best["epoch"],
                            "score": best[ex.METRIC],
                            "metric": ex.METRIC,
                            "model_state_dict": {"code": code},
                        }
                    },
                    path / f"seed_{seed}.pt",
                )
    return factory


class Tiny(torch.nn.Module):
    """Emit distinct probabilities per architecture, seed and fold."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.register_buffer("code", torch.tensor(0))
        self.sizes = []

    def forward(self, x, *, return_aux):
        assert return_aux and not self.training and not torch.is_grad_enabled()
        self.sizes.append(x.size(-1))
        logits = torch.zeros(len(x), 30)
        logits[:, self.code] = 4
        aux = torch.zeros(len(x), 6)
        aux[:, self.code % 6] = 2
        return logits, {"object_type": aux}


def check(root):
    data = smoke.ROOT / "flower-atlas-train"
    factory = fixture(root)
    from sampling_factory import eval_3fold

    train, test, folder = ex.inputs(data)
    runs = ex.runs(data, factory, train)
    assert len(runs) == 12
    csv = factory / "pseudo_round2/fold_1/new_samples.csv"
    original = csv.read_bytes()
    csv.write_bytes(original + b"\n")
    try:
        ex.runs(data, factory, train)
    except ValueError as exc:
        assert "pseudo_csv_sha256" in str(exc)
    else:
        raise AssertionError("Corrupt pseudo accepted")
    csv.write_bytes(original)
    device = torch.device("cpu")
    train = (
        train.groupby("fold")
        .head(2)
        .sample(frac=1, random_state=91)
        .reset_index(drop=True)
    )
    test = test.head(2)
    loader = torch.utils.data.DataLoader(
        eval_3fold.Flowers(test, folder, image_size=112), batch_size=2
    )
    for arch, _ in ex.ARCHS.values():
        model = eval_3fold.MultiTaskResNet18(
            30, ex.ATTRS, seed=42, head_mode="parallel", backbone_name=arch
        ).eval()
        assert ex.predict(model, loader, device).shape == (2, 36)
    tiny = Tiny().eval()
    ex.predict(tiny, loader, device)
    assert tiny.sizes == [112, 112, 112, 112, 96, 96]
    out = root / "output"
    with patch.object(eval_3fold, "MultiTaskResNet18", Tiny):
        wrong = runs["r18", 0, 42][0], runs["r18", 0, 43][1]
        try:
            ex.load_model(wrong, "resnet18", 42, device)
        except ValueError as exc:
            assert "Checkpoint" in str(exc)
        else:
            raise AssertionError("Swapped checkpoint accepted")
        ex.export(train, test, folder, data, runs, out, device, 2)
    assert sorted(p.name for p in out.iterdir()) == ["dn121.npz", "r18.npz"]
    for i, arch in enumerate(ex.ARCHS):
        with np.load(out / f"{arch}.npz", allow_pickle=False) as pack:
            assert set(pack) == {
                "ids",
                "test_ids",
                "fold",
                "probs",
                "aux",
                "test_probs",
                "test_aux",
            }
            assert pack["ids"].dtype.kind == pack["test_ids"].dtype.kind == "U"
            assert pack["fold"].dtype.kind == "i"
            np.testing.assert_array_equal(pack["ids"], train.Id)
            np.testing.assert_array_equal(pack["test_ids"], test.Id)
            np.testing.assert_array_equal(pack["fold"], train.fold)
            for name, size, diff in [("probs", 30, 4.0), ("aux", 6, 2.0)]:
                logits = torch.eye(size).roll(-i * 6, 0)[:6] * diff
                pred = logits.softmax(1).numpy()
                expected = pred.reshape((3, 2, size)).mean(1)[pack["fold"]]
                np.testing.assert_allclose(pack[name], expected, atol=1e-6)
                np.testing.assert_allclose(
                    pack["test_" + name],
                    np.tile(pred.mean(0), (len(test), 1)),
                    atol=1e-6,
                )
    print(
        "OK: 12 real logs and hashes, 2 untrained backbones, synthetic fold/seed checks and paired exports."
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="round2-export-") as tmp:
        check(Path(tmp))
