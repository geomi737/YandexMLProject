"""Compare the best ResNet18 with a variant that omits its last residual block."""

import torch

from sampling_factory.no_maxpool import (
    make_model_pool_after_each_layer, make_model_pool_after_each_layer_short_layer4,
)
from sampling_factory.train_layer3_head import SEED, run_comparison


def verify_initialization(dropout):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        baseline = make_model_pool_after_each_layer(30, SEED, dropout=dropout).eval()
        rng = torch.get_rng_state()
        model = make_model_pool_after_each_layer_short_layer4(30, SEED, dropout=dropout).eval()
        assert torch.equal(torch.get_rng_state(), rng)
        original = baseline.state_dict()
        smaller = model.state_dict()
        assert smaller.keys() == {name for name in original if not name.startswith("layer4.1.")}
        assert all(torch.equal(value, original[name]) for name, value in smaller.items())
        assert tuple(dict(model.layer4.named_children())) == ("0", "avgpool")
        assert sum(parameter.numel() for parameter in model.parameters()) == 6_481_214
        maps = {}
        for name in ("layer1", "layer2", "layer3", "layer4.0", "layer4"):
            model.get_submodule(name).register_forward_hook(
                lambda _, __, result, key=name: maps.update({key: tuple(result.shape[1:])}),
            )
        images = torch.randn(2, 3, 112, 112)
        scores = model(images)
        assert scores.shape == (2, 30) and scores.isfinite().all()
        scores.square().mean().backward()
        assert model.layer4[0].conv2.weight.grad.abs().max() > 0
        assert tuple(maps.values()) == (
            (64, 56, 56), (128, 28, 28), (256, 14, 14), (512, 14, 14), (512, 7, 7),
        )
        print("Verified 6,481,214 parameters, shared initialization, and unchanged stage shapes.", flush=True)
    finally:
        torch.set_num_threads(threads)


def main():
    run_comparison(
        variant="short_layer4", model_factory=make_model_pool_after_each_layer_short_layer4,
        config_overrides={"blocks_per_stage": [2, 2, 2, 1]},
        verify=verify_initialization, compare_train=True,
    )


if __name__ == "__main__":
    main()
