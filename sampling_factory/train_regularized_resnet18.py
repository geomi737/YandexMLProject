"""Compare the seed-44 baseline with dropout 0.2 and AdamW decay 0.1."""

import torch
from torch import nn

from sampling_factory.no_maxpool import make_model_pool_after_each_layer
from sampling_factory.train_layer3_head import SEED, run_comparison


def verify_initialization(dropout):
    baseline = make_model_pool_after_each_layer(30, SEED, dropout=0.4)
    model = make_model_pool_after_each_layer(30, SEED, dropout=dropout)
    layers = [module.p for module in model.modules() if isinstance(module, nn.Dropout)]
    assert layers == [0.2] * 8
    original = baseline.state_dict()
    candidate = model.state_dict()
    assert original.keys() == candidate.keys()
    assert all(torch.equal(value, candidate[name]) for name, value in original.items())
    print("Verified dropout 0.2 after eight blocks and identical initial weights.", flush=True)


def main():
    run_comparison(
        variant="wd_0p1_dropout_0p2", model_factory=make_model_pool_after_each_layer,
        config_overrides={"dropout": 0.2, "weight_decay": 0.1},
        verify=verify_initialization, compare_train=True,
    )


if __name__ == "__main__":
    main()
