import argparse
import hashlib
import json
from collections import OrderedDict
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torchvision.models.resnet import Bottleneck, ResNet
from torchvision.ops import SqueezeExcitation

from ansamble_experiment.experiment import (
    BEST_METRIC, IMAGE_SIZE, BasicBlockWithDropout, load_data, make_member, make_train_loader,
)
from ansamble_experiment.overfix_experiment import (
    cache_validation, evaluate_stage, read_checkpoint, train_member, write_json,
)
from sampling_factory.confident import MixedBatchLoader, PSEUDO_LOSS_WEIGHT
from sampling_factory.generate import DATA_DIR, FACTORY_DIR, replay_crops
from sampling_factory.train import GeneratedFlowers, SEEDS, load_generated

REFERENCE_DIR = FACTORY_DIR / "self_training" / "round_02"
OUTPUT_DIR = FACTORY_DIR / "self_training" / "no_maxpool"
LAYER4_STRIDE1_DIR = FACTORY_DIR / "self_training" / "no_maxpool_layer4_stride1"
MLP_HEAD_DIR = FACTORY_DIR / "self_training" / "no_maxpool_layer4_stride1_mlp"
MLP_BATCHNORM_DIR = FACTORY_DIR / "self_training" / "no_maxpool_layer4_stride1_mlp_batchnorm"
AVGPOOL_3X3_DIR = FACTORY_DIR / "self_training" / "no_maxpool_layer4_stride1_avgpool_3x3"
AVGPOOL_3X3_MLP_DIR = FACTORY_DIR / "self_training" / "no_maxpool_layer4_stride1_avgpool_3x3_mlp"
ONECYCLE_DIR = FACTORY_DIR / "self_training" / "no_maxpool_layer4_stride1_onecycle"
TWO_CONV_STEM = {"kernels": [3, 3], "strides": [1, 2], "channels": [3, 32, 64]}
LAYER4_DILATION = (1, 2, 2, 2)
EXPANDED_CHANNELS = 2048
SEED = 42
LEAKY_RELU_SLOPE = 0.01


def onecycle_directory(image_size):
    if image_size == IMAGE_SIZE:
        return ONECYCLE_DIR
    return ONECYCLE_DIR.with_name(f"{ONECYCLE_DIR.name}_{image_size}")


def make_model(num_classes, seed, *, dropout):
    model = make_member(num_classes, seed, dropout=dropout)
    model.maxpool = nn.Identity()
    return model


def _remove_block_downsampling(block):
    block.stride = 1
    strided_conv = block.conv2 if isinstance(block, Bottleneck) else block.conv1
    strided_conv.stride = (1, 1)
    block.downsample[0].stride = (1, 1)


def make_model_layer4_stride1(num_classes, seed, *, dropout):
    model = make_model(num_classes, seed, dropout=dropout)
    _remove_block_downsampling(model.layer4[0])
    return model


def _set_two_conv_stem(model):
    with torch.random.fork_rng(devices=[]):
        first = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        second = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False)
        for conv in (first, second):
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
        model.conv1 = nn.Sequential(first, nn.BatchNorm2d(32), nn.ReLU(inplace=True), second)


def make_model_two_conv_stem(num_classes, seed, *, dropout):
    model = make_model_layer4_stride1(num_classes, seed, dropout=dropout)
    _set_two_conv_stem(model)
    return model


def make_model_pool_after_first_block(num_classes, seed, *, dropout):
    model = make_model_two_conv_stem(num_classes, seed, dropout=dropout)
    model.conv1[-1].stride = (1, 1)
    model.layer1 = nn.Sequential(OrderedDict([
        ("0", model.layer1[0]),
        ("avgpool", nn.AvgPool2d(kernel_size=2, stride=2)),
        ("1", model.layer1[1]),
    ]))
    return model


def make_model_pool_after_layer1(num_classes, seed, *, dropout):
    model = make_model_two_conv_stem(num_classes, seed, dropout=dropout)
    model.conv1[-1].stride = (1, 1)
    model.layer1.add_module("avgpool", nn.AvgPool2d(kernel_size=2, stride=2))
    return model


def make_model_pool_after_each_layer(num_classes, seed, *, dropout):
    model = make_model_pool_after_layer1(num_classes, seed, dropout=dropout)
    for stage in (model.layer2, model.layer3):
        _remove_block_downsampling(stage[0])
    for stage in (model.layer2, model.layer3, model.layer4):
        stage.add_module("avgpool", nn.AvgPool2d(kernel_size=2, stride=2))
    return model


def make_resnet34_pool_after_each_layer(num_classes, seed, *, dropout):
    torch.manual_seed(seed)
    model = ResNet(BasicBlockWithDropout, [3, 4, 6, 3], num_classes=num_classes)
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.p = dropout
    model.maxpool = nn.Identity()
    _set_two_conv_stem(model)
    model.conv1[-1].stride = (1, 1)
    for stage in (model.layer2, model.layer3, model.layer4):
        _remove_block_downsampling(stage[0])
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        stage.add_module("avgpool", nn.AvgPool2d(kernel_size=2, stride=2))
    return model


def make_model_with_leaky_relu(num_classes, seed, *, dropout, model_factory=make_model_pool_after_each_layer):
    model = model_factory(num_classes, seed, dropout=dropout)
    for name, module in model.named_modules():
        if isinstance(module, nn.ReLU):
            model.set_submodule(name, nn.LeakyReLU(LEAKY_RELU_SLOPE, inplace=module.inplace))
    return model


def make_model_single_conv_stem(num_classes, seed, *, dropout):
    model = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
    with torch.random.fork_rng(devices=[]):
        model.conv1 = nn.Conv2d(
            model.conv1[0].in_channels, model.bn1.num_features,
            kernel_size=3, padding=1, bias=False,
        )
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    return model


def make_model_three_conv_stem(num_classes, seed, *, dropout):
    model = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
    first, norm, activation, last = model.conv1
    channels = first.out_channels
    with torch.random.fork_rng(devices=[]):
        middle = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        nn.init.kaiming_normal_(middle.weight, mode="fan_out", nonlinearity="relu")
        model.conv1 = nn.Sequential(
            first, norm, activation, middle, nn.BatchNorm2d(channels), nn.ReLU(inplace=True), last,
        )
    return model


def _make_plain_conv_block(in_channels, out_channels, pool):
    layers = []
    for kernel_size in (3, 3, 5):
        conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size,
            padding=kernel_size // 2, bias=False,
        )
        nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
        layers.extend((conv, nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)))
        in_channels = out_channels
    return nn.Sequential(*layers, pool)


def make_model_plain_5x5(num_classes, seed, *, dropout):
    if dropout != 0:
        raise ValueError("Plain 5x5 blocks require dropout=0.")
    model = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
    with torch.random.fork_rng(devices=[]):
        for name in ("layer1", "layer2", "layer3", "layer4"):
            stage = getattr(model, name)
            in_channels = stage[0].conv1.in_channels
            out_channels = stage[0].conv1.out_channels
            first_pool = nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False)
            setattr(model, name, nn.Sequential(
                _make_plain_conv_block(in_channels, out_channels, first_pool),
                _make_plain_conv_block(out_channels, out_channels, stage.avgpool),
            ))
    return model


def make_model_pool_after_each_layer_short_layer4(num_classes, seed, *, dropout):
    model = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
    stage = model.layer4
    model.layer4 = nn.Sequential(OrderedDict([("0", stage[0]), ("avgpool", stage.avgpool)]))
    return model


class ResNetWithLayer3Head(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        original_fc = backbone.fc
        layer3_channels = backbone.layer3[1].conv2.out_channels
        with torch.random.fork_rng(devices=[]):
            backbone.fc = nn.Linear(original_fc.in_features + layer3_channels, original_fc.out_features)
        with torch.no_grad():
            backbone.fc.weight.zero_()
            backbone.fc.weight[:, :original_fc.in_features].copy_(original_fc.weight)
            backbone.fc.bias.copy_(original_fc.bias)

    def forward(self, images):
        model = self.backbone
        stem = model.maxpool(model.relu(model.bn1(model.conv1(images))))
        layer3 = model.layer3(model.layer2(model.layer1(stem)))
        layer4 = model.layer4(layer3)
        pooled = torch.cat((model.avgpool(layer4), model.avgpool(layer3)), dim=1)
        return model.fc(pooled.flatten(1))


def make_model_pool_after_each_layer_layer3_head(num_classes, seed, *, dropout):
    backbone = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
    return ResNetWithLayer3Head(backbone)


def make_model_pool_after_each_layer_deeper_layer4(num_classes, seed, *, dropout):
    model = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
    channels = model.fc.in_features
    with torch.random.fork_rng(devices=[]):
        extra_block = BasicBlockWithDropout(channels, channels)
        for conv in (extra_block.conv1, extra_block.conv2):
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
    extra_block.dropout.p = dropout
    stage = model.layer4
    model.layer4 = nn.Sequential(OrderedDict([
        ("0", stage[0]),
        ("1", stage[1]),
        ("2", extra_block),
        ("avgpool", stage.avgpool),
    ]))
    return model


def make_model_stage_last_conv_stride(num_classes, seed, *, dropout):
    model = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        del stage.avgpool
        block = stage[1]
        block.stride = 2
        block.conv2.stride = (2, 2)
        block.downsample = nn.AvgPool2d(kernel_size=3, stride=2, padding=1, count_include_pad=False)
    return model


class BasicBlockWithSE(BasicBlockWithDropout):
    def __init__(self, block, reduction):
        channels = block.conv2.out_channels
        super().__init__(block.conv1.in_channels, channels, block.stride, block.downsample)
        self.load_state_dict(block.state_dict())
        self.dropout.p = block.dropout.p
        self.se = SqueezeExcitation(channels, channels // reduction)

    def forward(self, images):
        features = self.relu(self.bn1(self.conv1(images)))
        features = self.se(self.bn2(self.conv2(features)))
        identity = images if self.downsample is None else self.downsample(images)
        features += identity
        return self.dropout(self.relu(features))


def make_model_pool_after_each_layer_se(num_classes, seed, *, dropout, reduction=16):
    model = make_model_pool_after_each_layer(num_classes, seed, dropout=dropout)
    with torch.random.fork_rng(devices=[]):
        for stage in (model.layer3, model.layer4):
            stage[0] = BasicBlockWithSE(stage[0], reduction)
            stage[1] = BasicBlockWithSE(stage[1], reduction)
    return model


class ChannelLayerNorm(nn.LayerNorm):
    def forward(self, images):
        normalized = super().forward(images.permute(0, 2, 3, 1))
        return normalized.permute(0, 3, 1, 2).to(images.dtype)


def make_model_two_conv_stem_layernorm(num_classes, seed, *, dropout):
    model = make_model_two_conv_stem(num_classes, seed, dropout=dropout)
    for name, layer in tuple(model.named_modules()):
        if isinstance(layer, nn.BatchNorm2d):
            model.set_submodule(name, ChannelLayerNorm(layer.num_features, eps=layer.eps))
    return model


class BottleneckWithDropout(Bottleneck):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dropout = nn.Dropout()

    def forward(self, images):
        return self.dropout(super().forward(images))


def make_model_resnet50_two_conv_stem(num_classes, seed, *, dropout):
    torch.manual_seed(seed)
    model = ResNet(BottleneckWithDropout, [3, 4, 6, 3], num_classes=num_classes)
    model.maxpool = nn.Identity()
    _remove_block_downsampling(model.layer4[0])
    _set_two_conv_stem(model)
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.p = dropout
    return model


def make_model_layer3_stride1(num_classes, seed, *, dropout):
    model = make_model_two_conv_stem(num_classes, seed, dropout=dropout)
    _remove_block_downsampling(model.layer3[0])
    return model


def make_model_layer4_dilated(num_classes, seed, *, dropout):
    model = make_model_two_conv_stem(num_classes, seed, dropout=dropout)
    convolutions = (conv for block in model.layer4 for conv in (block.conv1, block.conv2))
    for conv, dilation in zip(convolutions, LAYER4_DILATION, strict=True):
        conv.dilation = (dilation, dilation)
        conv.padding = (dilation, dilation)
    return model


def make_model_expanded_pool(num_classes, seed, *, dropout):
    model = make_model_two_conv_stem(num_classes, seed, dropout=dropout)
    with torch.random.fork_rng(devices=[]):
        projection = nn.Conv2d(model.fc.in_features, EXPANDED_CHANNELS, kernel_size=1, bias=False)
        nn.init.kaiming_normal_(projection.weight, mode="fan_out", nonlinearity="relu")
        model.avgpool = nn.Sequential(
            projection, nn.BatchNorm2d(EXPANDED_CHANNELS), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
        )
        model.fc = nn.Linear(EXPANDED_CHANNELS, num_classes)
    return model


class AttentionPool(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.score = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, features):
        weights = self.score(features).flatten(2).softmax(dim=-1, dtype=torch.float32)
        pooled = (features.flatten(2) * weights).sum(dim=-1, keepdim=True)
        return pooled.unsqueeze(-1).to(features.dtype)


def make_model_attention_pool(num_classes, seed, *, dropout):
    model = make_model_layer4_stride1(num_classes, seed, dropout=dropout)
    with torch.random.fork_rng(devices=[]):
        model.avgpool = AttentionPool(model.fc.in_features)
    return model


def make_model_avgpool_3x3(num_classes, seed, *, dropout):
    model = make_model_layer4_stride1(num_classes, seed, dropout=dropout)
    model.avgpool = nn.AdaptiveAvgPool2d((3, 3))
    # Keep the control's RNG state for data augmentation after initializing the larger head.
    with torch.random.fork_rng(devices=[]):
        model.fc = nn.Linear(model.fc.in_features * 9, num_classes)
    return model


def make_model_avgpool_3x3_mlp(num_classes, seed, *, dropout):
    model = make_model_avgpool_3x3(num_classes, seed, dropout=dropout)
    with torch.random.fork_rng(devices=[]):
        model.fc = nn.Sequential(
            nn.Linear(model.fc.in_features, 256),
            nn.LeakyReLU(0.01),
            nn.Linear(256, num_classes),
        )
    return model


def make_model_mlp_head(num_classes, seed, *, dropout):
    model = make_model_layer4_stride1(num_classes, seed, dropout=dropout)
    model.fc = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, num_classes))
    return model


def make_model_mlp_batchnorm(num_classes, seed, *, dropout):
    model = make_model_mlp_head(num_classes, seed, dropout=dropout)
    model.fc.insert(1, nn.BatchNorm1d(256))
    return model


def best_validation(history, epochs):
    return max(history[:epochs], key=lambda record: record[BEST_METRIC])


def train_ensemble(output_dir, original, pseudo, val, num_classes, device, *, config, baseline,
                   model_factory, scheduler_factory=None):
    epochs = config["epochs"]
    path = output_dir / "ensemble_results.json"
    if path.is_file():
        results = json.loads(path.read_text())
        if results["config"] != config:
            raise ValueError("Saved ensemble configuration differs. Use a separate output directory.")
        if "ensemble" in results:
            return results
    else:
        results = {"config": config, "baseline": baseline, "completed_seeds": [SEED]}
        write_json(path, results)

    for seed in SEEDS[1:]:
        checkpoint = output_dir / f"seed_{seed}.pt"
        if seed in results["completed_seeds"] and checkpoint.is_file():
            continue
        train_loader = MixedBatchLoader(make_train_loader(original, seed), pseudo)
        train_member(seed, original, val, num_classes=num_classes, end_epoch=epochs, path=checkpoint,
                     device=device, train_loader=train_loader, pseudo_loss_weight=PSEUDO_LOSS_WEIGHT,
                     model_factory=model_factory, scheduler_factory=scheduler_factory)
        if seed not in results["completed_seeds"]:
            results["completed_seeds"].append(seed)
        write_json(path, results)
        print(f"Completed {len(results['completed_seeds'])}/{len(SEEDS)} seeds", flush=True)

    results.update(evaluate_stage(output_dir, val, num_classes, device, stages_seeds=SEEDS,
                                  reference_checkpoint=None, model_factory=model_factory))
    write_json(path, results)
    print(f"{len(SEEDS)} models · baseline {results['baseline']['ensemble'][BEST_METRIC]:.2%} BA · "
          f"candidate {results['ensemble'][BEST_METRIC]:.2%} BA", flush=True)
    return results


def run(data_dir, output_dir, *, epochs, ensemble=False, layer4_stride1=False,
        mlp_head=False, mlp_batchnorm=False, avgpool_3x3=False, avgpool_3x3_mlp=False,
        onecycle=False, image_size=IMAGE_SIZE, attention_pool=False, two_conv_stem=False, expanded_pool=False):
    if sum((layer4_stride1, mlp_head, mlp_batchnorm, avgpool_3x3, avgpool_3x3_mlp, onecycle)) > 1:
        raise ValueError("Choose one experiment mode")
    if ensemble and any((mlp_head, mlp_batchnorm, avgpool_3x3, avgpool_3x3_mlp, attention_pool, expanded_pool)):
        raise ValueError("Ensemble mode uses the ResNet18 with global average pooling and one linear head")
    change_onecycle_model = sum((attention_pool, two_conv_stem, expanded_pool))
    if change_onecycle_model > 1 or (change_onecycle_model and not onecycle):
        raise ValueError("Choose one architecture change to compare with the OneCycleLR model")
    if image_size < 1 or (image_size != IMAGE_SIZE and not onecycle):
        raise ValueError("Changing image size uses the OneCycleLR run as its control")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the round_02 control")
    device = torch.device("cuda")
    reference_run = json.loads((REFERENCE_DIR / "results.json").read_text())
    reference = reference_run["config"]
    if not 1 <= epochs <= reference["epochs"]:
        raise ValueError(f"Expected 1 to {reference['epochs']} epochs")
    if (str(torch.__version__) != reference["torch"]
            or hashlib.sha256((data_dir / "train.csv").read_bytes()).hexdigest() != reference["train_csv_sha256"]
            or hashlib.sha256((REFERENCE_DIR / "new_samples.csv").read_bytes()).hexdigest() != reference["new_samples_sha256"]):
        raise ValueError("Training data, pseudo-labels and PyTorch must match round_02")

    config = {**reference, "seeds": [SEED], "maxpool": "identity"}
    scheduler_factory = None
    if onecycle:
        control_dir, control_name = LAYER4_STRIDE1_DIR, "constant_lr"
        config["layer4_stride"] = 1
        model_factory, candidate_name = make_model_layer4_stride1, "onecycle"
        schedule = {
            "max_lr": reference["learning_rate"],
            "total_steps": reference["epochs"] * reference["steps_per_epoch"],
            "pct_start": 0.1,
            "anneal_strategy": "cos",
            "cycle_momentum": False,
            "div_factor": 10.0,
            "final_div_factor": 10.0,
        }
        scheduler_factory = partial(torch.optim.lr_scheduler.OneCycleLR, **schedule)
        candidate_config = {"lr_scheduler": {"name": "OneCycleLR", **schedule}}
        if image_size != IMAGE_SIZE:
            control_dir, control_name = ONECYCLE_DIR, f"onecycle_{IMAGE_SIZE}"
            config.update(candidate_config)
            candidate_name = f"onecycle_{image_size}"
            candidate_config = {"image_size": image_size}
        if change_onecycle_model:
            control_dir, control_name = onecycle_directory(image_size), f"onecycle_{image_size}"
            config.update(candidate_config)
            if attention_pool:
                model_factory, candidate_name = make_model_attention_pool, "attention_pool"
                candidate_config = {"attention_pool": {"score_kernel_size": 1, "initialization": "uniform"}}
            elif expanded_pool:
                control_dir, control_name = control_dir.with_name(f"{control_dir.name}_two_conv_stem"), "two_conv_stem"
                config["stem"] = TWO_CONV_STEM
                model_factory, candidate_name = make_model_expanded_pool, "expanded_pool"
                candidate_config = {"pool_projection": {"channels": EXPANDED_CHANNELS, "kernel_size": 1,
                                                         "batchnorm": True, "activation": "relu"}}
            else:
                model_factory, candidate_name = make_model_two_conv_stem, "two_conv_stem"
                candidate_config = {"stem": TWO_CONV_STEM}
    elif avgpool_3x3_mlp:
        control_dir, control_name = AVGPOOL_3X3_DIR, "avgpool_3x3"
        config.update(layer4_stride=1, avgpool_size=[3, 3])
        model_factory, candidate_name = make_model_avgpool_3x3_mlp, "avgpool_3x3_mlp"
        candidate_config = {"fc_hidden_features": 256, "fc_leaky_relu_slope": 0.01}
    elif mlp_batchnorm:
        control_dir, control_name = MLP_HEAD_DIR, "mlp_head"
        config.update(layer4_stride=1, fc_hidden_features=256)
        model_factory, candidate_name = make_model_mlp_batchnorm, "mlp_batchnorm"
        candidate_config = {"fc_batchnorm": True}
    elif mlp_head or avgpool_3x3:
        control_dir, control_name = LAYER4_STRIDE1_DIR, "layer4_stride1"
        config["layer4_stride"] = 1
        if avgpool_3x3:
            model_factory, candidate_name = make_model_avgpool_3x3, "avgpool_3x3"
            candidate_config = {"avgpool_size": [3, 3]}
        else:
            model_factory, candidate_name = make_model_mlp_head, "mlp_head"
            candidate_config = {"fc_hidden_features": 256}
    elif layer4_stride1:
        control_dir, control_name = OUTPUT_DIR, "no_maxpool"
        model_factory, candidate_name = make_model_layer4_stride1, "layer4_stride1"
        candidate_config = {"layer4_stride": 1}
    else:
        control_dir, control_name = REFERENCE_DIR / "checkpoints" / "pseudo", "original"
        model_factory, candidate_name = make_model, "no_maxpool"
        candidate_config = {}
    if candidate_config:
        control_config = json.loads((control_dir / "results.json").read_text())["config"]
        if control_config != config:
            raise ValueError("The control uses a different training configuration")
    config.update(candidate_config)
    control_path = control_dir / f"seed_{SEED}.pt"
    control_history = read_checkpoint(control_path)["metrics"]["val"]
    if len(control_history) < epochs:
        raise ValueError("The control must cover the requested epoch budget")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "results.json"
    checkpoint = output_dir / f"seed_{SEED}.pt"
    results = {"config": config, "stages": []}
    if path.is_file():
        results = json.loads(path.read_text())
        if results["config"] != config:
            raise ValueError("Saved configuration differs. Use a separate output directory.")
    elif checkpoint.exists():
        raise ValueError("Checkpoint is missing its experiment configuration")
    else:
        write_json(path, results)

    original, val, num_classes = load_data(data_dir, overfix_augmentation=True, image_size=image_size)
    val = cache_validation(val)
    pseudo_rows = load_generated(data_dir, REFERENCE_DIR)
    pseudo_dir = REFERENCE_DIR / "new_images"
    if image_size != IMAGE_SIZE:
        control_images = onecycle_directory(image_size) / "new_images"
        pseudo_dir = control_images if change_onecycle_model and control_images.is_dir() else output_dir / "new_images"
        replay_crops(data_dir, REFERENCE_DIR, pseudo_dir, pseudo_rows, image_size=image_size)
    pseudo = GeneratedFlowers(pseudo_rows, pseudo_dir, original.augmentation)
    train_loader = MixedBatchLoader(make_train_loader(original, SEED), pseudo)

    completed = {stage["epochs"] for stage in results["stages"]}
    if ensemble:
        if epochs != reference["epochs"] or epochs not in completed or not checkpoint.is_file():
            raise ValueError("The ensemble requires the completed seed 42 run at the reference epoch budget")
        seed_checkpoint = read_checkpoint(checkpoint)
        if len(seed_checkpoint["metrics"]["val"]) != epochs:
            raise ValueError("The seed 42 checkpoint does not match the reference epoch budget")
        if scheduler_factory is not None and seed_checkpoint["scheduler"]["last_epoch"] != schedule["total_steps"]:
            raise ValueError("The seed 42 checkpoint does not contain a complete OneCycleLR cycle")
        del seed_checkpoint
        if layer4_stride1 or onecycle:
            if two_conv_stem:
                prior_dir = onecycle_directory(image_size)
                prior_config = {key: value for key, value in config.items() if key != "stem"}
                prior_config["seeds"] = list(SEEDS)
            else:
                prior_dir = LAYER4_STRIDE1_DIR if onecycle else OUTPUT_DIR
                prior_config = {**reference, "maxpool": "identity"}
                if onecycle:
                    prior_config["layer4_stride"] = 1
            prior = json.loads((prior_dir / "ensemble_results.json").read_text())
            if prior["config"] != prior_config or prior["completed_seeds"] != list(SEEDS):
                raise ValueError("The reference ensemble uses a different training configuration")
            baseline = {"epochs_per_member": epochs, "ensemble": prior["ensemble"], "members": prior["members"]}
        else:
            baseline = next(stage for stage in reference_run["stages"] if stage["epochs_per_member"] == epochs)
        return train_ensemble(output_dir, original, pseudo, val, num_classes, device,
                              config={**config, "seeds": list(SEEDS)}, baseline=baseline,
                              model_factory=model_factory, scheduler_factory=scheduler_factory)

    milestones = [target for target in (60, 200) if target < epochs] + [epochs]
    print(f"Train: {len(original)} labeled + {len(pseudo)} pseudo-labeled · val: {len(val.dataset)}", flush=True)
    for target in milestones:
        if target in completed:
            continue
        train_member(SEED, original, val, num_classes=num_classes, end_epoch=target, path=checkpoint,
                     device=device, train_loader=train_loader, pseudo_loss_weight=PSEUDO_LOSS_WEIGHT,
                     model_factory=model_factory,
                     scheduler_factory=scheduler_factory)
        history = read_checkpoint(checkpoint)["metrics"]["val"]
        baseline = best_validation(control_history, target)
        candidate = best_validation(history, target)
        results["stages"].append({"epochs": target, "baseline": baseline, candidate_name: candidate})
        write_json(path, results)
        print(f"Epoch budget {target} · {control_name} {baseline[BEST_METRIC]:.2%} BA · "
              f"{candidate_name} {candidate[BEST_METRIC]:.2%} BA", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ResNet18 comparisons without its initial maxpool.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE, help="Use a different crop size with --onecycle.")
    parser.add_argument("--ensemble", action="store_true", help="Expand the completed seed 42 run to five models.")
    architecture = parser.add_mutually_exclusive_group()
    architecture.add_argument("--attention-pool", action="store_true", help="Test attention pooling with --onecycle.")
    architecture.add_argument("--two-conv-stem", action="store_true", help="Test two input convolutions with --onecycle.")
    architecture.add_argument("--expanded-pool", action="store_true", help="Test 2048 channels before pooling on the two-conv model.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--layer4-stride1", action="store_true", help="Compare with no downsampling at layer4.")
    mode.add_argument("--mlp-head", action="store_true", help="Test a two-layer classifier on the layer4 stride-1 model.")
    mode.add_argument("--mlp-batchnorm", action="store_true", help="Test BatchNorm1d before the classifier's ReLU.")
    mode.add_argument("--avgpool-3x3", action="store_true", help="Test spatial average pooling to a 3x3 grid.")
    mode.add_argument("--avgpool-3x3-mlp", action="store_true", help="Test a LeakyReLU classifier after AvgPool 3x3.")
    mode.add_argument("--onecycle", action="store_true", help="Test OneCycleLR with cosine decay on the layer4 stride-1 model.")
    args = parser.parse_args()
    onecycle_output = onecycle_directory(args.image_size)
    if args.attention_pool:
        onecycle_output = onecycle_output.with_name(f"{onecycle_output.name}_attention_pool")
    if args.two_conv_stem:
        onecycle_output = onecycle_output.with_name(f"{onecycle_output.name}_two_conv_stem")
    if args.expanded_pool:
        onecycle_output = onecycle_output.with_name(f"{onecycle_output.name}_two_conv_stem_expanded_pool")
    default_dir = next((path for enabled, path in (
        (args.layer4_stride1, LAYER4_STRIDE1_DIR), (args.mlp_head, MLP_HEAD_DIR),
        (args.mlp_batchnorm, MLP_BATCHNORM_DIR), (args.avgpool_3x3, AVGPOOL_3X3_DIR),
        (args.avgpool_3x3_mlp, AVGPOOL_3X3_MLP_DIR),
        (args.onecycle, onecycle_output),
    ) if enabled), OUTPUT_DIR)
    run(args.data_dir, args.output_dir or default_dir, epochs=args.epochs, ensemble=args.ensemble,
        layer4_stride1=args.layer4_stride1, mlp_head=args.mlp_head, mlp_batchnorm=args.mlp_batchnorm,
        avgpool_3x3=args.avgpool_3x3, avgpool_3x3_mlp=args.avgpool_3x3_mlp, onecycle=args.onecycle,
        image_size=args.image_size, attention_pool=args.attention_pool, two_conv_stem=args.two_conv_stem,
        expanded_pool=args.expanded_pool)
