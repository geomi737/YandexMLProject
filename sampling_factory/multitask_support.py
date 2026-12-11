"""Standalone data and ResNet helpers for the team multitask recipe.

The backbone and RGB preprocessing follow best_current/example.ipynb.
The schedule constants match the tracked sampling_factory experiment configs.
"""

import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.models.resnet import BasicBlock, ResNet
from torchvision.transforms.functional import pil_to_tensor

BATCH_SIZE = 24
BEST_METRIC = "Recall macro"
LEARNING_RATE = 0.001
PADDING = (124, 116, 104)
SAMPLING_POWER = 0.75
STEPS_PER_EPOCH = 32


class Flowers(Dataset):
    def __init__(self, frame, image_dir, augmentation=None, *, image_size=112):
        self.ids = frame.Id.tolist()
        self.targets = frame.Target.tolist() if "Target" in frame else self.ids
        self.augmentation = augmentation
        self.images = []
        for image_id in self.ids:
            with Image.open(image_dir / f"{image_id}.jpg") as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                self.images.append(
                    ImageOps.pad(
                        rgb,
                        (image_size, image_size),
                        method=Image.Resampling.BILINEAR,
                        color=PADDING,
                    )
                )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image = self.images[index]
        if self.augmentation is not None:
            image = self.augmentation(image)
        pixels = pil_to_tensor(image).float().div_(127.5).sub_(1.0)
        return pixels, self.targets[index]


def cache_validation(loader):
    images, targets = zip(*loader)
    dataset = TensorDataset(torch.cat(images), torch.cat(targets))
    return DataLoader(dataset, batch_size=loader.batch_size)


def write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8")
    temporary.replace(path)


class BasicBlockWithDropout(BasicBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dropout = nn.Dropout()

    def forward(self, images):
        return self.dropout(super().forward(images))


def make_model_pool_after_each_layer(num_classes, seed, *, dropout):
    torch.manual_seed(seed)
    model = ResNet(BasicBlockWithDropout, [2, 2, 2, 2], num_classes=num_classes)

    with torch.random.fork_rng(devices=[]):
        first = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        second = nn.Conv2d(32, 64, 3, padding=1, bias=False)
        for conv in (first, second):
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
        model.conv1 = nn.Sequential(first, nn.BatchNorm2d(32), nn.ReLU(inplace=True), second)

    model.maxpool = nn.Identity()
    for stage in (model.layer2, model.layer3, model.layer4):
        block = stage[0]
        block.stride = 1
        block.conv1.stride = (1, 1)
        block.downsample[0].stride = (1, 1)
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        stage.add_module("avgpool", nn.AvgPool2d(kernel_size=2, stride=2))
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = dropout
    return model
