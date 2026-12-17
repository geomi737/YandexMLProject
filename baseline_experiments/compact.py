from torch import nn


def compact_model(n_classes):
    from torchvision.models.resnet import BasicBlock

    channels = [32, 64, 128, 256]
    layers = [
        nn.PixelUnshuffle(2),
        nn.Conv2d(12, channels[0], 3, padding=1, bias=False),
        nn.BatchNorm2d(channels[0]),
        nn.ReLU(inplace=True),
    ]
    previous = channels[0]
    for width in channels:
        stride = 1 if width == previous else 2
        projection = None if stride == 1 else nn.Sequential(
            nn.Conv2d(previous, width, 1, stride=stride, bias=False),
            nn.BatchNorm2d(width),
        )
        layers.extend([BasicBlock(previous, width, stride, projection), BasicBlock(width, width)])
        previous = width
    layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(previous, n_classes)])
    return nn.Sequential(*layers)
