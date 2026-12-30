from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms

from .settings import MEAN, STD
ARCHITECTURES = ("baseline", "efficientnet_b0")


class BaselineCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        blocks = []
        channels = 3
        for width in (32, 64, 96, 160):
            blocks.extend([
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
            channels = width
        self.features = nn.Sequential(*blocks)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(channels, classes))

    def forward(self, inputs):
        return self.classifier(self.avgpool(self.features(inputs)).flatten(1))


def build_model(architecture, classes, pretrained=False):
    if architecture == "baseline":
        return BaselineCNN(classes)
    if architecture == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
        return model
    raise ValueError(f"Unsupported architecture: {architecture}")


def image_transform(size, training=False):
    steps = []
    if training:
        steps.extend([
            transforms.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomRotation(20, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.23, contrast=0.15, saturation=0.12),
        ])
    else:
        steps.append(transforms.Resize((size, size), antialias=True))
    return transforms.Compose([*steps, transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def save_model(path, model, architecture, classes, image_size, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({
        "architecture": architecture,
        "classes": list(classes),
        "image_size": image_size,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        **metadata,
    }, temporary)
    temporary.replace(path)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["architecture"], len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint
