"""A compact conventional CNN, the opponent of the Vision Transformer."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .vit import check_images


class WaferCNN(nn.Module):
    """Four times convolution, BatchNorm, ReLU, with max pooling in between, then the average over the image."""

    def __init__(self, *, image_size: int = 64, channels: int = 3, num_classes: int = 9, widths: Sequence[int] = (32, 64, 128, 256)):
        super().__init__()
        self.image_size, self.channels = image_size, channels
        layers: list[nn.Module] = []
        for i, (before, after) in enumerate(zip((channels, *widths), widths)):
            layers += [nn.MaxPool2d(2)] if i else []
            layers += [nn.Conv2d(before, after, 3, padding=1, bias=False), nn.BatchNorm2d(after), nn.ReLU()]
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(widths[-1], num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        check_images(images, self.channels, self.image_size)
        return self.classifier(self.features(images).mean(dim=(2, 3)))
