"""A small CNN trained from scratch: the project's baseline model.

The network is five VGG-style blocks followed by global average pooling and a
linear classifier. Each block applies two 3x3 convolutions (each followed by
batch normalization and ReLU) and then halves the spatial size with 2x2 max
pooling, so a 224x224 input becomes a 7x7 feature map with 512 channels:

    224 -> 112 -> 56 -> 28 -> 14 -> 7   (spatial size)
      3 ->  32 -> 64 -> 128 -> 256 -> 512   (channels)

Global average pooling turns the 7x7x512 map into a 512-vector, so the
classifier has 512 * 38 weights instead of the 25,088 * 38 a flattened map
would need. The model has about 4.7M parameters, a fifth of ResNet50.

AI assistance disclosure: this file was drafted with help from Claude
(Anthropic) and reviewed by the team.
"""

from __future__ import annotations

import torch
from torch import nn

from src.data.labels import NUM_CLASSES

DEFAULT_WIDTHS: tuple[int, ...] = (32, 64, 128, 256, 512)


class ConvBlock(nn.Sequential):
    """Two conv-BN-ReLU layers followed by 2x2 max pooling."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            # bias=False because batch normalization adds its own shift.
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )


class LeafCNN(nn.Module):
    """Baseline CNN for 224x224 RGB leaf images.

    Args:
        num_classes: Number of output classes (38 PlantVillage classes).
        widths: Output channels of each block. Each block halves the spatial
            size, so five blocks take 224 px down to 7 px.
        dropout: Dropout probability before the final linear layer.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        widths: tuple[int, ...] = DEFAULT_WIDTHS,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        blocks = []
        in_channels = 3
        for out_channels in widths:
            blocks.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        # Named "fc" like torchvision's ResNet so the training code can find
        # the classifier head the same way for every model.
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_channels, num_classes))
        self._init_weights()

    def _init_weights(self) -> None:
        # He (Kaiming) initialization suits ReLU networks: it keeps the
        # variance of activations roughly constant from layer to layer.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(self.features(x)))
