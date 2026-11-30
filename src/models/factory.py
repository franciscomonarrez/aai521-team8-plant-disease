"""Build models by name and split their parameters into backbone and head.

Every model exposes its classifier as ``model.fc`` so the training code can
treat them the same way: the head gets a higher learning rate, and for a
linear probe everything except the head is frozen.

To add a model, write a builder that returns a module with an ``fc`` head
and add it to ``_BUILDERS``.

AI assistance disclosure: this file was drafted with help from Claude
(Anthropic) and reviewed by the team.
"""

from __future__ import annotations

from collections.abc import Callable

from torch import nn
from torchvision import models

from src.data.labels import NUM_CLASSES
from src.models.scratch_cnn import LeafCNN


def _scratch_cnn(num_classes: int, pretrained: bool, dropout: float) -> nn.Module:
    if pretrained:
        raise ValueError("scratch_cnn has no pretrained weights; pass pretrained=False")
    return LeafCNN(num_classes=num_classes, dropout=dropout)


def _resnet50(num_classes: int, pretrained: bool, dropout: float) -> nn.Module:
    # IMAGENET1K_V2 is torchvision's improved ResNet50 recipe (80.9% ImageNet
    # top-1). The 1000-class ImageNet layer is replaced by a 38-class one.
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    return model


_BUILDERS: dict[str, Callable[[int, bool, float], nn.Module]] = {
    "scratch_cnn": _scratch_cnn,
    "resnet50": _resnet50,
}

MODEL_NAMES: tuple[str, ...] = tuple(_BUILDERS)
PRETRAINED_BY_DEFAULT: dict[str, bool] = {"scratch_cnn": False, "resnet50": True}


def build_model(
    name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool | None = None,
    dropout: float = 0.2,
) -> nn.Module:
    """Return the named model with a fresh ``num_classes``-way head."""
    if name not in _BUILDERS:
        raise ValueError(f"Unknown model {name!r}. Choose from: {', '.join(MODEL_NAMES)}")
    if pretrained is None:
        pretrained = PRETRAINED_BY_DEFAULT[name]
    return _BUILDERS[name](num_classes, pretrained, dropout)


def head_parameter_names(model: nn.Module) -> set[str]:
    """Names of the classifier-head parameters (everything under ``fc``)."""
    return {name for name, _ in model.named_parameters() if name.startswith("fc.")}


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze every parameter outside the classifier head."""
    head = head_parameter_names(model)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = trainable or name in head


def freeze_frozen_batchnorm(model: nn.Module) -> None:
    """Put batch-norm layers whose weights are frozen into eval mode.

    Call after ``model.train()``. A frozen backbone should keep using its
    ImageNet running statistics; in train mode batch norm would keep updating
    them from our batches even though the weights cannot change.
    """
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in module.parameters()):
                module.eval()


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
