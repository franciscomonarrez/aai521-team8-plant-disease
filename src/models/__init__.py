"""Model definitions for the plant-disease classifier."""

from src.models.factory import (
    MODEL_NAMES,
    build_model,
    count_parameters,
    freeze_frozen_batchnorm,
    set_backbone_trainable,
)
from src.models.scratch_cnn import LeafCNN

__all__ = [
    "MODEL_NAMES",
    "LeafCNN",
    "build_model",
    "count_parameters",
    "freeze_frozen_batchnorm",
    "set_backbone_trainable",
]
