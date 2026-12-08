"""Classification metrics shared by training and evaluation.

PlantVillage is imbalanced (5,507 citrus-greening images vs 152 healthy
potato), so accuracy alone can hide poor recall on small classes. We report
macro-F1 (the unweighted mean of per-class F1) and balanced accuracy (the
mean of per-class recall) next to accuracy.

PlantDoc only has 27 of the 38 classes. Scores are computed over the classes
that actually occur in ``y_true``; a prediction of a class that is absent
from the test set still counts as a miss for the true class.

AI assistance disclosure: this file was drafted with help from Claude
(Anthropic) and reviewed by the team.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from src.data.labels import PLANTVILLAGE_CLASSES


def crop_of(label: str) -> str:
    """Crop part of a PlantVillage class name, e.g. ``Tomato___Leaf_Mold`` -> ``Tomato``."""
    return label.split("___")[0]


def classification_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    """Accuracy, macro-F1, balanced accuracy, top-5 and crop accuracy."""
    y_true = np.asarray(y_true)
    y_pred = logits.argmax(axis=1)
    present = np.unique(y_true)
    _, recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present, zero_division=0
    )
    top5 = np.argsort(-logits, axis=1)[:, :5]
    crops = np.array([crop_of(name) for name in PLANTVILLAGE_CLASSES])
    return {
        "n": int(len(y_true)),
        "n_classes": int(len(present)),
        "accuracy": float((y_pred == y_true).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)
        ),
        "balanced_accuracy": float(recall.mean()),
        "top5_accuracy": float((top5 == y_true[:, None]).any(axis=1).mean()),
        # Right crop, regardless of disease: separates "wrong plant" errors
        # from "right plant, wrong disease" errors.
        "crop_accuracy": float((crops[y_pred] == crops[y_true]).mean()),
    }


def restrict_logits(logits: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Set logits of classes outside ``allowed`` to -inf.

    Used to score PlantDoc as a 27-way problem: the model can only pick one
    of the classes that the test set contains.
    """
    restricted = np.full_like(logits, -np.inf)
    restricted[:, allowed] = logits[:, allowed]
    return restricted


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Precision, recall, F1 and support for every class present in ``y_true``."""
    present = np.unique(y_true)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=present, zero_division=0
    )
    return pd.DataFrame(
        {
            "label": [PLANTVILLAGE_CLASSES[i] for i in present],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
