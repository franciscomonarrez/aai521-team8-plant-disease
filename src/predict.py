"""Score a trained checkpoint on val, test and PlantDoc and save predictions.

Usage (from the repository root)::

    python -m src.predict --checkpoint outputs/runs/resnet50_seed0/best.pt
    python -m src.predict --checkpoint .../best.pt --splits test plantdoc

For each split this writes, next to the checkpoint (or to ``--output-dir``):

- ``predictions/<split>.csv``: one row per image with ``path, label,
  label_idx, pred, pred_idx, correct`` and the 38 raw scores ``logit_00`` ...
  ``logit_37`` (column order follows ``PLANTVILLAGE_CLASSES``). PlantDoc rows
  also have ``pred_27`` / ``pred_27_idx``: the best class among the 27 that
  PlantDoc contains.
- ``predictions/<split>_per_class.csv``: precision, recall, F1 and support.
- ``predictions/metrics.json``: summary metrics for every split. PlantDoc is
  scored twice: ``plantdoc`` (38-way, the model may pick any class) and
  ``plantdoc_27`` (restricted to PlantDoc's 27 classes).

AI assistance disclosure: this file was drafted with help from Claude
(Anthropic) and reviewed by the team.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import PlantDiseaseDataset, build_transforms
from src.data.labels import NUM_CLASSES, PLANTVILLAGE_CLASSES
from src.data.paths import SPLITS_DIR
from src.metrics import classification_metrics, per_class_report, restrict_logits
from src.models import build_model

# CSV file for each evaluation split under each split scheme. "leaf" is the
# leaf-grouped split we report; "image_level" is the old leaky split, kept
# to measure how much the leakage inflates scores.
SPLIT_FILES: dict[str, dict[str, str]] = {
    "leaf": {"train": "train.csv", "val": "val.csv", "test": "test.csv"},
    "image_level": {
        "train": "train_imagelevel.csv",
        "val": "val_imagelevel.csv",
        "test": "test_imagelevel.csv",
    },
}
PLANTDOC_FILE = "plantdoc_test.csv"
EVAL_SPLITS = ("val", "test", "plantdoc")


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_dtype(device: torch.device) -> torch.dtype | None:
    """Mixed-precision dtype: bfloat16 on Ampere+ GPUs (A100, L4), float16 on older (T4)."""
    if device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def autocast_context(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def split_csv(split: str, scheme: str = "leaf", splits_dir: Path = SPLITS_DIR) -> Path:
    if split == "plantdoc":
        return Path(splits_dir) / PLANTDOC_FILE
    return Path(splits_dir) / SPLIT_FILES[scheme][split]


def default_num_workers() -> int:
    return min(8, os.cpu_count() or 1)


def make_eval_loader(dataset, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
    )


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over a loader and return (logits, targets) as numpy arrays."""
    model.eval()
    all_logits, all_targets = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.contiguous(memory_format=torch.channels_last)
        with autocast_context(device, amp_dtype):
            logits = model(images)
        all_logits.append(logits.float().cpu())
        all_targets.append(targets)
    return torch.cat(all_logits).numpy(), torch.cat(all_targets).numpy()


def load_model_from_checkpoint(path: str | Path, device: torch.device) -> tuple[nn.Module, dict]:
    """Rebuild the model saved by ``src.train`` and load its weights."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if list(checkpoint["classes"]) != list(PLANTVILLAGE_CLASSES):
        raise ValueError(f"{path} was trained with a different class order")
    # pretrained=False: the weights come from the checkpoint, not ImageNet.
    model = build_model(checkpoint["model_name"], num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model, checkpoint


def _predictions_frame(dataset: PlantDiseaseDataset, logits: np.ndarray, targets: np.ndarray) -> pd.DataFrame:
    pred_idx = logits.argmax(axis=1)
    frame = pd.DataFrame(
        {
            "path": dataset.paths,
            "label": [PLANTVILLAGE_CLASSES[i] for i in targets],
            "label_idx": targets,
            "pred": [PLANTVILLAGE_CLASSES[i] for i in pred_idx],
            "pred_idx": pred_idx,
            "correct": pred_idx == targets,
        }
    )
    logit_columns = pd.DataFrame(logits, columns=[f"logit_{i:02d}" for i in range(logits.shape[1])])
    return pd.concat([frame, logit_columns], axis=1)


def evaluate_split(
    model: nn.Module,
    split: str,
    csv_path: Path,
    output_dir: Path,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int | None = None,
) -> dict[str, dict]:
    """Predict one split, write its CSVs and return its metrics."""
    if num_workers is None:
        num_workers = default_num_workers()
    dataset = PlantDiseaseDataset(csv_path, transform=build_transforms("plantdoc" if split == "plantdoc" else "val"))
    loader = make_eval_loader(dataset, batch_size, num_workers, device)
    logits, targets = collect_logits(model, loader, device, autocast_dtype(device))

    frame = _predictions_frame(dataset, logits, targets)
    results = {split: classification_metrics(targets, logits)}
    if split == "plantdoc":
        allowed = np.unique(targets)
        restricted = restrict_logits(logits, allowed)
        pred_27 = restricted.argmax(axis=1)
        frame.insert(6, "pred_27", [PLANTVILLAGE_CLASSES[i] for i in pred_27])
        frame.insert(7, "pred_27_idx", pred_27)
        results["plantdoc_27"] = classification_metrics(targets, restricted)

    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / f"{split}.csv", index=False, float_format="%.5g")
    per_class_report(targets, logits.argmax(axis=1)).to_csv(
        output_dir / f"{split}_per_class.csv", index=False, float_format="%.4f"
    )
    return results


def run_predictions(
    checkpoint_path: str | Path,
    splits: tuple[str, ...] = EVAL_SPLITS,
    output_dir: str | Path | None = None,
    batch_size: int = 128,
    num_workers: int | None = None,
    splits_dir: Path = SPLITS_DIR,
) -> dict[str, dict]:
    """Score a checkpoint on several splits and write ``metrics.json``."""
    checkpoint_path = Path(checkpoint_path)
    out = Path(output_dir) if output_dir is not None else checkpoint_path.parent / "predictions"
    device = pick_device()
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device)
    scheme = checkpoint.get("config", {}).get("split", "leaf")

    metrics: dict[str, dict] = {}
    metrics_path = out / "metrics.json"
    if metrics_path.is_file():
        # Keep scores for splits that are not being re-run.
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for split in splits:
        csv_path = split_csv(split, scheme, splits_dir)
        print(f"Scoring {split} ({csv_path.name}) ...", flush=True)
        results = evaluate_split(model, split, csv_path, out, device, batch_size, num_workers)
        for name, values in results.items():
            metrics[name] = values
            print(
                f"  {name:12s} acc {values['accuracy']:.4f}  macro-F1 {values['macro_f1']:.4f}  "
                f"bal-acc {values['balanced_accuracy']:.4f}  top-5 {values['top5_accuracy']:.4f}",
                flush=True,
            )
    metrics["checkpoint"] = {
        "path": str(checkpoint_path),
        "model_name": checkpoint["model_name"],
        "epoch": checkpoint.get("epoch"),
        "split": scheme,
        "classes": list(PLANTVILLAGE_CLASSES),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="best.pt written by src.train")
    parser.add_argument("--splits", nargs="+", default=list(EVAL_SPLITS), choices=EVAL_SPLITS)
    parser.add_argument("--output-dir", default=None, help="default: <checkpoint dir>/predictions")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_predictions(args.checkpoint, tuple(args.splits), args.output_dir, args.batch_size, args.num_workers)


if __name__ == "__main__":
    main()
