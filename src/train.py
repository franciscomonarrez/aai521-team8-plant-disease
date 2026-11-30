"""Train one model on the PlantVillage split and score the best checkpoint.

Usage (from the repository root)::

    python -m src.train --model scratch_cnn --seed 0
    python -m src.train --model resnet50 --seed 0                  # full fine-tune
    python -m src.train --model resnet50 --linear-probe --seed 0   # frozen backbone
    python -m src.train --model resnet50 --split image_level --seed 0   # leakage check
    python -m src.train --model resnet50 --seed 0 --resume         # after a disconnect
    python -m src.train --model scratch_cnn --epochs 1 --limit-train 256 --limit-eval 128   # smoke test

Every run writes to ``<output-dir>/<run-name>/``:

- ``config.json``: the full set of options used.
- ``history.csv``: train loss/accuracy and val loss/accuracy/macro-F1 per epoch.
- ``best.pt``: weights from the epoch with the best val macro-F1.
- ``last.pt``: weights plus optimizer state, for ``--resume``.
- ``summary.json``: best epoch, best val scores, parameter count, run time.
- ``predictions/``: written by ``src.predict`` for val, test and PlantDoc.

Training recipe (same for every model, so they can be compared):

- AdamW with decoupled weight decay (not applied to biases or batch-norm
  weights), a one-epoch linear warm-up and cosine decay, stepped per batch.
- Cross-entropy with label smoothing 0.1 and class weights
  ``w_c = (N / (C * n_c)) ** 0.5``, normalized to mean 1. The square root
  softens plain inverse-frequency weights, which over-correct a 36x imbalance.
- The epoch with the best val macro-F1 is kept, and training stops early
  after ``--patience`` epochs without improvement.
- Mixed precision on GPU (bfloat16 on A100/L4, float16 with loss scaling on T4).
- Pretrained models train the new head alone for ``--freeze-epochs`` epochs
  first, so a randomly initialized head does not send large gradients into
  the pretrained backbone. The backbone then uses a 10x smaller learning rate.

AI assistance disclosure: this file was drafted with help from Claude
(Anthropic) and reviewed by the team.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data.dataset import PlantDiseaseDataset, build_transforms
from src.data.labels import NUM_CLASSES, PLANTVILLAGE_CLASSES
from src.data.paths import PROJECT_ROOT
from src.models import (
    MODEL_NAMES,
    build_model,
    count_parameters,
    freeze_frozen_batchnorm,
    set_backbone_trainable,
)
from src.predict import (
    EVAL_SPLITS,
    SPLIT_FILES,
    autocast_context,
    autocast_dtype,
    collect_logits,
    default_num_workers,
    make_eval_loader,
    pick_device,
    run_predictions,
    split_csv,
)

# Per-model defaults. Anything passed on the command line wins.
PRESETS: dict[str, dict] = {
    "scratch_cnn": {
        "epochs": 15,
        "batch_size": 64,
        "lr": 1e-3,
        "head_lr": 1e-3,
        "weight_decay": 0.05,
        "warmup_epochs": 1,
        "freeze_epochs": 0,
        "patience": 4,
        "dropout": 0.3,
    },
    "resnet50": {
        "epochs": 8,
        "batch_size": 64,
        "lr": 1e-4,  # backbone
        "head_lr": 1e-3,  # new 38-class layer
        "weight_decay": 0.05,
        "warmup_epochs": 1,
        "freeze_epochs": 1,
        "patience": 3,
        "dropout": 0.2,
    },
}
# A linear probe trains only the head on top of frozen ImageNet features.
LINEAR_PROBE_OVERRIDES: dict = {"epochs": 6, "head_lr": 1e-3, "patience": 3}


@dataclass
class TrainConfig:
    model: str
    seed: int
    run_name: str
    output_dir: str
    split: str
    linear_probe: bool
    pretrained: bool
    epochs: int
    batch_size: int
    lr: float
    head_lr: float
    weight_decay: float
    warmup_epochs: int
    freeze_epochs: int
    patience: int
    dropout: float
    label_smoothing: float
    class_weight_power: float
    num_workers: int
    amp: bool
    limit_train: int | None
    limit_eval: int | None


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch.

    cuDNN autotuning stays on for speed, so GPU runs are repeatable only up
    to small numerical differences; that is why we report mean +/- std over
    several seeds.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def class_weights(
    targets: list[int],
    power: float,
    num_classes: int = NUM_CLASSES,
    allow_missing: bool = False,
) -> torch.Tensor:
    """Inverse-frequency class weights raised to ``power`` and scaled to mean 1.

    ``power=0`` gives equal weights, ``power=1`` plain inverse frequency.
    ``allow_missing`` is for small smoke-test subsets that may lack a class;
    such classes are counted as having one image.
    """
    counts = np.bincount(np.asarray(targets), minlength=num_classes).astype(np.float64)
    if (counts == 0).any():
        if not allow_missing:
            missing = [PLANTVILLAGE_CLASSES[i] for i in np.flatnonzero(counts == 0)]
            raise ValueError(f"Training data has no images for: {', '.join(missing)}")
        counts = np.maximum(counts, 1.0)
    weights = (counts.sum() / (num_classes * counts)) ** power
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def _subset(dataset: PlantDiseaseDataset, limit: int | None, seed: int):
    """Random subset of ``limit`` images (for smoke tests), or the full dataset."""
    if limit is None or limit >= len(dataset):
        return dataset
    rng = np.random.default_rng(seed)
    return Subset(dataset, rng.choice(len(dataset), size=limit, replace=False).tolist())


def build_loaders(config: TrainConfig, device: torch.device) -> tuple[DataLoader, DataLoader, list[int]]:
    train_set = PlantDiseaseDataset(split_csv("train", config.split), transform=build_transforms("train"))
    val_set = PlantDiseaseDataset(split_csv("val", config.split), transform=build_transforms("val"))
    train_targets = train_set.targets
    train_data = _subset(train_set, config.limit_train, config.seed)
    if isinstance(train_data, Subset):
        train_targets = [train_set.targets[i] for i in train_data.indices]
    val_data = _subset(val_set, config.limit_eval, config.seed)

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config.num_workers > 0,
        drop_last=True,  # a final batch of one image breaks batch norm
        generator=generator,
    )
    val_loader = make_eval_loader(val_data, config.batch_size * 2, config.num_workers, device)
    return train_loader, val_loader, train_targets


def build_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    """AdamW with separate groups for backbone/head and decay/no-decay.

    Weight decay is skipped for biases and batch-norm weights (1-D tensors):
    shrinking them toward zero does not regularize the model in a useful way.
    Frozen parameters are included; they get no gradient, so AdamW skips them
    until they are unfrozen.
    """
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        is_head = name.startswith("fc.")
        decay = parameter.ndim > 1
        groups.setdefault((is_head, decay), []).append(parameter)
    param_groups = []
    for (is_head, decay), params in groups.items():
        param_groups.append(
            {
                "params": params,
                "lr": config.head_lr if is_head else config.lr,
                "weight_decay": config.weight_decay if decay else 0.0,
            }
        )
    return torch.optim.AdamW(param_groups)


def warmup_cosine(total_steps: int, warmup_steps: int):
    """LR multiplier: linear warm-up to 1, then cosine decay to 0."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return factor


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    log_every: int = 100,
) -> dict[str, float]:
    model.train()
    freeze_frozen_batchnorm(model)
    total_loss, correct, seen = 0.0, 0, 0
    start = time.time()
    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.contiguous(memory_format=torch.channels_last)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp_dtype):
            logits = model(images)
            loss = criterion(logits, targets)
        # The scaler only does something for float16 (T4); it is disabled otherwise.
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        batch = targets.size(0)
        total_loss += loss.item() * batch
        correct += (logits.argmax(dim=1) == targets).sum().item()
        seen += batch
        if log_every and step % log_every == 0:
            rate = seen / (time.time() - start)
            print(
                f"    step {step}/{len(loader)}  loss {total_loss / seen:.4f}  "
                f"acc {correct / seen:.4f}  {rate:.0f} img/s",
                flush=True,
            )
    return {"train_loss": total_loss / seen, "train_acc": correct / seen}


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    logits, targets = collect_logits(model, loader, device, amp_dtype)
    loss = criterion(torch.from_numpy(logits), torch.from_numpy(targets)).item()
    preds = logits.argmax(axis=1)
    return {
        "val_loss": loss,
        "val_acc": float((preds == targets).mean()),
        "val_macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
    }


def _save(obj: dict, path: Path) -> None:
    """Write to a temporary file first so a disconnect cannot leave a half-written checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(config: TrainConfig) -> dict:
    run_dir = Path(config.output_dir) / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"

    set_seed(config.seed)
    device = pick_device()
    amp_dtype = autocast_dtype(device) if config.amp else None
    print(f"Run {config.run_name} on {device} (mixed precision: {amp_dtype})", flush=True)

    train_loader, val_loader, train_targets = build_loaders(config, device)
    model = build_model(config.model, pretrained=config.pretrained, dropout=config.dropout).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    weights = class_weights(
        train_targets, config.class_weight_power, allow_missing=config.limit_train is not None
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=config.label_smoothing)
    # Validation loss is computed on the CPU from collected logits.
    val_criterion = nn.CrossEntropyLoss(weight=weights.cpu(), label_smoothing=config.label_smoothing)
    optimizer = build_optimizer(model, config)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        warmup_cosine(config.epochs * steps_per_epoch, config.warmup_epochs * steps_per_epoch),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)

    history: list[dict] = []
    start_epoch, best_f1, stale_epochs, elapsed = 1, -1.0, 0, 0.0
    if last_path.is_file():
        if not getattr(config, "_resume", False):
            raise FileExistsError(f"{last_path} exists. Pass --resume to continue or choose another --run-name.")
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_f1, stale_epochs = state["history"], state["best_f1"], state["stale_epochs"]
        elapsed = state.get("elapsed", 0.0)
        start_epoch = state["epoch"] + 1
        torch.set_rng_state(state["rng_torch"])
        print(f"Resumed from epoch {state['epoch']} (best val macro-F1 {best_f1:.4f})", flush=True)

    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    parameters = count_parameters(model)
    print(f"Parameters: {parameters['total']:,}", flush=True)

    for epoch in range(start_epoch, config.epochs + 1):
        if stale_epochs >= config.patience:
            break
        # Backbone frozen for the whole linear probe, or for the first
        # freeze_epochs of a fine-tune.
        frozen = config.linear_probe or epoch <= config.freeze_epochs
        set_backbone_trainable(model, not frozen)
        lr_at_start = optimizer.param_groups[0]["lr"]
        epoch_start = time.time()
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device, amp_dtype
        )
        val_stats = validate(model, val_loader, val_criterion, device, amp_dtype)
        seconds = time.time() - epoch_start
        elapsed += seconds
        row = {
            "epoch": epoch,
            "backbone_frozen": frozen,
            "lr_backbone": lr_at_start,
            **train_stats,
            **val_stats,
            "seconds": round(seconds, 1),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        improved = val_stats["val_macro_f1"] > best_f1
        if improved:
            best_f1, stale_epochs = val_stats["val_macro_f1"], 0
            _save(
                {
                    "model": model.state_dict(),
                    "model_name": config.model,
                    "classes": list(PLANTVILLAGE_CLASSES),
                    "epoch": epoch,
                    "val": val_stats,
                    "config": asdict(config),
                },
                best_path,
            )
        else:
            stale_epochs += 1
        print(
            f"Epoch {epoch}/{config.epochs}{' [head only]' if frozen else ''}  "
            f"train loss {train_stats['train_loss']:.4f} acc {train_stats['train_acc']:.4f}  |  "
            f"val loss {val_stats['val_loss']:.4f} acc {val_stats['val_acc']:.4f} "
            f"macro-F1 {val_stats['val_macro_f1']:.4f}{'  *best*' if improved else ''}  "
            f"({seconds:.0f}s)",
            flush=True,
        )
        _save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "history": history,
                "best_f1": best_f1,
                "stale_epochs": stale_epochs,
                "elapsed": elapsed,
                "rng_torch": torch.get_rng_state(),
            },
            last_path,
        )
        if stale_epochs >= config.patience:
            print(f"Stopping early: no val macro-F1 gain for {config.patience} epochs.", flush=True)

    best = max(history, key=lambda r: r["val_macro_f1"])
    summary = {
        "run_name": config.run_name,
        "model": config.model,
        "linear_probe": config.linear_probe,
        "split": config.split,
        "seed": config.seed,
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "best_val_macro_f1": best["val_macro_f1"],
        "best_val_acc": best["val_acc"],
        "parameters": parameters["total"],
        "train_minutes": round(elapsed / 60, 1),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else device.type,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Best epoch {best['epoch']}: val macro-F1 {best['val_macro_f1']:.4f}", flush=True)
    return summary


def experiment_name(model: str, linear_probe: bool, split: str) -> str:
    """Name shared by all seeds of one setup, e.g. ``resnet50_lp`` or ``resnet50_imagelevel``."""
    name = model + ("_lp" if linear_probe else "")
    return name + ("_imagelevel" if split == "image_level" else "")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", default=None, help="default: <experiment>_seed<seed>")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "runs"))
    parser.add_argument("--split", default="leaf", choices=sorted(SPLIT_FILES))
    parser.add_argument("--linear-probe", action="store_true", help="freeze the backbone for the whole run")
    parser.add_argument("--no-pretrained", action="store_true", help="random init instead of ImageNet weights")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt in the run folder")
    # Defaults of None mean "use the model's preset".
    for flag, kind in [
        ("epochs", int),
        ("batch-size", int),
        ("lr", float),
        ("head-lr", float),
        ("weight-decay", float),
        ("warmup-epochs", int),
        ("freeze-epochs", int),
        ("patience", int),
        ("dropout", float),
    ]:
        parser.add_argument(f"--{flag}", type=kind, default=None)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--class-weight-power", type=float, default=0.5, help="0 = no class weights")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true", help="train in full float32")
    parser.add_argument("--limit-train", type=int, default=None, help="random subset size, for smoke tests")
    parser.add_argument("--limit-eval", type=int, default=None, help="random val subset size, for smoke tests")
    parser.add_argument("--no-predict", action="store_true", help="skip scoring val/test/PlantDoc at the end")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    settings = dict(PRESETS[args.model])
    if args.linear_probe:
        if args.model == "scratch_cnn":
            raise ValueError("A linear probe needs a pretrained backbone; scratch_cnn has none.")
        settings.update(LINEAR_PROBE_OVERRIDES)
    for key in settings:
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    pretrained = args.model != "scratch_cnn" and not args.no_pretrained
    config = TrainConfig(
        model=args.model,
        seed=args.seed,
        run_name=args.run_name or f"{experiment_name(args.model, args.linear_probe, args.split)}_seed{args.seed}",
        output_dir=args.output_dir,
        split=args.split,
        linear_probe=args.linear_probe,
        pretrained=pretrained,
        label_smoothing=args.label_smoothing,
        class_weight_power=args.class_weight_power,
        num_workers=default_num_workers() if args.num_workers is None else args.num_workers,
        amp=not args.no_amp,
        limit_train=args.limit_train,
        limit_eval=args.limit_eval,
        **settings,
    )
    config._resume = args.resume  # not saved in config.json
    return config


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = config_from_args(args)
    train(config)
    if not args.no_predict:
        run_dir = Path(config.output_dir) / config.run_name
        run_predictions(run_dir / "best.pt", EVAL_SPLITS, num_workers=config.num_workers)


if __name__ == "__main__":
    main()
