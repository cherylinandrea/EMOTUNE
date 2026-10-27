"""Train the EfficientNetV2-S emotion classifier on FER2013.

Usage (from the ml/ directory, with the ML virtual environment active):

    python -m src.train --data-csv data/fer2013.csv --epochs 20

Run `python -m src.train --help` for all options.

Reproducibility notes:
- A fixed random seed (default 42) seeds Python's `random`, NumPy, and
  PyTorch (CPU and CUDA) at the start of the run.
- The FER2013 Training/PublicTest/PrivateTest split is used as-is
  (see dataset.py) — no random re-splitting of the data.
- Class imbalance is handled with class-weighted cross-entropy: each
  class's weight is inversely proportional to its frequency in the
  training set. This is the standard first approach for a moderately
  imbalanced 7-class problem like FER2013's "disgust" being rare, and
  it keeps the pipeline simple (a single, well-understood loss
  function) as required for this step. More elaborate approaches
  (focal loss, oversampling, etc.) are left for later tuning.
- The device is selected automatically: CUDA if available, else CPU.
  Training does not require a GPU; it will simply be slower on CPU.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import FER2013Dataset
from .labels import EMOTION_CLASSES, NUM_CLASSES
from .model import build_model
from .transforms import DEFAULT_IMAGE_SIZE, build_eval_transforms, build_train_transforms


@dataclass
class TrainConfig:
    data_csv: str = "data/fer2013.csv"
    output_dir: str = "checkpoints"
    image_size: int = DEFAULT_IMAGE_SIZE
    batch_size: int = 64
    epochs: int = 20
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    seed: int = 42
    pretrained: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_class_weights(counts: np.ndarray) -> torch.Tensor:
    """Inverse-frequency class weights, normalized to mean 1.0."""
    counts = counts.astype(np.float64)
    counts[counts == 0] = 1.0  # guard against division by zero on a broken CSV
    weights = 1.0 / counts
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer, device, train: bool) -> tuple[float, float]:
    model.train(mode=train)
    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def train(config: TrainConfig) -> None:
    set_seed(config.seed)
    device = get_device()
    print(f"Using device: {device}")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = FER2013Dataset(
        config.data_csv, split="train", transform=build_train_transforms(config.image_size)
    )
    val_ds = FER2013Dataset(
        config.data_csv, split="val", transform=build_eval_transforms(config.image_size)
    )

    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers,
    )

    class_weights = compute_class_weights(train_ds.class_counts()).to(device)
    print("Class weights (inverse frequency, mean-normalized):")
    for name, w in zip(EMOTION_CLASSES, class_weights.tolist()):
        print(f"  {name:10s}: {w:.3f}")

    model = build_model(num_classes=NUM_CLASSES, pretrained=config.pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    best_val_acc = 0.0
    history = []

    for epoch in range(1, config.epochs + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, device, train=False
        )
        scheduler.step()
        elapsed = time.time() - start

        print(
            f"Epoch {epoch:3d}/{config.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "classes": EMOTION_CLASSES,
            "image_size": config.image_size,
            "arch": "efficientnet_v2_s",
            "epoch": epoch,
            "val_acc": val_acc,
            "config": asdict(config),
        }

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(checkpoint, output_dir / "best_model.pt")
            print(f"  -> new best (val_acc={val_acc:.4f}), saved best_model.pt")

        torch.save(checkpoint, output_dir / "last_model.pt")

    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val_acc={best_val_acc:.4f}")
    print(f"Checkpoints saved under: {output_dir.resolve()}")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train EmoTune's EfficientNetV2-S emotion model")
    defaults = TrainConfig()
    parser.add_argument("--data-csv", default=defaults.data_csv)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument("--image-size", type=int, default=defaults.image_size)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--no-pretrained", action="store_true",
        help="Train from random initialization instead of ImageNet weights (not recommended).",
    )
    args = parser.parse_args()
    return TrainConfig(
        data_csv=args.data_csv,
        output_dir=args.output_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    train(parse_args())
