"""Evaluate a trained checkpoint on the FER2013 PrivateTest split.

This is the held-out final test set — never used during training or
for best-checkpoint selection (that uses PublicTest, see dataset.py
and train.py).

Usage:

    python -m src.evaluate --checkpoint checkpoints/best_model.pt --data-csv data/fer2013.csv

Outputs (written under --output-dir, default checkpoints/):
    metrics.json        machine-readable accuracy/precision/recall/F1
    confusion_matrix.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; safe for headless/CI use
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from .dataset import FER2013Dataset
from .labels import EMOTION_CLASSES
from .model import build_model
from .train import get_device
from .transforms import build_eval_transforms


def load_checkpoint(checkpoint_path: str | Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint["classes"] != EMOTION_CLASSES:
        raise ValueError(
            "Checkpoint's class order does not match labels.EMOTION_CLASSES. "
            "Refusing to evaluate to avoid a silent class-order mismatch."
        )
    model = build_model(num_classes=len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def collect_predictions(model, loader, device):
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())
    return np.concatenate(all_preds), np.concatenate(all_labels)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (PrivateTest)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate(checkpoint_path: str, data_csv: str, output_dir: str, batch_size: int = 64) -> dict:
    device = get_device()
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    image_size = checkpoint.get("image_size", 224)

    test_ds = FER2013Dataset(data_csv, split="test", transform=build_eval_transforms(image_size))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    preds, labels = collect_predictions(model, test_loader, device)

    report = classification_report(
        labels, preds, target_names=EMOTION_CLASSES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=list(range(len(EMOTION_CLASSES))))

    metrics = {
        "checkpoint": str(checkpoint_path),
        "num_test_examples": int(len(test_ds)),
        "accuracy": report["accuracy"],
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "per_class": {
            name: {
                "precision": report[name]["precision"],
                "recall": report[name]["recall"],
                "f1": report[name]["f1-score"],
                "support": report[name]["support"],
            }
            for name in EMOTION_CLASSES
        },
        "confusion_matrix": cm.tolist(),
    }

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir_path / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(cm, EMOTION_CLASSES, output_dir_path / "confusion_matrix.png")

    print(f"Accuracy:      {metrics['accuracy']:.4f}")
    print(f"Macro F1:      {metrics['macro_f1']:.4f}")
    print(f"Weighted F1:   {metrics['weighted_f1']:.4f}")
    print(f"Saved metrics to {metrics_path}")

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained EmoTune checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-csv", default="data/fer2013.csv")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args.checkpoint, args.data_csv, args.output_dir, args.batch_size)
