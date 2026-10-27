"""Validate that the Step 2 ML pipeline is wired together correctly.

This does NOT train on real FER2013 data and produces NO real accuracy
numbers. It only checks that:
  1. Every module imports without error.
  2. The model builds and accepts a dummy input of the right shape.
  3. A dummy forward pass produces output shape [batch_size, 7].
  4. A tiny synthetic FER2013-shaped CSV can be loaded by FER2013Dataset.
  5. One dummy training step (forward + backward + optimizer step) runs
     without error, on the synthetic CSV.
  6. ONNX export and PyTorch-vs-ONNX verification succeed on a randomly
     initialized model.

Run from the ml/ directory:

    python scripts/validate_pipeline.py

A clean run means the pipeline is wired correctly and ready to point at
real FER2013 data — it says nothing about model accuracy.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import FER2013Dataset  # noqa: E402
from src.export_onnx import export_onnx, verify_onnx  # noqa: E402
from src.labels import EMOTION_CLASSES, NUM_CLASSES  # noqa: E402
from src.model import build_model  # noqa: E402
from src.train import compute_class_weights, get_device, run_epoch  # noqa: E402
from src.transforms import build_eval_transforms, build_train_transforms  # noqa: E402


def make_synthetic_csv(path: Path, image_size_source: int = 48, rows_per_split: int = 4) -> None:
    """Write a tiny synthetic CSV with the same schema as real fer2013.csv."""
    rng = np.random.default_rng(0)
    records = []
    for usage in ["Training", "PublicTest", "PrivateTest"]:
        for i in range(rows_per_split):
            pixels = rng.integers(0, 256, size=image_size_source * image_size_source)
            emotion = i % NUM_CLASSES
            records.append(
                {
                    "emotion": emotion,
                    "pixels": " ".join(str(p) for p in pixels),
                    "Usage": usage,
                }
            )
    pd.DataFrame(records).to_csv(path, index=False)


def main() -> None:
    print("1. Checking imports...")
    print(f"   Classes: {EMOTION_CLASSES}")

    print("2. Building model...")
    device = get_device()
    model = build_model(num_classes=NUM_CLASSES, pretrained=False).to(device)

    print("3. Dummy forward pass...")
    dummy = torch.randn(2, 3, 224, 224).to(device)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (2, 7), f"Expected shape (2, 7), got {tuple(out.shape)}"
    print(f"   Output shape OK: {tuple(out.shape)}")

    print("4. Loading a tiny synthetic FER2013-shaped CSV...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="emotune_validate_"))
    try:
        csv_path = tmp_dir / "synthetic_fer2013.csv"
        make_synthetic_csv(csv_path)

        train_ds = FER2013Dataset(csv_path, split="train", transform=build_train_transforms(224))
        val_ds = FER2013Dataset(csv_path, split="val", transform=build_eval_transforms(224))
        print(f"   train examples: {len(train_ds)}, val examples: {len(val_ds)}")

        print("5. One dummy training step...")
        loader = torch.utils.data.DataLoader(train_ds, batch_size=4, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=4)
        class_weights = compute_class_weights(train_ds.class_counts()).to(device)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        train_loss, train_acc = run_epoch(model, loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        print(f"   dummy train_loss={train_loss:.4f} train_acc={train_acc:.4f}")
        print(f"   dummy val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        print("6. ONNX export + verification on the randomly-initialized model...")
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "classes": EMOTION_CLASSES,
            "image_size": 224,
            "arch": "efficientnet_v2_s",
        }
        ckpt_path = tmp_dir / "dummy_checkpoint.pt"
        torch.save(checkpoint, ckpt_path)
        onnx_path = tmp_dir / "dummy_model.onnx"
        export_onnx(str(ckpt_path), str(onnx_path))
        verify_onnx(str(ckpt_path), str(onnx_path))

        print("\nPIPELINE VALIDATION PASSED.")
        print(
            "This confirms the code is wired correctly using synthetic data.\n"
            "It is NOT a trained model and has NO real accuracy — run src/train.py\n"
            "on real fer2013.csv for actual results."
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
