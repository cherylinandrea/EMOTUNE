"""Export a trained checkpoint to ONNX and verify it against PyTorch.

Usage:

    python -m src.export_onnx --checkpoint checkpoints/best_model.pt

This does three things in one run:
  1. Exports the model to checkpoints/model.onnx
  2. Writes checkpoints/model.onnx.json, a small metadata sidecar (image
     size, class order, normalization) that inference.py reads
     automatically so callers don't have to remember these by hand.
  3. Immediately verifies the export by running the same input through
     both the PyTorch model and the ONNX model (via ONNX Runtime) and
     reporting the maximum absolute difference between their outputs.

ONNX model contract (this is what the browser-side code in a later
step must match):

    Input:
        name: "input"
        shape: [batch_size, 3, image_size, image_size]  (dynamic batch)
        dtype: float32
        channel order: RGB (grayscale replicated to 3 channels)
        normalization: ImageNet mean/std, see transforms.py
          mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]
    Output:
        name: "logits"
        shape: [batch_size, 7]
        dtype: float32
        class order: labels.EMOTION_CLASSES, i.e.
          [angry, disgust, fear, happy, sad, surprise, neutral]
        These are raw logits, not probabilities — apply softmax
        downstream (browser or Python inference code) to get
        probabilities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .labels import EMOTION_CLASSES
from .model import build_model

VERIFY_TOLERANCE = 1e-3  # max absolute difference allowed between PyTorch and ONNX outputs


def load_model_from_checkpoint(checkpoint_path: str | Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    classes = checkpoint["classes"]
    if classes != EMOTION_CLASSES:
        raise ValueError(
            "Checkpoint's class order does not match labels.EMOTION_CLASSES. "
            "Refusing to export to avoid a silent class-order mismatch."
        )
    model = build_model(num_classes=len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    image_size = checkpoint.get("image_size", 224)
    return model, image_size


def export_onnx(checkpoint_path: str, output_path: str, image_size: int | None = None) -> str:
    model, ckpt_image_size = load_model_from_checkpoint(checkpoint_path)
    image_size = image_size or ckpt_image_size

    dummy_input = torch.randn(1, 3, image_size, image_size)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )
    print(f"Exported ONNX model to {output_path} (image_size={image_size})")

    # Write a small metadata sidecar next to the .onnx file. This is what
    # lets inference.py's EmotionClassifier (and, later, browser-side code)
    # auto-discover the correct image_size and class order instead of the
    # caller having to remember and re-supply them by hand.
    meta_path = output_path.with_suffix(output_path.suffix + ".json")
    meta = {
        "arch": "efficientnet_v2_s",
        "image_size": image_size,
        "classes": EMOTION_CLASSES,
        "input_name": "input",
        "output_name": "logits",
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote model metadata to {meta_path}")

    return str(output_path)


def verify_onnx(checkpoint_path: str, onnx_path: str, image_size: int | None = None) -> float:
    import onnxruntime as ort

    model, ckpt_image_size = load_model_from_checkpoint(checkpoint_path)
    image_size = image_size or ckpt_image_size

    torch.manual_seed(0)
    sample_input = torch.randn(2, 3, image_size, image_size)  # batch of 2 to also check dynamic batch

    with torch.no_grad():
        torch_output = model(sample_input).numpy()

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_output = session.run(["logits"], {"input": sample_input.numpy().astype(np.float32)})[0]

    max_abs_diff = float(np.max(np.abs(torch_output - onnx_output)))
    print(f"Max absolute difference (PyTorch vs ONNX): {max_abs_diff:.6f}")

    if max_abs_diff > VERIFY_TOLERANCE:
        raise RuntimeError(
            f"ONNX verification FAILED: max abs diff {max_abs_diff:.6f} "
            f"exceeds tolerance {VERIFY_TOLERANCE}. Do not trust this export."
        )

    print(f"ONNX verification PASSED (tolerance={VERIFY_TOLERANCE})")
    return max_abs_diff


def parse_args():
    parser = argparse.ArgumentParser(description="Export and verify EmoTune's ONNX model")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="checkpoints/model.onnx")
    parser.add_argument("--image-size", type=int, default=None, help="Override checkpoint's image_size")
    parser.add_argument("--skip-verify", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    onnx_path = export_onnx(args.checkpoint, args.output, args.image_size)
    if not args.skip_verify:
        verify_onnx(args.checkpoint, onnx_path, args.image_size)
