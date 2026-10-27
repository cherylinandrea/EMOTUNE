"""Reusable inference interface for the exported ONNX emotion model.

This defines the conceptual boundary that a later step's browser-side
(ONNX Runtime Web) code will mirror: give it a face image, get back
class probabilities in the centralized 7-class order. No webcam
handling, no MediaPipe, and no FastAPI endpoint are implemented here —
those belong to later steps.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .labels import EMOTION_CLASSES
from .transforms import build_eval_transforms


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class EmotionClassifier:
    """Loads an exported ONNX emotion model and runs single-image inference.

    Example:
        clf = EmotionClassifier("checkpoints/model.onnx")
        probs = clf.predict(Image.open("face.png"))
        # probs -> {"angry": 0.01, "disgust": 0.00, ..., "neutral": 0.73}

    If a "<onnx_path>.json" metadata sidecar (written automatically by
    export_onnx.py) exists next to the model, its image_size and class
    order are used automatically. The `image_size` argument is only a
    fallback for when no sidecar is present.
    """

    def __init__(self, onnx_path: str | Path, image_size: int = 224):
        import onnxruntime as ort

        onnx_path = Path(onnx_path)

        meta_path = onnx_path.with_suffix(onnx_path.suffix + ".json")
        classes = EMOTION_CLASSES
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            image_size = meta.get("image_size", image_size)
            meta_classes = meta.get("classes")
            if meta_classes is not None and meta_classes != EMOTION_CLASSES:
                raise ValueError(
                    f"{meta_path} declares a class order that does not match "
                    "labels.EMOTION_CLASSES. Refusing to run inference to avoid "
                    "a silent class-order mismatch."
                )

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.transform = build_eval_transforms(image_size)
        self.image_size = image_size
        self.classes = classes

    def predict(self, image: Image.Image) -> dict[str, float]:
        """Predict class probabilities for a single PIL image (any mode, any size)."""
        tensor = self.transform(image).unsqueeze(0).numpy().astype(np.float32)
        logits = self.session.run(["logits"], {"input": tensor})[0]
        probs = _softmax(logits)[0]
        return {name: float(p) for name, p in zip(self.classes, probs)}

    def predict_top1(self, image: Image.Image) -> tuple[str, float]:
        """Convenience method returning just the top predicted class and its probability."""
        probs = self.predict(image)
        top_class = max(probs, key=probs.get)
        return top_class, probs[top_class]
