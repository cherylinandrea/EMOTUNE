"""Centralized emotion class mapping.

Every part of the pipeline (dataset loading, training, evaluation,
ONNX export, ONNX verification, inference) imports the class list
from here. This is the single source of truth so the class order can
never silently drift between training and inference.

FER2013's original label integers (as used in the classic
`fer2013.csv` "emotion" column) are:

    0 = angry
    1 = disgust
    2 = fear
    3 = happy
    4 = sad
    5 = surprise
    6 = neutral

EMOTION_CLASSES preserves this exact order, so index i in a model's
output vector always corresponds to EMOTION_CLASSES[i].
"""

from __future__ import annotations

EMOTION_CLASSES: list[str] = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
]

NUM_CLASSES: int = len(EMOTION_CLASSES)

LABEL_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(EMOTION_CLASSES)}
INDEX_TO_LABEL: dict[int, str] = {i: name for i, name in enumerate(EMOTION_CLASSES)}


def label_name(index: int) -> str:
    """Return the class name for a predicted index. Raises KeyError on a bad index."""
    return INDEX_TO_LABEL[index]
