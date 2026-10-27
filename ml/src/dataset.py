"""FER2013 dataset loading.

Expected input file (NOT committed to Git):

    ml/data/fer2013.csv

This is the classic FER2013 CSV distribution (from the original Kaggle
"Challenges in Representation Learning: Facial Expression Recognition
Challenge", also mirrored as the "fer2013" dataset by other Kaggle
uploaders). It has exactly three columns:

    emotion  - integer 0-6, see ml/src/labels.py for the mapping
    pixels   - 2304 space-separated integers (a flattened 48x48 image)
    Usage    - one of "Training", "PublicTest", "PrivateTest"

Split usage in this project (documented, no random re-mixing):

    Training    -> training set
    PublicTest  -> validation set (used for best-checkpoint selection
                   during training and for epoch-by-epoch monitoring)
    PrivateTest -> held-out final test set (used only in evaluate.py,
                   never touched during training)

This mirrors the original FER2013 challenge's own split and avoids
leaking test data into model selection.

If your downloaded copy of FER2013 instead comes as class-named image
folders (a newer Kaggle re-packaging) rather than a single CSV, convert
it to this CSV format before using this pipeline, keeping the same
three-column schema and Usage values.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

VALID_USAGE_TO_SPLIT = {
    "Training": "train",
    "PublicTest": "val",
    "PrivateTest": "test",
}


class FER2013Dataset(Dataset):
    """Loads one split ("train", "val", or "test") of FER2013 from a CSV file."""

    def __init__(self, csv_path: str | Path, split: str, transform=None):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")

        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"FER2013 CSV not found at {csv_path}. "
                "Download fer2013.csv and place it there (see ml/README.md)."
            )

        df = pd.read_csv(csv_path)
        required_cols = {"emotion", "pixels", "Usage"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"fer2013.csv is missing expected columns: {sorted(missing)}"
            )

        usage_for_split = {v: k for k, v in VALID_USAGE_TO_SPLIT.items()}[split]
        df = df[df["Usage"] == usage_for_split].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(
                f"No rows found for Usage={usage_for_split!r} (split={split!r}). "
                "Check that fer2013.csv is the full, unmodified file."
            )

        self.df = df
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        label = int(row["emotion"])
        pixels = np.array(row["pixels"].split(), dtype=np.uint8)
        image = pixels.reshape(48, 48)
        image = Image.fromarray(image, mode="L")

        if self.transform is not None:
            image = self.transform(image)

        return image, label

    def class_counts(self) -> np.ndarray:
        """Number of training examples per class (index-aligned to labels.EMOTION_CLASSES)."""
        counts = self.df["emotion"].value_counts().sort_index()
        return counts.reindex(range(7), fill_value=0).to_numpy()
