# ml/

Training, evaluation, and ONNX export for EmoTune's facial emotion model.

## What's here

```
ml/
├── data/            FER2013 dataset goes here (gitignored, not committed)
├── checkpoints/     trained checkpoints, metrics, ONNX exports (gitignored)
├── configs/         reference copy of default hyperparameters (default.yaml)
├── src/
│   ├── labels.py        centralized 7-class mapping (single source of truth)
│   ├── transforms.py    shared preprocessing for train/eval/inference
│   ├── dataset.py       FER2013 CSV loading + train/val/test split
│   ├── model.py         EfficientNetV2-S model builder
│   ├── train.py         training loop
│   ├── evaluate.py      evaluation on the held-out PrivateTest split
│   ├── export_onnx.py   ONNX export + PyTorch-vs-ONNX verification
│   └── inference.py     reusable EmotionClassifier for single-image inference
└── scripts/
    └── validate_pipeline.py   synthetic-data pipeline check (no real dataset needed)
```

## Dataset setup

This pipeline expects the classic FER2013 CSV format: a single file with
three columns (`emotion`, `pixels`, `Usage`), where `Usage` is one of
`Training`, `PublicTest`, `PrivateTest`. This is the original Kaggle
"Challenges in Representation Learning" competition format, also
distributed as `fer2013.csv` under various Kaggle dataset listings.

1. Download `fer2013.csv` (Kaggle account required; search "fer2013").
2. Place it at:

   ```
   ml/data/fer2013.csv
   ```

3. Do not commit this file — `ml/data/` is gitignored.

If your copy of FER2013 instead comes as folders of images grouped by
class name, convert it to the CSV schema above (same three columns and
Usage values) before using this pipeline.

Split usage (see `src/dataset.py` for details):
| CSV `Usage` value | Used as |
|---|---|
| `Training` | training set |
| `PublicTest` | validation set (used during training) |
| `PrivateTest` | final held-out test set (evaluate.py only) |

## How training works

`src/train.py` builds an ImageNet-pretrained EfficientNetV2-S, replaces
its classifier head with a 7-class layer, and fine-tunes the whole model
with class-weighted cross-entropy (to offset FER2013's class imbalance,
e.g. very few "disgust" examples). It reports training/validation loss
and accuracy every epoch, and saves:

- `checkpoints/best_model.pt` — best validation-accuracy checkpoint
- `checkpoints/last_model.pt` — most recent epoch's checkpoint
- `checkpoints/training_history.json` — per-epoch metrics

Each checkpoint stores the model weights, the class list, the image
size used, and the training config, so it's self-describing.

## How evaluation works

`src/evaluate.py` loads a checkpoint and runs it once against the
PrivateTest split (never seen during training). It writes:

- `checkpoints/metrics.json` — accuracy, macro/weighted precision,
  recall, F1, per-class precision/recall/F1, and the confusion matrix
- `checkpoints/confusion_matrix.png` — a plotted confusion matrix

## How ONNX export works

`src/export_onnx.py` exports a checkpoint to `checkpoints/model.onnx`,
writes a `checkpoints/model.onnx.json` metadata sidecar (image size,
class order, normalization), and immediately verifies the export: the
same random input is run through both the PyTorch model and the
exported ONNX model (via ONNX Runtime), and the maximum absolute
difference between their outputs is checked against a small tolerance.
`inference.py`'s `EmotionClassifier` reads that sidecar automatically,
so the correct image size and class order are picked up without the
caller having to remember and re-supply them. See the docstring at the
top of `export_onnx.py` for the exact input/output contract (shape,
dtype, channel order, normalization, class order) that any later
browser-side code must match.

## Which generated files are intentionally ignored

Everything under `ml/data/` and `ml/checkpoints/` is gitignored:
the raw dataset, trained weights, ONNX exports, metrics.json, the
confusion matrix image, and training_history.json. None of these
belong in Git — they're either large, regenerable, or both.

## Full walkthrough

See `docs/step-02-emotion-model-training.md` for exact commands,
expected output, and troubleshooting.
