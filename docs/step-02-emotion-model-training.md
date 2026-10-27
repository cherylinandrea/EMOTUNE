# Step 2 — Emotion Model Training Pipeline

> Save this file as `docs/step-02-emotion-model-training.md` in your repo.
> Builds on Step 1 (`docs/step-01-project-foundation.md`) — the FastAPI/Next.js
> skeleton is untouched in this step.

## 1. Goal

Build and validate the full pipeline that turns a face image into an emotion
prediction: FER2013 → PyTorch training → evaluation → ONNX export →
PyTorch-vs-ONNX verification. This is **not** the browser webcam integration —
that's a later step.

## 2. What we are building

```
FER2013 CSV
   -> FER2013Dataset (train/val/test split)
   -> EfficientNetV2-S (ImageNet-pretrained, 7-class head)
   -> training loop (class-weighted loss, best-checkpoint saving)
   -> evaluation (accuracy, F1, confusion matrix on held-out test set)
   -> ONNX export (+ metadata sidecar)
   -> PyTorch vs ONNX numerical verification
   -> EmotionClassifier (single-image inference interface)
```

## 3. Why it exists

Step 3+ (browser camera + ONNX Runtime Web) needs an already-trained,
already-verified ONNX model to run. Step 2 produces exactly that model and
proves the ONNX version behaves the same as the PyTorch version before it
ever reaches a browser.

## 4. Prerequisites

- Step 1 complete and working.
- Python 3.10, 3.11, or 3.12 (your machine has 3.10.5 — fine).
- A Kaggle account (to download FER2013 — see section 6).
- Patience: CPU training is slower than GPU training. A GPU is optional,
  not required — the code auto-detects and uses one only if present.

## 5. Tools/dependencies

| Package | Purpose |
|---|---|
| torch, torchvision | model + training |
| pandas, numpy | dataset loading |
| scikit-learn | evaluation metrics |
| matplotlib | confusion matrix plot |
| Pillow | image handling |
| onnx, onnxruntime | ONNX export + verification |
| tqdm | small utility, not required by the code but handy if you add progress bars |

All free, all pip-installable. See `requirements.txt` for exact versions and
a note on why `torch==2.4.1`/`torchvision==0.19.1` is a safe, matched pair
for Windows + Python 3.10.

## 6. Dataset setup

We use the classic **FER2013** CSV (from the original Kaggle "Challenges in
Representation Learning: Facial Expression Recognition Challenge", also
mirrored under other FER2013 dataset listings). It's a single CSV with three
columns: `emotion` (0–6), `pixels` (2304 space-separated grayscale values),
`Usage` (`Training` / `PublicTest` / `PrivateTest`).

1. Go to Kaggle, search "fer2013", and download it (requires a free Kaggle
   account).
2. Extract it, and place the CSV file at exactly:
   ```
   ml/data/fer2013.csv
   ```
3. **Do not commit this file.** `ml/data/` is already gitignored from Step 1.

If your download instead gives you folders of images grouped by class name
(a newer repackaging some Kaggle uploads use), you'll need to convert it to
the 3-column CSV format above before using this pipeline as-is.

## 7. Files/folders

```
ml/
├── data/                          (put fer2013.csv here — gitignored)
├── checkpoints/                   (generated — gitignored)
├── configs/
│   └── default.yaml               (reference copy of default hyperparameters)
├── src/
│   ├── __init__.py
│   ├── labels.py                  centralized 7-class mapping
│   ├── transforms.py              shared preprocessing (train/eval)
│   ├── dataset.py                 FER2013 CSV loading + split logic
│   ├── model.py                   EfficientNetV2-S builder
│   ├── train.py                   training loop
│   ├── evaluate.py                held-out test evaluation + confusion matrix
│   ├── export_onnx.py             ONNX export + verification + metadata sidecar
│   └── inference.py               EmotionClassifier (single-image inference)
├── scripts/
│   └── validate_pipeline.py       synthetic-data pipeline check
├── README.md
└── requirements.txt
```

## 8. Exact commands

All commands below run from the `ml/` folder with its own virtual
environment (kept separate from the backend's).

```powershell
cd C:\projects\emotune\ml
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

This is a plain, direct install — on Windows it pulls a self-contained
PyTorch wheel that works on CPU automatically if you have no GPU (see the
comment at the top of `requirements.txt` for a smaller CPU-only download
if you want one instead).

## 9. Code architecture explanation (simple language)

- **`labels.py`** — the master list of the 7 emotions, in order. Every other
  file imports from here, so training and inference can never accidentally
  use a different class order.
- **`transforms.py`** — turns a raw grayscale FER2013 image into what the
  model expects: 3 color channels, resized, and normalized the same way
  ImageNet-pretrained models expect. Training gets a little random flip and
  rotation added (helps generalization); evaluation/inference stays
  perfectly deterministic (no randomness), so scores are reproducible.
- **`dataset.py`** — reads `fer2013.csv` and hands out one of three slices:
  `train` (for learning), `val` (checked every epoch, used to pick the best
  checkpoint), `test` (touched only once, at the very end, in `evaluate.py`).
- **`model.py`** — loads EfficientNetV2-S with its ImageNet knowledge already
  built in, and swaps its final layer for one that outputs 7 numbers instead
  of 1000.
- **`train.py`** — the training loop. Each epoch: show it the training
  images, adjust the model, then check it against the validation images
  (without adjusting). Saves the model whenever validation accuracy improves.
  Also computes class weights so the model doesn't just learn to always
  guess "happy" because FER2013 has way more happy examples than disgust.
- **`evaluate.py`** — the final report card, run once on images the model
  has truly never seen (`PrivateTest`). Produces accuracy, F1 scores, and a
  visual confusion matrix (which emotions get confused with which). It also
  refuses to run if the checkpoint's class order doesn't match the
  project's master list — a safety net against silently-wrong results.
- **`export_onnx.py`** — converts the trained model into ONNX format (a
  portable format a browser can run), writes a small metadata file next to
  it (so nothing about the model has to be "remembered" separately), and
  then double-checks the conversion didn't change the model's behavior by
  comparing outputs side by side.
- **`inference.py`** — a small wrapper so that later, running the model on
  one image (in Python, and conceptually in the browser too) is a single
  clean function call. It reads that metadata file automatically, so you
  don't have to pass the right image size by hand.

## 10. Training configuration

Defaults (override any of them with a `--flag`, see `python -m src.train --help`):

| Flag | Default | Meaning |
|---|---|---|
| `--data-csv` | `data/fer2013.csv` | dataset location |
| `--output-dir` | `checkpoints` | where to save results |
| `--image-size` | `224` | input resolution (see `transforms.py` for why not 384) |
| `--batch-size` | `64` | images per training step |
| `--epochs` | `20` | full passes over the training data |
| `--lr` | `0.0003` | learning rate |
| `--weight-decay` | `0.0001` | regularization |
| `--seed` | `42` | for reproducibility |

## 11. How to train

```powershell
cd C:\projects\emotune\ml
.\.venv\Scripts\Activate.ps1
python -m src.train --data-csv data/fer2013.csv --epochs 20
```

This will print one line per epoch and save `checkpoints/best_model.pt`,
`checkpoints/last_model.pt`, and `checkpoints/training_history.json`.

**CPU training will be slow** — FER2013 has ~29,000 training images.
Expect it to take a while per epoch on a laptop CPU. Start with a smaller
`--epochs` value (e.g. `2`) just to see it work end to end, then run a full
training pass separately if you're comfortable with the runtime.

## 12. How to evaluate

```powershell
python -m src.evaluate --checkpoint checkpoints/best_model.pt --data-csv data/fer2013.csv
```

Produces `checkpoints/metrics.json` and `checkpoints/confusion_matrix.png`.

## 13. How to export ONNX

```powershell
python -m src.export_onnx --checkpoint checkpoints/best_model.pt
```

This also runs verification automatically (see next section) — you don't
need a separate command. It also writes `checkpoints/model.onnx.json`.

## 14. How to verify ONNX

Verification is built into the export command above — it happens
automatically and prints a line like:

```
Max absolute difference (PyTorch vs ONNX): 0.000123
ONNX verification PASSED (tolerance=0.001)
```

If you ever want to re-verify an existing `.onnx` file against a checkpoint
without re-exporting, you can call `verify_onnx(...)` directly from a Python
shell — see the function in `src/export_onnx.py`.

## 15. Expected outputs

- `checkpoints/best_model.pt`, `checkpoints/last_model.pt`
- `checkpoints/training_history.json`
- `checkpoints/metrics.json`, `checkpoints/confusion_matrix.png`
- `checkpoints/model.onnx`, `checkpoints/model.onnx.json`
- Console output showing the max PyTorch-vs-ONNX difference, well under the
  `0.001` tolerance

## 16. Common errors

| Problem | Fix |
|---|---|
| `FileNotFoundError: FER2013 CSV not found` | Make sure `fer2013.csv` is at exactly `ml/data/fer2013.csv` |
| `fer2013.csv is missing expected columns` | You have the wrong FER2013 format (image folders, not CSV) — convert it first |
| Training is extremely slow | Expected on CPU. Lower `--epochs` for a quick check, or consider a smaller `--batch-size` if you run out of memory |
| `CUDA out of memory` (if you do have a GPU) | Lower `--batch-size` |
| ONNX verification fails (`RuntimeError`) | Something changed between export and the loaded checkpoint — re-run `export_onnx.py` fresh, don't mix checkpoints/onnx files from different runs |
| `Checkpoint's class order does not match labels.EMOTION_CLASSES` | You're pointing at a checkpoint from a different/older code version — retrain, or don't edit `labels.py` after training |
| `ModuleNotFoundError: No module named 'src'` | Run commands from inside the `ml/` folder, using `python -m src.train` (not `python src/train.py`) |

## 17. Troubleshooting

- Always run the synthetic pipeline check first (section 18) before
  spending hours on a real training run — it catches wiring problems in
  seconds.
- If accuracy looks stuck near 1/7 (~14%), double check `--lr` isn't too
  extreme and that `fer2013.csv` actually loaded the expected row counts
  (the console prints dataset sizes at the start of training).
- Keep `ml/data/` and `ml/checkpoints/` out of Git — they're already
  gitignored from Step 1; don't force-add them.

## 18. Completion checklist

- [ ] `fer2013.csv` placed at `ml/data/fer2013.csv`
- [ ] `pip install -r requirements.txt` succeeds in `ml/.venv`
- [ ] `python scripts/validate_pipeline.py` passes (synthetic data — proves
      the pipeline is wired correctly, not real accuracy)
- [ ] A real training run completes (even a short 1–2 epoch run) and
      produces `checkpoints/best_model.pt`
- [ ] `python -m src.evaluate ...` produces `metrics.json` and
      `confusion_matrix.png` with numbers you believe (compare qualitatively:
      "happy" should usually be the easiest class, "disgust"/"fear" the
      hardest — that's a well-known FER2013 pattern)
- [ ] `python -m src.export_onnx ...` prints "ONNX verification PASSED"
- [ ] Existing Step 1 backend tests (`pytest` from repo root) still pass
- [ ] `docs/step-02-emotion-model-training.md` saved in the repo

## 19. What comes next

**Step 3 — ONNX and browser performance** (getting the exported model
running efficiently client-side). Will not start until you say
"start Step 3".
