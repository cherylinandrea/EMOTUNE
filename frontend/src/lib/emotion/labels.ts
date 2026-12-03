/**
 * Centralized emotion class list — the TypeScript mirror of
 * ml/src/labels.py's EMOTION_CLASSES.
 *
 * This order must always match:
 *   1. ml/src/labels.py (Python, training/evaluation)
 *   2. the "classes" field inside the model's metadata sidecar
 *      (public/models/emotune.onnx.json, written by ml/src/export_onnx.py)
 *
 * EmotionModel (model.ts) verifies #2 against this list at load time and
 * throws if they disagree, so a mismatch can never silently produce wrong
 * labels.
 */

export const EMOTION_CLASSES = [
  "angry",
  "disgust",
  "fear",
  "happy",
  "sad",
  "surprise",
  "neutral",
] as const;

export type EmotionLabel = (typeof EMOTION_CLASSES)[number];

export const NUM_CLASSES = EMOTION_CLASSES.length;
