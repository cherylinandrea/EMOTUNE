/**
 * Confidence-weighted temporal aggregation over a 5-6 second observation
 * window, per the master spec's Step 5 requirement: "Do not use a naive
 * single-frame decision. Do not continuously change the recommendation
 * during observation."
 *
 * Deliberately pure and DOM-free (no performance.now(), no timers inside)
 * so its logic can be unit-tested in plain Node with synthetic timestamps
 * — the same pure/impure split already used for preprocess.ts vs
 * capture.ts, and faceDetector.ts vs the live page that drives it.
 *
 * Two kinds of input arrive at different rates from the live pipeline
 * (see live-test/page.tsx):
 *   - A face-detection STATUS on every video frame (cheap, dense): whether
 *     a face, no face, or multiple faces were seen. This decides the
 *     overall "no-face" / "multiple-faces" states, since those should
 *     reflect what the camera mostly saw during the whole window, not
 *     just the few moments an (expensive) emotion prediction happened to
 *     run.
 *   - An emotion PREDICTION on the throttled ~600ms cadence Step 4 already
 *     established (expensive, sparse). These are the "valid probability
 *     predictions" the spec says to collect and aggregate.
 */

import type { EmotionLabel } from "../emotion/labels";
import { EMOTION_CLASSES } from "../emotion/labels";
import type { EmotionProbabilities } from "../emotion/model";

export type FrameStatus = "single-face" | "no-face" | "multiple-faces";

export interface PredictionSample {
  probabilities: EmotionProbabilities;
  /** The top class's own probability — the natural, free-of-cost confidence signal already produced by softmax, with no extra model output needed. */
  confidence: number;
}

export type AggregationResult =
  | { state: "stable"; emotion: EmotionLabel; confidence: number; probabilities: EmotionProbabilities }
  | { state: "mixed"; topEmotions: [EmotionLabel, EmotionLabel]; probabilities: EmotionProbabilities }
  | { state: "low-confidence"; probabilities: EmotionProbabilities }
  | { state: "no-face" }
  | { state: "multiple-faces" };

export interface AggregatorConfig {
  /** Total observation length. Spec says "approximately 5-6 seconds"; 5.5s is the chosen default. */
  windowMs: number;
  /** Below this aggregated top-class probability, the result is "low-confidence" rather than a specific emotion. 1/7 ≈ 0.143 is chance level for 7 classes, so 0.35 is meaningfully above chance while still modest. */
  lowConfidenceThreshold: number;
  /** Below this gap between the aggregated top and second class, two emotions are considered to be competing ("mixed") rather than one being clearly dominant. */
  mixedMarginThreshold: number;
  /** Below this fraction of individual prediction samples agreeing with the final aggregated top class, the result is "mixed" even if the blended margin looks fine — this catches flip-flopping between frames that a simple average could otherwise mask. */
  mixedAgreementThreshold: number;
  /** Minimum number of valid (single-face) prediction samples required to say anything more specific than "no-face". */
  minValidSamples: number;
  /** If at least this fraction of all frame-level detections in the window were "no-face", the overall result is "no-face" regardless of the few predictions collected. */
  noFaceFrameRatioThreshold: number;
  /** Same idea as above, for "multiple-faces". */
  multipleFacesFrameRatioThreshold: number;
}

export const DEFAULT_AGGREGATOR_CONFIG: AggregatorConfig = {
  windowMs: 5500,
  lowConfidenceThreshold: 0.35,
  mixedMarginThreshold: 0.12,
  mixedAgreementThreshold: 0.5,
  minValidSamples: 3,
  noFaceFrameRatioThreshold: 0.5,
  multipleFacesFrameRatioThreshold: 0.5,
};

function argmaxLabel(probs: EmotionProbabilities): { label: EmotionLabel; value: number } {
  let bestLabel: EmotionLabel = EMOTION_CLASSES[0];
  let bestValue = -Infinity;
  for (const label of EMOTION_CLASSES) {
    if (probs[label] > bestValue) {
      bestValue = probs[label];
      bestLabel = label;
    }
  }
  return { label: bestLabel, value: bestValue };
}

function secondBest(probs: EmotionProbabilities, topLabel: EmotionLabel): { label: EmotionLabel; value: number } {
  let bestLabel: EmotionLabel | null = null;
  let bestValue = -Infinity;
  for (const label of EMOTION_CLASSES) {
    if (label === topLabel) continue;
    if (probs[label] > bestValue) {
      bestValue = probs[label];
      bestLabel = label;
    }
  }
  return { label: bestLabel ?? topLabel, value: bestValue };
}

/** Confidence-weighted average of several probability vectors. Each sample's own top-class confidence is its weight, so frames the model was more sure about count for more, per the spec's "confidence-weighted probability aggregation." */
export function weightedAverageProbabilities(samples: PredictionSample[]): EmotionProbabilities {
  const totals = {} as Record<EmotionLabel, number>;
  for (const label of EMOTION_CLASSES) totals[label] = 0;

  let weightSum = 0;
  for (const sample of samples) {
    const weight = sample.confidence;
    weightSum += weight;
    for (const label of EMOTION_CLASSES) {
      totals[label] += sample.probabilities[label] * weight;
    }
  }

  const out = {} as EmotionProbabilities;
  for (const label of EMOTION_CLASSES) {
    out[label] = weightSum > 0 ? totals[label] / weightSum : 0;
  }
  return out;
}

export class TemporalAggregator {
  private config: AggregatorConfig;
  private windowStartMs: number | null = null;
  private frameCounts: Record<FrameStatus, number> = { "single-face": 0, "no-face": 0, "multiple-faces": 0 };
  private predictionSamples: PredictionSample[] = [];

  constructor(config: Partial<AggregatorConfig> = {}) {
    this.config = { ...DEFAULT_AGGREGATOR_CONFIG, ...config };
  }

  /** Begin (or restart) a new observation window at the given time. */
  start(nowMs: number): void {
    this.windowStartMs = nowMs;
    this.frameCounts = { "single-face": 0, "no-face": 0, "multiple-faces": 0 };
    this.predictionSamples = [];
  }

  /** Record one frame's detection status. Call this on every video frame. */
  addFrame(status: FrameStatus): void {
    if (this.windowStartMs === null) return;
    this.frameCounts[status] += 1;
  }

  /** Record one emotion prediction. Call this only on the throttled inference ticks, and only when a single face was present. */
  addPrediction(sample: PredictionSample): void {
    if (this.windowStartMs === null) return;
    this.predictionSamples.push(sample);
  }

  /** Whether the observation window has elapsed and finalize() should be called. */
  isComplete(nowMs: number): boolean {
    if (this.windowStartMs === null) return false;
    return nowMs - this.windowStartMs >= this.config.windowMs;
  }

  /** Milliseconds remaining in the current window (0 if complete or not started), for a UI countdown. */
  getRemainingMs(nowMs: number): number {
    if (this.windowStartMs === null) return this.config.windowMs;
    const elapsed = nowMs - this.windowStartMs;
    return Math.max(0, this.config.windowMs - elapsed);
  }

  /** Compute the confirmed result for the just-finished window. Does not reset state — call start() again for the next window. */
  finalize(): AggregationResult {
    const totalFrames =
      this.frameCounts["single-face"] + this.frameCounts["no-face"] + this.frameCounts["multiple-faces"];

    const noFaceRatio = totalFrames > 0 ? this.frameCounts["no-face"] / totalFrames : 1;
    const multipleFacesRatio = totalFrames > 0 ? this.frameCounts["multiple-faces"] / totalFrames : 0;

    if (noFaceRatio >= this.config.noFaceFrameRatioThreshold && noFaceRatio >= multipleFacesRatio) {
      return { state: "no-face" };
    }
    if (multipleFacesRatio >= this.config.multipleFacesFrameRatioThreshold) {
      return { state: "multiple-faces" };
    }
    if (this.predictionSamples.length < this.config.minValidSamples) {
      return { state: "no-face" };
    }

    const aggregated = weightedAverageProbabilities(this.predictionSamples);
    const top = argmaxLabel(aggregated);
    const second = secondBest(aggregated, top.label);
    const margin = top.value - second.value;

    if (top.value < this.config.lowConfidenceThreshold) {
      return { state: "low-confidence", probabilities: aggregated };
    }

    const agreementCount = this.predictionSamples.filter(
      (s) => argmaxLabel(s.probabilities).label === top.label
    ).length;
    const agreementFraction = agreementCount / this.predictionSamples.length;

    if (margin < this.config.mixedMarginThreshold || agreementFraction < this.config.mixedAgreementThreshold) {
      return { state: "mixed", topEmotions: [top.label, second.label], probabilities: aggregated };
    }

    return { state: "stable", emotion: top.label, confidence: top.value, probabilities: aggregated };
  }
}
