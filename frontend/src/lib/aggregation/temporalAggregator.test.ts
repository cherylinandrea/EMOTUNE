import { describe, expect, it } from "vitest";
import {
  TemporalAggregator,
  weightedAverageProbabilities,
  DEFAULT_AGGREGATOR_CONFIG,
  type PredictionSample,
} from "./temporalAggregator";
import { EMOTION_CLASSES, type EmotionLabel } from "../emotion/labels";
import type { EmotionProbabilities } from "../emotion/model";

function makeProbs(dominant: EmotionLabel, dominantValue: number): EmotionProbabilities {
  const rest = (1 - dominantValue) / (EMOTION_CLASSES.length - 1);
  const out = {} as EmotionProbabilities;
  for (const label of EMOTION_CLASSES) {
    out[label] = label === dominant ? dominantValue : rest;
  }
  return out;
}

function sample(dominant: EmotionLabel, dominantValue: number): PredictionSample {
  return { probabilities: makeProbs(dominant, dominantValue), confidence: dominantValue };
}

describe("weightedAverageProbabilities", () => {
  it("weights a higher-confidence sample more heavily than a lower-confidence one", () => {
    const blended = weightedAverageProbabilities([sample("happy", 0.9), sample("sad", 0.2)]);
    expect(blended.happy).toBeGreaterThan(blended.sad);
  });
});

describe("TemporalAggregator — required states", () => {
  it("resolves to 'stable' for a consistent, confident single emotion", () => {
    const agg = new TemporalAggregator();
    agg.start(0);
    for (let i = 0; i < 10; i++) agg.addFrame("single-face");
    for (let i = 0; i < 9; i++) agg.addPrediction(sample("happy", 0.85));

    const result = agg.finalize();
    expect(result.state).toBe("stable");
    if (result.state === "stable") {
      expect(result.emotion).toBe("happy");
    }
  });

  it("resolves to 'mixed' when two emotions flip-flop, each individually confident", () => {
    const agg = new TemporalAggregator();
    agg.start(0);
    for (let i = 0; i < 10; i++) agg.addFrame("single-face");
    for (let i = 0; i < 5; i++) agg.addPrediction(sample("happy", 0.8));
    for (let i = 0; i < 5; i++) agg.addPrediction(sample("sad", 0.8));

    expect(agg.finalize().state).toBe("mixed");
  });

  it("resolves to 'low-confidence' for a near-uniform distribution", () => {
    const agg = new TemporalAggregator();
    agg.start(0);
    for (let i = 0; i < 10; i++) agg.addFrame("single-face");
    for (let i = 0; i < 9; i++) agg.addPrediction(sample("neutral", 0.2));

    expect(agg.finalize().state).toBe("low-confidence");
  });

  it("resolves to 'no-face' when the camera saw no face at all", () => {
    const agg = new TemporalAggregator();
    agg.start(0);
    for (let i = 0; i < 10; i++) agg.addFrame("no-face");

    expect(agg.finalize().state).toBe("no-face");
  });

  it("resolves to 'no-face' when most frames saw no face, even with a few confident predictions", () => {
    const agg = new TemporalAggregator();
    agg.start(0);
    for (let i = 0; i < 7; i++) agg.addFrame("no-face");
    for (let i = 0; i < 3; i++) agg.addFrame("single-face");
    for (let i = 0; i < 3; i++) agg.addPrediction(sample("happy", 0.9));

    expect(agg.finalize().state).toBe("no-face");
  });

  it("resolves to 'multiple-faces' when more than one person is in frame for most of the window", () => {
    const agg = new TemporalAggregator();
    agg.start(0);
    for (let i = 0; i < 8; i++) agg.addFrame("multiple-faces");
    for (let i = 0; i < 2; i++) agg.addFrame("single-face");

    expect(agg.finalize().state).toBe("multiple-faces");
  });

  it("treats too few prediction samples as 'no-face' rather than a false-confident guess", () => {
    const agg = new TemporalAggregator();
    agg.start(0);
    for (let i = 0; i < 10; i++) agg.addFrame("single-face");
    agg.addPrediction(sample("happy", 0.9)); // 1 sample, below minValidSamples (3)

    expect(agg.finalize().state).toBe("no-face");
  });
});

describe("TemporalAggregator — window timing", () => {
  it("is not complete before the configured window elapses, and is complete at the boundary", () => {
    const agg = new TemporalAggregator({ windowMs: 5500 });
    agg.start(1000);
    expect(agg.isComplete(1000)).toBe(false);
    expect(agg.isComplete(6400)).toBe(false);
    expect(agg.isComplete(6500)).toBe(true);
  });

  it("reports remaining time correctly mid-window", () => {
    const agg = new TemporalAggregator({ windowMs: DEFAULT_AGGREGATOR_CONFIG.windowMs });
    agg.start(1000);
    expect(agg.getRemainingMs(3000)).toBeCloseTo(3500, 0);
  });
});
