/**
 * Browser-side emotion inference via ONNX Runtime Web.
 *
 * Loads the model exported by ml/src/export_onnx.py (and copied into
 * frontend/public/models/ — see docs/step-03-onnx-browser-performance.md)
 * together with its metadata sidecar, so image size and class order are
 * picked up automatically instead of being hard-coded here — the same
 * principle ml/src/inference.py's EmotionClassifier already follows on the
 * Python side.
 *
 * This module does NOT touch the webcam or MediaPipe — that's Step 4. It
 * accepts any already-captured image (an <img>, <video>, or <canvas>
 * element, or a plain RawImage) so it can be exercised today with a static
 * test image, and will be called the same way from live video frames later.
 */

import * as ort from "onnxruntime-web";
import { EMOTION_CLASSES, type EmotionLabel } from "./labels";
import { preprocessImage, type RawImage } from "./preprocess";

export interface ModelMetadata {
  arch: string;
  image_size: number;
  classes: string[];
  input_name: string;
  output_name: string;
  normalization: { mean: number[]; std: number[] };
}

export type EmotionProbabilities = Record<EmotionLabel, number>;

export interface BenchmarkResult {
  runs: number;
  meanMs: number;
  medianMs: number;
  p95Ms: number;
  minMs: number;
  maxMs: number;
}

function softmax(logits: Float32Array): Float32Array {
  const max = Math.max(...logits);
  const exps = Float32Array.from(logits, (v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return Float32Array.from(exps, (v) => v / sum);
}

/**
 * Configure where ONNX Runtime Web loads its .wasm binaries from.
 * Call this once, before creating an EmotionModel. In Next.js, copy the
 * .wasm files from node_modules/onnxruntime-web/dist/ into public/ort/ (a
 * postinstall script or manual copy — see the step-03 doc) and pass "/ort/".
 */
export function configureOrtWasmPath(wasmPathPrefix: string): void {
  ort.env.wasm.wasmPaths = wasmPathPrefix;
}

export class EmotionModel {
  private session: ort.InferenceSession;
  private metadata: ModelMetadata;

  private constructor(session: ort.InferenceSession, metadata: ModelMetadata) {
    this.session = session;
    this.metadata = metadata;
  }

  static async load(modelUrl: string, metadataUrl: string): Promise<EmotionModel> {
    const metaResponse = await fetch(metadataUrl);
    if (!metaResponse.ok) {
      throw new Error(`Failed to fetch model metadata from ${metadataUrl}`);
    }
    const metadata: ModelMetadata = await metaResponse.json();

    if (JSON.stringify(metadata.classes) !== JSON.stringify(EMOTION_CLASSES)) {
      throw new Error(
        `Model metadata's class order does not match EMOTION_CLASSES. ` +
          `Refusing to load to avoid a silent class-order mismatch. ` +
          `metadata=${JSON.stringify(metadata.classes)} expected=${JSON.stringify(EMOTION_CLASSES)}`
      );
    }

    // "wasm" is the universally-supported execution provider; "webgl" is
    // added as a second preference where available (GPU-accelerated, but
    // less consistently supported across browsers for every op EfficientNet
    // uses). ONNX Runtime Web falls through the list automatically.
    const session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    return new EmotionModel(session, metadata);
  }

  get imageSize(): number {
    return this.metadata.image_size;
  }

  async predict(image: RawImage): Promise<EmotionProbabilities> {
    const chw = preprocessImage(image, this.metadata.image_size);
    const tensor = new ort.Tensor("float32", chw, [1, 3, this.metadata.image_size, this.metadata.image_size]);

    const feeds: Record<string, ort.Tensor> = { [this.metadata.input_name]: tensor };
    const results = await this.session.run(feeds);
    const logits = results[this.metadata.output_name].data as Float32Array;
    const probs = softmax(logits);

    const out = {} as EmotionProbabilities;
    EMOTION_CLASSES.forEach((label, i) => {
      out[label] = probs[i];
    });
    return out;
  }

  /** Run `runs` predictions on the same image and report latency statistics. Used to tune execution providers/thread counts for Step 3. */
  async benchmark(image: RawImage, runs = 30): Promise<BenchmarkResult> {
    const timingsMs: number[] = [];
    for (let i = 0; i < runs; i++) {
      const start = performance.now();
      await this.predict(image);
      timingsMs.push(performance.now() - start);
    }
    timingsMs.sort((a, b) => a - b);
    const sum = timingsMs.reduce((a, b) => a + b, 0);
    return {
      runs,
      meanMs: sum / runs,
      medianMs: timingsMs[Math.floor(runs / 2)],
      p95Ms: timingsMs[Math.min(runs - 1, Math.floor(runs * 0.95))],
      minMs: timingsMs[0],
      maxMs: timingsMs[runs - 1],
    };
  }
}
