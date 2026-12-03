"use client";

import { useRef, useState } from "react";
import { EmotionModel, configureOrtWasmPath, type EmotionProbabilities, type BenchmarkResult } from "@/lib/emotion/model";
import { captureRawImage } from "@/lib/emotion/capture";
import { EMOTION_CLASSES } from "@/lib/emotion/labels";

type LoadState = "idle" | "loading" | "ready" | "error";

export default function ModelTestPage() {
  const [loadState, setLoadState] = useState<LoadState>("idle");
  const [error, setError] = useState<string | null>(null);
  const [probs, setProbs] = useState<EmotionProbabilities | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkResult | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);

  const modelRef = useRef<EmotionModel | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  async function ensureModelLoaded() {
    if (modelRef.current) return modelRef.current;
    setLoadState("loading");
    try {
      configureOrtWasmPath("/ort/");
      const model = await EmotionModel.load("/models/emotune.onnx", "/models/emotune.onnx.json");
      modelRef.current = model;
      setLoadState("ready");
      return model;
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setLoadState("error");
      throw e;
    }
  }

  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    setImageUrl(url);
    setProbs(null);
    setBenchmark(null);
  }

  async function handlePredict() {
    if (!imgRef.current) return;
    setError(null);
    try {
      const model = await ensureModelLoaded();
      const raw = captureRawImage(imgRef.current);
      const result = await model.predict(raw);
      setProbs(result);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function handleBenchmark() {
    if (!imgRef.current) return;
    setError(null);
    try {
      const model = await ensureModelLoaded();
      const raw = captureRawImage(imgRef.current);
      const result = await model.benchmark(raw, 30);
      setBenchmark(result);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <main className="flex min-h-screen flex-col items-center gap-6 p-8">
      <h1 className="text-3xl font-light tracking-tight">EmoTune — Model Test (Step 3)</h1>
      <p className="max-w-xl text-center text-sm text-neutral-500">
        Upload a face image to test the exported ONNX model directly in the browser. This
        page exists only to validate and benchmark ONNX Runtime Web — the real webcam
        pipeline (face detection, live video) is built in Step 4.
      </p>

      <input type="file" accept="image/*" onChange={handleFileChange} />

      {imageUrl && (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          ref={imgRef}
          src={imageUrl}
          alt="uploaded face"
          className="max-h-64 rounded-md border border-neutral-700"
        />
      )}

      <div className="flex gap-3">
        <button
          onClick={handlePredict}
          disabled={!imageUrl || loadState === "loading"}
          className="rounded-md bg-neutral-800 px-4 py-2 text-white disabled:opacity-40"
        >
          {loadState === "loading" ? "Loading model..." : "Predict"}
        </button>
        <button
          onClick={handleBenchmark}
          disabled={!imageUrl || loadState === "loading"}
          className="rounded-md bg-neutral-700 px-4 py-2 text-white disabled:opacity-40"
        >
          Benchmark (30 runs)
        </button>
      </div>

      {error && <p className="text-sm text-red-500">{error}</p>}

      {probs && (
        <div className="w-full max-w-sm space-y-1">
          {EMOTION_CLASSES.map((label) => (
            <div key={label} className="flex items-center gap-2 text-sm">
              <span className="w-20 shrink-0">{label}</span>
              <div className="h-3 flex-1 overflow-hidden rounded bg-neutral-800">
                <div
                  className="h-full bg-emerald-500"
                  style={{ width: `${(probs[label] * 100).toFixed(1)}%` }}
                />
              </div>
              <span className="w-12 shrink-0 text-right">{(probs[label] * 100).toFixed(1)}%</span>
            </div>
          ))}
        </div>
      )}

      {benchmark && (
        <div className="text-sm text-neutral-400">
          <p>runs: {benchmark.runs}</p>
          <p>mean: {benchmark.meanMs.toFixed(1)} ms</p>
          <p>median: {benchmark.medianMs.toFixed(1)} ms</p>
          <p>p95: {benchmark.p95Ms.toFixed(1)} ms</p>
          <p>
            min / max: {benchmark.minMs.toFixed(1)} / {benchmark.maxMs.toFixed(1)} ms
          </p>
        </div>
      )}
    </main>
  );
}
