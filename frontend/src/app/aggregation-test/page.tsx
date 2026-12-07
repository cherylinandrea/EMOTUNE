"use client";

import { useEffect, useRef, useState } from "react";
import { EmotionModel, configureOrtWasmPath } from "@/lib/emotion/model";
import { captureRawImageRegion } from "@/lib/emotion/capture";
import { EMOTION_CLASSES, type EmotionLabel } from "@/lib/emotion/labels";
import {
  LiveFaceDetector,
  padAndClampBoundingBox,
  type PixelBoundingBox,
} from "@/lib/face-detection/faceDetector";
import {
  TemporalAggregator,
  DEFAULT_AGGREGATOR_CONFIG,
  type AggregationResult,
} from "@/lib/aggregation/temporalAggregator";

// Same throttle as Step 4's /live-test, for the same reason: ONNX inference
// (~100-200ms measured in Step 3) is far too slow to run every video frame.
const MIN_INFERENCE_INTERVAL_MS = 600;

type PipelineState =
  | "requesting-camera"
  | "camera-denied"
  | "camera-error"
  | "loading-models"
  | "model-error"
  | "idle"
  | "observing"
  | "result";

export default function AggregationTestPage() {
  const [state, setState] = useState<PipelineState>("requesting-camera");
  const [errorDetail, setErrorDetail] = useState<string | null>(null);
  const [remainingMs, setRemainingMs] = useState(DEFAULT_AGGREGATOR_CONFIG.windowMs);
  const [result, setResult] = useState<AggregationResult | null>(null);
  const [manualMood, setManualMood] = useState<EmotionLabel | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const faceDetectorRef = useRef<LiveFaceDetector | null>(null);
  const emotionModelRef = useRef<EmotionModel | null>(null);
  const aggregatorRef = useRef<TemporalAggregator>(new TemporalAggregator());
  const rafRef = useRef<number | null>(null);
  const lastInferenceAtRef = useRef(0);
  const inferenceInFlightRef = useRef(false);
  const streamRef = useRef<MediaStream | null>(null);
  const observingRef = useRef(false);

  // --- camera permission + stream (same as Step 4) ------------------------
  useEffect(() => {
    let cancelled = false;

    async function startCamera() {
      setState("requesting-camera");
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        setState("loading-models");
      } catch (err) {
        if (cancelled) return;
        const name = err instanceof DOMException ? err.name : "";
        setState(name === "NotAllowedError" || name === "PermissionDeniedError" ? "camera-denied" : "camera-error");
        if (!(name === "NotAllowedError" || name === "PermissionDeniedError")) {
          setErrorDetail(err instanceof Error ? err.message : String(err));
        }
      }
    }

    startCamera();
    return () => {
      cancelled = true;
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  // --- load models (same as Step 4) ---------------------------------------
  useEffect(() => {
    if (state !== "loading-models") return;
    let cancelled = false;

    async function loadModels() {
      try {
        configureOrtWasmPath("/ort/");
        const [faceDetector, emotionModel] = await Promise.all([
          LiveFaceDetector.load({
            wasmBasePath: "/mediapipe/wasm",
            modelAssetPath: "/models/blaze_face_short_range.tflite",
          }),
          EmotionModel.load("/models/emotune.onnx", "/models/emotune.onnx.json"),
        ]);
        if (cancelled) return;
        faceDetectorRef.current = faceDetector;
        emotionModelRef.current = emotionModel;
        setState("idle");
      } catch (err) {
        if (cancelled) return;
        setState("model-error");
        setErrorDetail(err instanceof Error ? err.message : String(err));
      }
    }

    loadModels();
    return () => {
      cancelled = true;
    };
  }, [state]);

  // --- render loop: runs continuously once ready; only feeds the
  //     aggregator and shows a confirmed result while "observing" ---------
  useEffect(() => {
    if (state !== "idle" && state !== "observing") return;

    function drawBox(box: PixelBoundingBox | null, frameWidth: number, frameHeight: number) {
      const canvas = overlayRef.current;
      if (!canvas) return;
      canvas.width = frameWidth;
      canvas.height = frameHeight;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.clearRect(0, 0, frameWidth, frameHeight);
      if (!box) return;
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = Math.max(2, frameWidth * 0.004);
      ctx.strokeRect(box.x, box.y, box.width, box.height);
    }

    function tick() {
      const video = videoRef.current;
      const faceDetector = faceDetectorRef.current;
      const emotionModel = emotionModelRef.current;
      const aggregator = aggregatorRef.current;

      if (video && faceDetector && video.readyState >= 2) {
        const now = performance.now();
        const detection = faceDetector.detect(video, now);
        const box = detection.status === "no-face" ? null : detection.box;
        drawBox(box, video.videoWidth, video.videoHeight);

        if (observingRef.current) {
          aggregator.addFrame(detection.status);

          if (
            detection.status === "single-face" &&
            emotionModel &&
            !inferenceInFlightRef.current &&
            now - lastInferenceAtRef.current > MIN_INFERENCE_INTERVAL_MS
          ) {
            lastInferenceAtRef.current = now;
            inferenceInFlightRef.current = true;
            const paddedBox = padAndClampBoundingBox(detection.box, video.videoWidth, video.videoHeight);
            const raw = captureRawImageRegion(video, paddedBox);
            emotionModel
              .predict(raw)
              .then((probabilities) => {
                const confidence = Math.max(...EMOTION_CLASSES.map((l) => probabilities[l]));
                aggregator.addPrediction({ probabilities, confidence });
              })
              .catch((err) => console.error("Emotion inference failed:", err))
              .finally(() => {
                inferenceInFlightRef.current = false;
              });
          }

          setRemainingMs(aggregator.getRemainingMs(now));

          if (aggregator.isComplete(now)) {
            observingRef.current = false;
            const finalResult = aggregator.finalize();
            setResult(finalResult);
            setState("result");
          }
        }
      }

      rafRef.current = requestAnimationFrame(tick);
    }

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [state]);

  function startObservation() {
    aggregatorRef.current.start(performance.now());
    observingRef.current = true;
    setResult(null);
    setManualMood(null);
    setRemainingMs(DEFAULT_AGGREGATOR_CONFIG.windowMs);
    setState("observing");
  }

  function pickManualMood(label: EmotionLabel) {
    setManualMood(label);
    setResult(null);
    setState("result");
  }

  const canObserve = state === "idle" || state === "result";

  return (
    <main className="flex min-h-screen flex-col items-center gap-6 p-8">
      <h1 className="text-3xl font-light tracking-tight">EmoTune — Observation (Step 5)</h1>
      <p className="max-w-xl text-center text-sm text-neutral-500">
        A single 5.5-second observation, confidence-weighted across every valid prediction
        collected during it, ending in ONE confirmed result — never a frame-by-frame guess.
      </p>

      {state === "requesting-camera" && <p>Requesting camera permission...</p>}
      {state === "camera-denied" && (
        <p className="text-red-500">Camera permission was denied. Allow camera access and reload.</p>
      )}
      {state === "camera-error" && (
        <p className="text-red-500">Could not access the camera{errorDetail ? `: ${errorDetail}` : "."}</p>
      )}
      {state === "loading-models" && <p>Loading face detector and emotion model...</p>}
      {state === "model-error" && (
        <p className="text-red-500">Failed to load models{errorDetail ? `: ${errorDetail}` : "."}</p>
      )}

      <div className="relative" style={{ transform: "scaleX(-1)" }}>
        <video ref={videoRef} playsInline muted className="max-h-96 rounded-md border border-neutral-700" />
        <canvas ref={overlayRef} className="pointer-events-none absolute left-0 top-0 h-full w-full" />
      </div>

      {state === "observing" && (
        <p className="text-sm text-neutral-400">Observing... {(remainingMs / 1000).toFixed(1)}s remaining</p>
      )}

      {canObserve && (
        <button
          onClick={startObservation}
          className="rounded-md bg-neutral-800 px-5 py-2 text-white"
        >
          {state === "result" ? "Observe again" : "Start Observation"}
        </button>
      )}

      {state === "result" && manualMood && (
        <p className="text-lg">
          You told us you&apos;re feeling <strong>{manualMood}</strong>.
        </p>
      )}

      {state === "result" && !manualMood && result && (
        <ResultMessage result={result} />
      )}

      {(state === "idle" || state === "result" || state === "observing") && (
        <div className="mt-2 flex flex-col items-center gap-2">
          <p className="text-xs text-neutral-500">Can&apos;t read your expression? Pick your mood instead.</p>
          <div className="flex flex-wrap justify-center gap-2">
            {EMOTION_CLASSES.map((label) => (
              <button
                key={label}
                onClick={() => pickManualMood(label)}
                className="rounded-full border border-neutral-600 px-3 py-1 text-xs text-neutral-300 hover:bg-neutral-800"
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      )}
    </main>
  );
}

function ResultMessage({ result }: { result: AggregationResult }) {
  switch (result.state) {
    case "stable":
      return (
        <p className="text-lg">
          Looks like you&apos;re feeling <strong>{result.emotion}</strong>.
        </p>
      );
    case "mixed":
      return (
        <p className="text-lg">
          Hard to pin down a single feeling — somewhere between{" "}
          <strong>{result.topEmotions[0]}</strong> and <strong>{result.topEmotions[1]}</strong>.
        </p>
      );
    case "low-confidence":
      return <p className="text-lg">We&apos;re not confident enough to call this one — mind trying again?</p>;
    case "no-face":
      return <p className="text-lg">We couldn&apos;t see your face clearly enough during that observation.</p>;
    case "multiple-faces":
      return <p className="text-lg">We saw more than one face — make sure only you are in frame and try again.</p>;
  }
}
