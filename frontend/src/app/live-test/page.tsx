"use client";

import { useEffect, useRef, useState } from "react";
import { EmotionModel, configureOrtWasmPath, type EmotionProbabilities } from "@/lib/emotion/model";
import { captureRawImageRegion } from "@/lib/emotion/capture";
import { EMOTION_CLASSES } from "@/lib/emotion/labels";
import {
  LiveFaceDetector,
  padAndClampBoundingBox,
  type PixelBoundingBox,
} from "@/lib/face-detection/faceDetector";

// Emotion inference (ONNX, ~100-200ms measured in Step 3) is far more
// expensive than face detection (MediaPipe, sub-frame) and must NOT run on
// every animation frame. This throttles how often a new prediction is
// kicked off; face-box tracking still updates every frame regardless, so
// the overlay stays smooth even while inference runs less often.
const MIN_INFERENCE_INTERVAL_MS = 600;

type PipelineState =
  | "requesting-camera"
  | "camera-denied"
  | "camera-error"
  | "loading-models"
  | "model-error"
  | "ready";

export default function LiveTestPage() {
  const [state, setState] = useState<PipelineState>("requesting-camera");
  const [errorDetail, setErrorDetail] = useState<string | null>(null);
  const [hasFace, setHasFace] = useState(false);
  const [probs, setProbs] = useState<EmotionProbabilities | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const faceDetectorRef = useRef<LiveFaceDetector | null>(null);
  const emotionModelRef = useRef<EmotionModel | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastInferenceAtRef = useRef(0);
  const inferenceInFlightRef = useRef(false);
  const streamRef = useRef<MediaStream | null>(null);

  // --- Step 1: camera permission + stream ---------------------------------
  useEffect(() => {
    let cancelled = false;

    async function startCamera() {
      setState("requesting-camera");
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user" },
          audio: false,
        });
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
        if (name === "NotAllowedError" || name === "PermissionDeniedError") {
          setState("camera-denied");
        } else {
          setState("camera-error");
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

  // --- Step 2: load the face detector + emotion model in parallel --------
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
        setState("ready");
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

  // --- Step 3: render loop — face tracking every frame, throttled inference ---
  useEffect(() => {
    if (state !== "ready") return;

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

      if (video && faceDetector && video.readyState >= 2) {
        const now = performance.now();
        // detectForVideo requires a video with real dimensions and a
        // strictly increasing timestamp — both satisfied here.
        const result = faceDetector.detect(video, now);
        const box = result.status === "no-face" ? null : result.box;
        setHasFace(result.status !== "no-face");
        drawBox(box, video.videoWidth, video.videoHeight);

        if (
          box &&
          emotionModel &&
          !inferenceInFlightRef.current &&
          now - lastInferenceAtRef.current > MIN_INFERENCE_INTERVAL_MS
        ) {
          lastInferenceAtRef.current = now;
          inferenceInFlightRef.current = true;
          const paddedBox = padAndClampBoundingBox(box, video.videoWidth, video.videoHeight);
          const raw = captureRawImageRegion(video, paddedBox);
          emotionModel
            .predict(raw)
            .then((predictionResult) => setProbs(predictionResult))
            .catch((err) => console.error("Emotion inference failed:", err))
            .finally(() => {
              inferenceInFlightRef.current = false;
            });
        } else if (!box) {
          setProbs(null);
        }
      }

      rafRef.current = requestAnimationFrame(tick);
    }

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [state]);

  return (
    <main className="flex min-h-screen flex-col items-center gap-6 p-8">
      <h1 className="text-3xl font-light tracking-tight">EmoTune — Live Inference (Step 4)</h1>
      <p className="max-w-xl text-center text-sm text-neutral-500">
        Camera -&gt; MediaPipe face detection -&gt; crop -&gt; preprocessing -&gt; ONNX Runtime Web.
        This shows the single-latest-frame prediction, unaggregated. For the real 5-6 second
        confidence-weighted aggregation into one confirmed emotion, see Step 5&apos;s
        <code> /aggregation-test</code> page.
      </p>

      {state === "requesting-camera" && <p>Requesting camera permission...</p>}
      {state === "camera-denied" && (
        <p className="text-red-500">
          Camera permission was denied. Allow camera access in your browser settings and reload.
        </p>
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

      {state === "ready" && !hasFace && <p className="text-sm text-neutral-500">No face detected.</p>}

      {probs && (
        <div className="w-full max-w-sm space-y-1">
          {EMOTION_CLASSES.map((label) => (
            <div key={label} className="flex items-center gap-2 text-sm">
              <span className="w-20 shrink-0">{label}</span>
              <div className="h-3 flex-1 overflow-hidden rounded bg-neutral-800">
                <div className="h-full bg-emerald-500" style={{ width: `${(probs[label] * 100).toFixed(1)}%` }} />
              </div>
              <span className="w-12 shrink-0 text-right">{(probs[label] * 100).toFixed(1)}%</span>
            </div>
          ))}
        </div>
      )}
    </main>
  );
}
