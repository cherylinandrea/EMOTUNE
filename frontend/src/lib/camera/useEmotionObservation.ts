"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { EmotionModel, configureOrtWasmPath } from "../emotion/model";
import { captureRawImageRegion } from "../emotion/capture";
import { EMOTION_CLASSES } from "../emotion/labels";
import { LiveFaceDetector, padAndClampBoundingBox, type PixelBoundingBox } from "../face-detection/faceDetector";
import { TemporalAggregator, DEFAULT_AGGREGATOR_CONFIG, type AggregationResult } from "../aggregation/temporalAggregator";

const MIN_INFERENCE_INTERVAL_MS = 600;

export type ObservationPhase =
  | "not-started"
  | "requesting-camera"
  | "camera-denied"
  | "camera-error"
  | "loading-models"
  | "model-error"
  | "idle"
  | "observing";

export interface UseEmotionObservation {
  phase: ObservationPhase;
  errorDetail: string | null;
  remainingMs: number;
  videoRef: React.RefObject<HTMLVideoElement>;
  overlayRef: React.RefObject<HTMLCanvasElement>;
  beginSetup: () => void;
  startObservation: () => void;
}

export function useEmotionObservation(onComplete: (result: AggregationResult) => void): UseEmotionObservation {
  const [phase, setPhase] = useState<ObservationPhase>("not-started");
  const [errorDetail, setErrorDetail] = useState<string | null>(null);
  const [remainingMs, setRemainingMs] = useState(DEFAULT_AGGREGATOR_CONFIG.windowMs);
  const [started, setStarted] = useState(false);
  const startedRef = useRef(false);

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
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  // --- camera permission + stream ----------------------------------------
  useEffect(() => {
    if (!started) return;
    let cancelled = false;

    async function startCamera() {
      setPhase("requesting-camera");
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
        setPhase("loading-models");
      } catch (err) {
        if (cancelled) return;
        const name = err instanceof DOMException ? err.name : "";
        if (name === "NotAllowedError" || name === "PermissionDeniedError") {
          setPhase("camera-denied");
        } else {
          setPhase("camera-error");
          setErrorDetail(err instanceof Error ? err.message : String(err));
        }
      }
    }

    startCamera();
    return () => {
      cancelled = true;
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, [started]);

  // --- load face detector + emotion model ---------------------------------
  useEffect(() => {
    if (phase !== "loading-models") return;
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
        setPhase("idle");
      } catch (err) {
        if (cancelled) return;
        setPhase("model-error");
        setErrorDetail(err instanceof Error ? err.message : String(err));
      }
    }

    loadModels();
    return () => {
      cancelled = true;
    };
  }, [phase]);

  // --- render loop: face tracking every frame, throttled inference -------
  useEffect(() => {
    if (phase !== "idle" && phase !== "observing") return;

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
            setPhase("idle");
            onCompleteRef.current(aggregator.finalize());
          }
        }
      }

      rafRef.current = requestAnimationFrame(tick);
    }

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [phase]);

  const beginSetup = useCallback(() => {
    // Guard with a ref, not the functional-updater form of setStarted:
    // calling setPhase() as a side effect inside a setState updater
    // violates React's "updater functions must be pure" rule (updaters
    // are invoked twice under Strict Mode specifically to catch this).
    // The ref check is a plain synchronous read/write with no such
    // constraint, and the two setState calls below are then simple,
    // independent, pure assignments.
    if (startedRef.current) return;
    startedRef.current = true;
    setStarted(true);
    setPhase("requesting-camera");
  }, []);

  const startObservation = useCallback(() => {
    aggregatorRef.current.start(performance.now());
    observingRef.current = true;
    setRemainingMs(DEFAULT_AGGREGATOR_CONFIG.windowMs);
    setPhase("observing");
  }, []);

  return { phase, errorDetail, remainingMs, videoRef, overlayRef, beginSetup, startObservation };
}
