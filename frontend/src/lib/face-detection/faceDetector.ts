/**
 * Browser-side face detection via MediaPipe's current Tasks Vision API
 * (`@mediapipe/tasks-vision`'s `FaceDetector`, NOT the deprecated
 * `@mediapipe/face_detection` package).
 *
 * This module only detects faces and reports their status/bounding box in
 * pixel coordinates of the given video frame. It does not do anything with
 * that box — cropping, preprocessing, and emotion inference stay in
 * lib/emotion/; deciding what a whole observation window means stays in
 * lib/aggregation/.
 *
 * UPDATED for Step 5: detect() now returns a status — "no-face",
 * "single-face", or "multiple-faces" — instead of just a box or null.
 * Step 4 only needed a box to draw and crop; Step 5's temporal aggregator
 * needs to know when multiple faces were in frame, so this is now
 * surfaced explicitly rather than silently discarded.
 */

import {
  FilesetResolver,
  FaceDetector as MediaPipeFaceDetector,
  type Detection,
} from "@mediapipe/tasks-vision";

export interface PixelBoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface FaceDetectionOptions {
  /** Path to the directory containing MediaPipe's wasm runtime files (e.g. "/mediapipe/wasm"). */
  wasmBasePath: string;
  /** Path/URL to the blaze_face_short_range.tflite model (e.g. "/models/blaze_face_short_range.tflite"). */
  modelAssetPath: string;
  minDetectionConfidence?: number;
  delegate?: "CPU" | "GPU";
}

export type FaceDetectionStatus =
  | { status: "no-face" }
  | { status: "single-face"; box: PixelBoundingBox }
  /** `box` is the primary (largest) face, usable for cropping if you want to keep showing *a* prediction while multiple faces are present; the aggregator is what actually turns this status into the "multiple-faces" result state. */
  | { status: "multiple-faces"; box: PixelBoundingBox };

function boundingBoxArea(detection: Detection): number {
  const box = detection.boundingBox;
  if (!box) return 0;
  return box.width * box.height;
}

/** Of possibly-several detected faces, pick the largest (most likely the primary subject closest to camera) as the one to crop, while still reporting that multiple faces were present. */
function pickPrimaryDetection(detections: Detection[]): Detection | null {
  if (detections.length === 0) return null;
  return detections.reduce((largest, d) => (boundingBoxArea(d) > boundingBoxArea(largest) ? d : largest));
}

export class LiveFaceDetector {
  private detector: MediaPipeFaceDetector;

  private constructor(detector: MediaPipeFaceDetector) {
    this.detector = detector;
  }

  static async load(options: FaceDetectionOptions): Promise<LiveFaceDetector> {
    const vision = await FilesetResolver.forVisionTasks(options.wasmBasePath);
    const detector = await MediaPipeFaceDetector.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: options.modelAssetPath,
        delegate: options.delegate ?? "GPU",
      },
      runningMode: "VIDEO",
      minDetectionConfidence: options.minDetectionConfidence ?? 0.5,
    });
    return new LiveFaceDetector(detector);
  }

  /**
   * Detect faces in the current frame of `video` and report the status —
   * no face, exactly one, or more than one — plus the primary face's
   * bounding box in pixel coordinates when at least one was found.
   *
   * IMPORTANT: this must be called with the RAW (unmirrored) video element.
   * Any left/right mirroring for display (a selfie-style preview) must be
   * done with a CSS transform on the <video> element, never by flipping the
   * underlying pixel data — detectForVideo, and everything downstream of
   * it, always operates on the true unmirrored frame.
   *
   * detectForVideo() is synchronous (MediaPipe's own design) and requires
   * a strictly increasing timestamp across calls for the same video.
   */
  detect(video: HTMLVideoElement, timestampMs: number): FaceDetectionStatus {
    const result = this.detector.detectForVideo(video, timestampMs);
    const count = result.detections.length;

    if (count === 0) {
      return { status: "no-face" };
    }

    const primary = pickPrimaryDetection(result.detections);
    if (!primary || !primary.boundingBox) {
      return { status: "no-face" };
    }

    const { originX, originY, width, height } = primary.boundingBox;
    const box: PixelBoundingBox = { x: originX, y: originY, width, height };

    return count === 1 ? { status: "single-face", box } : { status: "multiple-faces", box };
  }
}

/** Expand a tight face bounding box by a margin (as a fraction of its size) and clamp to the frame bounds. BlazeFace's raw box is often tight around just eyes/nose/mouth; a little padding gives the model more context, matching how FER2013 crops aren't pixel-perfect-tight either. */
export function padAndClampBoundingBox(
  box: PixelBoundingBox,
  frameWidth: number,
  frameHeight: number,
  marginFraction = 0.25
): PixelBoundingBox {
  const marginX = box.width * marginFraction;
  const marginY = box.height * marginFraction;

  const x0 = Math.max(0, box.x - marginX);
  const y0 = Math.max(0, box.y - marginY);
  const x1 = Math.min(frameWidth, box.x + box.width + marginX);
  const y1 = Math.min(frameHeight, box.y + box.height + marginY);

  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}
