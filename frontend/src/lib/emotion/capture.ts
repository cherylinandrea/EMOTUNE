/**
 * Browser-only helper: pulls pixel data out of an <img>, <video>, or
 * <canvas> element into the plain RawImage shape preprocess.ts expects.
 * Kept separate from preprocess.ts so that file can stay pure/DOM-free and
 * unit-testable in plain Node.
 */

import type { RawImage } from "./preprocess";

export function captureRawImage(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement
): RawImage {
  const width =
    source instanceof HTMLVideoElement ? source.videoWidth : source.width;
  const height =
    source instanceof HTMLVideoElement ? source.videoHeight : source.height;

  if (!width || !height) {
    throw new Error("Source element has no pixel dimensions yet (not loaded/ready?).");
  }

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("Could not get a 2D canvas context.");
  }
  ctx.drawImage(source, 0, 0, width, height);
  const imageData = ctx.getImageData(0, 0, width, height);
  return { data: imageData.data, width, height };
}
