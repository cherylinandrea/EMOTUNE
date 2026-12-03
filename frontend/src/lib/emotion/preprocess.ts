/**
 * Preprocessing that mirrors ml/src/transforms.py's `build_eval_transforms`
 * EXACTLY, step for step, so a browser prediction matches what the trained
 * PyTorch/ONNX model actually saw during evaluation:
 *
 *   1. Grayscale (3-channel replication of the same luma value)
 *   2. Resize (shorter edge -> IMAGE_SIZE, aspect ratio preserved)
 *   3. CenterCrop (IMAGE_SIZE x IMAGE_SIZE)
 *   4. ToTensor (0-255 -> 0-1)
 *   5. Normalize (ImageNet mean/std, per channel)
 *
 * Deliberately pure and DOM-free (no <canvas>, no Image/Video elements) so
 * this logic can be unit-tested in plain Node and reused from a Web Worker.
 * The caller is responsible for getting pixel data into a plain
 * {data, width, height} shape (a real browser ImageData object already has
 * exactly this shape).
 *
 * IMPORTANT: the model was trained on FER2013, which is grayscale at the
 * source. A live color webcam frame MUST be grayscale-converted here before
 * being fed to the model, or its predictions will be unreliable — this is
 * not optional, it matches the training data distribution.
 */

export interface RawImage {
  data: Uint8ClampedArray; // RGBA, length = width * height * 4
  width: number;
  height: number;
}

export const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const;
export const IMAGENET_STD = [0.229, 0.224, 0.225] as const;

/**
 * RGBA -> single-channel grayscale luma, using the same ITU-R 601-2
 * coefficients PIL's Image.convert("L") uses (0.299, 0.587, 0.114), so a
 * color frame grayscales the same way Python would.
 */
export function toGrayscale(image: RawImage): Float32Array {
  const { data, width, height } = image;
  const out = new Float32Array(width * height);
  for (let i = 0, p = 0; i < out.length; i++, p += 4) {
    out[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  }
  return out;
}

/**
 * Bilinear resize of a single-channel image to an exact target size.
 * (Canvas-based resizing is faster in a real browser and is what the
 * production `model.ts` path uses via OffscreenCanvas; this pure version
 * exists so the resampling math itself can be unit-tested without a DOM.)
 */
export function resizeGray(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): Float32Array {
  const dst = new Float32Array(dstW * dstH);
  const xRatio = srcW / dstW;
  const yRatio = srcH / dstH;

  for (let y = 0; y < dstH; y++) {
    const srcY = (y + 0.5) * yRatio - 0.5;
    const y0 = Math.max(0, Math.floor(srcY));
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = srcY - y0;

    for (let x = 0; x < dstW; x++) {
      const srcX = (x + 0.5) * xRatio - 0.5;
      const x0 = Math.max(0, Math.floor(srcX));
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = srcX - x0;

      const topLeft = src[y0 * srcW + x0];
      const topRight = src[y0 * srcW + x1];
      const bottomLeft = src[y1 * srcW + x0];
      const bottomRight = src[y1 * srcW + x1];

      const top = topLeft * (1 - wx) + topRight * wx;
      const bottom = bottomLeft * (1 - wx) + bottomRight * wx;
      dst[y * dstW + x] = top * (1 - wy) + bottom * wy;
    }
  }
  return dst;
}

/** Resize so the shorter edge equals `size`, preserving aspect ratio (matches torchvision.transforms.Resize(size)). */
export function resizeShorterEdge(
  src: Float32Array,
  srcW: number,
  srcH: number,
  size: number
): { data: Float32Array; width: number; height: number } {
  let dstW: number;
  let dstH: number;
  if (srcW <= srcH) {
    dstW = size;
    dstH = Math.round((srcH * size) / srcW);
  } else {
    dstH = size;
    dstW = Math.round((srcW * size) / srcH);
  }
  return { data: resizeGray(src, srcW, srcH, dstW, dstH), width: dstW, height: dstH };
}

/** Crop a centered size x size square out of a (possibly larger) single-channel image. */
export function centerCrop(
  src: Float32Array,
  srcW: number,
  srcH: number,
  size: number
): Float32Array {
  const startX = Math.max(0, Math.floor((srcW - size) / 2));
  const startY = Math.max(0, Math.floor((srcH - size) / 2));
  const out = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      out[y * size + x] = src[(startY + y) * srcW + (startX + x)];
    }
  }
  return out;
}

/**
 * Replicate a single-channel [0,255] image into 3 ImageNet-normalized
 * channels, laid out in CHW order (what the ONNX model's "input" expects:
 * [1, 3, size, size]).
 */
export function toNormalizedCHW(gray: Float32Array, size: number): Float32Array {
  const out = new Float32Array(3 * size * size);
  const planeLen = size * size;
  for (let c = 0; c < 3; c++) {
    const mean = IMAGENET_MEAN[c];
    const std = IMAGENET_STD[c];
    const base = c * planeLen;
    for (let i = 0; i < planeLen; i++) {
      out[base + i] = (gray[i] / 255 - mean) / std;
    }
  }
  return out;
}

/** Full pipeline: RawImage -> normalized CHW Float32Array ready for the model's "input". */
export function preprocessImage(image: RawImage, imageSize: number): Float32Array {
  const gray = toGrayscale(image);
  const resized = resizeShorterEdge(gray, image.width, image.height, imageSize);
  const cropped = centerCrop(resized.data, resized.width, resized.height, imageSize);
  return toNormalizedCHW(cropped, imageSize);
}
