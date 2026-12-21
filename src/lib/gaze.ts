// Gaze model math, copied from yakhyo/gaze-estimation (MIT):
//   onnx_inference.py  -> preprocess(), softmax(), decode()
//   utils/helpers.py   -> draw_gaze(), gaze_to_3d()
//   config.py          -> gaze360: bins=90, binwidth=4, angle=180

export const INPUT_SIZE = 448;
export const INPUT_MEAN = [0.485, 0.456, 0.406] as const;
export const INPUT_STD = [0.229, 0.224, 0.225] as const;

export const NUM_BINS = 90;
export const BIN_WIDTH = 4;
export const ANGLE_OFFSET = 180;

export interface GazeAngles {
  /** Horizontal angle in radians. Positive looks to the left side of the (unmirrored) frame. */
  yaw: number;
  /** Vertical angle in radians. Positive looks down. */
  pitch: number;
}

export interface ArrowVector {
  dx: number;
  dy: number;
}

/**
 * Turn RGBA pixels of a 448x448 face crop into the model input tensor.
 * RGB order, divided by 255, ImageNet mean/std, HWC -> CHW, one batch item.
 * Same as GazeEstimationONNX.preprocess() (which resizes with cv2.resize and converts BGR->RGB).
 */
export function preprocessRgba(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number = INPUT_SIZE,
  height: number = INPUT_SIZE,
): Float32Array {
  const pixels = width * height;
  if (rgba.length < pixels * 4) {
    throw new Error(`Expected at least ${pixels * 4} RGBA bytes, got ${rgba.length}`);
  }
  const out = new Float32Array(3 * pixels);
  const [mr, mg, mb] = INPUT_MEAN;
  const [sr, sg, sb] = INPUT_STD;
  for (let i = 0; i < pixels; i++) {
    const o = i * 4;
    out[i] = (rgba[o] / 255 - mr) / sr;
    out[pixels + i] = (rgba[o + 1] / 255 - mg) / sg;
    out[2 * pixels + i] = (rgba[o + 2] / 255 - mb) / sb;
  }
  return out;
}

/** Numerically stable softmax (same result as the repo's softmax over axis 1). */
export function softmax(logits: ArrayLike<number>): Float64Array {
  const n = logits.length;
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    if (logits[i] > max) max = logits[i];
  }
  const probs = new Float64Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] - max);
    probs[i] = e;
    sum += e;
  }
  for (let i = 0; i < n; i++) probs[i] /= sum;
  return probs;
}

/**
 * Decode one 90-bin logit vector to an angle in degrees.
 * repo: sum(softmax(logits) * arange(90)) * 4 - 180
 */
export function decodeAngleDegrees(logits: ArrayLike<number>): number {
  if (logits.length !== NUM_BINS) {
    throw new Error(`Expected ${NUM_BINS} bins, got ${logits.length}`);
  }
  const probs = softmax(logits);
  let expected = 0;
  for (let i = 0; i < NUM_BINS; i++) expected += probs[i] * i;
  return expected * BIN_WIDTH - ANGLE_OFFSET;
}

/** Decode the model's two outputs (yaw logits, pitch logits) to radians. */
export function decodeGaze(
  yawLogits: ArrayLike<number>,
  pitchLogits: ArrayLike<number>,
): GazeAngles {
  const deg2rad = Math.PI / 180;
  return {
    yaw: decodeAngleDegrees(yawLogits) * deg2rad,
    pitch: decodeAngleDegrees(pitchLogits) * deg2rad,
  };
}

/**
 * Arrow vector in frame pixels for a face box of the given length.
 * repo utils/helpers.py draw_gaze():
 *   length = x_max - x_min
 *   dx = -length * sin(yaw) * cos(pitch)
 *   dy = -length * sin(pitch)
 */
export function gazeToArrow(yaw: number, pitch: number, length: number): ArrowVector {
  return {
    dx: -length * Math.sin(pitch === 0 ? yaw : yaw) * Math.cos(pitch),
    dy: -length * Math.sin(pitch),
  };
}
