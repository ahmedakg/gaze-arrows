// One frame: detect faces -> crop each box -> resize 448 -> gaze model -> arrow vectors.
import { gazeToArrow, preprocessRgba, INPUT_SIZE } from "./gaze";
import { clampBox, type Box } from "./geometry";

export interface FaceArrow {
  /** Face box in frame pixels. */
  box: Box;
  /** Yaw and pitch in radians. */
  yaw: number;
  pitch: number;
  /** Arrow end point offset from the box center, in frame pixels. */
  dx: number;
  dy: number;
}

export interface RawDetection {
  boundingBox?: { originX: number; originY: number; width: number; height: number };
  categories?: Array<{ score?: number }>;
}

export interface DetectorLike {
  detectForVideo(source: unknown, timestampMs: number): { detections: RawDetection[] };
}

export interface GazeModelLike {
  estimate(rgba: Uint8ClampedArray): Promise<{ yaw: number; pitch: number }>;
}

export interface CropGrabber {
  /** Draw the box region of `source` at 448x448 and return its RGBA pixels. */
  grab(source: CanvasImageSource, box: Box): Uint8ClampedArray;
}

export function createCropGrabber(): CropGrabber {
  const canvas = document.createElement("canvas");
  canvas.width = INPUT_SIZE;
  canvas.height = INPUT_SIZE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Could not create the crop canvas.");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "medium";
  return {
    grab(source, box) {
      ctx.clearRect(0, 0, INPUT_SIZE, INPUT_SIZE);
      ctx.drawImage(source, box.x, box.y, box.width, box.height, 0, 0, INPUT_SIZE, INPUT_SIZE);
      return ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
    },
  };
}

/** RGBA 448x448 crop -> normalized 1x3x448x448 tensor. Exported for tests. */
export function rgbaToTensorData(rgba: Uint8ClampedArray): Float32Array {
  return preprocessRgba(rgba, INPUT_SIZE, INPUT_SIZE);
}

/**
 * Detect faces in the source frame and estimate gaze for each face.
 * Follows onnx_inference.py: crop the face box (no landmark step), resize to 448x448,
 * run the model, decode yaw/pitch, build the arrow from the box width.
 */
export async function processFrame(
  source: CanvasImageSource,
  frameWidth: number,
  frameHeight: number,
  detector: DetectorLike,
  model: GazeModelLike,
  cropper: CropGrabber,
  timestampMs: number,
  minScore: number = 0.35,
): Promise<FaceArrow[]> {
  const result = detector.detectForVideo(source, timestampMs);
  const arrows: FaceArrow[] = [];
  for (const detection of result.detections ?? []) {
    const raw = detection.boundingBox;
    if (!raw) continue;
    const score = detection.categories?.[0]?.score ?? 1;
    if (score < minScore) continue;
    const box = clampBox(
      { x: raw.originX, y: raw.originY, width: raw.width, height: raw.height },
      frameWidth,
      frameHeight,
    );
    if (!box) continue;
    const rgba = cropper.grab(source, box);
    const { yaw, pitch } = await model.estimate(rgba);
    const { dx, dy } = gazeToArrow(yaw, pitch, box.width);
    arrows.push({ box, yaw, pitch, dx, dy });
  }
  return arrows;
}
