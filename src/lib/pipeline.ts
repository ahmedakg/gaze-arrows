// Frame processing helpers: detect faces -> crop each box -> resize 448 -> gaze model -> arrow vectors.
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

export interface AsyncDetectorLike {
  detectForVideo(source: unknown, timestampMs: number): Promise<{ detections: unknown[] }>;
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

/** Default width of the small frame the face detector looks at. */
export const DETECT_MAX_WIDTH = 320;

export interface Downscaler {
  canvas: HTMLCanvasElement;
  width: number;
  height: number;
  /** Multiply a detection box from canvas pixels back to frame pixels. */
  scaleX: number;
  scaleY: number;
  /** Copy and shrink a source frame onto the small canvas. */
  draw(source: CanvasImageSource, frameWidth: number, frameHeight: number): void;
}

/** Small canvas for the face detector: the detector runs on a reduced width, not the full video. */
export function createDownscaler(maxWidth: number = DETECT_MAX_WIDTH): Downscaler {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Could not create the detector canvas.");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "medium";
  return {
    canvas,
    width: 0,
    height: 0,
    scaleX: 1,
    scaleY: 1,
    draw(source, frameWidth, frameHeight) {
      const ratio = frameWidth > maxWidth ? maxWidth / frameWidth : 1;
      const width = Math.max(1, Math.round(frameWidth * ratio));
      const height = Math.max(1, Math.round(frameHeight * ratio));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      ctx.drawImage(source, 0, 0, frameWidth, frameHeight, 0, 0, width, height);
      this.width = width;
      this.height = height;
      this.scaleX = frameWidth / width;
      this.scaleY = frameHeight / height;
    },
  };
}

/**
 * Turn detector output into clamped face boxes in frame pixels.
 * Boxes come in the reduced detector canvas size, so they are scaled back by scaleX/scaleY.
 */
export function detectionsToBoxes(
  detections: unknown[],
  scoreScale: { scaleX: number; scaleY: number },
  frameWidth: number,
  frameHeight: number,
  minScore: number = 0.35,
): Box[] {
  const boxes: Box[] = [];
  for (const item of detections) {
    const detection = item as RawDetection;
    const raw = detection.boundingBox;
    if (!raw) continue;
    const score = detection.categories?.[0]?.score ?? 1;
    if (score < minScore) continue;
    const box = clampBox(
      {
        x: raw.originX * scoreScale.scaleX,
        y: raw.originY * scoreScale.scaleY,
        width: raw.width * scoreScale.scaleX,
        height: raw.height * scoreScale.scaleY,
      },
      frameWidth,
      frameHeight,
    );
    if (box) boxes.push(box);
  }
  return boxes;
}

/** Detect faces on a small frame and return boxes in full-frame pixels. */
export async function detectFaces(
  detector: AsyncDetectorLike,
  smallFrame: CanvasImageSource,
  timestampMs: number,
  scale: { scaleX: number; scaleY: number },
  frameWidth: number,
  frameHeight: number,
  minScore: number = 0.35,
): Promise<Box[]> {
  const result = await detector.detectForVideo(smallFrame, timestampMs);
  return detectionsToBoxes(result.detections ?? [], scale, frameWidth, frameHeight, minScore);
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
  const boxes = detectionsToBoxes(result.detections ?? [], { scaleX: 1, scaleY: 1 }, frameWidth, frameHeight, minScore);
  const arrows: FaceArrow[] = [];
  for (const box of boxes) {
    const rgba = cropper.grab(source, box);
    const { yaw, pitch } = await model.estimate(rgba);
    const { dx, dy } = gazeToArrow(yaw, pitch, box.width);
    arrows.push({ box, yaw, pitch, dx, dy });
  }
  return arrows;
}
