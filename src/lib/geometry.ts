// Coordinate helpers shared by the overlay renderer and the tests.
// All coordinates are in video (frame) pixels unless the name says "stage".

export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Point {
  x: number;
  y: number;
}

export interface CoverTransform {
  /** Frame pixels -> stage CSS pixels. */
  scale: number;
  offsetX: number;
  offsetY: number;
}

/**
 * Clamp a detector box to the frame, the same way the repo does with
 * `x_min, y_min, x_max, y_max = map(int, bbox[:4])` and a slice crop.
 * Returns null when the crop would be empty.
 */
export function clampBox(box: Box, frameWidth: number, frameHeight: number): Box | null {
  const x1 = clamp(Math.trunc(box.x), 0, frameWidth);
  const y1 = clamp(Math.trunc(box.y), 0, frameHeight);
  const x2 = clamp(Math.trunc(box.x + box.width), 0, frameWidth);
  const y2 = clamp(Math.trunc(box.y + box.height), 0, frameHeight);
  const width = x2 - x1;
  const height = y2 - y1;
  if (width <= 0 || height <= 0) return null;
  return { x: x1, y: y1, width, height };
}

export function boxCenter(box: Box): Point {
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

/**
 * The video uses CSS `object-fit: cover`. This gives the matching transform
 * from frame pixels to stage pixels (stage is the visible box in CSS px).
 */
export function coverTransform(
  frameWidth: number,
  frameHeight: number,
  stageWidth: number,
  stageHeight: number,
): CoverTransform {
  if (frameWidth <= 0 || frameHeight <= 0 || stageWidth <= 0 || stageHeight <= 0) {
    return { scale: 1, offsetX: 0, offsetY: 0 };
  }
  const scale = Math.max(stageWidth / frameWidth, stageHeight / frameHeight);
  return {
    scale,
    offsetX: (stageWidth - frameWidth * scale) / 2,
    offsetY: (stageHeight - frameHeight * scale) / 2,
  };
}

/** Map a frame point to canvas pixels (stage CSS px * pixelRatio). */
export function frameToCanvas(
  point: Point,
  transform: CoverTransform,
  pixelRatio: number = 1,
): Point {
  return {
    x: (point.x * transform.scale + transform.offsetX) * pixelRatio,
    y: (point.y * transform.scale + transform.offsetY) * pixelRatio,
  };
}

/**
 * Front camera: the picture is mirrored with CSS scaleX(-1) on both the video
 * and the arrow canvas. This maps a stage x to where it appears on screen.
 * (Used by tests and debugging; the canvas itself draws in unmirrored frame space.)
 */
export function mirrorStageX(x: number, stageWidth: number): number {
  return stageWidth - x;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}
