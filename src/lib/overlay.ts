// Draws gaze arrows on the canvas that sits on top of the video.
import { boxCenter, frameToCanvas, type CoverTransform } from "./geometry";
import type { FaceArrow } from "./pipeline";

const ARROW_COLOR = "#ffd60a";
const OUTLINE_COLOR = "rgba(0, 0, 0, 0.72)";

export function drawArrows(
  ctx: CanvasRenderingContext2D,
  arrows: FaceArrow[],
  transform: CoverTransform,
  pixelRatio: number,
): void {
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  for (const arrow of arrows) {
    const center = boxCenter(arrow.box);
    const start = frameToCanvas(center, transform, pixelRatio);
    const end = frameToCanvas(
      { x: center.x + arrow.dx, y: center.y + arrow.dy },
      transform,
      pixelRatio,
    );

    const faceSize = Math.min(arrow.box.width, arrow.box.height) * transform.scale * pixelRatio;
    const lineWidth = clamp(faceSize * 0.05, 3.5 * pixelRatio, 9 * pixelRatio);
    const length = Math.hypot(end.x - start.x, end.y - start.y);
    const headLength = clamp(faceSize * 0.3, 10 * pixelRatio, Math.max(10 * pixelRatio, length * 0.5));

    // Dark outline first, then the bright arrow, so it stays visible on any background.
    drawArrow(ctx, start, end, headLength, lineWidth + 3 * pixelRatio, OUTLINE_COLOR);
    drawArrow(ctx, start, end, headLength, lineWidth, ARROW_COLOR);

    const dotRadius = clamp(faceSize * 0.06, 3.5 * pixelRatio, 7 * pixelRatio);
    ctx.beginPath();
    ctx.arc(start.x, start.y, dotRadius + 1.5 * pixelRatio, 0, Math.PI * 2);
    ctx.fillStyle = OUTLINE_COLOR;
    ctx.fill();
    ctx.beginPath();
    ctx.arc(start.x, start.y, dotRadius, 0, Math.PI * 2);
    ctx.fillStyle = ARROW_COLOR;
    ctx.fill();
  }
}

function drawArrow(
  ctx: CanvasRenderingContext2D,
  start: { x: number; y: number },
  end: { x: number; y: number },
  headLength: number,
  lineWidth: number,
  color: string,
): void {
  const angle = Math.atan2(end.y - start.y, end.x - start.x);
  const length = Math.hypot(end.x - start.x, end.y - start.y);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;

  // Shaft
  ctx.beginPath();
  ctx.moveTo(start.x, start.y);
  ctx.lineTo(end.x, end.y);
  ctx.stroke();

  // Head (not drawn when the arrow is shorter than the line cap)
  if (length > 1) {
    const spread = Math.PI / 7;
    ctx.beginPath();
    ctx.moveTo(end.x, end.y);
    ctx.lineTo(
      end.x - headLength * Math.cos(angle - spread),
      end.y - headLength * Math.sin(angle - spread),
    );
    ctx.lineTo(
      end.x - headLength * Math.cos(angle + spread),
      end.y - headLength * Math.sin(angle + spread),
    );
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}
