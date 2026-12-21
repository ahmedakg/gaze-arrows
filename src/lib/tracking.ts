// Face tracking, gaze smoothing and inference cadence.
// The detector and the gaze model run less often than the screen refreshes;
// this module keeps one track per face, smooths box and gaze angles toward the
// latest measurements, and keeps a face for a short grace time after it is lost.
import { gazeToArrow } from "./gaze";
import type { Box } from "./geometry";
import type { FaceArrow } from "./pipeline";

export interface Track {
  id: number;
  /** Smoothed face box in frame pixels (used for drawing). */
  box: Box;
  /** Last detected face box in frame pixels (used for cropping). */
  targetBox: Box;
  /** Smoothed gaze angles in radians (used for drawing). */
  yaw: number;
  pitch: number;
  /** Last model estimate in radians. */
  targetYaw: number;
  targetPitch: number;
  /** True after the first gaze estimate for this face. */
  hasGaze: boolean;
  /** Time of the last detection that matched this track. */
  lastSeenMs: number;
  /** Time of the last gaze estimate for this track. */
  lastGazeMs: number;
}

export interface TrackerConfig {
  /** Keep a face (with its last box and arrow) this long after it is no longer detected. */
  lostGraceMs: number;
  /** Minimum time between two gaze estimates for the same face. */
  gazeIntervalMs: number;
  /** Time constant for smoothing the face box toward the detected box. */
  boxTauMs: number;
  /** Time constant for smoothing the gaze angles toward the last estimate. */
  gazeTauMs: number;
  /** Minimum box overlap (IoU) to match a detection to an existing track. */
  matchIou: number;
}

export const DEFAULT_TRACKER_CONFIG: TrackerConfig = {
  lostGraceMs: 450,
  gazeIntervalMs: 120,
  boxTauMs: 70,
  gazeTauMs: 120,
  matchIou: 0.25,
};

export function boxIou(a: Box, b: Box): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  const union = a.width * a.height + b.width * b.height - inter;
  return union > 0 ? inter / union : 0;
}

/** Distance between box centers divided by the larger box size. */
export function normalizedCenterDistance(a: Box, b: Box): number {
  const ax = a.x + a.width / 2;
  const ay = a.y + a.height / 2;
  const bx = b.x + b.width / 2;
  const by = b.y + b.height / 2;
  const size = Math.max(a.width, a.height, b.width, b.height, 1);
  return Math.hypot(ax - bx, ay - by) / size;
}

/** Smallest signed difference between two angles, in (-PI, PI]. */
export function angleDelta(from: number, to: number): number {
  const twoPi = Math.PI * 2;
  let d = (to - from) % twoPi;
  if (d > Math.PI) d -= twoPi;
  if (d <= -Math.PI) d += twoPi;
  return d;
}

/** Exponential smoothing factor for a step of dtMs milliseconds and time constant tauMs. */
export function smoothingAlpha(dtMs: number, tauMs: number): number {
  if (!(dtMs > 0) || !(tauMs > 0)) return 0;
  return 1 - Math.exp(-dtMs / tauMs);
}

function lerp(from: number, to: number, alpha: number): number {
  return from + (to - from) * alpha;
}

function copyBox(box: Box): Box {
  return { x: box.x, y: box.y, width: box.width, height: box.height };
}

interface MatchResult {
  /** track index -> detection index */
  pairs: Array<[number, number]>;
  /** detection indexes that did not match a track */
  unmatchedDetections: number[];
}

/** Greedy box matching: best overlap first, then nearest center for fast motion. */
export function matchBoxes(tracks: Track[], boxes: Box[], minIou: number): MatchResult {
  const pairs: Array<[number, number]> = [];
  const usedTracks = new Set<number>();
  const usedBoxes = new Set<number>();

  const candidates: Array<{ t: number; b: number; iou: number }> = [];
  for (let t = 0; t < tracks.length; t++) {
    for (let b = 0; b < boxes.length; b++) {
      const iou = boxIou(tracks[t].box, boxes[b]);
      if (iou >= minIou) candidates.push({ t, b, iou });
    }
  }
  candidates.sort((a, b) => b.iou - a.iou);
  for (const c of candidates) {
    if (usedTracks.has(c.t) || usedBoxes.has(c.b)) continue;
    usedTracks.add(c.t);
    usedBoxes.add(c.b);
    pairs.push([c.t, c.b]);
  }

  // Fallback for fast moves: pair the remaining boxes with the nearest remaining track.
  const near: Array<{ t: number; b: number; dist: number }> = [];
  for (let t = 0; t < tracks.length; t++) {
    if (usedTracks.has(t)) continue;
    for (let b = 0; b < boxes.length; b++) {
      if (usedBoxes.has(b)) continue;
      const dist = normalizedCenterDistance(tracks[t].box, boxes[b]);
      // Up to 0.9 box sizes apart: covers a fast move between two detector passes.
      if (dist <= 0.9) near.push({ t, b, dist });
    }
  }
  near.sort((a, b) => a.dist - b.dist);
  for (const c of near) {
    if (usedTracks.has(c.t) || usedBoxes.has(c.b)) continue;
    usedTracks.add(c.t);
    usedBoxes.add(c.b);
    pairs.push([c.t, c.b]);
  }

  const unmatchedDetections: number[] = [];
  for (let b = 0; b < boxes.length; b++) {
    if (!usedBoxes.has(b)) unmatchedDetections.push(b);
  }
  return { pairs, unmatchedDetections };
}

export class GazeTracker {
  tracks: Track[] = [];
  readonly config: TrackerConfig;
  private nextId = 1;

  constructor(config: Partial<TrackerConfig> = {}) {
    this.config = { ...DEFAULT_TRACKER_CONFIG, ...config };
  }

  reset(): void {
    this.tracks = [];
  }

  /**
   * Apply one detector result. Matched tracks move to the new box; new boxes become
   * fresh tracks (snapped, no smoothing yet); tracks not seen for longer than the
   * grace time are removed. Tracks inside the grace time stay, with their old box.
   */
  updateDetections(boxes: Box[], nowMs: number): void {
    const { pairs, unmatchedDetections } = matchBoxes(this.tracks, boxes, this.config.matchIou);
    const matchedTracks = new Set<number>();
    for (const [t, b] of pairs) {
      const track = this.tracks[t];
      track.targetBox = copyBox(boxes[b]);
      track.lastSeenMs = nowMs;
      matchedTracks.add(t);
    }
    // Keep tracks that are still inside the lost-frame grace time.
    const kept: Track[] = [];
    for (let t = 0; t < this.tracks.length; t++) {
      const track = this.tracks[t];
      if (matchedTracks.has(t) || nowMs - track.lastSeenMs <= this.config.lostGraceMs) {
        kept.push(track);
      }
    }
    for (const b of unmatchedDetections) {
      const box = copyBox(boxes[b]);
      kept.push({
        id: this.nextId++,
        box,
        targetBox: copyBox(box),
        yaw: 0,
        pitch: 0,
        targetYaw: 0,
        targetPitch: 0,
        hasGaze: false,
        lastSeenMs: nowMs,
        lastGazeMs: -Infinity,
      });
    }
    this.tracks = kept;
  }

  /** Tracks whose gaze estimate is due, oldest estimate first. */
  dueForGaze(nowMs: number): Track[] {
    return this.tracks
      .filter((track) => !track.hasGaze || nowMs - track.lastGazeMs >= this.config.gazeIntervalMs)
      .sort((a, b) => a.lastGazeMs - b.lastGazeMs);
  }

  /** Store a new model estimate. The first estimate for a face snaps; later ones smooth. */
  applyGaze(track: Track, yaw: number, pitch: number, nowMs: number): void {
    track.targetYaw = yaw;
    track.targetPitch = pitch;
    track.lastGazeMs = nowMs;
    if (!track.hasGaze) {
      track.yaw = yaw;
      track.pitch = pitch;
      track.hasGaze = true;
    }
  }

  /** Advance box and gaze smoothing by dtMs. Call once per drawn screen frame. */
  advance(dtMs: number): void {
    const dt = Math.min(Math.max(dtMs, 0), 200);
    if (dt === 0) return;
    const boxAlpha = smoothingAlpha(dt, this.config.boxTauMs);
    const gazeAlpha = smoothingAlpha(dt, this.config.gazeTauMs);
    for (const track of this.tracks) {
      track.box = {
        x: lerp(track.box.x, track.targetBox.x, boxAlpha),
        y: lerp(track.box.y, track.targetBox.y, boxAlpha),
        width: lerp(track.box.width, track.targetBox.width, boxAlpha),
        height: lerp(track.box.height, track.targetBox.height, boxAlpha),
      };
      if (track.hasGaze) {
        track.yaw = wrapAngle(track.yaw + angleDelta(track.yaw, track.targetYaw) * gazeAlpha);
        track.pitch = wrapAngle(track.pitch + angleDelta(track.pitch, track.targetPitch) * gazeAlpha);
      }
    }
  }

  /** Arrows for drawing, built from the smoothed state with the repo's arrow formula. */
  arrows(): FaceArrow[] {
    const out: FaceArrow[] = [];
    for (const track of this.tracks) {
      if (!track.hasGaze) continue;
      const { dx, dy } = gazeToArrow(track.yaw, track.pitch, track.box.width);
      out.push({ box: copyBox(track.box), yaw: track.yaw, pitch: track.pitch, dx, dy });
    }
    return out;
  }
}

function wrapAngle(angle: number): number {
  const twoPi = Math.PI * 2;
  let a = angle % twoPi;
  if (a > Math.PI) a -= twoPi;
  if (a <= -Math.PI) a += twoPi;
  return a;
}
