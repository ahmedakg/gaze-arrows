import { describe, expect, it } from "vitest";
import { gazeToArrow } from "../../src/lib/gaze";
import {
  DEFAULT_TRACKER_CONFIG,
  GazeTracker,
  angleDelta,
  boxIou,
  normalizedCenterDistance,
  smoothingAlpha,
} from "../../src/lib/tracking";

const BOX = { x: 100, y: 100, width: 100, height: 100 };

describe("box matching helpers", () => {
  it("computes intersection over union", () => {
    expect(boxIou(BOX, BOX)).toBeCloseTo(1, 12);
    expect(boxIou(BOX, { x: 300, y: 300, width: 50, height: 50 })).toBe(0);
    // Half overlap: 50x100 = 5000 shared, union = 10000 + 10000 - 5000 = 15000.
    expect(boxIou(BOX, { x: 150, y: 100, width: 100, height: 100 })).toBeCloseTo(5000 / 15000, 12);
  });

  it("measures center distance relative to the larger box", () => {
    expect(normalizedCenterDistance(BOX, BOX)).toBe(0);
    expect(normalizedCenterDistance(BOX, { x: 130, y: 100, width: 100, height: 100 })).toBeCloseTo(0.3, 12);
  });
});

describe("angle helpers", () => {
  it("returns the shortest signed angle difference across the wrap point", () => {
    expect(angleDelta(0.1, 0.4)).toBeCloseTo(0.3, 12);
    expect(angleDelta(0.4, 0.1)).toBeCloseTo(-0.3, 12);
    const from = (170 * Math.PI) / 180;
    const to = (-170 * Math.PI) / 180;
    expect(angleDelta(from, to)).toBeCloseTo((20 * Math.PI) / 180, 12);
  });

  it("turns exponential smoothing into a time based factor", () => {
    expect(smoothingAlpha(0, 100)).toBe(0);
    expect(smoothingAlpha(-5, 100)).toBe(0);
    expect(smoothingAlpha(100, 100)).toBeCloseTo(1 - Math.exp(-1), 12);
    // Smaller steps give a smaller factor; a long step approaches 1 but never overshoots.
    expect(smoothingAlpha(16, 100)).toBeLessThan(smoothingAlpha(33, 100));
    expect(smoothingAlpha(10000, 100)).toBeLessThanOrEqual(1);
  });
});

describe("GazeTracker: tracking and arrows", () => {
  it("creates a track for a new face and snap-sets its first gaze estimate", () => {
    const tracker = new GazeTracker();
    tracker.updateDetections([BOX], 1000);
    expect(tracker.tracks).toHaveLength(1);
    expect(tracker.tracks[0].box).toEqual(BOX);
    // No arrow before the first estimate.
    expect(tracker.arrows()).toHaveLength(0);

    const yaw = 0.4;
    const pitch = -0.2;
    tracker.applyGaze(tracker.tracks[0], yaw, pitch, 1010);
    // First estimate is used as is: no slow drift in from zero.
    expect(tracker.tracks[0].yaw).toBe(yaw);
    expect(tracker.tracks[0].pitch).toBe(pitch);

    const arrows = tracker.arrows();
    expect(arrows).toHaveLength(1);
    // Arrow is built with the repo formula from the smoothed box width.
    expect(arrows[0].box).toEqual(BOX);
    const expected = gazeToArrow(yaw, pitch, BOX.width);
    expect(arrows[0].dx).toBeCloseTo(expected.dx, 12);
    expect(arrows[0].dy).toBeCloseTo(expected.dy, 12);
  });

  it("smooths gaze angles toward a new estimate instead of jumping", () => {
    const tracker = new GazeTracker({ gazeTauMs: 100 });
    tracker.updateDetections([BOX], 0);
    tracker.applyGaze(tracker.tracks[0], 0, 0, 0);
    // A new estimate arrives; the drawn angle must move part of the way in one 16 ms frame.
    tracker.applyGaze(tracker.tracks[0], 1.0, 0.5, 100);
    tracker.advance(16);
    const track = tracker.tracks[0];
    expect(track.targetYaw).toBe(1.0);
    expect(track.yaw).toBeGreaterThan(0);
    expect(track.yaw).toBeLessThan(0.2);
    // After enough time it converges to the target without overshooting.
    for (let i = 0; i < 100; i++) tracker.advance(16);
    expect(track.yaw).toBeCloseTo(1.0, 3);
    expect(track.pitch).toBeCloseTo(0.5, 3);
  });

  it("smooths yaw across the wrap point by the short way", () => {
    const tracker = new GazeTracker({ gazeTauMs: 100 });
    tracker.updateDetections([BOX], 0);
    const from = (170 * Math.PI) / 180;
    const to = (-170 * Math.PI) / 180;
    tracker.applyGaze(tracker.tracks[0], from, 0, 0);
    tracker.applyGaze(tracker.tracks[0], to, 0, 100);
    tracker.advance(16);
    const yaw = tracker.tracks[0].yaw;
    // Should go past 180 degrees (i.e. stay above 170 degrees), not back through zero.
    expect(yaw).toBeGreaterThan(from);
    for (let i = 0; i < 200; i++) tracker.advance(16);
    expect(angleDelta(to, tracker.tracks[0].yaw)).toBeCloseTo(0, 3);
  });

  it("smooths the face box toward the newest detected box", () => {
    const tracker = new GazeTracker({ boxTauMs: 50 });
    tracker.updateDetections([BOX], 0);
    tracker.applyGaze(tracker.tracks[0], 0, 0, 0);
    const moved = { x: 170, y: 100, width: 100, height: 100 };
    tracker.updateDetections([moved], 100);
    tracker.advance(16);
    expect(tracker.tracks[0].targetBox).toEqual(moved);
    expect(tracker.tracks[0].box.x).toBeGreaterThan(BOX.x);
    expect(tracker.tracks[0].box.x).toBeLessThan(moved.x);
    for (let i = 0; i < 100; i++) tracker.advance(16);
    expect(tracker.tracks[0].box.x).toBeCloseTo(moved.x, 3);
  });

  it("does not advance when dt is zero", () => {
    const tracker = new GazeTracker();
    tracker.updateDetections([BOX], 0);
    tracker.advance(0);
    expect(tracker.tracks[0].box).toEqual(BOX);
  });
});

describe("GazeTracker: matching, grace and cadence", () => {
  it("keeps the same track id for an overlapping detection and adds a new id for a new face", () => {
    const tracker = new GazeTracker();
    tracker.updateDetections([BOX], 0);
    const id = tracker.tracks[0].id;
    tracker.applyGaze(tracker.tracks[0], 0.1, 0.1, 0);
    tracker.updateDetections([{ x: 110, y: 105, width: 100, height: 100 }], 100);
    expect(tracker.tracks).toHaveLength(1);
    expect(tracker.tracks[0].id).toBe(id);
    // Same arrow continues; no fresh snap.
    tracker.updateDetections(
      [{ x: 110, y: 105, width: 100, height: 100 }, { x: 500, y: 300, width: 80, height: 80 }],
      200,
    );
    expect(tracker.tracks).toHaveLength(2);
    expect(tracker.tracks[1].id).not.toBe(id);
    expect(tracker.tracks[1].hasGaze).toBe(false);
  });

  it("matches a fast moving face by center distance", () => {
    const tracker = new GazeTracker();
    tracker.updateDetections([BOX], 0);
    // Moved by 70 px with no overlap.
    tracker.updateDetections([{ x: 170, y: 100, width: 100, height: 100 }], 100);
    expect(tracker.tracks).toHaveLength(1);
    expect(tracker.tracks[0].targetBox.x).toBe(170);
  });

  it("keeps a lost face for the grace time, then removes it", () => {
    const tracker = new GazeTracker({ lostGraceMs: 400 });
    tracker.updateDetections([BOX], 0);
    tracker.applyGaze(tracker.tracks[0], 0.2, 0.1, 0);
    // One missed detection: track and arrow stay (hysteresis).
    tracker.updateDetections([], 100);
    expect(tracker.tracks).toHaveLength(1);
    expect(tracker.arrows()).toHaveLength(1);
    // Still inside the grace window.
    tracker.updateDetections([], 400);
    expect(tracker.tracks).toHaveLength(1);
    // Past the grace window: removed.
    tracker.updateDetections([], 401);
    expect(tracker.tracks).toHaveLength(0);
    expect(tracker.arrows()).toHaveLength(0);
  });

  it("does not lose a track when the detector misses one frame in a row", () => {
    const tracker = new GazeTracker();
    tracker.updateDetections([BOX], 0);
    tracker.applyGaze(tracker.tracks[0], 0.2, 0.1, 0);
    tracker.updateDetections([], 100);
    tracker.updateDetections([{ x: 105, y: 100, width: 100, height: 100 }], 200);
    expect(tracker.tracks).toHaveLength(1);
    expect(tracker.tracks[0].id).toBe(1);
    expect(tracker.tracks[0].lastSeenMs).toBe(200);
  });

  it("runs gaze again only after the gaze interval, oldest estimate first", () => {
    const cfg = { ...DEFAULT_TRACKER_CONFIG, gazeIntervalMs: 120 };
    const tracker = new GazeTracker(cfg);
    tracker.updateDetections([BOX, { x: 400, y: 100, width: 100, height: 100 }], 0);
    // Both new faces are due at once.
    expect(tracker.dueForGaze(0).map((t) => t.id)).toEqual([1, 2]);
    tracker.applyGaze(tracker.tracks[0], 0.1, 0, 0);
    tracker.applyGaze(tracker.tracks[1], -0.1, 0, 50);
    // Nothing is due before the interval for each face.
    expect(tracker.dueForGaze(60).map((t) => t.id)).toEqual([]);
    expect(tracker.dueForGaze(119).map((t) => t.id)).toEqual([]);
    // At 120 ms only face 1 is due; at 170 ms face 2 is due too (oldest first).
    expect(tracker.dueForGaze(120).map((t) => t.id)).toEqual([1]);
    expect(tracker.dueForGaze(170).map((t) => t.id)).toEqual([1, 2]);
    tracker.applyGaze(tracker.tracks[0], 0.1, 0, 130);
    expect(tracker.dueForGaze(170).map((t) => t.id)).toEqual([2]);
  });
});
