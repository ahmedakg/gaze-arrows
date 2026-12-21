import { describe, expect, it } from "vitest";
import {
  ANGLE_OFFSET,
  BIN_WIDTH,
  INPUT_MEAN,
  INPUT_SIZE,
  INPUT_STD,
  NUM_BINS,
  decodeAngleDegrees,
  decodeGaze,
  gazeToArrow,
  preprocessRgba,
  softmax,
} from "../../src/lib/gaze";

function logitsWithPeak(bin: number, peak = 60): Float32Array {
  const logits = new Float32Array(NUM_BINS).fill(0);
  logits[bin] = peak;
  return logits;
}

describe("preprocessRgba", () => {
  it("returns a 1x3x448x448 tensor's worth of floats", () => {
    const rgba = new Uint8ClampedArray(INPUT_SIZE * INPUT_SIZE * 4);
    const out = preprocessRgba(rgba);
    expect(INPUT_SIZE).toBe(448);
    expect(out).toBeInstanceOf(Float32Array);
    expect(out.length).toBe(1 * 3 * 448 * 448);
  });

  it("normalizes a black pixel with the repo's ImageNet mean/std in NCHW order", () => {
    const n = 4 * 4;
    const rgba = new Uint8ClampedArray(n * 4); // all zero = black, alpha 0
    const out = preprocessRgba(rgba, 4, 4);
    for (let i = 0; i < n; i++) {
      expect(out[i]).toBeCloseTo((0 - INPUT_MEAN[0]) / INPUT_STD[0], 5);
      expect(out[n + i]).toBeCloseTo((0 - INPUT_MEAN[1]) / INPUT_STD[1], 5);
      expect(out[2 * n + i]).toBeCloseTo((0 - INPUT_MEAN[2]) / INPUT_STD[2], 5);
    }
  });

  it("keeps RGB channel order and layout (pixel i goes to plane c at offset c*n + i)", () => {
    const width = 2;
    const height = 2;
    const n = width * height;
    const rgba = new Uint8ClampedArray(n * 4);
    // Pixel index 2 is pure red, pixel index 1 is pure blue, pixel 0 is white.
    rgba[0 * 4 + 0] = 255;
    rgba[0 * 4 + 1] = 255;
    rgba[0 * 4 + 2] = 255;
    rgba[1 * 4 + 2] = 255;
    rgba[2 * 4 + 0] = 255;
    const out = preprocessRgba(rgba, width, height);

    // Red plane: pixel 0 = white -> (1 - mr)/sr, pixel 1 = blue -> (0 - mr)/sr, pixel 2 = red -> (1 - mr)/sr
    expect(out[0]).toBeCloseTo((1 - INPUT_MEAN[0]) / INPUT_STD[0], 5);
    expect(out[1]).toBeCloseTo((0 - INPUT_MEAN[0]) / INPUT_STD[0], 5);
    expect(out[2]).toBeCloseTo((1 - INPUT_MEAN[0]) / INPUT_STD[0], 5);
    // Green plane: only white pixel has green
    expect(out[n + 0]).toBeCloseTo((1 - INPUT_MEAN[1]) / INPUT_STD[1], 5);
    expect(out[n + 1]).toBeCloseTo((0 - INPUT_MEAN[1]) / INPUT_STD[1], 5);
    // Blue plane: white and blue pixels
    expect(out[2 * n + 0]).toBeCloseTo((1 - INPUT_MEAN[2]) / INPUT_STD[2], 5);
    expect(out[2 * n + 1]).toBeCloseTo((1 - INPUT_MEAN[2]) / INPUT_STD[2], 5);
    expect(out[2 * n + 2]).toBeCloseTo((0 - INPUT_MEAN[2]) / INPUT_STD[2], 5);
    // Alpha is ignored
    expect(out[3 * n]).toBeUndefined();
  });

  it("throws when there are too few bytes", () => {
    expect(() => preprocessRgba(new Uint8ClampedArray(10), 2, 2)).toThrow();
  });
});

describe("softmax", () => {
  it("returns probabilities that sum to 1 and are shift invariant", () => {
    const a = [1, 2, 3, 4];
    const b = [101, 102, 103, 104];
    const pa = softmax(a);
    const pb = softmax(b);
    expect(pa.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 10);
    for (let i = 0; i < a.length; i++) expect(pa[i]).toBeCloseTo(pb[i], 12);
  });

  it("does not overflow on large logits", () => {
    const p = softmax([1000, 1000, -1000]);
    expect(p[0]).toBeCloseTo(0.5, 10);
    expect(p[1]).toBeCloseTo(0.5, 10);
    expect(p[2]).toBeCloseTo(0, 10);
  });
});

describe("decodeAngleDegrees", () => {
  it("maps bin 45 to 0 degrees, bin 0 to -180 and bin 89 to 176", () => {
    expect(decodeAngleDegrees(logitsWithPeak(45))).toBeCloseTo(0, 6);
    expect(decodeAngleDegrees(logitsWithPeak(0))).toBeCloseTo(0 * BIN_WIDTH - ANGLE_OFFSET, 6);
    expect(decodeAngleDegrees(logitsWithPeak(NUM_BINS - 1))).toBeCloseTo(
      (NUM_BINS - 1) * BIN_WIDTH - ANGLE_OFFSET,
      6,
    );
  });

  it("matches sum(softmax * idx) * binwidth - offset for a mixed distribution", () => {
    const logits = new Float32Array(NUM_BINS);
    logits[40] = 2;
    logits[44] = 1.5;
    logits[70] = 0.7;
    const probs = softmax(logits);
    let expected = 0;
    for (let i = 0; i < NUM_BINS; i++) expected += probs[i] * i;
    expected = expected * BIN_WIDTH - ANGLE_OFFSET;
    expect(decodeAngleDegrees(logits)).toBeCloseTo(expected, 10);
  });

  it("rejects a logit vector with the wrong number of bins", () => {
    expect(() => decodeAngleDegrees(new Float32Array(28))).toThrow();
  });
});

describe("decodeGaze", () => {
  it("returns yaw and pitch in radians", () => {
    const { yaw, pitch } = decodeGaze(logitsWithPeak(40), logitsWithPeak(50));
    expect(yaw).toBeCloseTo((-20 * Math.PI) / 180, 6); // 40 * 4 - 180 = -20 deg
    expect(pitch).toBeCloseTo((20 * Math.PI) / 180, 6); // 50 * 4 - 180 = +20 deg
  });
});

describe("gazeToArrow", () => {
  const length = 100;

  it("gives no horizontal or vertical shift for a straight gaze", () => {
    const { dx, dy } = gazeToArrow(0, 0, length);
    expect(dx).toBeCloseTo(0, 10);
    expect(dy).toBeCloseTo(0, 10);
  });

  it("points left in frame space for positive yaw and right for negative yaw", () => {
    const left = gazeToArrow((20 * Math.PI) / 180, 0, length);
    expect(left.dx).toBeCloseTo(-length * Math.sin((20 * Math.PI) / 180), 6);
    expect(left.dy).toBeCloseTo(0, 10);
    expect(left.dx).toBeLessThan(0);

    const right = gazeToArrow((-20 * Math.PI) / 180, 0, length);
    expect(right.dx).toBeGreaterThan(0);
    expect(right.dx).toBeCloseTo(Math.abs(left.dx), 6);
  });

  it("points up in frame space (smaller y) for positive pitch", () => {
    const up = gazeToArrow(0, (15 * Math.PI) / 180, length);
    expect(up.dy).toBeCloseTo(-length * Math.sin((15 * Math.PI) / 180), 6);
    expect(up.dy).toBeLessThan(0);
    const down = gazeToArrow(0, (-15 * Math.PI) / 180, length);
    expect(down.dy).toBeGreaterThan(0);
  });

  it("follows the repo formula dx = -L sin(yaw) cos(pitch), dy = -L sin(pitch)", () => {
    const yaw = (30 * Math.PI) / 180;
    const pitch = (20 * Math.PI) / 180;
    const { dx, dy } = gazeToArrow(yaw, pitch, length);
    expect(dx).toBeCloseTo(-length * Math.sin(yaw) * Math.cos(pitch), 10);
    expect(dy).toBeCloseTo(-length * Math.sin(pitch), 10);
    // Vertical shift does not depend on yaw, horizontal shift shrinks with pitch.
    expect(Math.abs(dx)).toBeLessThan(length * Math.abs(Math.sin(yaw)));
  });

  it("scales the arrow with the face length", () => {
    const small = gazeToArrow(-0.3, 0.2, 50);
    const big = gazeToArrow(-0.3, 0.2, 100);
    expect(big.dx).toBeCloseTo(small.dx * 2, 10);
    expect(big.dy).toBeCloseTo(small.dy * 2, 10);
  });
});
