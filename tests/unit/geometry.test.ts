import { describe, expect, it } from "vitest";
import {
  boxCenter,
  clampBox,
  coverTransform,
  frameToCanvas,
  mirrorStageX,
} from "../../src/lib/geometry";

describe("clampBox", () => {
  it("keeps a box that is fully inside the frame", () => {
    expect(clampBox({ x: 10, y: 20, width: 100, height: 80 }, 640, 480)).toEqual({
      x: 10,
      y: 20,
      width: 100,
      height: 80,
    });
  });

  it("clamps boxes that stick out of the frame", () => {
    expect(clampBox({ x: -15.7, y: -3.2, width: 100, height: 50 }, 640, 480)).toEqual({
      x: 0,
      y: 0,
      width: 84,
      height: 46,
    });
    expect(clampBox({ x: 600, y: 450, width: 100, height: 100 }, 640, 480)).toEqual({
      x: 600,
      y: 450,
      width: 40,
      height: 30,
    });
  });

  it("returns null when nothing is left after clamping", () => {
    expect(clampBox({ x: 700, y: 10, width: 50, height: 50 }, 640, 480)).toBeNull();
    expect(clampBox({ x: 10, y: 500, width: 50, height: 50 }, 640, 480)).toBeNull();
    expect(clampBox({ x: 10, y: 10, width: 0, height: 50 }, 640, 480)).toBeNull();
    expect(clampBox({ x: 10, y: 10, width: 50, height: -5 }, 640, 480)).toBeNull();
  });
});

describe("boxCenter", () => {
  it("gives the middle of the box", () => {
    expect(boxCenter({ x: 10, y: 20, width: 100, height: 60 })).toEqual({ x: 60, y: 50 });
  });
});

describe("coverTransform (object-fit: cover mapping)", () => {
  it("matches the video box exactly when the aspect ratios are equal", () => {
    const t = coverTransform(1280, 720, 640, 360);
    expect(t.scale).toBeCloseTo(0.5, 12);
    expect(t.offsetX).toBeCloseTo(0, 12);
    expect(t.offsetY).toBeCloseTo(0, 12);
  });

  it("fills a portrait stage with a portrait frame and maps the center to the center", () => {
    // 720x1280 frame on a 412x915 stage (aspect ratios differ slightly -> cover crops the sides).
    const t = coverTransform(720, 1280, 412, 915);
    const expectedScale = Math.max(412 / 720, 915 / 1280); // height wins
    expect(t.scale).toBeCloseTo(expectedScale, 12);
    expect(t.offsetY).toBeCloseTo(0, 12);
    expect(t.offsetX).toBeLessThan(0);
    const center = frameToCanvas({ x: 360, y: 640 }, t);
    expect(center.x).toBeCloseTo(412 / 2, 9);
    expect(center.y).toBeCloseTo(915 / 2, 9);
  });

  it("fills a portrait stage with a landscape frame by scaling to the height and cropping sides", () => {
    // 1280x720 frame on a 412x915 stage.
    const t = coverTransform(1280, 720, 412, 915);
    expect(t.scale).toBeCloseTo(915 / 720, 12);
    // The whole stage height is filled: frame top -> stage top, frame bottom -> stage bottom.
    expect(frameToCanvas({ x: 640, y: 0 }, t).y).toBeCloseTo(0, 9);
    expect(frameToCanvas({ x: 640, y: 720 }, t).y).toBeCloseTo(915, 9);
    // The frame is wider than the stage, so the left part is off-screen and offsets are negative.
    expect(t.offsetX).toBeLessThan(0);
    const right = t.offsetX + 1280 * t.scale;
    expect(right).toBeCloseTo(412 - t.offsetX, 9);
    // The frame center still lands on the stage center.
    expect(frameToCanvas({ x: 640, y: 360 }, t).x).toBeCloseTo(206, 9);
    expect(frameToCanvas({ x: 640, y: 360 }, t).y).toBeCloseTo(457.5, 9);
  });

  it("multiplies by the canvas pixel ratio after mapping to CSS pixels", () => {
    const t = coverTransform(1000, 500, 500, 250);
    const css = frameToCanvas({ x: 100, y: 50 }, t, 1);
    const hidpi = frameToCanvas({ x: 100, y: 50 }, t, 2);
    expect(css).toEqual({ x: 50, y: 25 });
    expect(hidpi).toEqual({ x: 100, y: 50 });
  });

  it("returns the identity for empty sizes", () => {
    expect(coverTransform(0, 0, 412, 915)).toEqual({ scale: 1, offsetX: 0, offsetY: 0 });
    expect(coverTransform(1280, 720, 0, 0)).toEqual({ scale: 1, offsetX: 0, offsetY: 0 });
  });
});

describe("mirrorStageX", () => {
  it("flips stage x for the front-camera mirror", () => {
    expect(mirrorStageX(0, 400)).toBe(400);
    expect(mirrorStageX(100, 400)).toBe(300);
    expect(mirrorStageX(200, 400)).toBe(200);
  });
});
