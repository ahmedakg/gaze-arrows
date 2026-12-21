import { describe, expect, it, vi } from "vitest";
import { INPUT_SIZE, gazeToArrow } from "../../src/lib/gaze";
import {
  processFrame,
  rgbaToTensorData,
  type CropGrabber,
  type DetectorLike,
  type GazeModelLike,
  type RawDetection,
} from "../../src/lib/pipeline";

function fakeDetector(detections: RawDetection[]): DetectorLike & { calls: Array<[unknown, number]> } {
  const calls: Array<[unknown, number]> = [];
  return {
    calls,
    detectForVideo(source, timestampMs) {
      calls.push([source, timestampMs]);
      return { detections };
    },
  };
}

function fakeCropper(): CropGrabber & { boxes: Array<{ x: number; y: number; width: number; height: number }> } {
  const boxes: Array<{ x: number; y: number; width: number; height: number }> = [];
  return {
    boxes,
    grab(_source, box) {
      boxes.push(box);
      return new Uint8ClampedArray(INPUT_SIZE * INPUT_SIZE * 4);
    },
  };
}

function fakeModel(yaw: number, pitch: number): GazeModelLike & { inputs: Uint8ClampedArray[] } {
  const inputs: Uint8ClampedArray[] = [];
  return {
    inputs,
    async estimate(rgba) {
      inputs.push(rgba);
      return { yaw, pitch };
    },
  };
}

describe("rgbaToTensorData", () => {
  it("produces one float32 NCHW tensor of shape 1x3x448x448", () => {
    const data = rgbaToTensorData(new Uint8ClampedArray(448 * 448 * 4));
    expect(data.length).toBe(3 * 448 * 448);
    expect(data.length % 3).toBe(0);
    expect(data[0]).toBeLessThan(0); // black: normalized below zero
  });
});

describe("processFrame", () => {
  const source = {} as CanvasImageSource;

  it("creates one arrow per detected face, cropped from that face's box", async () => {
    const detector = fakeDetector([
      { boundingBox: { originX: 100, originY: 50, width: 120, height: 160 }, categories: [{ score: 0.95 }] },
      { boundingBox: { originX: 600, originY: 200, width: 80, height: 90 }, categories: [{ score: 0.8 }] },
    ]);
    const cropper = fakeCropper();
    const yaw = -0.25;
    const pitch = 0.1;
    const model = fakeModel(yaw, pitch);

    const arrows = await processFrame(source, 1280, 720, detector, model, cropper, 1234);

    expect(detector.calls).toEqual([[source, 1234]]);
    expect(arrows).toHaveLength(2);
    expect(cropper.boxes).toEqual([
      { x: 100, y: 50, width: 120, height: 160 },
      { x: 600, y: 200, width: 80, height: 90 },
    ]);
    expect(model.inputs).toHaveLength(2);

    for (let i = 0; i < arrows.length; i++) {
      const arrow = arrows[i];
      const box = cropper.boxes[i];
      expect(arrow.box).toEqual(box);
      expect(arrow.yaw).toBeCloseTo(yaw, 12);
      expect(arrow.pitch).toBeCloseTo(pitch, 12);
      // Arrow length is the face box width, as in the repo.
      const expected = gazeToArrow(yaw, pitch, box.width);
      expect(arrow.dx).toBeCloseTo(expected.dx, 9);
      expect(arrow.dy).toBeCloseTo(expected.dy, 9);
    }
  });

  it("clamps a face box to the frame before cropping", async () => {
    const detector = fakeDetector([
      { boundingBox: { originX: -10, originY: -20, width: 100, height: 100 }, categories: [{ score: 0.9 }] },
    ]);
    const cropper = fakeCropper();
    const arrows = await processFrame(source, 640, 480, detector, fakeModel(0, 0), cropper, 1);
    expect(cropper.boxes).toEqual([{ x: 0, y: 0, width: 90, height: 80 }]);
    expect(arrows[0].box).toEqual({ x: 0, y: 0, width: 90, height: 80 });
  });

  it("skips weak detections, detections without a box, and boxes outside the frame", async () => {
    const detector = fakeDetector([
      { boundingBox: { originX: 10, originY: 10, width: 50, height: 50 }, categories: [{ score: 0.2 }] },
      { categories: [{ score: 0.99 }] },
      { boundingBox: { originX: 700, originY: 10, width: 50, height: 50 }, categories: [{ score: 0.99 }] },
      { boundingBox: { originX: 20, originY: 20, width: 50, height: 50 }, categories: [{ score: 0.6 }] },
    ]);
    const cropper = fakeCropper();
    const arrows = await processFrame(source, 640, 480, detector, fakeModel(0, 0), cropper, 1);
    expect(arrows).toHaveLength(1);
    expect(arrows[0].box).toEqual({ x: 20, y: 20, width: 50, height: 50 });
    expect(cropper.boxes).toHaveLength(1);
  });

  it("returns no arrows when no face is found", async () => {
    const detector = fakeDetector([]);
    const model = fakeModel(0, 0);
    const arrows = await processFrame(source, 640, 480, detector, model, fakeCropper(), 1);
    expect(arrows).toEqual([]);
    expect(model.inputs).toHaveLength(0);
  });

  it("accepts a detection without categories (score defaults to 1)", async () => {
    const detector = fakeDetector([
      { boundingBox: { originX: 5, originY: 5, width: 40, height: 40 } },
    ]);
    const arrows = await processFrame(source, 640, 480, detector, fakeModel(0, 0), fakeCropper(), 1);
    expect(arrows).toHaveLength(1);
  });

  it("propagates model errors", async () => {
    const detector = fakeDetector([
      { boundingBox: { originX: 5, originY: 5, width: 40, height: 40 }, categories: [{ score: 1 }] },
    ]);
    const failing: GazeModelLike = {
      estimate: vi.fn().mockRejectedValue(new Error("boom")),
    };
    await expect(processFrame(source, 640, 480, detector, failing, fakeCropper(), 1)).rejects.toThrow(
      "boom",
    );
  });
});
