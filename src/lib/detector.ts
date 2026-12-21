// Face detector: MediaPipe Face Detector (BlazeFace full range), WASM from our own origin.
// The full-range model finds faces from close-up to about 5 m away, which covers several
// people in one phone view. The repo only needs the face box for cropping, so boxes are enough.
// MediaPipe is a TensorFlow Lite runtime (not ONNX), so it cannot use onnxruntime-web's
// WebGPU provider. It uses its own GPU delegate (WebGL) when that works, and CPU otherwise.
import type { FaceDetector, FaceDetectorResult, ImageSource } from "@mediapipe/tasks-vision";

export const WASM_MEDIAPIPE_PATH = "/wasm/mediapipe";
export const FACE_MODEL_PATH = "/models/blaze_face_full_range.tflite";

export type DetectorDelegate = "GPU" | "CPU";

export interface FaceDetectorHandle {
  readonly delegate: DetectorDelegate;
  detectForVideo(source: CanvasImageSource, timestampMs: number): Promise<{ detections: unknown[] }>;
}

function hasWebGL(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2") ?? canvas.getContext("webgl"));
  } catch {
    return false;
  }
}

async function createDetector(delegate: DetectorDelegate): Promise<FaceDetector> {
  const { FilesetResolver, FaceDetector } = await import("@mediapipe/tasks-vision");
  const fileset = await FilesetResolver.forVisionTasks(WASM_MEDIAPIPE_PATH);
  return FaceDetector.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath: FACE_MODEL_PATH,
      delegate,
    },
    runningMode: "VIDEO",
    // 0.35 catches faces that are small, turned, or partly in shade (scores around 0.4-0.5).
    minDetectionConfidence: 0.35,
    minSuppressionThreshold: 0.3,
  });
}

export async function loadDetector(): Promise<FaceDetectorHandle> {
  let detector: FaceDetector | null = null;
  let delegate: DetectorDelegate = "CPU";

  if (hasWebGL()) {
    try {
      detector = await createDetector("GPU");
      delegate = "GPU";
    } catch (error) {
      console.warn("Face detector GPU delegate failed, using CPU instead:", error);
      detector = null;
    }
  }
  if (!detector) {
    detector = await createDetector("CPU");
    delegate = "CPU";
  }

  const active = detector;
  const handle: FaceDetectorHandle = {
    get delegate() {
      return delegate;
    },
    async detectForVideo(source: CanvasImageSource, timestampMs: number) {
      try {
        const result: FaceDetectorResult = active.detectForVideo(source as ImageSource, timestampMs);
        return { detections: result.detections ?? [] };
      } catch (error) {
        if (delegate !== "GPU") throw error;
        // The GPU delegate can fail at run time on some drivers. Switch to CPU once and retry.
        console.warn("Face detector GPU run failed, switching to CPU:", error);
        const cpu = await createDetector("CPU");
        delegate = "CPU";
        const result: FaceDetectorResult = cpu.detectForVideo(source as ImageSource, timestampMs);
        return { detections: result.detections ?? [] };
      }
    },
  };
  return handle;
}
