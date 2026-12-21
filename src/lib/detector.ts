// Face detector: MediaPipe Face Detector (BlazeFace full range), WASM from our own origin.
// The full-range model finds faces from close-up to about 5 m away, which covers several
// people in one phone view. The repo only needs the face box for cropping, so boxes are enough.
import type { FaceDetector } from "@mediapipe/tasks-vision";

export const WASM_MEDIAPIPE_PATH = "/wasm/mediapipe";
export const FACE_MODEL_PATH = "/models/blaze_face_full_range.tflite";

export async function loadDetector(): Promise<FaceDetector> {
  const { FilesetResolver, FaceDetector } = await import("@mediapipe/tasks-vision");
  const fileset = await FilesetResolver.forVisionTasks(WASM_MEDIAPIPE_PATH);
  return FaceDetector.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath: FACE_MODEL_PATH,
      delegate: "CPU",
    },
    runningMode: "VIDEO",
    // 0.35 catches faces that are small, turned, or partly in shade (scores around 0.4-0.5).
    minDetectionConfidence: 0.35,
    minSuppressionThreshold: 0.3,
  });
}
