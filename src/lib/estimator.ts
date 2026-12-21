// Gaze model: MobileOne S0 ONNX (yakhyo/gaze-estimation, MIT) on onnxruntime-web WASM.
import { decodeGaze, preprocessRgba, INPUT_SIZE, type GazeAngles } from "./gaze";

export const GAZE_MODEL_PATH = "/models/mobileone_s0_gaze.onnx";

export interface GazeModel {
  estimate(rgba: Uint8ClampedArray): Promise<GazeAngles>;
  inputName: string;
  outputNames: string[];
}

type OrtModule = typeof import("onnxruntime-web/wasm");

export async function loadGazeModel(): Promise<GazeModel> {
  const ort: OrtModule = await import("onnxruntime-web/wasm");
  // The runtime finds its own WASM file next to the bundled JS (Vite emits it as an asset).
  // Threads need SharedArrayBuffer and a cross-origin isolated page (COOP/COEP headers).
  // Without that, stay on one thread so the runtime never hangs.
  const isolated = typeof crossOriginIsolated !== "undefined" && crossOriginIsolated;
  ort.env.wasm.numThreads = isolated ? Math.min(4, Math.max(1, navigator.hardwareConcurrency || 1)) : 1;
  ort.env.wasm.simd = true;
  ort.env.logLevel = "error";

  const session = await ort.InferenceSession.create(GAZE_MODEL_PATH, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });

  const inputName = session.inputNames[0];
  const outputNames = [...session.outputNames];
  if (!inputName || outputNames.length !== 2) {
    throw new Error("Unexpected gaze model inputs/outputs.");
  }

  return {
    inputName,
    outputNames,
    async estimate(rgba: Uint8ClampedArray): Promise<GazeAngles> {
      const data = preprocessRgba(rgba, INPUT_SIZE, INPUT_SIZE);
      const input = new ort.Tensor("float32", data, [1, 3, INPUT_SIZE, INPUT_SIZE]);
      const outputs = await session.run({ [inputName]: input });
      const yawLogits = outputs[outputNames[0]].data as Float32Array;
      const pitchLogits = outputs[outputNames[1]].data as Float32Array;
      return decodeGaze(yawLogits, pitchLogits);
    },
  };
}
