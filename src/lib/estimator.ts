// Gaze model: MobileOne S0 ONNX (yakhyo/gaze-estimation, MIT) on onnxruntime-web.
// Tries the WebGPU execution provider first and checks that a real inference runs on it;
// falls back to WebAssembly (multi-threaded + SIMD when the page is cross-origin isolated).
import { decodeGaze, preprocessRgba, INPUT_SIZE, type GazeAngles } from "./gaze";

export const GAZE_MODEL_PATH = "/models/mobileone_s0_gaze.onnx";
// Self-contained onnxruntime-web bundle served from our origin. Loaded by URL at run time
// (not bundled) so its threaded workers can load the same file from its own URL.
export const ORT_MODULE_PATH = "/wasm/ort/ort.all.bundle.min.mjs";
// Gzipped copy of node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm (WebGPU + WASM).
export const ORT_WASM_GZ_PATH = "/wasm/ort/ort-wasm-simd-threaded.jsep.wasm.gz";

export type GazeBackend = "webgpu" | "wasm";

export interface GazeModel {
  estimate(rgba: Uint8ClampedArray): Promise<GazeAngles>;
  inputName: string;
  outputNames: string[];
  backend: GazeBackend;
  /** Why WebGPU was not used, if it was tried and failed. */
  webgpuError: string | null;
}

export interface GazeModelOptions {
  /** Skip WebGPU (used by tests and the ?forceWasm=1 debug switch). */
  forceWasm?: boolean;
}

type OrtModule = typeof import("onnxruntime-web/all");
type OrtSession = Awaited<ReturnType<OrtModule["InferenceSession"]["create"]>>;

let ortPromise: Promise<OrtModule> | null = null;

/** Read the gzipped WASM runtime and hand onnxruntime-web the raw bytes. */
async function fetchWasmBinary(): Promise<ArrayBuffer> {
  const res = await fetch(ORT_WASM_GZ_PATH);
  if (!res.ok) throw new Error(`Could not load the onnxruntime runtime (HTTP ${res.status}).`);
  const raw = new Uint8Array(await res.arrayBuffer());
  // 1f 8b = gzip magic. If a proxy already decompressed it, use the bytes as they are.
  if (raw.length > 2 && raw[0] === 0x1f && raw[1] === 0x8b) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("This browser cannot decompress the onnxruntime runtime.");
    }
    const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
    return await new Response(stream).arrayBuffer();
  }
  return raw.buffer;
}

async function loadOrt(): Promise<OrtModule> {
  if (!ortPromise) {
    ortPromise = (async () => {
      // Load the prebuilt runtime module from our own origin as text and import it through a
      // blob URL. This keeps Vite (dev and build) out of the file: its threaded workers load
      // the same module from its own URL, which must not pull in the app chunk.
      const res = await fetch(ORT_MODULE_PATH);
      if (!res.ok) throw new Error(`Could not load the onnxruntime runtime (HTTP ${res.status}).`);
      const code = await res.text();
      // Keep the blob URL alive: the runtime's thread workers load the module from it.
      const blobUrl = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
      const ort = (await import(/* @vite-ignore */ blobUrl)) as unknown as OrtModule;
      // Threads need SharedArrayBuffer and a cross-origin isolated page (COOP/COEP headers).
      // Without that, stay on one thread so the runtime never hangs.
      const isolated = typeof crossOriginIsolated !== "undefined" && crossOriginIsolated;
      ort.env.wasm.numThreads = isolated ? Math.min(4, Math.max(1, navigator.hardwareConcurrency || 1)) : 1;
      ort.env.wasm.simd = true;
      ort.env.logLevel = "error";
      ort.env.wasm.wasmBinary = await fetchWasmBinary();
      return ort;
    })();
  }
  return ortPromise;
}

function errorText(error: unknown): string {
  return String((error as Error)?.message ?? error);
}

async function hasWebGpuAdapter(): Promise<boolean> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  if (!gpu) return false;
  try {
    const adapter = await gpu.requestAdapter();
    return adapter !== null && adapter !== undefined;
  } catch {
    return false;
  }
}

async function runOnce(ort: OrtModule, session: OrtSession, inputName: string, outputNames: string[]): Promise<void> {
  const data = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  const outputs = await session.run({ [inputName]: new ort.Tensor("float32", data, [1, 3, INPUT_SIZE, INPUT_SIZE]) });
  for (const name of outputNames) {
    const values = outputs[name]?.data as ArrayLike<number> | undefined;
    if (!values || values.length !== 90) throw new Error("The gaze model returned an unexpected result.");
    for (let i = 0; i < values.length; i++) {
      if (!Number.isFinite(values[i])) throw new Error("The gaze model returned a non-finite value.");
    }
  }
}

export async function loadGazeModel(options: GazeModelOptions = {}): Promise<GazeModel> {
  const ort = await loadOrt();
  const graphOptions = { graphOptimizationLevel: "all" as const };

  let session: OrtSession | null = null;
  let backend: GazeBackend = "wasm";
  let webgpuError: string | null = null;

  if (!options.forceWasm) {
    if (!(await hasWebGpuAdapter())) {
      webgpuError = "No WebGPU adapter on this device.";
    } else {
      let gpuSession: OrtSession | null = null;
      try {
        ort.env.webgpu.powerPreference = "high-performance";
        // Only the WebGPU provider: if this session is created, WebGPU is really used.
        gpuSession = await ort.InferenceSession.create(GAZE_MODEL_PATH, {
          ...graphOptions,
          executionProviders: ["webgpu"],
        });
        const names = [...gpuSession.outputNames];
        if (!gpuSession.inputNames[0] || names.length !== 2) {
          throw new Error("Unexpected gaze model inputs/outputs.");
        }
        // A real inference on WebGPU: this catches missing shaders/features and broken drivers.
        await runOnce(ort, gpuSession, gpuSession.inputNames[0], names);
        session = gpuSession;
        backend = "webgpu";
      } catch (error) {
        webgpuError = errorText(error);
        console.warn("WebGPU gaze session failed, using WASM instead:", error);
        try {
          await gpuSession?.release();
        } catch {
          // ignore
        }
      }
    }
  } else {
    webgpuError = "Turned off by ?forceWasm=1.";
  }

  if (!session) {
    session = await ort.InferenceSession.create(GAZE_MODEL_PATH, {
      ...graphOptions,
      executionProviders: ["wasm"],
    });
    backend = "wasm";
  }

  const inputName = session.inputNames[0];
  const outputNames = [...session.outputNames];
  if (!inputName || outputNames.length !== 2) {
    throw new Error("Unexpected gaze model inputs/outputs.");
  }

  // Warm up the WASM path too, so the first real face does not pay the startup cost.
  if (backend === "wasm") {
    await runOnce(ort, session, inputName, outputNames);
  }

  const activeSession = session;
  return {
    inputName,
    outputNames,
    backend,
    webgpuError,
    async estimate(rgba: Uint8ClampedArray): Promise<GazeAngles> {
      const data = preprocessRgba(rgba, INPUT_SIZE, INPUT_SIZE);
      const input = new ort.Tensor("float32", data, [1, 3, INPUT_SIZE, INPUT_SIZE]);
      const outputs = await activeSession.run({ [inputName]: input });
      const yawLogits = outputs[outputNames[0]].data as Float32Array;
      const pitchLogits = outputs[outputNames[1]].data as Float32Array;
      return decodeGaze(yawLogits, pitchLogits);
    },
  };
}
