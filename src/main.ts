import "./style.css";
import { loadDetector, type FaceDetectorHandle } from "./lib/detector";
import { loadGazeModel, type GazeBackend, type GazeModel } from "./lib/estimator";
import { boxCenter, coverTransform, frameToCanvas, type Box, type Point } from "./lib/geometry";
import { drawArrows } from "./lib/overlay";
import {
  createCropGrabber,
  createDownscaler,
  detectFaces,
  type CropGrabber,
  type Downscaler,
  type FaceArrow,
} from "./lib/pipeline";
import { GazeTracker } from "./lib/tracking";

interface Models {
  detector: FaceDetectorHandle;
  model: GazeModel;
}

interface DebugArrow {
  box: Box;
  yawDeg: number;
  pitchDeg: number;
  dx: number;
  dy: number;
  /** Arrow start and end in stage CSS pixels (before the front-camera mirror). */
  start: Point;
  end: Point;
}

interface DebugState {
  ready: boolean;
  running: boolean;
  status: string;
  /** Drawn screen frames per second (this is what the user sees moving). */
  fps: number;
  mirrored: boolean;
  frameWidth: number;
  frameHeight: number;
  stageWidth: number;
  stageHeight: number;
  arrows: DebugArrow[];
  error: string | null;
  /** "webgpu" or "wasm": which onnxruntime-web execution provider runs the gaze model. */
  backend: GazeBackend | "loading";
  webgpuError: string | null;
  /** "GPU" or "CPU": which MediaPipe delegate runs the face detector. */
  detectorDelegate: string;
  /** Number of drawn screen frames, detector passes and gaze model runs (for tests and tuning). */
  renders: number;
  inferences: number;
  gazes: number;
}

declare global {
  interface Window {
    __gazeApp?: DebugState;
  }
}

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id}`);
  return el as T;
}

const stage = byId<HTMLDivElement>("stage");
const video = byId<HTMLVideoElement>("video");
const testImage = byId<HTMLImageElement>("testImage");
const overlay = byId<HTMLCanvasElement>("overlay");
const hud = byId<HTMLDivElement>("hud");
const statusEl = byId<HTMLSpanElement>("status");
const fpsEl = byId<HTMLSpanElement>("fps");
const tip = byId<HTMLParagraphElement>("tip");
const flipBtn = byId<HTMLButtonElement>("flip");
const idle = byId<HTMLDivElement>("idle");
const startBtn = byId<HTMLButtonElement>("start");
const loadNote = byId<HTMLParagraphElement>("loadNote");

// Optional still-image mode for tests and demos: /?testImage=/test/faces.jpg
const params = new URLSearchParams(location.search);
const testImageUrl = params.get("testImage");
// Debug switch: /?forceWasm=1 skips WebGPU so the WASM fallback can be compared.
const forceWasm = params.has("forceWasm");

const debug: DebugState = {
  ready: false,
  running: false,
  status: "Loading model",
  fps: 0,
  mirrored: false,
  frameWidth: 0,
  frameHeight: 0,
  stageWidth: 0,
  stageHeight: 0,
  arrows: [],
  error: null,
  backend: "loading",
  webgpuError: null,
  detectorDelegate: "CPU",
  renders: 0,
  inferences: 0,
  gazes: 0,
};
window.__gazeApp = debug;

// Inference cadence. The video and arrows are redrawn every screen frame;
// the detector and the gaze model run on their own, slower schedule.
const DETECT_INTERVAL_MS = 100;
/** At most this many gaze estimates per inference pass, so boxes refresh often with many faces. */
const MAX_GAZES_PER_PASS = 2;

let models: Models | null = null;
let cropper: CropGrabber | null = null;
let downscaler: Downscaler | null = null;
let tracker: GazeTracker | null = null;
let stream: MediaStream | null = null;
let running = false;
let switching = false;
let mirrored = false;
let currentFacing = "environment";
let frameErrors = 0;
let frameWidth = 0;
let frameHeight = 0;
let lastFrameAt = 0;
let lastDetectDoneAt = -Infinity;
let inferenceBusy = false;

// Still-image mode uses a canvas copy of the image as the frame source.
const stillCanvas = document.createElement("canvas");
const stillCtx = stillCanvas.getContext("2d", { willReadFrequently: true });
let stillTimestamp = 0;

// Rolling FPS window over drawn screen frames.
const FPS_WINDOW_MS = 1000;
const renderTimes: number[] = [];
let fpsShownAt = 0;

function backendLabel(): string {
  if (debug.backend === "webgpu") return "WebGPU";
  if (debug.backend === "wasm") return "WASM";
  return "";
}

function updateFpsText(): void {
  const label = backendLabel();
  fpsEl.textContent = `${debug.fps} fps${label ? ` · ${label}` : ""}`;
}

function setStatus(text: string): void {
  if (statusEl.textContent !== text) statusEl.textContent = text;
  debug.status = text;
}

function setMirrored(next: boolean): void {
  mirrored = next;
  debug.mirrored = next;
  video.classList.toggle("mirrored", next);
  overlay.classList.toggle("mirrored", next);
}

function showIdleMessage(message: string, isError: boolean): void {
  loadNote.textContent = message;
  loadNote.classList.toggle("error", isError);
}

function showFatal(message: string, error?: unknown): void {
  running = false;
  debug.running = false;
  debug.error = error ? String((error as Error)?.message ?? error) : message;
  stopCamera();
  idle.hidden = false;
  hud.hidden = true;
  tip.hidden = true;
  flipBtn.hidden = true;
  startBtn.disabled = false;
  clearOverlay();
  showIdleMessage(message, true);
}

function stopCamera(): void {
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  video.srcObject = null;
  video.hidden = true;
}

function clearOverlay(): void {
  const ctx = overlay.getContext("2d");
  ctx?.clearRect(0, 0, overlay.width, overlay.height);
}

function resetPipeline(): void {
  tracker?.reset();
  debug.arrows = [];
  debug.renders = 0;
  debug.inferences = 0;
  debug.gazes = 0;
  renderTimes.length = 0;
  debug.fps = 0;
  lastFrameAt = 0;
  lastDetectDoneAt = -Infinity;
  inferenceBusy = false;
  updateFpsText();
}

function loadModels(): Promise<Models> {
  return (async () => {
    // Yield once so the first paint (Start camera button) is not blocked by WASM setup.
    await new Promise((resolve) => setTimeout(resolve, 0));
    const [detector, model] = await Promise.all([loadDetector(), loadGazeModel({ forceWasm })]);
    models = { detector, model };
    cropper = createCropGrabber();
    downscaler = createDownscaler();
    tracker = new GazeTracker();
    debug.backend = model.backend;
    debug.webgpuError = model.webgpuError;
    debug.detectorDelegate = detector.delegate;
    debug.ready = true;
    updateFpsText();
    showIdleMessage("Ready.", false);
    return models;
  })();
}

const modelsPromise = loadModels();
modelsPromise.catch((error) => {
  console.error("Model load failed", error);
  debug.error = String((error as Error)?.message ?? error);
  if (!running) showIdleMessage("The model could not load. Check the internet connection.", true);
});

function cameraErrorMessage(error: unknown): string {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    return "The camera needs a secure (HTTPS) link. Open the https:// link in Chrome.";
  }
  const name = (error as DOMException)?.name;
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "Camera access is blocked. Allow camera for this site in Chrome, then tap Start camera again.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "No camera was found on this device.";
  }
  return "The camera could not start. Tap Start camera to try again.";
}

async function openCamera(preferred: string): Promise<void> {
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("getUserMedia is not available");

  const videoConstraints: MediaTrackConstraints = {
    facingMode: { ideal: preferred },
    width: { ideal: 1280 },
    height: { ideal: 720 },
  };
  let next: MediaStream;
  try {
    next = await navigator.mediaDevices.getUserMedia({ audio: false, video: videoConstraints });
  } catch (error) {
    const name = (error as DOMException)?.name;
    if (name === "OverconstrainedError" || name === "ConstraintNotSatisfiedError") {
      next = await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
    } else {
      throw error;
    }
  }

  stream = next;
  const track = next.getVideoTracks()[0];
  const settings = track?.getSettings?.() ?? {};
  const actual = settings.facingMode === "user" || settings.facingMode === "environment"
    ? settings.facingMode
    : preferred;
  currentFacing = actual;
  // Front camera: mirror video and arrows together, like a mirror.
  setMirrored(actual === "user");

  testImage.hidden = true;
  video.hidden = false;
  video.srcObject = next;
  clearOverlay();
  resetPipeline();

  await video.play();
  if (video.videoWidth === 0) {
    await new Promise<void>((resolve) => {
      video.addEventListener("loadedmetadata", () => resolve(), { once: true });
    });
  }
  frameWidth = video.videoWidth;
  frameHeight = video.videoHeight;
}

async function setupStillSource(url: string): Promise<void> {
  testImage.src = url;
  if (!testImage.complete) {
    await new Promise<void>((resolve, reject) => {
      testImage.addEventListener("load", () => resolve(), { once: true });
      testImage.addEventListener("error", () => reject(new Error("Could not load the test image.")), {
        once: true,
      });
    });
  }
  const width = testImage.naturalWidth;
  const height = testImage.naturalHeight;
  if (!width || !height) throw new Error("The test image has no size.");
  stillCanvas.width = width;
  stillCanvas.height = height;
  stillCtx?.drawImage(testImage, 0, 0, width, height);
  video.hidden = true;
  testImage.hidden = false;
  setMirrored(false);
  clearOverlay();
  resetPipeline();
  frameWidth = width;
  frameHeight = height;
}

async function start(): Promise<void> {
  if (running) return;
  startBtn.disabled = true;
  debug.error = null;
  idle.hidden = true;
  hud.hidden = false;
  tip.hidden = false;
  flipBtn.hidden = Boolean(testImageUrl);
  setStatus("Loading model");

  try {
    if (testImageUrl) {
      await setupStillSource(testImageUrl);
    } else {
      await openCamera("environment");
    }
  } catch (error) {
    console.error("Camera start failed", error);
    showFatal(cameraErrorMessage(error), error);
    return;
  }

  try {
    await modelsPromise;
  } catch (error) {
    showFatal(
      "The model could not load. Check the internet connection, then tap Start camera again.",
      error,
    );
    return;
  }

  if (!models || !cropper || !tracker || !downscaler) return;
  setStatus("Camera on");
  running = true;
  debug.running = true;
  frameErrors = 0;
  lastFrameAt = 0;
  requestAnimationFrame(frame);
}

/** Current frame source and size (camera video, or the still test image). */
function currentSource(): CanvasImageSource | null {
  if (testImageUrl) return stillCanvas;
  if (video.readyState >= 2 && video.videoWidth > 0) return video;
  return null;
}

/** Screen loop: redraw the arrows every frame and start inference when it is due. */
function frame(now: number): void {
  if (!running) return;
  const dt = lastFrameAt > 0 ? now - lastFrameAt : 16;
  lastFrameAt = now;

  if (tracker) tracker.advance(dt);
  render(tracker ? tracker.arrows() : []);
  countRender(now);

  if (
    !inferenceBusy &&
    !switching &&
    models &&
    cropper &&
    tracker &&
    downscaler &&
    now - lastDetectDoneAt >= DETECT_INTERVAL_MS
  ) {
    inferenceBusy = true;
    void runInference().finally(() => {
      inferenceBusy = false;
    });
  }

  requestAnimationFrame(frame);
}

/**
 * One inference pass: detect faces on a small frame, update tracks, then run the gaze
 * model for the faces that are due. The drawing loop keeps running while this awaits.
 */
async function runInference(): Promise<void> {
  if (!running || !models || !tracker || !cropper || !downscaler) return;
  const source = currentSource();
  if (!source) {
    lastDetectDoneAt = performance.now();
    return;
  }
  const width = frameWidth;
  const height = frameHeight;
  if (!(width > 0) || !(height > 0)) return;

  try {
    downscaler.draw(source, width, height);
    let timestamp = Math.round(performance.now());
    if (testImageUrl) {
      // MediaPipe VIDEO mode needs strictly increasing timestamps.
      stillTimestamp = Math.max(timestamp, stillTimestamp + 1);
      timestamp = stillTimestamp;
    }
    const boxes = await detectFaces(
      models.detector,
      downscaler.canvas,
      timestamp,
      downscaler,
      width,
      height,
    );
    if (!running) return;
    debug.inferences += 1;
    debug.detectorDelegate = models.detector.delegate;
    tracker.updateDetections(boxes, performance.now());

    // Oldest estimate first, a small number per pass so tracking stays responsive.
    const due = tracker.dueForGaze(performance.now()).slice(0, MAX_GAZES_PER_PASS);
    for (const track of due) {
      if (!running) return;
      const rgba = cropper.grab(source, track.targetBox);
      const { yaw, pitch } = await models.model.estimate(rgba);
      tracker.applyGaze(track, yaw, pitch, performance.now());
      debug.gazes += 1;
    }
    frameErrors = 0;
  } catch (error) {
    console.error("Frame processing failed", error);
    frameErrors += 1;
    debug.error = String((error as Error)?.message ?? error);
    if (frameErrors >= 3) setStatus("Something went wrong. Tap Switch camera to retry.");
  } finally {
    lastDetectDoneAt = performance.now();
  }
}

function render(arrows: FaceArrow[]): void {
  const stageWidth = stage.clientWidth;
  const stageHeight = stage.clientHeight;
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  const canvasWidth = Math.max(1, Math.round(stageWidth * pixelRatio));
  const canvasHeight = Math.max(1, Math.round(stageHeight * pixelRatio));
  if (overlay.width !== canvasWidth || overlay.height !== canvasHeight) {
    overlay.width = canvasWidth;
    overlay.height = canvasHeight;
  }
  const ctx = overlay.getContext("2d");
  if (!ctx) return;

  if (frameWidth > 0 && frameHeight > 0 && stageWidth > 0 && stageHeight > 0) {
    const transform = coverTransform(frameWidth, frameHeight, stageWidth, stageHeight);
    drawArrows(ctx, arrows, transform, pixelRatio);
  } else {
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  debug.frameWidth = frameWidth;
  debug.frameHeight = frameHeight;
  debug.stageWidth = stageWidth;
  debug.stageHeight = stageHeight;
  debug.arrows = arrows.map((arrow) => {
    const transform = coverTransform(frameWidth, frameHeight, stageWidth, stageHeight);
    const center = boxCenter(arrow.box);
    return {
      box: arrow.box,
      yawDeg: (arrow.yaw * 180) / Math.PI,
      pitchDeg: (arrow.pitch * 180) / Math.PI,
      dx: arrow.dx,
      dy: arrow.dy,
      start: frameToCanvas(center, transform, 1),
      end: frameToCanvas({ x: center.x + arrow.dx, y: center.y + arrow.dy }, transform, 1),
    };
  });

  if (arrows.length > 0) {
    const count = arrows.length;
    setStatus(`Camera on · ${count} ${count === 1 ? "face" : "faces"}`);
  } else {
    setStatus("No face found");
  }
}

function countRender(now: number): void {
  debug.renders += 1;
  renderTimes.push(now);
  while (renderTimes.length > 0 && now - renderTimes[0] > FPS_WINDOW_MS) renderTimes.shift();
  if (now - fpsShownAt >= 250) {
    const span = renderTimes.length >= 2 ? renderTimes[renderTimes.length - 1] - renderTimes[0] : 0;
    const fps = span > 0 ? ((renderTimes.length - 1) * 1000) / span : 0;
    debug.fps = Math.round(fps);
    updateFpsText();
    fpsShownAt = now;
  }
}

startBtn.addEventListener("click", () => void start());

flipBtn.addEventListener("click", async () => {
  if (!stream || switching) return;
  switching = true;
  flipBtn.disabled = true;
  try {
    const next = currentFacing === "user" ? "environment" : "user";
    await openCamera(next);
    setStatus(models ? "Camera on" : "Loading model");
  } catch (error) {
    console.error("Camera switch failed", error);
    setStatus("Camera switch failed. Tap it again.");
  } finally {
    switching = false;
    flipBtn.disabled = false;
  }
});
