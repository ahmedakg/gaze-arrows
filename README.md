# Gaze Arrows

Open the app on an Android phone in Chrome, tap **Start camera**, and see an arrow on each face that shows where that person is looking. Everything runs in the phone browser. No account, no server, no video leaves the phone.

Live app: **https://gaze-arrows-k67i3g-preview.freebuff.site/**

## What it does

- One screen: the camera view with yellow arrows drawn on top.
- **Start camera** asks for camera permission (rear camera first).
- **Switch camera** flips between the rear and front camera. The front camera view is mirrored, and the arrows are mirrored with it, so they stay on the faces.
- Each detected face gets its own arrow. The arrow starts at the face box center, points in the gaze direction (left/right/up/down), and its length and angle follow the model estimate.
- Status pills: `Loading model`, `Camera on`, `No face found`, and the screen frame rate with the active gaze runtime (`fps · WebGPU` or `fps · WASM`).
- Tip line: "Hold the phone steady and keep faces in view."
- The model loads in the background while the start screen is shown, so the page does not freeze.
- Speed: the camera view and arrows redraw every screen frame. The face detector runs on a 320 px wide copy of the frame about 10 times a second; the gaze model runs for each face at most every 120 ms, two faces per pass. Arrows are smoothed and a lost face keeps its arrow for 0.45 s before it disappears. See "Speed and remaining work" below.

## How it works

The gaze model is the MobileGaze **MobileOne S0** ONNX model from [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation) (MIT license). It runs in the browser with `onnxruntime-web` 1.31.1. The app asks for the **WebGPU** execution provider first and checks it with a real inference (a session created with WebGPU only must run and return finite output). If WebGPU is missing or fails, it falls back to **WebAssembly** with SIMD and threads when the page is cross-origin isolated (one thread otherwise). The face detector uses MediaPipe's own **GPU** delegate (WebGL) when it works, and its CPU delegate otherwise; MediaPipe is TensorFlow Lite, so it cannot use onnxruntime-web's WebGPU provider.

### Speed and remaining work

When a phone is slow, the usual causes are: the model running on every frame, the detector scanning the full-size video, too many WASM threads on a 2-core CPU, and the WebGL canvas being large. This version:

- draws the video and the arrows at screen rate (`requestAnimationFrame`), decoupled from inference; arrows are smoothed with time-based exponential smoothing of the face box and the yaw/pitch angles (the first estimate for a new face snaps into place), and a face keeps its last arrow for 450 ms after it is lost, so a missed detection does not make arrows flicker;
- runs the face detector on a 320 px wide canvas, about 10 times a second;
- runs the gaze model per face at most every 120 ms, at most two faces per pass (oldest estimate first);
- uses WebGPU for the gaze model when the phone supports it, with the WASM fallback above.

The model, preprocessing, decoding and arrow math are unchanged.

The code follows the repo's own ONNX inference:

| Step | Repo (`onnx_inference.py`, `utils/helpers.py`, `config.py`) | This app (`src/lib/gaze.ts`, `src/lib/pipeline.ts`) |
| --- | --- | --- |
| Face crop | Bounding box from RetinaFace, `frame[y1:y2, x1:x2]` | Bounding box from MediaPipe Face Detector (BlazeFace full range), clamped to the frame |
| Resize | `cv2.resize` to 448x448 | Canvas `drawImage` to 448x448 |
| Normalize | RGB, `/255`, ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`, HWC to CHW, batch 1 | Same (`preprocessRgba`) |
| Decode | 90 bins, `sum(softmax(logits) * arange(90)) * 4 - 180`, then radians | Same (`decodeGaze`) |
| Arrow | `length = box width`, `dx = -length * sin(yaw) * cos(pitch)`, `dy = -length * sin(pitch)`, from box center | Same (`gazeToArrow`) |

The repo crops with the plain face box (no landmark step), so the app only needs face boxes from the detector. The full-range MediaPipe model was chosen because the short-range model missed people more than about 2 m away; the full-range model finds faces from close-up to about 5 m and detects several people at once.

The overlay canvas and the video both use `object-fit: cover` coordinates, so arrows stay on the faces on any screen shape. With the front camera, CSS `scaleX(-1)` is applied to both the video and the canvas together.

Downloads (first visit, then cached by the browser and the host):

| File | Size (raw) | Purpose |
| --- | --- | --- |
| `mobileone_s0_gaze.onnx` | 5.0 MB | Gaze model |
| `blaze_face_full_range.tflite` | 1.1 MB | Face detector model |
| MediaPipe WASM runtime | 13.8 MB | Face detector runtime |
| `ort.all.bundle.min.mjs` | 0.85 MB | onnxruntime-web module (WASM + WebGPU backends) |
| `ort-wasm-simd-threaded.jsep.wasm.gz` | 7.0 MB gz (29.5 MB raw) | onnxruntime-web runtime binary; decompressed in memory at load |

The onnxruntime runtime is served as a prebuilt module from our own origin (not bundled by Vite) because its threaded workers load the same module from its own URL. Its WASM binary is stored gzipped because the raw file is larger than a static host accepts as one file. All files are cached by the browser and the host.

## Run locally

```sh
npm install
npm run dev
```

On the first run, `scripts/prepare-assets.mjs` copies the MediaPipe and onnxruntime-web runtimes from `node_modules` (the onnxruntime WASM binary is stored gzipped in `public/wasm/ort/`) and downloads the two model files from their official release URLs into `public/models/` (and `public/wasm/`). These runtime files are not stored in git. `npm run dev` and `npm run build` run this step automatically.

Open `http://localhost:5173/`. The camera works on `localhost` (Chrome treats it as secure).

Other scripts:

```sh
npm run prepare-assets  # copy WASM runtime + download models if missing
npm run build           # prepare assets, typecheck, production build into dist/
npm run preview         # serve dist/ on http://localhost:4173/
npm run typecheck
npm test                # unit tests (Vitest)
npm run test:e2e        # browser tests (Playwright Chromium)
```

The Playwright browser tests need the Chromium browser: `npx playwright install chromium`. If Chromium cannot start on your machine because system libraries are missing, run `npx playwright install --with-deps chromium` or let CI run the tests.

## Test a still image

Put any picture in `public/test/` (for example `public/test/faces.jpg`), open `http://localhost:5173/?testImage=/test/faces.jpg`, and tap **Start camera**. Instead of opening the camera, the app uses that picture as the video frame. This is how the browser test runs without a real person in front of the camera.

The browser test downloads its own fixture, a classroom frame (seven people) from the `gaze-estimation` repo (Pexels video by Yan Krukau, used with attribution there), into `public/test/classroom.jpg` before it runs.

## Tests

- `tests/unit/gaze.test.ts`: preprocessing shape and channel order, softmax, bin decoding, gaze vector to arrow angle and length.
- `tests/unit/geometry.test.ts`: face box clamping, `object-fit: cover` mapping, pixel ratio, mirror mapping.
- `tests/unit/pipeline.test.ts`: one arrow per detected face, clamped crop, skipped weak/empty/outside boxes, arrow length from the box width.
- `tests/unit/tracking.test.ts`: box matching (overlap and fast motion), lost-face grace window, gaze cadence (interval, oldest first), angle wrapping, exponential smoothing of box and gaze, arrow built from smoothed state with the repo formula.
- `tests/e2e/gaze.spec.ts`:
  - still image `?testImage=/test/classroom.jpg` at 1280x720: six faces, one arrow per detected face at the mapped face center, arrow vectors follow the box width, left/right/down arrows all present, arrow pixels really painted on the overlay canvas, status `Camera on · 6 faces`, fps with the backend label, tip shown, screen frames redrawn more often than detector/gaze passes, no console errors;
  - camera path with Chromium's fake camera device in a phone-sized viewport (412x915): **Start camera** opens the video, status becomes `No face found`, fps updates, **Switch camera** mirrors both video and arrow canvas and switches back;
  - `?forceWasm=1`: the WASM fallback loads, reports `WASM`, and the camera path still runs.

## Hosting

The live app runs on Cloudflare Sites as a static build (`dist/`) behind a small worker (`server/worker.mjs`, manifest `deploy.json`). The worker serves the files and adds:

- `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` on every response, so the page is cross-origin isolated and onnxruntime-web can use several threads.

`vercel.json` sets the same headers for Vercel, plus a one-week cache for `/models/*`. A Vercel project named `gaze-arrows` exists, but it is not connected to the GitHub repo yet: Vercel needs a GitHub account connected to the Vercel account before it can build from GitHub. After that, import `ahmedakg/gaze-arrows` in Vercel (framework Vite, build `npm run build`, output `dist`). HTTPS is required for phone camera access either way.

## Limits

- Gaze accuracy is the model's accuracy (about 12.6 degrees mean error on Gaze360). It is a guide, not a measurement. It works best when the whole face is visible and the person is not too far away.
- The face detector can miss a face that is heavily turned away, covered, or cut off at the edge of the frame.
- Only the MobileOne S0 model is included to keep the download small.
- The WebGPU path is checked by running a real inference; on devices with a software WebGPU adapter (for example a desktop VM without a GPU) it can be slower than WASM. On a phone with a hardware GPU it should be much faster, but that is not measured here; the fps pill shows which runtime is active (`WebGPU` or `WASM`) so you can compare.
- Speed on a real mid-range Android phone has not been measured. In the headless test browser (2 CPU cores, software rendering, WASM fallback) the screen frame rate went from about 1-4 fps to about 7-15 fps with six faces on the classroom photo and about 15-20 fps with no face. A real phone should do much better; the `fps` pill on screen shows the real number.

## Credits

- Gaze model, preprocessing, decoding, and arrow math: [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation) (MIT license).
- Face detection: [MediaPipe Tasks Vision Face Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector) (Apache-2.0), BlazeFace full-range model.
- Inference runtime: [onnxruntime-web](https://onnxruntime.ai/) (MIT license).
- Test frame: classroom video from [Pexels](https://www.pexels.com/video/male-teacher-with-his-students-8617126/) by Yan Krukau, as used in the `gaze-estimation` repo.

This project is MIT licensed. See [LICENSE](LICENSE).
