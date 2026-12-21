# Gaze Arrows

Open the app on an Android phone in Chrome, tap **Start camera**, and see an arrow on each face that shows where that person is looking. Everything runs in the phone browser. No account, no server, no video leaves the phone.

Live app: **https://gaze-arrows-k67i3g-preview.freebuff.site/**

## What it does

- One screen: the camera view with yellow arrows drawn on top.
- **Start camera** asks for camera permission (rear camera first).
- **Switch camera** flips between the rear and front camera. The front camera view is mirrored, and the arrows are mirrored with it, so they stay on the faces.
- Each detected face gets its own arrow. The arrow starts at the face box center, points in the gaze direction (left/right/up/down), and its length and angle follow the model estimate.
- Status pills: `Loading model`, `Camera on`, `No face found`, and frames per second (`fps`).
- Tip line: "Hold the phone steady and keep faces in view."
- The model loads in the background while the start screen is shown, so the page does not freeze.

## How it works

The gaze model is the MobileGaze **MobileOne S0** ONNX model from [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation) (MIT license). It runs in the browser with `onnxruntime-web` (WebAssembly with SIMD and threads when the page is cross-origin isolated; one thread otherwise).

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
| onnxruntime-web WASM runtime | 14.8 MB | Gaze model runtime |

The two WASM files are large but compress well (about 3.5 MB each over the network) and are cached long-term.

## Run locally

```sh
npm install
npm run dev
```

On the first run, `scripts/prepare-assets.mjs` copies the MediaPipe WASM runtime from `node_modules` and downloads the two model files from their official release URLs into `public/models/` (and `public/wasm/`). These runtime files are not stored in git. `npm run dev` and `npm run build` run this step automatically.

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
- `tests/e2e/gaze.spec.ts`:
  - still image `?testImage=/test/classroom.jpg` at 1280x720: at least five faces, one arrow per detected face at the mapped face center, arrow vectors follow the box width, left/right/down arrows all present, arrow pixels really painted on the overlay canvas, status `Camera on · N faces`, fps shown, tip shown, no console errors;
  - camera path with Chromium's fake camera device in a phone-sized viewport (412x915): **Start camera** opens the video, status becomes `No face found`, fps updates, **Switch camera** mirrors both video and arrow canvas and switches back.

## Hosting

The live app runs on Cloudflare Sites as a static build (`dist/`) behind a small worker (`server/worker.mjs`, manifest `deploy.json`). The worker serves the files and adds:

- `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` on every response, so the page is cross-origin isolated and onnxruntime-web can use several threads.

`vercel.json` sets the same headers for Vercel, plus a one-week cache for `/models/*`. A Vercel project named `gaze-arrows` exists, but it is not connected to the GitHub repo yet: Vercel needs a GitHub account connected to the Vercel account before it can build from GitHub. After that, import `ahmedakg/gaze-arrows` in Vercel (framework Vite, build `npm run build`, output `dist`). HTTPS is required for phone camera access either way.

## Limits

- Gaze accuracy is the model's accuracy (about 12.6 degrees mean error on Gaze360). It is a guide, not a measurement. It works best when the whole face is visible and the person is not too far away.
- The face detector can miss a face that is heavily turned away, covered, or cut off at the edge of the frame.
- Only the MobileOne S0 model is included to keep the download small.
- The app uses the WebAssembly runtime of onnxruntime-web. It does not use WebGPU.

## Credits

- Gaze model, preprocessing, decoding, and arrow math: [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation) (MIT license).
- Face detection: [MediaPipe Tasks Vision Face Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector) (Apache-2.0), BlazeFace full-range model.
- Inference runtime: [onnxruntime-web](https://onnxruntime.ai/) (MIT license).
- Test frame: classroom video from [Pexels](https://www.pexels.com/video/male-teacher-with-his-students-8617126/) by Yan Krukau, as used in the `gaze-estimation` repo.

This project is MIT licensed. See [LICENSE](LICENSE).
