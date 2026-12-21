// Prepares the runtime files that are not stored in git:
//  - MediaPipe WASM runtime: copied from node_modules into public/wasm/
//  - Gaze model (MobileGaze MobileOne S0, MIT) and face detector model (MediaPipe BlazeFace):
//    downloaded from their official release URLs into public/models/ when missing.
// Run automatically by `npm run dev`, `npm run build` and the Playwright test server.
import { copyFileSync, existsSync, mkdirSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const nm = join(root, "node_modules");

const copies = [
  ["@mediapipe/tasks-vision/wasm/vision_wasm_internal.js", "public/wasm/mediapipe/vision_wasm_internal.js"],
  ["@mediapipe/tasks-vision/wasm/vision_wasm_internal.wasm", "public/wasm/mediapipe/vision_wasm_internal.wasm"],
];

const downloads = [
  {
    path: "public/models/mobileone_s0_gaze.onnx",
    minBytes: 4_000_000,
    url: "https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobileone_s0_gaze.onnx",
  },
  {
    path: "public/models/blaze_face_full_range.tflite",
    minBytes: 900_000,
    url: "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
  },
];

for (const [from, to] of copies) {
  const src = join(nm, from);
  if (!existsSync(src)) {
    console.warn(`[prepare-assets] missing ${from} (run npm install first)`);
    process.exitCode = 1;
    continue;
  }
  const dest = join(root, to);
  mkdirSync(dirname(dest), { recursive: true });
  copyFileSync(src, dest);
}

for (const { path, url, minBytes } of downloads) {
  const dest = join(root, path);
  if (existsSync(dest) && statSync(dest).size >= minBytes) continue;
  mkdirSync(dirname(dest), { recursive: true });
  const tmp = `${dest}.download`;
  console.log(`[prepare-assets] downloading ${path} ...`);
  const res = await fetch(url, { redirect: "follow" });
  if (!res.ok) {
    console.error(`[prepare-assets] download failed (${res.status}) for ${url}`);
    process.exitCode = 1;
    continue;
  }
  const bytes = Buffer.from(await res.arrayBuffer());
  if (bytes.length < minBytes) {
    rmSync(tmp, { force: true });
    console.error(`[prepare-assets] downloaded file is too small (${bytes.length} bytes): ${url}`);
    process.exitCode = 1;
    continue;
  }
  writeFileSync(tmp, bytes);
  renameSync(tmp, dest);
  console.log(`[prepare-assets] saved ${dest} (${bytes.length} bytes)`);
}

console.log("Prepared WASM runtimes and model files.");
