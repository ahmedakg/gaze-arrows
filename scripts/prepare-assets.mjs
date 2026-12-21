// Prepares the runtime files that are not stored in git:
//  - MediaPipe WASM runtime: copied from node_modules into public/wasm/
//  - onnxruntime-web JSEP/WebGPU WASM runtime: gzipped from node_modules into public/wasm/ort/
//    (the raw file is about 29 MB, more than a static host accepts as one file;
//     the app downloads the .gz and decompresses it in memory)
//  - Gaze model (MobileGaze MobileOne S0, MIT) and face detector model (MediaPipe BlazeFace):
//    downloaded from their official release URLs into public/models/ when missing.
// Run automatically by `npm run dev`, `npm run build` and the Playwright test server.
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const nm = join(root, "node_modules");

const copies = [
  ["@mediapipe/tasks-vision/wasm/vision_wasm_internal.js", "public/wasm/mediapipe/vision_wasm_internal.js"],
  ["@mediapipe/tasks-vision/wasm/vision_wasm_internal.wasm", "public/wasm/mediapipe/vision_wasm_internal.wasm"],
];

const copiesWithRoot = [
  // Self-contained ES module (WASM + WebGPU backends). Loaded at run time by URL, not bundled:
  // its threaded workers load the same file from its own URL.
  ["onnxruntime-web/dist/ort.all.bundle.min.mjs", "public/wasm/ort/ort.all.bundle.min.mjs"],
];

const gzipped = [
  [
    "onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm",
    "public/wasm/ort/ort-wasm-simd-threaded.jsep.wasm.gz",
  ],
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
  try {
    copyFileSync(join(nm, from), join(root, to));
  } catch (error) {
    mkdirSync(dirname(join(root, to)), { recursive: true });
    try {
      copyFileSync(join(nm, from), join(root, to));
    } catch {
      console.warn(`[prepare-assets] missing ${from} (run npm install first)`);
      process.exitCode = 1;
      void error;
    }
  }
}

for (const [from, to] of copiesWithRoot) {
  const src = join(nm, from);
  if (!existsSync(src)) {
    console.warn(`[prepare-assets] missing ${from} (run npm install first)`);
    process.exitCode = 1;
    continue;
  }
  mkdirSync(dirname(join(root, to)), { recursive: true });
  copyFileSync(src, join(root, to));
}

for (const [from, to] of gzipped) {
  const src = join(nm, from);
  const dest = join(root, to);
  if (!existsSync(src)) {
    console.warn(`[prepare-assets] missing ${from} (run npm install first)`);
    process.exitCode = 1;
    continue;
  }
  const raw = readFileSync(src);
  // Rebuild the .gz when the source runtime changed (compare size with the original).
  const stamp = `${dest}.size`;
  const oldStamp = existsSync(stamp) ? Number(readFileSync(stamp, "utf8").trim()) : -1;
  if (existsSync(dest) && oldStamp === raw.length) continue;
  mkdirSync(dirname(dest), { recursive: true });
  const packed = gzipSync(raw, { level: 6 });
  writeFileSync(dest, packed);
  writeFileSync(stamp, String(raw.length));
  console.log(`[prepare-assets] wrote ${to} (${packed.length} bytes from ${raw.length})`);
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
