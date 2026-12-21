import { expect, test, type Page } from "@playwright/test";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

// Fixed test image for the still-image test: a classroom frame (seven people) from the
// gaze-estimation repo (Pexels video by Yan Krukau, used with attribution there).
// It is downloaded once into public/test/ (not committed to git).
const FIXTURE_URL =
  "https://raw.githubusercontent.com/yakhyo/gaze-estimation/417c5962e71c65074b5970f980a129f87440f040/assets/results/out_video.jpg";
const FIXTURE_FILE = join(process.cwd(), "public", "test", "classroom.jpg");

test.beforeAll(async () => {
  if (existsSync(FIXTURE_FILE)) return;
  const res = await fetch(FIXTURE_URL);
  if (!res.ok) {
    throw new Error(`Could not download the test image (HTTP ${res.status}) from ${FIXTURE_URL}`);
  }
  mkdirSync(dirname(FIXTURE_FILE), { recursive: true });
  writeFileSync(FIXTURE_FILE, Buffer.from(await res.arrayBuffer()));
});

interface DebugArrow {
  box: { x: number; y: number; width: number; height: number };
  yawDeg: number;
  pitchDeg: number;
  dx: number;
  dy: number;
  start: { x: number; y: number };
  end: { x: number; y: number };
}

interface DebugState {
  ready: boolean;
  running: boolean;
  status: string;
  fps: number;
  mirrored: boolean;
  frameWidth: number;
  frameHeight: number;
  stageWidth: number;
  stageHeight: number;
  arrows: DebugArrow[];
  error: string | null;
}

function readState(page: Page): Promise<DebugState> {
  return page.evaluate(() => window.__gazeApp as unknown as DebugState);
}

test("still image: draws an arrow on every face and shows plain status", async ({ page }) => {
  const consoleErrors: string[] = [];
  page.on("console", (msg) => {
    // MediaPipe prints this informational line through console.error on every load.
    if (msg.type() === "error" && !msg.text().startsWith("INFO: Created TensorFlow Lite")) {
      consoleErrors.push(msg.text());
    }
  });
  page.on("pageerror", (err) => consoleErrors.push(String(err)));

  // Landscape viewport so the whole classroom frame is visible (stage == frame pixels).
  await page.setViewportSize({ width: 1280, height: 720 });
  await page.goto("/?testImage=%2Ftest%2Fclassroom.jpg");

  // Idle screen: one Start button, model loads in the background.
  await expect(page.getByRole("heading", { name: "Gaze Arrows" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Start camera" })).toBeVisible();
  await page.waitForFunction(() => window.__gazeApp?.ready === true, null, { timeout: 90_000 });

  await page.getByRole("button", { name: "Start camera" }).click();

  await page.waitForFunction(
    () => (window.__gazeApp?.arrows.length ?? 0) >= 5 && (window.__gazeApp?.fps ?? 0) > 0,
    null,
    { timeout: 60_000 },
  );

  const state = await readState(page);
  expect(state.running).toBe(true);
  expect(state.error).toBeNull();
  // The frame has seven people; the detector finds the clearly visible faces (six at the time of writing).
  expect(state.arrows.length).toBeGreaterThanOrEqual(5);
  expect(state.frameWidth).toBe(1280);
  expect(state.frameHeight).toBe(720);
  expect(state.status).toBe(`Camera on · ${state.arrows.length} ${state.arrows.length === 1 ? "face" : "faces"}`);

  // Plain on-screen status and speed.
  await expect(page.locator("#hud")).toBeVisible();
  await expect(page.locator("#status")).toHaveText(state.status);
  await expect(page.locator("#fps")).toContainText("fps");
  await expect(page.locator("#tip")).toHaveText("Hold the phone steady and keep faces in view.");
  await expect(page.locator("#idle")).toBeHidden();

  // Coordinate mapping: each arrow starts at its face box center mapped with object-fit: cover.
  const scale = Math.max(state.stageWidth / state.frameWidth, state.stageHeight / state.frameHeight);
  const offsetX = (state.stageWidth - state.frameWidth * scale) / 2;
  const offsetY = (state.stageHeight - state.frameHeight * scale) / 2;
  for (const arrow of state.arrows) {
    const centerX = (arrow.box.x + arrow.box.width / 2) * scale + offsetX;
    const centerY = (arrow.box.y + arrow.box.height / 2) * scale + offsetY;
    expect(arrow.start.x).toBeCloseTo(centerX, 6);
    expect(arrow.start.y).toBeCloseTo(centerY, 6);
    expect(arrow.end.x).toBeCloseTo(centerX + arrow.dx * scale, 6);
    expect(arrow.end.y).toBeCloseTo(centerY + arrow.dy * scale, 6);
    // Arrow length follows the repo formula: vector length <= face box width mapped to the stage.
    const vectorLength = Math.hypot(arrow.dx, arrow.dy);
    expect(vectorLength).toBeLessThanOrEqual(arrow.box.width + 1e-6);
    expect(vectorLength).toBeGreaterThan(2);
    // Arrow coordinates are finite (an arrow may point past the screen edge and be clipped there).
    expect(Number.isFinite(arrow.end.x)).toBe(true);
    expect(Number.isFinite(arrow.end.y)).toBe(true);
    // Start point is inside the face box.
    expect(arrow.start.x).toBeGreaterThanOrEqual(offsetX + arrow.box.x * scale);
    expect(arrow.start.x).toBeLessThanOrEqual(offsetX + (arrow.box.x + arrow.box.width) * scale);
  }

  // People in this frame look in different directions, so the arrows are not all the same.
  expect(state.arrows.some((a) => a.dx < -5)).toBe(true); // some look left
  expect(state.arrows.some((a) => a.dx > 5)).toBe(true); // some look right
  expect(state.arrows.some((a) => a.dy > 5)).toBe(true); // some look down

  // The arrows are really painted on the overlay canvas: sample pixels at the arrow head and at the center dot.
  const painted = await page.evaluate(() => {
    const app = window.__gazeApp as unknown as DebugState;
    const canvas = document.getElementById("overlay") as HTMLCanvasElement;
    const ctx = canvas.getContext("2d");
    if (!ctx) return { checked: 0, paintedHeads: 0, paintedStarts: 0 };
    const ratio = canvas.width / app.stageWidth;
    const alphaAt = (p: { x: number; y: number }) => {
      const x = Math.round(p.x * ratio);
      const y = Math.round(p.y * ratio);
      const data = ctx.getImageData(Math.max(0, x - 6), Math.max(0, y - 6), 12, 12).data;
      let maxAlpha = 0;
      for (let i = 3; i < data.length; i += 4) maxAlpha = Math.max(maxAlpha, data[i]);
      return maxAlpha;
    };
    return {
      checked: app.arrows.length,
      paintedHeads: app.arrows.filter((a) => alphaAt(a.end) > 200).length,
      paintedStarts: app.arrows.filter((a) => alphaAt(a.start) > 200).length,
    };
  });
  expect(painted.checked).toBe(state.arrows.length);
  expect(painted.paintedHeads).toBe(state.arrows.length);
  expect(painted.paintedStarts).toBe(state.arrows.length);

  // Save a screenshot for review.
  await page.screenshot({ path: "test-results/still-image.png" });

  expect(consoleErrors).toEqual([]);
});

test("phone camera path: starts the camera, flips it, and reports when no face is found", async ({
  page,
}) => {
  await page.goto("/");
  await page.waitForFunction(() => window.__gazeApp?.ready === true, null, { timeout: 90_000 });

  await expect(page.locator("#tip")).toBeHidden();
  await page.getByRole("button", { name: "Start camera" }).click();
  await expect(page.locator("#video")).toBeVisible();
  await expect(page.locator("#idle")).toBeHidden();
  await expect(page.locator("#flip")).toBeVisible();
  await expect(page.locator("#tip")).toBeVisible();
  await expect(page.locator("#tip")).toHaveText("Hold the phone steady and keep faces in view.");

  // Chromium's fake camera feed has no faces, so the status must say so.
  await expect(page.locator("#status")).toHaveText("No face found", { timeout: 45_000 });
  await expect(page.locator("#fps")).not.toHaveText("0 fps", { timeout: 45_000 });
  await expect(page.locator("#fps")).toContainText("fps");

  const state = await readState(page);
  expect(state.error).toBeNull();
  expect(state.frameWidth).toBeGreaterThan(0);
  expect(state.frameHeight).toBeGreaterThan(0);
  expect(state.mirrored).toBe(false);
  await expect(page.locator("#video")).not.toHaveClass(/mirrored/);
  await expect(page.locator("#overlay")).not.toHaveClass(/mirrored/);

  // Switch to the front camera: both video and arrow canvas must be mirrored together.
  await page.locator("#flip").click();
  await page.waitForFunction(() => window.__gazeApp?.mirrored === true, null, { timeout: 30_000 });
  await expect(page.locator("#video")).toHaveClass(/mirrored/);
  await expect(page.locator("#overlay")).toHaveClass(/mirrored/);
  await expect(page.locator("#status")).toHaveText(/No face found|Camera on/, { timeout: 45_000 });

  // Switch back to the rear camera.
  await page.locator("#flip").click();
  await page.waitForFunction(() => window.__gazeApp?.mirrored === false, null, { timeout: 30_000 });
  await expect(page.locator("#video")).not.toHaveClass(/mirrored/);
  await expect(page.locator("#overlay")).not.toHaveClass(/mirrored/);
});
