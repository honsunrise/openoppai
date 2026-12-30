import os from "os";
import { expect, open, test } from "nsh/test";

function hostDesktopPlatform(): "macos" | "windows" | "linux" {
  const current = os.platform();
  if (current === "macos" || current === "windows" || current === "linux") {
    return current;
  }
  return "linux";
}

function makeHand(wristX: number, wristY: number, gap: number, tipYOffset: number) {
  const pts = Array.from({ length: 21 }, () => ({ x: wristX, y: wristY }));
  pts[5] = { x: wristX - 0.06, y: wristY - 0.08 };
  pts[9] = { x: wristX, y: wristY - 0.1 };
  pts[17] = { x: wristX + 0.06, y: wristY - 0.08 };
  pts[4] = { x: wristX - gap * 0.5, y: wristY + tipYOffset };
  pts[8] = { x: wristX + gap * 0.5, y: wristY + tipYOffset };
  pts[12] = { x: wristX, y: wristY + tipYOffset };
  pts[16] = { x: wristX + 0.02, y: wristY + tipYOffset };
  pts[20] = { x: wristX + 0.04, y: wristY + tipYOffset };
  return pts;
}

test("runs OpenOPPAI lab, camera host hand tracking, and NatuPy 3D view", async () => {
  const app = await open("./App.tsx", {
    platform: hostDesktopPlatform(),
    host: {
      handlers: {
        "camera.start": () => ({ ok: true, mode: "pinch" }),
        "camera.setMode": (args: unknown) => ({ ok: true, args }),
        "camera.stop": () => ({ ok: true, state: "off" }),
      },
    },
  });

  await app.waitFor("text:TRIAL 000");

  await app.press("Run Experiment");
  await app.waitFor("text:TRIAL 001");

  // Exercise real host camera pipeline (enable -> open hand -> pinch -> release -> bounce)
  await app.press("Enable Camera");
  await app.waitFor("text:Stop Camera");
  await app.host.send("camera.status", { state: "ready", message: "Camera on · Ready" });
  await app.host.send("camera.hands", {
    hands: [makeHand(0.75, 0.55, 0.09, -0.04)],
    aspect: 4 / 3,
    timeMs: 1000,
    mode: "pinch",
  });
  await app.host.send("camera.hands", {
    hands: [makeHand(0.75, 0.55, 0.02, -0.04)],
    aspect: 4 / 3,
    timeMs: 1040,
    mode: "pinch",
  });
  await app.host.send("camera.hands", {
    hands: [makeHand(0.75, 0.55, 0.09, -0.04)],
    aspect: 4 / 3,
    timeMs: 1090,
    mode: "pinch",
  });
  await app.waitFor("text:TRIAL 002");

  await app.press("Stop Camera");
  await app.waitFor("text:Enable Camera");

  await app.press("Simulate Freehand");
  await app.waitFor("text:TRIAL 003");

  await app.press("Reset");
  await app.waitFor("text:TRIAL 000");

  await app.press("Anime Character");
  await app.waitFor("text:Bounce Character");
  await app.press("Bounce Character");
  await app.waitFor("text:TRIAL 001");

  await app.press("3D NatuPy FEM");
  await app.press("Run 60fps Gait Cycle");
  await app.waitFor("text:NatuPy (400 mL · bra · L) · N3 vertical range: 44.52 mm");
  expect(
    app.texts().some((line) => line.includes("Frame 30 (mm) — N3: (5.56, -14.47, -0.37)")),
  ).toBe(true);
});
