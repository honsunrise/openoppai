import { effect, host, mount, Scroll, signal, Text, View } from "nsh";
import { Button, Link, Slider, Switch, Tab, Tabs } from "nsh/base";
import { Window } from "nsh/desktop";
import {
  AnimeView,
  type AnimeViewRef,
  FreehandGesture,
  NatuPyModel,
  NatuPyView,
  type NatuPyViewRef,
  OpenOppai,
  type OpenOppaiRef,
  PinchGesture,
  type Point2,
} from "nsh-openoppai";

const ALL_VOLUMES = [100, 200, 300, 400, 534.21, 635.07, 743.54, 859.93, 984.55] as const;
const NATUPY_CONDITIONS = [
  { id: "none", label: "None" },
  { id: "bra", label: "Bra" },
  { id: "sports", label: "Sports" },
  { id: "bikini", label: "Bikini" },
] as const;
const NATUPY_MOTIONS = [
  { id: "run", label: "Run" },
  { id: "bounce", label: "Bounce" },
  { id: "dance", label: "Dance" },
  { id: "idle", label: "Idle" },
] as const;
const NATUPY_MESH_LEVELS = [
  { level: 0, label: "Low", trisPerSide: 26 },
  { level: 1, label: "Med", trisPerSide: 104 },
  { level: 2, label: "High", trisPerSide: 416 },
  { level: 3, label: "Ultra", trisPerSide: 1664 },
] as const;

const ANIME_MOTIONS = [
  { id: "breathing", label: "Breathe" },
  { id: "run", label: "Run" },
  { id: "bounce", label: "Bounce" },
  { id: "dance", label: "Dance" },
  { id: "idle", label: "Tap Only" },
] as const;

type WorkspaceTab = "lab2d" | "anime" | "fem3d" | "split";

type CameraHandsPayload = {
  hands?: Point2[][];
  aspect?: number;
  timeMs?: number;
  mode?: "pinch" | "freehand";
};

type CameraStatusPayload = {
  state?: string;
  message?: string;
};

function makeSyntheticHand(
  wristX: number,
  wristY: number,
  gap: number,
  tipYOffset: number,
): Point2[] {
  const pts: Point2[] = Array.from({ length: 21 }, () => ({ x: wristX, y: wristY }));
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

function LabButton(props: {
  label: string;
  variant?: "primary" | "secondary" | "ghost" | "danger";
  active?: boolean;
  full?: boolean;
  onPress: () => void;
}) {
  const boxCls = () => {
    const v = props.variant ?? "secondary";
    const widthCls = props.full ? "flex-1 items-center justify-center" : "items-center justify-center";
    if (v === "primary") {
      return `${widthCls} rounded-lg bg-[#005c45] hover:bg-[#004c39] active:bg-[#003e2f] px-4 py-2.5`;
    }
    if (v === "danger") {
      return `${widthCls} rounded-lg bg-[#b42318] hover:bg-[#912018] px-3.5 py-2`;
    }
    if (props.active) {
      return `${widthCls} rounded-lg border border-[#005c45] bg-[#e6f4ef] px-3 py-1.5`;
    }
    if (v === "ghost") {
      return `${widthCls} rounded-lg hover:bg-[#eef4f1] px-2.5 py-1.5`;
    }
    return `${widthCls} rounded-lg border border-[#d6e2dc] bg-white hover:bg-[#f2f7f4] px-3 py-1.5`;
  };
  const textCls = () => {
    const v = props.variant ?? "secondary";
    if (v === "primary" || v === "danger") {
      return "text-sm font-medium text-white";
    }
    return props.active ? "text-xs font-semibold text-[#004c39]" : "text-xs font-medium text-[#2c3e37]";
  };

  return (
    <Button onPress={props.onPress} class={boxCls()}>
      <Text class={textCls()}>{props.label}</Text>
    </Button>
  );
}

function SliderControl(props: {
  label: string;
  valueText: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <View class="gap-1.5">
      <View class="flex-row items-center justify-between">
        <Text class="text-xs font-medium text-[#3b4f47]">{props.label}</Text>
        <Text class="text-xs font-mono font-semibold text-[#005842]">{props.valueText}</Text>
      </View>
      <Slider
        value={props.value}
        min={props.min}
        max={props.max}
        step={props.step}
        accessibilityLabel={props.label}
        trackClass="h-6 justify-center"
        indicatorClass="h-1.5 rounded-full bg-[#dce7e1]"
        rangeClass="rounded-full bg-[#00694e]"
        thumbClass="size-4 rounded-full bg-white border-2 border-[#005c45] shadow-sm hover:scale-110"
        onChange={(ev) => {
          const val = Array.isArray(ev.value) ? ev.value[0] : ev.value;
          if (typeof val === "number" && Number.isFinite(val)) {
            props.onChange(val);
          }
        }}
      />
    </View>
  );
}

function SwitchRow(props: { label: string; checked: boolean; onChange: (checked: boolean) => void }) {
  return (
    <View class="flex-row items-center justify-between gap-2.5 py-1">
      <Text class="text-xs font-medium text-[#3b4f47]">{props.label}</Text>
      <Switch
        checked={props.checked}
        accessibilityLabel={props.label}
        trackClass="w-10 h-5 rounded-full bg-[#cfdcd5] checked:bg-[#00694e] p-0.5 justify-center"
        thumbClass="size-4 rounded-full bg-white shadow-sm checked:translate-x-5"
        onChange={(ev) => props.onChange(ev.checked)}
      />
    </View>
  );
}

function SectionDivider() {
  return <View class="h-[1px] w-full bg-[#e4ede8]" />;
}

function App() {
  let labRef: OpenOppaiRef | undefined;
  let natupyRef: NatuPyViewRef | undefined;
  let animeRef: AnimeViewRef | undefined;
  const pinch = new PinchGesture();
  const freehand = new FreehandGesture();
  let pinchHolding = false;
  let freehandHolding = false;
  let simFreehandActive = false;
  let pinchDownSide: "left" | "right" = "left";
  let cameraOpSeq = 0;

  const activeTab = signal<WorkspaceTab>("lab2d");

  // 2D OpenOPPAI state
  const size = signal(100);
  const stiffness = signal(20);
  const showMesh = signal(true);
  const reducedMotion = signal(false);
  const trials = signal(0);
  const lastAction = signal("Tap a dome to bounce, or hold and drag to press.");

  // Camera hand tracking state
  const cameraOn = signal(false);
  const handMode = signal<"pinch" | "freehand">("pinch");
  const cameraStatus = signal("Camera off. Video stays on-device via local MediaPipe.");

  // NatuPy 3D FEM state
  const volume = signal<number>(400);
  const condition = signal<string>("bra");
  const motion = signal<string>("run");
  const natupyPlaying = signal(true);
  const softness = signal<number>(1.0);
  const damping = signal<number>(1.0);
  const dualSide = signal(true);
  const subdivision = signal<number>(2);
  const wireframe = signal(false);
  const camYaw = signal(0.42);
  const camPitch = signal(-0.14);
  const natupySummary = signal("Ready — 400 mL, bra, Run 60fps");
  const natupyMetrics = signal("Drag the 3D viewport to orbit. Press Run 60fps Gait Cycle for exact metrics.");

  // Anime character Live2D FEM state
  const animeMotion = signal<string>("breathing");
  const animePlaying = signal(true);
  const animeShowMesh = signal(false);
  const animeStatus = signal("Tap or hold-drag directly on the character, or choose a motion preset.");
  const animeTelemetry = signal("N3 Δy: +0.0 mm · Range: 0.0 mm");

  const formatTrial = () => String(trials()).padStart(3, "0");

  const setCameraStatusIfChanged = (msg: string) => {
    if (cameraStatus() !== msg) cameraStatus.set(msg);
  };

  const currentLabGeometry = () => {
    const scale = size() / 100;
    const radius = (285 * scale) / (1 + 0.58 * scale);
    const height = radius * (1.04 + stiffness() * 0.001);
    return { radius, height, floor: 600 };
  };

  const releaseCameraHold = () => {
    if (pinchHolding) {
      pinchHolding = false;
      labRef?.releaseHold();
    }
    if (freehandHolding) {
      freehandHolding = false;
      if (labRef) void labRef.pressContacts([], false);
    }
  };

  effect(() => {
    const offStatus = host.on("camera.status", (raw) => {
      const payload = (raw ?? {}) as CameraStatusPayload;
      if (payload.message) {
        setCameraStatusIfChanged(payload.message);
      }
      if (
        payload.state === "off" ||
        payload.state === "denied" ||
        payload.state === "unavailable" ||
        payload.state === "failed"
      ) {
        cameraOn.set(false);
        pinch.cancel();
        freehand.cancel();
        releaseCameraHold();
        labRef?.setTrackedHands([]);
      } else if (
        payload.state === "ready" ||
        payload.state === "loading" ||
        payload.state === "permission"
      ) {
        cameraOn.set(true);
      }
    });

    const offHands = host.on("camera.hands", (raw) => {
      const payload = (raw ?? {}) as CameraHandsPayload;
      if (!show2D() || !labRef) return;
      const hands = Array.isArray(payload.hands) ? payload.hands : [];
      const timeMs = typeof payload.timeMs === "number" ? payload.timeMs : Date.now();
      const aspect =
        typeof payload.aspect === "number" && payload.aspect > 0 ? payload.aspect : 4 / 3;
      const mode = payload.mode ?? handMode();

      if (mode === "freehand") {
        const out = freehand.sample(hands, timeMs, currentLabGeometry());
        if (out.visible || freehandHolding || !simFreehandActive) {
          if (out.visible) simFreehandActive = false;
          freehandHolding = out.contacts.length > 0;
          void labRef.pressContacts(out.contacts, out.visible);
          labRef.setTrackedHands(out.hands);
        }
        setCameraStatusIfChanged(
          out.visible
            ? out.contacts.length > 0
              ? `Freehand active: ${out.contacts.length} fingertip contacts`
              : "Hand detected. Lower fingertips onto either dome."
            : "Camera active. Show one or both hands.",
        );
      } else {
        const first = hands.length > 0 ? hands[0] : null;
        const out = pinch.sample(first, timeMs, aspect);
        if (out.action === "cancel" && pinchHolding) {
          pinchHolding = false;
          labRef.releaseHold();
        }
        if (!out.tracked) {
          labRef.setTrackedHands([]);
          setCameraStatusIfChanged("Camera active. Show one open hand and pinch thumb with index.");
          return;
        }
        const pressures = Array.from({ length: 21 }, (_, i) =>
          out.pinched && (i === 4 || i === 8) ? 1 : 0,
        );
        labRef.setTrackedHands([{ landmarks: out.hand, pressures }]);
        setCameraStatusIfChanged(
          out.pinched
            ? out.holding
              ? "Pinch holding — move sideways to shift press."
              : "Pinched — release to bounce, or hold to press."
            : "Hand detected.",
        );

        if (out.action === "begin") {
          pinchHolding = false;
          pinchDownSide = out.stageX < 0 ? "left" : "right";
        } else if (out.action === "move") {
          if (out.holding && !pinchHolding) {
            pinchHolding = true;
            void labRef.beginHold(out.stageX);
          } else if (pinchHolding) {
            void labRef.moveHold(out.stageX);
          }
        } else if (out.action === "end") {
          if (!pinchHolding) {
            void labRef.bounce(pinchDownSide);
          } else {
            labRef.releaseHold();
          }
          pinchHolding = false;
        }
      }
    });

    return () => {
      offStatus();
      offHands();
    };
  });

  const toggleCamera = async () => {
    if (!host.available()) {
      cameraStatus.set("Camera bridge requires a browser host.");
      return;
    }
    const seq = ++cameraOpSeq;
    if (cameraOn()) {
      await host.call("camera.stop", {});
      if (seq !== cameraOpSeq) return;
      cameraOn.set(false);
      pinch.cancel();
      freehand.cancel();
      releaseCameraHold();
      labRef?.setTrackedHands([]);
      return;
    }
    cameraOn.set(true);
    cameraStatus.set("Loading local MediaPipe hand landmarker…");
    try {
      const res = (await host.call("camera.start", { mode: handMode() })) as {
        ok?: boolean;
        cancelled?: boolean;
        error?: string;
      };
      if (seq !== cameraOpSeq || res?.cancelled) return;
      if (res && res.ok === false) {
        cameraOn.set(false);
        if (res.error) cameraStatus.set(res.error);
      }
    } catch (err) {
      if (seq !== cameraOpSeq) return;
      host.post("camera.stop", {});
      cameraOn.set(false);
      cameraStatus.set(`Camera failed: ${String(err)}`);
    }
  };

  const selectHandMode = async (next: "pinch" | "freehand") => {
    handMode.set(next);
    pinch.cancel();
    freehand.cancel();
    releaseCameraHold();
    labRef?.setTrackedHands([]);
    if (cameraOn() && host.available()) {
      await host.call("camera.setMode", { mode: next });
    }
  };

  const triggerBounce = async (target: "left" | "right" | "both") => {
    if (!cameraOn()) labRef?.setTrackedHands([]);
    const next = (await labRef?.bounce(target)) ?? trials();
    trials.set(next);
    lastAction.set(`Bounced ${target} dome (trial ${String(next).padStart(3, "0")})`);
  };

  const simulatePinch = async () => {
    const simPinch = new PinchGesture();
    const openHand = makeSyntheticHand(0.75, 0.55, 0.09, -0.04);
    const pinchedHand = makeSyntheticHand(0.75, 0.55, 0.02, -0.04);
    simPinch.sample(openHand, 100, 4 / 3);
    const begin = simPinch.sample(pinchedHand, 140, 4 / 3);
    const end = simPinch.sample(openHand, 200, 4 / 3);
    if (begin.action === "begin" && end.action === "end") {
      const target = begin.stageX < 0 ? "left" : "right";
      const next = (await labRef?.bounce(target)) ?? trials();
      trials.set(next);
      labRef?.setTrackedHands([
        {
          landmarks: begin.hand,
          pressures: Array.from({ length: 21 }, (_, i) => (i === 4 || i === 8 ? 1 : 0)),
        },
      ]);
      lastAction.set(`Simulated pinch on ${target} dome`);
    }
  };

  const simulateFreehand = async () => {
    if (!labRef) return;
    const simFreehand = new FreehandGesture();
    const geom = await labRef.geometry();
    const hand = makeSyntheticHand(0.73, 0.65, 0.03, 0.02);
    const out = simFreehand.sample([hand], 1000, geom);
    freehandHolding = false;
    simFreehandActive = out.contacts.length > 0;
    await labRef.pressContacts(out.contacts, out.visible);
    labRef.setTrackedHands(out.hands);
    const snap = await labRef.snapshot();
    trials.set(snap.trials);
    lastAction.set(`Freehand applied ${out.contacts.length} fingertip contacts`);
  };

  const releaseHold = () => {
    simFreehandActive = false;
    pinchHolding = false;
    freehandHolding = false;
    labRef?.releaseHold();
    labRef?.setTrackedHands([]);
    lastAction.set("Released hold");
  };

  const resetLab = () => {
    size.set(100);
    stiffness.set(20);
    showMesh.set(true);
    reducedMotion.set(false);
    pinchHolding = false;
    freehandHolding = false;
    simFreehandActive = false;
    pinch.cancel();
    freehand.cancel();
    labRef?.reset();
    trials.set(0);
    lastAction.set("Reset to initial preview pose.");
  };

  const runNatuPyCycle = () => {
    const vol = volume();
    const cond = condition();
    const n = 30;
    const fps = 60;
    const positions: number[][] = [];
    const rotations: number[][][] = [];
    for (let i = 0; i < n; i++) {
      const phase = (2 * Math.PI * i) / n;
      positions.push([0.01 * Math.sin(phase), 0.04 * Math.sin(2 * phase), 0.015 * Math.cos(phase)]);
      const yaw = 0.08 * Math.sin(phase);
      const pitch = 0.04 * Math.cos(2 * phase);
      const cy = Math.cos(yaw);
      const sy = Math.sin(yaw);
      const cp = Math.cos(pitch);
      const sp = Math.sin(pitch);
      rotations.push([
        [cy, sy * sp, sy * cp],
        [0, cp, -sp],
        [-sy, cy * sp, cy * cp],
      ]);
    }
    const drives = NatuPyModel.driveFromPoses(positions, rotations, fps, true);
    const model = new NatuPyModel(vol, cond, true, "L", softness(), damping());
    let minY = Infinity;
    let maxY = -Infinity;
    let lastN3 = { x: 0, y: 0, z: 0 };
    let lastT1 = { x: 0, y: 0, z: 0 };
    let lastB3 = { x: 0, y: 0, z: 0 };
    for (let i = 0; i < drives.length; i++) {
      const phase = (2 * Math.PI * i) / n;
      const arm = NatuPyModel.armSwing(25 * Math.sin(phase), -25 * Math.sin(phase));
      const disp = model.step(1 / fps, drives[i], arm);
      const n3 = disp.find((p) => p.name === "N3");
      const t1 = disp.find((p) => p.name === "T1");
      const b3 = disp.find((p) => p.name === "B3");
      if (n3) {
        minY = Math.min(minY, n3.y);
        maxY = Math.max(maxY, n3.y);
        lastN3 = n3;
      }
      if (t1) lastT1 = t1;
      if (b3) lastB3 = b3;
    }
    const rangeMm = (maxY - minY) * 1000;
    natupySummary.set(
      `NatuPy (${vol} mL · ${cond} · L) · N3 vertical range: ${rangeMm.toFixed(2)} mm`,
    );
    natupyMetrics.set(
      `Frame 30 (mm) — N3: (${(lastN3.x * 1000).toFixed(2)}, ${(lastN3.y * 1000).toFixed(2)}, ${(lastN3.z * 1000).toFixed(2)}) · T1.y: ${(lastT1.y * 1000).toFixed(2)} · B3.y: ${(lastB3.y * 1000).toFixed(2)}`,
    );
  };

  const show2D = () => activeTab() === "lab2d" || activeTab() === "split";
  const showAnime = () => activeTab() === "anime";
  const show3D = () => activeTab() === "fem3d" || activeTab() === "split";

  // Keep 2D/3D/Anime refs, trial counter, and live camera lifecycle synchronized when switching tabs.
  effect(() => {
    if (!show2D()) {
      labRef = undefined;
      pinchHolding = false;
      freehandHolding = false;
      simFreehandActive = false;
      pinch.cancel();
      freehand.cancel();
      trials.set(0);
      if (cameraOn() && host.available()) {
        cameraOpSeq += 1;
        host.post("camera.stop", {});
        cameraOn.set(false);
      }
    }
    if (!showAnime()) {
      animeRef = undefined;
    }
    if (!show3D()) {
      natupyRef = undefined;
    }
  });

  return (
    <Scroll class="flex-1 bg-[#f5f8f6]">
      <View class="w-full max-w-[1240px] self-center px-6 py-5 gap-5">
        {/* Top Workbench Bar */}
        <View class="flex-row flex-wrap items-center justify-between gap-4 pb-3 border-b border-[#dde7e1]">
          <View class="gap-0.5">
            <Text class="text-xl font-semibold text-[#0d221b]">OpenOPPAI Physics Lab</Text>
            <Text class="text-xs text-[#546b62]">
              Soft-body 2D spring simulator, anime character Live2D FEM, webcam hand tracking, and NatuPy 3D surface viewer
            </Text>
          </View>

          <Tabs
            orientation="horizontal"
            accessibilityLabel="Workspace views"
            class="flex-row rounded-lg bg-[#e6efea] p-1 gap-1"
            indicatorClass="inset-y-1 rounded-md bg-white shadow-sm"
          >
            <Tab
              selected={activeTab() === "lab2d"}
              onPress={() => activeTab.set("lab2d")}
              class="px-3.5 py-1.5 rounded-md"
            >
              <Text
                class={
                  activeTab() === "lab2d"
                    ? "text-xs font-semibold text-[#004c39]"
                    : "text-xs font-medium text-[#4a6158]"
                }
              >
                2D Physics Lab
              </Text>
            </Tab>
            <Tab
              selected={activeTab() === "anime"}
              onPress={() => activeTab.set("anime")}
              class="px-3.5 py-1.5 rounded-md"
            >
              <Text
                class={
                  activeTab() === "anime"
                    ? "text-xs font-semibold text-[#004c39]"
                    : "text-xs font-medium text-[#4a6158]"
                }
              >
                Anime Character
              </Text>
            </Tab>
            <Tab
              selected={activeTab() === "fem3d"}
              onPress={() => activeTab.set("fem3d")}
              class="px-3.5 py-1.5 rounded-md"
            >
              <Text
                class={
                  activeTab() === "fem3d"
                    ? "text-xs font-semibold text-[#004c39]"
                    : "text-xs font-medium text-[#4a6158]"
                }
              >
                3D NatuPy FEM
              </Text>
            </Tab>
            <Tab
              selected={activeTab() === "split"}
              onPress={() => activeTab.set("split")}
              class="px-3.5 py-1.5 rounded-md"
            >
              <Text
                class={
                  activeTab() === "split"
                    ? "text-xs font-semibold text-[#004c39]"
                    : "text-xs font-medium text-[#4a6158]"
                }
              >
                Split View
              </Text>
            </Tab>
          </Tabs>

          <View class="rounded-lg border border-[#c9ddd3] bg-white px-3.5 py-1.5">
            <Text class="text-xs font-mono font-semibold text-[#005842]">
              {`TRIAL ${formatTrial()}`}
            </Text>
          </View>
        </View>

        {/* 2D Physics Workbench */}
        {show2D() ? (
          <View class="flex-row flex-wrap gap-5 items-start">
            {/* Stage Column */}
            <View class="flex-1 min-w-[540px] gap-3">
              <View class="h-[500px] w-full rounded-2xl border border-[#d6e4dc] bg-white overflow-hidden">
                <OpenOppai
                  ref={(el) => {
                    labRef = el;
                  }}
                  size={size()}
                  stiffness={stiffness()}
                  showMesh={showMesh()}
                  reducedMotion={reducedMotion()}
                  renderWidth={880}
                  renderHeight={550}
                  onTrial={(ev) => {
                    trials.set(ev.trials);
                    lastAction.set(`Trial ${String(ev.trials).padStart(3, "0")} (${ev.side})`);
                  }}
                  onError={(ev) => {
                    lastAction.set(`Error: ${ev.message}`);
                  }}
                />
              </View>
              <View class="flex-row items-center justify-between px-1">
                <Text class="text-xs text-[#4b6259]">{lastAction()}</Text>
                <Text class="text-xs text-[#6d827a]">Tap to bounce, hold and drag to indent</Text>
              </View>
            </View>

            {/* Right Control Column */}
            <View class="w-[330px] rounded-2xl border border-[#d6e4dc] bg-white p-5 gap-4">
              <View class="gap-2.5">
                <LabButton
                  label="Run Experiment"
                  variant="primary"
                  full
                  onPress={() => void triggerBounce("both")}
                />
                <View class="flex-row gap-2">
                  <LabButton label="Bounce Left" full onPress={() => void triggerBounce("left")} />
                  <LabButton label="Bounce Right" full onPress={() => void triggerBounce("right")} />
                  <LabButton label="Reset" onPress={resetLab} />
                </View>
              </View>

              <SectionDivider />

              <View class="gap-3">
                <SliderControl
                  label="Size"
                  valueText={`${Math.round(size())}%`}
                  value={size()}
                  min={60}
                  max={140}
                  step={1}
                  onChange={(v) => size.set(v)}
                />
                <SliderControl
                  label="Stiffness"
                  valueText={`${Math.round(stiffness())}`}
                  value={stiffness()}
                  min={1}
                  max={100}
                  step={1}
                  onChange={(v) => stiffness.set(v)}
                />
              </View>

              <SectionDivider />

              <View class="gap-1">
                <SwitchRow
                  label="Geodesic Mesh"
                  checked={showMesh()}
                  onChange={(c) => showMesh.set(c)}
                />
                <SwitchRow
                  label="Reduced Motion"
                  checked={reducedMotion()}
                  onChange={(c) => reducedMotion.set(c)}
                />
              </View>

              <SectionDivider />

              <View class="gap-2.5">
                <View class="flex-row items-center justify-between">
                  <Text class="text-xs font-semibold text-[#173027]">Webcam Hand Tracking</Text>
                  <LabButton
                    label={cameraOn() ? "Stop Camera" : "Enable Camera"}
                    variant={cameraOn() ? "danger" : "primary"}
                    onPress={() => void toggleCamera()}
                  />
                </View>

                <View class="flex-row gap-2">
                  <LabButton
                    label="Pinch"
                    active={handMode() === "pinch"}
                    full
                    onPress={() => void selectHandMode("pinch")}
                  />
                  <LabButton
                    label="Freehand"
                    active={handMode() === "freehand"}
                    full
                    onPress={() => void selectHandMode("freehand")}
                  />
                </View>

                <Text class="text-xs text-[#546b62]">{cameraStatus()}</Text>

                <View class="flex-row flex-wrap gap-1.5 pt-1">
                  <LabButton label="Simulate Pinch" variant="ghost" onPress={() => void simulatePinch()} />
                  <LabButton
                    label="Simulate Freehand"
                    variant="ghost"
                    onPress={() => void simulateFreehand()}
                  />
                  <LabButton label="Release" variant="ghost" onPress={releaseHold} />
                </View>
              </View>
            </View>
          </View>
        ) : null}

        {/* Anime Character Live2D FEM Showcase */}
        {showAnime() ? (
          <View class="flex-row flex-wrap gap-5 items-start">
            {/* Character Portrait Stage */}
            <View class="flex-1 min-w-[540px] gap-3">
              <View class="h-[580px] w-full rounded-2xl border border-[#d6e4dc] bg-[#eef7f3] overflow-hidden">
                <AnimeView
                  ref={(el) => {
                    animeRef = el;
                  }}
                  volumeMl={volume()}
                  condition={condition()}
                  adult
                  motion={animeMotion()}
                  playing={animePlaying()}
                  softness={softness()}
                  damping={damping()}
                  showMesh={animeShowMesh()}
                  onTrial={(ev) => {
                    trials.set(ev.trials);
                    animeStatus.set(`Impulse on ${ev.side} (trial ${String(ev.trials).padStart(3, "0")})`);
                  }}
                  onTelemetry={(ev) => {
                    const dy = ev.telemetry.n3DispMm[1] ?? 0;
                    animeTelemetry.set(
                      `N3 Δy: ${dy >= 0 ? "+" : ""}${dy.toFixed(1)} mm · Range: ${ev.telemetry.n3VerticalRangeMm.toFixed(1)} mm · Peak: ${ev.telemetry.maxDispMm.toFixed(1)} mm`,
                    );
                  }}
                  onError={(ev) => animeStatus.set(`Anime physics error: ${ev.message}`)}
                />
              </View>
              <View class="flex-row flex-wrap items-center justify-between gap-2 px-1">
                <Text class="text-xs text-[#4b6259]">{animeStatus()}</Text>
                <Text class="text-xs font-mono text-[#005842]">{animeTelemetry()}</Text>
              </View>
            </View>

            {/* Right Anime Physics Controls */}
            <View class="w-[330px] rounded-2xl border border-[#d6e4dc] bg-white p-5 gap-4">
              <View class="gap-2.5">
                <LabButton
                  label="Bounce Character"
                  variant="primary"
                  full
                  onPress={() => void animeRef?.impulse("both")}
                />
                <View class="flex-row gap-2">
                  <LabButton label="Left" full onPress={() => void animeRef?.impulse("right")} />
                  <LabButton label="Right" full onPress={() => void animeRef?.impulse("left")} />
                  <LabButton
                    label="Reset"
                    onPress={() => {
                      animeRef?.reset();
                      trials.set(0);
                      animeStatus.set("Reset anime soft-body state.");
                    }}
                  />
                </View>
              </View>

              <SectionDivider />

              <View class="gap-2">
                <View class="flex-row items-center justify-between">
                  <Text class="text-xs font-semibold text-[#173027]">Character Motion</Text>
                  <LabButton
                    label={animePlaying() ? "Pause" : "Play"}
                    active={animePlaying()}
                    onPress={() => animePlaying.set(!animePlaying())}
                  />
                </View>
                <View class="flex-row flex-wrap gap-1.5">
                  {ANIME_MOTIONS.map((m) => (
                    <LabButton
                      label={m.label}
                      active={animeMotion() === m.id}
                      onPress={() => animeMotion.set(m.id)}
                    />
                  ))}
                </View>
              </View>

              <SectionDivider />

              <View class="gap-2">
                <Text class="text-xs font-semibold text-[#173027]">Support Condition (NatuPy FEM)</Text>
                <View class="flex-row gap-1.5">
                  {NATUPY_CONDITIONS.map((c) => (
                    <LabButton
                      label={c.label}
                      active={condition() === c.id}
                      full
                      onPress={() => condition.set(c.id)}
                    />
                  ))}
                </View>
              </View>

              <SectionDivider />

              <View class="gap-2">
                <View class="flex-row items-center justify-between">
                  <Text class="text-xs font-semibold text-[#173027]">Volume (per side)</Text>
                  <Text class="text-xs font-mono font-semibold text-[#005842]">{`${volume()} mL`}</Text>
                </View>
                <View class="flex-row flex-wrap gap-1.5">
                  {ALL_VOLUMES.map((v) => (
                    <LabButton
                      label={`${v}`}
                      active={volume() === v}
                      onPress={() => volume.set(v)}
                    />
                  ))}
                </View>
              </View>

              <SectionDivider />

              <View class="gap-3">
                <SliderControl
                  label="Softness"
                  valueText={`${softness().toFixed(2)}x`}
                  value={softness()}
                  min={1.0}
                  max={2.0}
                  step={0.05}
                  onChange={(v) => softness.set(Math.round(v * 20) / 20)}
                />
                <SliderControl
                  label="Damping"
                  valueText={`${damping().toFixed(2)}x`}
                  value={damping()}
                  min={0.25}
                  max={1.0}
                  step={0.05}
                  onChange={(v) => damping.set(Math.round(v * 20) / 20)}
                />
              </View>

              <SectionDivider />

              <SwitchRow
                label="Show Live2D FEM Cage"
                checked={animeShowMesh()}
                onChange={(c) => animeShowMesh.set(c)}
              />
            </View>
          </View>
        ) : null}

        {/* 3D NatuPy FEM Workbench */}
        {show3D() ? (
          <View class="flex-row flex-wrap gap-5 items-start">
            {/* 3D Viewport Column */}
            <View class="flex-1 min-w-[540px] gap-3">
              <View class="h-[520px] w-full rounded-2xl border border-[#1f323d] overflow-hidden bg-[#0b131a]">
                <NatuPyView
                  ref={(el) => {
                    natupyRef = el;
                  }}
                  volumeMl={volume()}
                  condition={condition()}
                  adult
                  motion={motion()}
                  playing={natupyPlaying()}
                  softness={softness()}
                  damping={damping()}
                  dualSide={dualSide()}
                  subdivision={subdivision()}
                  wireframe={wireframe()}
                  yaw={camYaw()}
                  pitch={camPitch()}
                  onError={(ev) => natupySummary.set(`NatuPy error: ${ev.message}`)}
                />
              </View>

              <View class="flex-row flex-wrap items-center justify-between gap-2 px-1">
                <View class="flex-row flex-wrap gap-2">
                  <LabButton
                    label={natupyPlaying() ? "Pause 3D" : "Play 3D"}
                    active={natupyPlaying()}
                    onPress={() => natupyPlaying.set(!natupyPlaying())}
                  />
                  <LabButton label="Impulse 3D" onPress={() => natupyRef?.triggerImpulse()} />
                  <LabButton
                    label="3/4 View"
                    onPress={() => {
                      camYaw.set(0.42);
                      camPitch.set(-0.14);
                      void natupyRef?.setCamera(0.42, -0.14);
                    }}
                  />
                  <LabButton
                    label="Front"
                    onPress={() => {
                      camYaw.set(0.0);
                      camPitch.set(0.0);
                      void natupyRef?.setCamera(0.0, 0.0);
                    }}
                  />
                  <LabButton
                    label="Side"
                    onPress={() => {
                      camYaw.set(1.25);
                      camPitch.set(-0.08);
                      void natupyRef?.setCamera(1.25, -0.08);
                    }}
                  />
                </View>
                <View class="flex-row items-center gap-4">
                  <SwitchRow
                    label="Wireframe"
                    checked={wireframe()}
                    onChange={(c) => wireframe.set(c)}
                  />
                  <SwitchRow
                    label="Dual L+R"
                    checked={dualSide()}
                    onChange={(c) => dualSide.set(c)}
                  />
                </View>
              </View>
            </View>

            {/* Right NatuPy Control Column */}
            <View class="w-[330px] rounded-2xl border border-[#d6e4dc] bg-white p-5 gap-4">
              <View class="gap-2">
                <Text class="text-xs font-semibold text-[#173027]">Thorax Motion</Text>
                <View class="flex-row gap-1.5">
                  {NATUPY_MOTIONS.map((m) => (
                    <LabButton
                      label={m.label}
                      active={motion() === m.id}
                      full
                      onPress={() => motion.set(m.id)}
                    />
                  ))}
                </View>
              </View>

              <SectionDivider />

              <View class="gap-2">
                <View class="flex-row items-center justify-between">
                  <Text class="text-xs font-semibold text-[#173027]">Volume (per side)</Text>
                  <Text class="text-xs font-mono font-semibold text-[#005842]">{`${volume()} mL`}</Text>
                </View>
                <View class="flex-row flex-wrap gap-1.5">
                  {ALL_VOLUMES.map((v) => (
                    <LabButton
                      label={`${v}`}
                      active={volume() === v}
                      onPress={() => volume.set(v)}
                    />
                  ))}
                </View>
              </View>

              <SectionDivider />

              <View class="gap-2">
                <Text class="text-xs font-semibold text-[#173027]">Support Condition</Text>
                <View class="flex-row gap-1.5">
                  {NATUPY_CONDITIONS.map((c) => (
                    <LabButton
                      label={c.label}
                      active={condition() === c.id}
                      full
                      onPress={() => condition.set(c.id)}
                    />
                  ))}
                </View>
              </View>

              <SectionDivider />

              <View class="gap-2">
                <View class="flex-row items-center justify-between">
                  <Text class="text-xs font-semibold text-[#173027]">Mesh Density</Text>
                  <Text class="text-xs font-mono font-semibold text-[#005842]">
                    {`${(NATUPY_MESH_LEVELS[subdivision()]?.trisPerSide ?? 416) * (dualSide() ? 2 : 1)} tris`}
                  </Text>
                </View>
                <View class="flex-row gap-1.5">
                  {NATUPY_MESH_LEVELS.map((m) => (
                    <LabButton
                      label={m.label}
                      active={subdivision() === m.level}
                      full
                      onPress={() => subdivision.set(m.level)}
                    />
                  ))}
                </View>
              </View>

              <SectionDivider />

              <View class="gap-3">
                <SliderControl
                  label="Softness"
                  valueText={`${softness().toFixed(2)}x`}
                  value={softness()}
                  min={1.0}
                  max={2.0}
                  step={0.05}
                  onChange={(v) => softness.set(Math.round(v * 20) / 20)}
                />
                <SliderControl
                  label="Damping"
                  valueText={`${damping().toFixed(2)}x`}
                  value={damping()}
                  min={0.25}
                  max={1.0}
                  step={0.05}
                  onChange={(v) => damping.set(Math.round(v * 20) / 20)}
                />
              </View>

              <SectionDivider />

              <View class="gap-2">
                <LabButton
                  label="Run 60fps Gait Cycle"
                  variant="primary"
                  full
                  onPress={runNatuPyCycle}
                />
                <Text class="text-xs font-medium text-[#173027]">{natupySummary()}</Text>
                <Text class="text-xs font-mono text-[#546b62]">{natupyMetrics()}</Text>
              </View>
            </View>
          </View>
        ) : null}

        {/* Upstream Attribution Footer */}
        <View class="flex-row flex-wrap items-center justify-between gap-3 pt-3 border-t border-[#dde7e1]">
          <View class="flex-row flex-wrap items-center gap-x-2 gap-y-1">
            <Text class="text-xs text-[#546b62]">Based on upstream open-source projects (MIT):</Text>
            <Link
              href="https://openoppai.com/"
              title="OpenOPPAI Physics Lab"
              class="rounded hover:bg-[#e6f4ef] px-1 py-0.5"
            >
              <Text class="text-xs font-medium text-[#005842] underline">OpenOPPAI</Text>
            </Link>
            <Text class="text-xs text-[#546b62]">by</Text>
            <Link
              href="https://www.nyxyujin.com/"
              title="NyxYujin"
              class="rounded hover:bg-[#e6f4ef] px-1 py-0.5"
            >
              <Text class="text-xs font-medium text-[#005842] underline">NyxYujin</Text>
            </Link>
            <Text class="text-xs text-[#7b9188]">·</Text>
            <Link
              href="https://github.com/mino-minomushi/NatuPy"
              title="NatuPy on GitHub"
              class="rounded hover:bg-[#e6f4ef] px-1 py-0.5"
            >
              <Text class="text-xs font-medium text-[#005842] underline">NatuPy</Text>
            </Link>
            <Text class="text-xs text-[#546b62]">by るー (@ru__ru__ru__ru)</Text>
          </View>
          <Link
            href="https://github.com/honsunrise/openoppai"
            title="Rust / Native Shell port source repository"
            class="rounded hover:bg-[#e6f4ef] px-1 py-0.5"
          >
            <Text class="text-xs font-mono text-[#005842] underline">github.com/honsunrise/openoppai</Text>
          </Link>
        </View>
      </View>
    </Scroll>
  );
}

mount(() => (
  <Window
    id="main"
    title="OpenOPPAI Physics Lab (nsh-openoppai)"
    defaultSize={{ width: 1240, height: 820 }}
  >
    {App}
  </Window>
));
