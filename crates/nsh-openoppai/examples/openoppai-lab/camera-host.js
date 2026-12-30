// Web host bridge for OpenOPPAI camera hand tracking (MediaPipe Tasks Vision 0.10.35).
// Runs entirely in the browser: video frames stay on-device, no audio, no upload.

export function createHost(player) {
  let active = false;
  let starting = false;
  let mode = "pinch";
  let stream = null;
  let video = null;
  let previewBox = null;
  let landmarker = null;
  let landmarkerInit = null;
  let landmarkerQueue = Promise.resolve();
  let landmarkerHands = 1;
  let loopTimer = null;
  let lastVideoTime = -1;
  let lastDetectMs = 0;
  let sessionId = 0;
  let useImageData = !hasWebGL2();
  let frameCanvas = null;
  let frameCtx = null;

  function hasWebGL2() {
    try {
      const c = document.createElement("canvas");
      return Boolean(c.getContext("webgl2"));
    } catch {
      return false;
    }
  }

  function captureImageData(vid) {
    const srcW = vid.videoWidth || 640;
    const srcH = vid.videoHeight || 480;
    const scale = Math.min(1, 480 / Math.max(srcW, srcH));
    const w = Math.max(1, Math.round(srcW * scale));
    const h = Math.max(1, Math.round(srcH * scale));
    if (!frameCanvas) {
      frameCanvas = document.createElement("canvas");
      frameCtx = frameCanvas.getContext("2d", { willReadFrequently: true });
    }
    if (frameCanvas.width !== w || frameCanvas.height !== h) {
      frameCanvas.width = w;
      frameCanvas.height = h;
    }
    frameCtx.drawImage(vid, 0, 0, w, h);
    return frameCtx.getImageData(0, 0, w, h);
  }

  function emitStatus(state, message) {
    try {
      player.hostEvent("camera.status", { state, message });
    } catch {
      // Ignore if player is shutting down.
    }
  }

  function removePreview() {
    if (previewBox) {
      previewBox.remove();
      previewBox = null;
    }
  }

  function attachPreview(vid) {
    removePreview();
    const box = document.createElement("div");
    box.id = "openoppai-camera-pip";
    Object.assign(box.style, {
      position: "fixed",
      right: "16px",
      bottom: "16px",
      width: "192px",
      height: "144px",
      borderRadius: "12px",
      overflow: "hidden",
      border: "2px solid rgba(0, 122, 94, 0.75)",
      boxShadow: "0 10px 28px rgba(0, 0, 0, 0.28)",
      background: "#0b131a",
      zIndex: "2500",
      pointerEvents: "none",
    });
    Object.assign(vid.style, {
      width: "100%",
      height: "100%",
      objectFit: "cover",
      transform: "scaleX(-1)",
      display: "block",
    });
    box.appendChild(vid);
    document.body.appendChild(box);
    previewBox = box;
  }

  function ensureLandmarker(expectedSession) {
    const task = landmarkerQueue.then(async () => {
      if (expectedSession !== sessionId) return null;
      if (!landmarker) {
        if (!landmarkerInit) {
          landmarkerInit = (async () => {
            const root = new URL("./hands/", window.location.href).href;
            const mod = await import(root + "vision_bundle.mjs");
            const files = await mod.FilesetResolver.forVisionTasks(root + "wasm");
            const instance = await mod.HandLandmarker.createFromOptions(files, {
              baseOptions: {
                modelAssetPath: root + "hand_landmarker.task",
                delegate: "CPU",
              },
              runningMode: "VIDEO",
              numHands: 2,
            });
            landmarker = instance;
            landmarkerHands = 2;
            return instance;
          })().catch((err) => {
            landmarkerInit = null;
            throw err;
          });
        }
        await landmarkerInit;
      }
      if (expectedSession !== sessionId) return null;
      const targetHands = mode === "freehand" ? 2 : 1;
      if (landmarkerHands !== targetHands) {
        await landmarker.setOptions({ numHands: targetHands });
        landmarkerHands = targetHands;
      }
      return expectedSession === sessionId ? landmarker : null;
    });
    landmarkerQueue = task.catch(() => {});
    return task;
  }

  function stopCamera(state = "off", message = "Camera off") {
    sessionId += 1;
    active = false;
    starting = false;
    if (loopTimer !== null) {
      clearTimeout(loopTimer);
      loopTimer = null;
    }
    if (stream) {
      for (const track of stream.getTracks()) track.stop();
      stream = null;
    }
    if (video) {
      video.srcObject = null;
      video = null;
    }
    removePreview();
    lastVideoTime = -1;
    emitStatus(state, message);
    return { ok: true, state };
  }

  async function detectLoop() {
    if (!active || !video || !landmarker) return;
    const started = performance.now();
    try {
      if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        const nextTimestamp = () => {
          const ts = Math.max(performance.now(), lastDetectMs + 1);
          lastDetectMs = ts;
          return ts;
        };
        let nowMs = nextTimestamp();
        let result;
        if (useImageData) {
          result = landmarker.detectForVideo(captureImageData(video), nowMs);
        } else {
          try {
            result = landmarker.detectForVideo(video, nowMs);
          } catch {
            useImageData = true;
            nowMs = nextTimestamp();
            result = landmarker.detectForVideo(captureImageData(video), nowMs);
          }
        }
        const hands = (result?.landmarks ?? []).map((hand) =>
          hand.map((p) => ({ x: p.x, y: p.y })),
        );
        const aspect =
          video.videoWidth > 0 && video.videoHeight > 0
            ? video.videoWidth / video.videoHeight
            : 4 / 3;
        player.hostEvent("camera.hands", {
          hands,
          aspect,
          timeMs: nowMs,
          mode,
        });
      }
    } catch (err) {
      stopCamera("failed", `Hand tracking error: ${err?.message ?? err}`);
      return;
    }
    const elapsed = performance.now() - started;
    loopTimer = setTimeout(detectLoop, Math.max(8, 36 - elapsed));
  }

  async function startCamera(requestedMode) {
    if (requestedMode === "freehand" || requestedMode === "pinch") {
      mode = requestedMode;
    }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      const hint = window.isSecureContext
        ? "Camera API unavailable in this browser."
        : "Camera requires HTTPS or http://127.0.0.1:8792/ (secure context).";
      stopCamera("unavailable", hint);
      return { ok: false, error: hint };
    }

    stopCamera("loading", "Loading hand tracking model (~19 MB local)…");
    starting = true;
    const mySession = sessionId;
    try {
      await ensureLandmarker(mySession);
    } catch (err) {
      if (mySession !== sessionId) return { ok: false, cancelled: true };
      const msg = `Failed to load MediaPipe hand model: ${err?.message ?? err}`;
      stopCamera("failed", msg);
      return { ok: false, error: msg };
    }
    if (mySession !== sessionId) return { ok: false, cancelled: true };

    emitStatus("permission", "Waiting for camera permission…");
    let acquiredStream;
    try {
      acquiredStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: "user",
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
      });
    } catch (err) {
      if (mySession !== sessionId) return { ok: false, cancelled: true };
      const denied = err?.name === "NotAllowedError" || err?.name === "PermissionDeniedError";
      const msg = denied
        ? "Camera permission denied. Allow camera access in browser settings."
        : `Camera unavailable: ${err?.message ?? err}`;
      stopCamera(denied ? "denied" : "unavailable", msg);
      return { ok: false, error: msg };
    }
    if (mySession !== sessionId) {
      for (const track of acquiredStream.getTracks()) track.stop();
      return { ok: false, cancelled: true };
    }
    stream = acquiredStream;

    video = document.createElement("video");
    video.playsInline = true;
    video.muted = true;
    video.autoplay = true;
    video.srcObject = stream;
    const track = stream.getVideoTracks()[0];
    if (track) {
      track.onended = () => {
        if (active && mySession === sessionId) stopCamera("unavailable", "Camera disconnected.");
      };
    }

    try {
      await video.play();
    } catch (err) {
      if (mySession !== sessionId) return { ok: false, cancelled: true };
      const msg = `Unable to play camera stream: ${err?.message ?? err}`;
      stopCamera("unavailable", msg);
      return { ok: false, error: msg };
    }
    if (mySession !== sessionId) return { ok: false, cancelled: true };
    if (document.hidden) {
      stopCamera("off", "Camera paused (tab hidden)");
      return { ok: false, cancelled: true };
    }

    // Re-sync numHands if the user switched Pinch <-> Freehand while startup was awaiting.
    try {
      await ensureLandmarker(mySession);
    } catch (err) {
      if (mySession !== sessionId) return { ok: false, cancelled: true };
      const msg = `Failed to update hand landmarker mode: ${err?.message ?? err}`;
      stopCamera("failed", msg);
      return { ok: false, error: msg };
    }
    if (mySession !== sessionId || document.hidden) {
      if (document.hidden && mySession === sessionId) {
        stopCamera("off", "Camera paused (tab hidden)");
      }
      return { ok: false, cancelled: true };
    }

    starting = false;
    attachPreview(video);
    active = true;
    emitStatus(
      "ready",
      mode === "freehand"
        ? "Camera on · Show one or both hands to press domes"
        : "Camera on · Show one open hand, pinch thumb & index",
    );
    detectLoop();
    return { ok: true, mode };
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden && (active || starting)) {
      stopCamera("off", "Camera paused (tab hidden)");
    }
  });
  window.addEventListener("pagehide", () => {
    if (active || starting) stopCamera("off", "Camera off");
  });

  return {
    async call(name, args) {
      switch (name) {
        case "camera.start":
          return await startCamera(args?.mode);
        case "camera.stop":
          return stopCamera("off", "Camera off");
        case "camera.setMode": {
          const nextMode = args?.mode === "freehand" ? "freehand" : "pinch";
          mode = nextMode;
          const mySession = sessionId;
          if (active && landmarker) {
            await ensureLandmarker(mySession);
            if (!active || mySession !== sessionId) return { ok: true, mode };
            emitStatus(
              "ready",
              mode === "freehand"
                ? "Camera on · Show one or both hands to press domes"
                : "Camera on · Show one open hand, pinch thumb & index",
            );
          }
          return { ok: true, mode };
        }
        case "camera.status":
          return { active, mode };
        default:
          throw new Error(`Unknown host method: ${name}`);
      }
    },
    post(name, args) {
      if (name === "camera.stop") stopCamera("off", "Camera off");
      if (name === "camera.setMode" && (args?.mode === "pinch" || args?.mode === "freehand")) {
        mode = args.mode;
      }
    },
  };
}
