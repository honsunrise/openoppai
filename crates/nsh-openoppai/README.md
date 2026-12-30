# nsh-openoppai

Native Shell (`nsh 0.11.1`) module backed by [`openoppai`](https://github.com/honsunrise/openoppai), providing JS/TSX bindings, hardware-accelerated `Painter` renderers, and declarative `<OpenOppai />` / `<NatuPyView />` components.

Live interactive Web demo: **[https://honsunrise.github.io/openoppai/](https://honsunrise.github.io/openoppai/)**

## Features

- **Pure-Rust core via [`openoppai`](https://crates.io/crates/openoppai)**: Re-exports the standalone `openoppai` crate with zero `nsh-core` coupling in the core engine.
- **`<OpenOppai />` 2D Physics Component & `OpenOppaiLab` Class**: Hardware-accelerated Native Shell `Painter` canvas with 160x80 indexed-PNG caustics, geodesic wireframe overlay, pointer tap/hold-and-drag handling, and imperative ref API (`bounce`, `impulse`, `beginHold`, `moveHold`, `releaseHold`, `pressContacts`, `setTrackedHands`, `reset`, `geometry`, `snapshot`).
- **Gesture State Machines (`PinchGesture`, `FreehandGesture`)**: Native Shell class wrappers over `openoppai`'s 21-landmark hand gesture recognizers.
- **`<NatuPyView />` 3D FEM Visualizer & `NatuPyModel` Class (`natupy` feature, enabled by default)**: Real-time 60 FPS interpolating Loop-subdivided 3D surface visualizer (levels `0..=3`, up to 3,328 dual-side triangles), Blinn-Phong displacement heat-map shading, wireframe toggle, `N3` tip trail, and orbit camera. Requires `adult = true`.

## Usage

```tsx
import { NatuPyModel, NatuPyView, OpenOppai, type OpenOppaiRef } from "nsh-openoppai";

export function Demo() {
  let labRef: OpenOppaiRef | undefined;

  const model = new NatuPyModel(400, "bra", true, "L", 1.0, 1.0);
  const rest = model.rest();

  return (
    <OpenOppai
      ref={(el) => {
        labRef = el;
      }}
      size={100}
      stiffness={20}
      showMesh
      onTrial={(ev) => console.log("trial:", ev.trials, ev.side, rest.length)}
    />
  );
}
```

## Example

An interactive TSX example application lives under [`examples/openoppai-lab`](examples/openoppai-lab/App.tsx):

```sh
cd examples/openoppai-lab
devenv shell -- nsh package --target web --out ./dist
```

2D physics, 3D NatuPy visualization, and simulated hand gestures work out of the box. For live webcam hand tracking on Web, place the local MediaPipe Tasks Vision `0.10.35` bundle (`vision_bundle.mjs`, `hand_landmarker.task`, and `wasm/vision_wasm_*`) in a `hands/` directory alongside the packaged `index.html` and serve over `http://127.0.0.1` or HTTPS.

## Development

This repository uses [devenv](https://devenv.sh/) (native 2.x workflow) with pinned Rust (`1.99.1`, MSRV `1.97`), nightly `rustfmt`, `taplo`, and `nsh 0.11.1`.

```sh
devenv shell -- taplo format
devenv shell -- cargo fmt --all
devenv shell rust-check
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream MIT notices for OpenOPPAI and NatuPy.
