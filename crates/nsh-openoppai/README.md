# nsh-openoppai

Native Shell (`nsh 0.12.0`) module backed by [`openoppai`](https://github.com/honsunrise/openoppai), providing JS/TSX bindings, hardware-accelerated `Painter` renderers, and declarative `<OpenOppai />` / `<AnimeView />` / `<NatuPyView />` components ported from [OpenOPPAI](https://openoppai.com/) and [NatuPy](https://github.com/mino-minomushi/NatuPy).

Live interactive Web demo: **[https://honsunrise.github.io/openoppai/](https://honsunrise.github.io/openoppai/)**

## Features

- **Pure-Rust core via [`openoppai`](https://crates.io/crates/openoppai)**: Re-exports the standalone `openoppai` crate with zero `nsh-core` coupling in the core engine.
- **`<OpenOppai />` 2D Physics Component & `OpenOppaiLab` Class**: Hardware-accelerated Native Shell `Painter` canvas with 160x80 indexed-PNG caustics, geodesic wireframe overlay, pointer tap/hold-and-drag handling, and imperative ref API (`bounce`, `impulse`, `beginHold`, `moveHold`, `releaseHold`, `pressContacts`, `setTrackedHands`, `reset`, `geometry`, `snapshot`).
- **Gesture State Machines (`PinchGesture`, `FreehandGesture`)**: Native Shell class wrappers over `openoppai`'s 21-landmark hand gesture recognizers.
- **`<AnimeView />` Interactive 2D Anime Character Showcase (`natupy` feature)**: Live2D-style `32×40` control-cage bilinear deformer over a cel-shaded portrait driven in real time by left/right `NatuPy` FEM solvers, breathing/gait/bounce/dance cycles, direct tap/drag soft-body impulses, and an optional Live2D FEM cage overlay.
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

## Credits & Upstream Projects

`nsh-openoppai` builds on `openoppai`, porting algorithms and model parameters from the following upstream open-source projects:

- **OpenOPPAI Physics Lab** — [openoppai.com](https://openoppai.com/) by [NyxYujin](https://www.nyxyujin.com/) ([`@NyxYujin`](https://x.com/NyxYujin)), MIT License. Source of the 2D dual-dome soft-body physics simulation, visual design, and 21-landmark pinch/freehand gesture recognizers.
- **NatuPy** — [github.com/mino-minomushi/NatuPy](https://github.com/mino-minomushi/NatuPy) by るー (`@ru__ru__ru__ru`), MIT License. Source of the 3D reduced-order FEM breast surface motion model and all 36 volume × garment-condition coefficient sets.

Full upstream license texts are preserved in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream MIT notices for OpenOPPAI and NatuPy.
