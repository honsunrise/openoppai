# openoppai

Pure-Rust implementation of the [OpenOPPAI](https://openoppai.com/) 2D dual-dome spring-damper soft-body physics lab, coordinate-based 21-landmark hand gesture recognizers, `tiny-skia` software RGBA renderer, and the [NatuPy](https://github.com/mino-minomushi/NatuPy) 3D reduced-order FEM breast surface displacement engine (including exact-interpolating Loop subdivision).

Live interactive WebAssembly demo (built with `nsh-openoppai`): **[https://honsunrise.github.io/openoppai/](https://honsunrise.github.io/openoppai/)**

## Workspace Crates

- **`openoppai`** (root): Pure-Rust core engine with zero Native Shell dependencies.
- **`nsh-openoppai`** ([`crates/nsh-openoppai`](crates/nsh-openoppai/README.md)): Native Shell (`nsh 0.12.0`) bindings, hardware-accelerated `Painter` renderers, `<OpenOppai />` / `<AnimeView />` / `<NatuPyView />` components, and interactive TSX lab example.

## Features (`openoppai`)

- **`physics`**: 2D dual-dome volume-preserving soft-body spring-damper simulator (`OpenOppaiPhysics`), single-point hold/drag, multi-finger indentation field (`FIELD_SAMPLES = 81`), and geodesic hemisphere wireframe generator (`HemisphereMesh`).
- **`gesture`**: Hardware-agnostic 21-landmark pinch (`PinchRecognizer`) and multi-hand fingertip press (`FreehandRecognizer`) recognizers.
- **`render`** *(enabled by default)*: Pure-Rust `tiny-skia` software RGBA8 renderer (`render_lab_rgba`).
- **`natupy`** *(enabled by default)*: All 36 adult-only `volume × condition` reduced-order FEM breast surface motion models (`SwayModel`, `drive_from_poses`, `arm_swing`), allocation-free `step_coords`, and exact-interpolating Loop surface subdivision (`natupy::subdiv`).

## Quick Start

```rust
use openoppai::{LabConfig, OpenOppaiPhysics, Side};

let mut sim = OpenOppaiPhysics::new(LabConfig::default())?;
sim.bounce(Side::Left);
for _ in 0..30 {
    sim.step(1.0 / 60.0)?;
}
let snap = sim.snapshot();
println!("left y={:.4}, trials={}", snap.left.y, snap.trials);
```

With the default `natupy` feature enabled:

```rust
use openoppai::{AT_REST, BreastSide, Condition, SwayModel};

let mut model = SwayModel::new(400.0, Condition::Bra, true, BreastSide::L, 1.0, 1.0)?;
let (disp, pos) = model.step_coords(1.0 / 60.0, AT_REST, 0.0)?;
println!("N3 position (m): {:?}", pos[14]);
```

## Development

```sh
devenv shell -- taplo format
devenv shell -- cargo fmt --all
devenv shell rust-check
```

## Credits & Upstream Projects

This project is a Rust / Native Shell port of algorithms and model parameters from the following upstream open-source projects:

- **OpenOPPAI Physics Lab** — [openoppai.com](https://openoppai.com/) by [NyxYujin](https://www.nyxyujin.com/) ([`@NyxYujin`](https://x.com/NyxYujin)), MIT License. Source of the 2D dual-dome spring-damper physics solver, visual diagram design, and 21-landmark pinch/freehand gesture recognizers.
- **NatuPy** — [github.com/mino-minomushi/NatuPy](https://github.com/mino-minomushi/NatuPy) by るー (`@ru__ru__ru__ru`), MIT License. Source of the 3D reduced-order FEM breast surface displacement model and all 36 volume × garment-condition coefficient sets.

Full upstream license texts are preserved in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream MIT notices for OpenOPPAI and NatuPy.
