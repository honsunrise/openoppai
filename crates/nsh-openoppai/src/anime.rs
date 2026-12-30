//! Live2D-style interactive 2D anime character physics component `<AnimeView />`.
//!
//! Deforms an embedded cel-shaded portrait (`384x512`) in real time through a `32x40`
//! control-cage bilinear warp driven by both `openoppai::natupy::SwayModel` (left and right
//! reduced-order FEM solvers) and direct interactive pointer tap/hold-and-drag impulses.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::rc::Rc;
use std::sync::OnceLock;

use nsh_core::canvas::{LineCap, LineJoin};
use nsh_core::color::{Hsla, Rgba};
use nsh_core::element::{
    Accessible, Bounds, Event, ImageSrc, Interactive, IntoElement, JsError, MouseEvent, Painter,
    ParentElement, Points, PressEvent, Prop, Props, Scope, Signal, Styled, TouchEvent, canvas, component,
    effect, image, methods, next_frame, signal, spawn, view,
};
use nsh_core::{ResizeMode, TouchPhase};
use openoppai::OpenOppaiError;
use openoppai::natupy::{AT_REST, BreastSide, Condition, SwayModel, arm_swing, drive_from_poses};

use crate::bridge::to_js_error;
use crate::natupy::NatuPyTelemetry;

const PORTRAIT_PNG: &[u8] = include_bytes!("assets/anime_character.png");
const IMG_W: usize = 384;
const IMG_H: usize = 512;
const GRID_X: usize = 32;
const GRID_Y: usize = 40;
const GRID_COLS: usize = GRID_X + 1;
const GRID_ROWS: usize = GRID_Y + 1;
const GRID_VERTS: usize = GRID_COLS * GRID_ROWS;
const SIM_FPS: f64 = 60.0;
const SIM_DT: f64 = 1.0 / SIM_FPS;
const TRAIL_LEN: usize = 60;

// Calibrated normalized portrait coordinates (viewer space: x=0 left .. x=1 right, y=0 top .. y=1 bottom).
// Viewer-left corresponds to character's right side (`BreastSide::R`); viewer-right is `BreastSide::L`.
const ANCHOR_R_X: f64 = 0.395;
const ANCHOR_L_X: f64 = 0.605;
const ANCHOR_Y: f64 = 0.625;
const ANCHOR_RX: f64 = 0.145;
const ANCHOR_RY: f64 = 0.120;

/// Props for the [`AnimeView`] interactive 2D anime soft-body physics component.
#[derive(Clone, Debug, PartialEq, Props)]
pub struct AnimeViewProps {
    /// Single-breast volume in `mL` (must be one of `VOLUMES_ML`, default `400.0`).
    #[prop(default = 400.0)]
    pub volume_ml: Prop<f64>,
    /// Garment support condition: `"none"`, `"bra"`, `"sports"`, or `"bikini"` (default `"bra"`).
    #[prop(default = "bra".to_owned())]
    pub condition: Prop<String>,
    /// Must be `true` to run the adult-only NatuPy FEM model.
    #[prop(default = false)]
    pub adult: Prop<bool>,
    /// Thorax motion preset: `"breathing"`, `"run"`, `"bounce"`, `"dance"`, or `"idle"` (default `"breathing"`).
    #[prop(default = "breathing".to_owned())]
    pub motion: Prop<String>,
    /// Whether the 60 FPS simulation advances automatically (default `true`).
    #[prop(default = true)]
    pub playing: Prop<bool>,
    /// Softness tuning multiplier `1.0..=2.0` (default `1.0`).
    #[prop(default = 1.0)]
    pub softness: Prop<f64>,
    /// Damping tuning multiplier `0.25..=1.0` (default `1.0`).
    #[prop(default = 1.0)]
    pub damping: Prop<f64>,
    /// Overlay the live deformed Live2D physics cage and FEM displacement vectors (default `false`).
    #[prop(default = false)]
    pub show_mesh: Prop<bool>,
    /// Enable direct pointer tap-to-impulse and hold-and-drag soft-body indentation (default `true`).
    #[prop(default = true)]
    pub interactive: Prop<bool>,
}

/// Events emitted by [`AnimeView`].
#[derive(Clone, Debug, PartialEq, Event)]
pub enum AnimeViewEvent {
    /// Emitted whenever a user tap, drag, or imperative impulse excites the character physics.
    Trial {
        /// Cumulative interaction count.
        trials: u64,
        /// Target side (`"left"`, `"right"`, or `"both"`).
        side: String,
    },
    /// Periodic FEM telemetry snapshot.
    Telemetry {
        /// Latest telemetry summary.
        telemetry: NatuPyTelemetry,
    },
    /// Configuration or model instantiation error.
    Error {
        /// Human-readable diagnostic message.
        message: String,
    },
}

struct PortraitAsset {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

fn portrait_asset() -> &'static PortraitAsset {
    static ASSET: OnceLock<PortraitAsset> = OnceLock::new();
    ASSET.get_or_init(|| {
        let decoder = png::Decoder::new(std::io::Cursor::new(PORTRAIT_PNG));
        let mut reader = decoder.read_info().expect("embedded anime portrait PNG header");
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader
            .next_frame(&mut buf)
            .expect("embedded anime portrait PNG frame");
        let raw = &buf[..info.buffer_size()];
        let width = info.width as usize;
        let height = info.height as usize;
        let rgb = match info.color_type {
            png::ColorType::Rgb => raw.to_vec(),
            png::ColorType::Rgba => {
                let mut out = Vec::with_capacity(width * height * 3);
                for px in raw.as_chunks::<4>().0 {
                    out.extend_from_slice(&px[..3]);
                }
                out
            },
            other => panic!("unexpected anime portrait PNG color type: {other:?}"),
        };
        PortraitAsset { width, height, rgb }
    })
}

struct RigWeights {
    base_u: [f32; GRID_VERTS],
    base_v: [f32; GRID_VERTS],
    w_r: [f32; GRID_VERTS],
    w_l: [f32; GRID_VERTS],
    w_torso: [f32; GRID_VERTS],
    w_head: [f32; GRID_VERTS],
    w_hair: [f32; GRID_VERTS],
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn wendland_ellipse(u: f64, v: f64, cx: f64, cy: f64, rx: f64, ry: f64) -> f64 {
    let dx = (u - cx) / rx;
    let dy = (v - cy) / ry;
    let r2 = dx * dx + dy * dy;
    if r2 >= 1.0 {
        0.0
    } else {
        let q = 1.0 - r2;
        q * q
    }
}

fn rig_weights() -> &'static RigWeights {
    static WEIGHTS: OnceLock<RigWeights> = OnceLock::new();
    WEIGHTS.get_or_init(|| {
        let mut base_u = [0.0f32; GRID_VERTS];
        let mut base_v = [0.0f32; GRID_VERTS];
        let mut w_r = [0.0f32; GRID_VERTS];
        let mut w_l = [0.0f32; GRID_VERTS];
        let mut w_torso = [0.0f32; GRID_VERTS];
        let mut w_head = [0.0f32; GRID_VERTS];
        let mut w_hair = [0.0f32; GRID_VERTS];

        for gy in 0..GRID_ROWS {
            let v = (gy as f64) / (GRID_Y as f64);
            for gx in 0..GRID_COLS {
                let u = (gx as f64) / (GRID_X as f64);
                let idx = gy * GRID_COLS + gx;
                base_u[idx] = u as f32;
                base_v[idx] = v as f32;

                // Compact C2 soft-body weights strictly isolated from arms, collar, and face.
                let wr = wendland_ellipse(u, v, ANCHOR_R_X, ANCHOR_Y, ANCHOR_RX, ANCHOR_RY);
                let wl = wendland_ellipse(u, v, ANCHOR_L_X, ANCHOR_Y, ANCHOR_RX, ANCHOR_RY);
                // Softly attenuate across outer arm boundaries (x < 0.25 or x > 0.75) and above collar.
                let torso_mask = smoothstep(0.45, 0.52, v)
                    * (1.0 - smoothstep(0.74, 0.80, v))
                    * smoothstep(0.24, 0.30, u)
                    * (1.0 - smoothstep(0.70, 0.76, u));
                w_r[idx] = (wr * torso_mask) as f32;
                w_l[idx] = (wl * torso_mask) as f32;

                // Grounded whole-body breathing & thorax bounce (zero at bottom waist edge).
                let body_vert = 1.0 - smoothstep(0.72, 0.98, v);
                let body_horiz = smoothstep(0.06, 0.20, u) * (1.0 - smoothstep(0.80, 0.94, u));
                w_torso[idx] = (body_vert * body_horiz) as f32;

                // Gentle head/neck follow-through above collar line.
                let head_v = 1.0 - smoothstep(0.36, 0.46, v);
                let head_u = smoothstep(0.22, 0.34, u) * (1.0 - smoothstep(0.66, 0.78, u));
                w_head[idx] = (head_v * head_u) as f32;

                // Flowing lower hair tips on outer left/right flanks.
                let outer_band =
                    smoothstep(0.22, 0.31, (u - 0.5).abs()) * (1.0 - smoothstep(0.38, 0.46, (u - 0.5).abs()));
                let hair_v = smoothstep(0.46, 0.58, v) * (1.0 - smoothstep(0.78, 0.88, v));
                w_hair[idx] = (outer_band * hair_v) as f32;
            }
        }

        RigWeights {
            base_u,
            base_v,
            w_r,
            w_l,
            w_torso,
            w_head,
            w_hair,
        }
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AnimeMotion {
    Breathing,
    Run,
    Bounce,
    Dance,
    Idle,
}

impl AnimeMotion {
    fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "run" | "jog" => Self::Run,
            "bounce" | "jump" => Self::Bounce,
            "dance" | "sway" => Self::Dance,
            "idle" | "rest" | "interactive" => Self::Idle,
            _ => Self::Breathing,
        }
    }
}

struct AnimeCycle {
    preset: AnimeMotion,
    drives: Vec<[f64; 9]>,
    arms: Vec<f64>,
    thorax_xy: Vec<[f64; 2]>,
}

impl AnimeCycle {
    fn build(preset: AnimeMotion) -> Self {
        match preset {
            AnimeMotion::Idle => Self {
                preset,
                drives: vec![AT_REST],
                arms: vec![0.0],
                thorax_xy: vec![[0.0, 0.0]],
            },
            AnimeMotion::Breathing => {
                let n = 180usize; // 3.0 s calm breath loop at 60 FPS
                let mut positions = Vec::with_capacity(n);
                let mut rotations = Vec::with_capacity(n);
                let mut arms = Vec::with_capacity(n);
                let mut thorax_xy = Vec::with_capacity(n);
                for i in 0..n {
                    let phase = 2.0 * PI * (i as f64) / (n as f64);
                    let y = 0.0055 * phase.sin();
                    let x = 0.0025 * (phase * 0.5).sin();
                    positions.push([x, y, 0.003 * phase.sin()]);
                    let pitch = 0.012 * phase.sin();
                    let (cp, sp) = (pitch.cos(), pitch.sin());
                    rotations.push([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]]);
                    arms.push(0.0);
                    thorax_xy.push([x * 0.45, y * 1.4]);
                }
                let drives =
                    drive_from_poses(&positions, &rotations, SIM_FPS, true).unwrap_or_else(|_| vec![AT_REST]);
                Self {
                    preset,
                    drives,
                    arms,
                    thorax_xy,
                }
            },
            AnimeMotion::Run => {
                let n = 36usize;
                let mut positions = Vec::with_capacity(n);
                let mut rotations = Vec::with_capacity(n);
                let mut arms = Vec::with_capacity(n);
                let mut thorax_xy = Vec::with_capacity(n);
                for i in 0..n {
                    let phase = 2.0 * PI * (i as f64) / (n as f64);
                    let x = 0.012 * phase.sin();
                    let y = 0.044 * (2.0 * phase).sin();
                    positions.push([x, y, 0.016 * phase.cos()]);
                    let yaw = 0.11 * phase.sin();
                    let pitch = 0.045 * (2.0 * phase).cos();
                    let (cy, sy) = (yaw.cos(), yaw.sin());
                    let (cp, sp) = (pitch.cos(), pitch.sin());
                    rotations.push([[cy, sy * sp, sy * cp], [0.0, cp, -sp], [-sy, cy * sp, cy * cp]]);
                    arms.push(arm_swing(32.0 * phase.sin(), -32.0 * phase.sin()));
                    thorax_xy.push([x * 0.35, y * 0.38]);
                }
                let drives =
                    drive_from_poses(&positions, &rotations, SIM_FPS, true).unwrap_or_else(|_| vec![AT_REST]);
                Self {
                    preset,
                    drives,
                    arms,
                    thorax_xy,
                }
            },
            AnimeMotion::Bounce => {
                let n = 30usize;
                let mut positions = Vec::with_capacity(n);
                let mut rotations = Vec::with_capacity(n);
                let mut arms = Vec::with_capacity(n);
                let mut thorax_xy = Vec::with_capacity(n);
                for i in 0..n {
                    let phase = 2.0 * PI * (i as f64) / (n as f64);
                    let y = 0.052 * phase.sin();
                    positions.push([0.0, y, 0.008 * phase.cos()]);
                    let pitch = 0.03 * phase.cos();
                    let (cp, sp) = (pitch.cos(), pitch.sin());
                    rotations.push([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]]);
                    arms.push(0.0);
                    thorax_xy.push([0.0, y * 0.44]);
                }
                let drives =
                    drive_from_poses(&positions, &rotations, SIM_FPS, true).unwrap_or_else(|_| vec![AT_REST]);
                Self {
                    preset,
                    drives,
                    arms,
                    thorax_xy,
                }
            },
            AnimeMotion::Dance => {
                let n = 48usize;
                let mut positions = Vec::with_capacity(n);
                let mut rotations = Vec::with_capacity(n);
                let mut arms = Vec::with_capacity(n);
                let mut thorax_xy = Vec::with_capacity(n);
                for i in 0..n {
                    let phase = 2.0 * PI * (i as f64) / (n as f64);
                    let x = 0.035 * phase.sin();
                    let y = 0.022 * (2.0 * phase).sin();
                    positions.push([x, y, 0.012 * (2.0 * phase).cos()]);
                    let yaw = 0.18 * phase.sin();
                    let roll = 0.07 * phase.cos();
                    let (cy, sy) = (yaw.cos(), yaw.sin());
                    let (cr, sr) = (roll.cos(), roll.sin());
                    rotations.push([[cy * cr, -cy * sr, sy], [sr, cr, 0.0], [-sy * cr, sy * sr, cy]]);
                    arms.push(arm_swing(20.0 * phase.cos(), -15.0 * phase.sin()));
                    thorax_xy.push([x * 0.42, y * 0.42]);
                }
                let drives =
                    drive_from_poses(&positions, &rotations, SIM_FPS, true).unwrap_or_else(|_| vec![AT_REST]);
                Self {
                    preset,
                    drives,
                    arms,
                    thorax_xy,
                }
            },
        }
    }
}

#[derive(Default, Clone, Copy)]
struct LocalSpring {
    x: f64,
    y: f64,
    vx: f64,
    vy: f64,
}

impl LocalSpring {
    fn step(&mut self, dt: f64, target_x: f64, target_y: f64, softness: f64, damping: f64) {
        // Higher softness lowers natural frequency; higher damping suppresses oscillation.
        let omega = 22.0 / softness.clamp(1.0, 2.0).sqrt();
        let zeta = (0.14 + 0.16 * damping.clamp(0.25, 1.0)).clamp(0.12, 0.42);
        let ax = omega * omega * (target_x - self.x) - 2.0 * zeta * omega * self.vx;
        let ay = omega * omega * (target_y - self.y) - 2.0 * zeta * omega * self.vy;
        self.vx += ax * dt;
        self.vy += ay * dt;
        self.x = (self.x + self.vx * dt).clamp(-0.045, 0.045);
        self.y = (self.y + self.vy * dt).clamp(-0.048, 0.048);
        if self.x.abs() < 1e-5 && self.vx.abs() < 1e-4 && target_x.abs() < 1e-6 {
            self.x = 0.0;
            self.vx = 0.0;
        }
        if self.y.abs() < 1e-5 && self.vy.abs() < 1e-4 && target_y.abs() < 1e-6 {
            self.y = 0.0;
            self.vy = 0.0;
        }
    }

    fn energy(&self) -> f64 {
        self.x.abs() + self.y.abs() + (self.vx.abs() + self.vy.abs()) * 0.05
    }
}

struct DragState {
    active: bool,
    side: i8, // -1 viewer-left (R), +1 viewer-right (L), 0 both
    origin_u: f64,
    origin_v: f64,
    cur_u: f64,
    cur_v: f64,
    dragged: bool,
}

impl DragState {
    fn idle() -> Self {
        Self {
            active: false,
            side: 0,
            origin_u: 0.5,
            origin_v: ANCHOR_Y,
            cur_u: 0.5,
            cur_v: ANCHOR_Y,
            dragged: false,
        }
    }
}

struct AnimeRuntime {
    left: Option<SwayModel>,  // Character's left (viewer-right)
    right: Option<SwayModel>, // Character's right (viewer-left)
    left_disp: [f64; 3],
    right_disp: [f64; 3],
    left_max_mm: f64,
    n3_y_window: VecDeque<f64>,
    spring_r: LocalSpring,
    spring_l: LocalSpring,
    head_spring: LocalSpring,
    hair_spring: LocalSpring,
    cycle: AnimeCycle,
    cycle_idx: usize,
    frame: u64,
    trials: u64,
    next_telemetry_frame: u64,
    accum_sec: f64,
    impulse_ticks: u32,
    impulse_side: i8, // -1 viewer-left (R), 0 both, +1 viewer-right (L)
    settled: bool,
    softness: f64,
    damping: f64,
    volume_ml: f64,
    condition: String,
    drag: DragState,
    error: Option<String>,
    // Pre-allocated warp grid & RGBA output buffer
    grid_src_u: Vec<f32>,
    grid_src_v: Vec<f32>,
    grid_shade: Vec<f32>,
    frame_rgba: Vec<u8>,
}

impl AnimeRuntime {
    fn new() -> Self {
        let mut rt = Self {
            left: None,
            right: None,
            left_disp: [0.0; 3],
            right_disp: [0.0; 3],
            left_max_mm: 0.0,
            n3_y_window: VecDeque::with_capacity(TRAIL_LEN),
            spring_r: LocalSpring::default(),
            spring_l: LocalSpring::default(),
            head_spring: LocalSpring::default(),
            hair_spring: LocalSpring::default(),
            cycle: AnimeCycle::build(AnimeMotion::Breathing),
            cycle_idx: 0,
            frame: 0,
            trials: 0,
            next_telemetry_frame: 12,
            accum_sec: 0.0,
            impulse_ticks: 0,
            impulse_side: 0,
            settled: false,
            softness: 1.0,
            damping: 1.0,
            volume_ml: 400.0,
            condition: "bra".to_owned(),
            drag: DragState::idle(),
            error: None,
            grid_src_u: vec![0.0; GRID_VERTS],
            grid_src_v: vec![0.0; GRID_VERTS],
            grid_shade: vec![0.0; GRID_VERTS],
            frame_rgba: vec![255u8; IMG_W * IMG_H * 4],
        };
        rt.render_frame();
        rt
    }

    fn rebuild_models(
        &mut self,
        volume_ml: f64,
        condition: &str,
        adult: bool,
        softness: f64,
        damping: f64,
    ) -> Result<(), String> {
        let cond = Condition::parse(condition).map_err(|e| e.to_string())?;
        let left = SwayModel::new(volume_ml, cond, adult, BreastSide::L, softness, damping)
            .map_err(|e| e.to_string())?;
        let right = SwayModel::new(volume_ml, cond, adult, BreastSide::R, softness, damping)
            .map_err(|e| e.to_string())?;
        self.left = Some(left);
        self.right = Some(right);
        self.left_disp = [0.0; 3];
        self.right_disp = [0.0; 3];
        self.left_max_mm = 0.0;
        self.n3_y_window.clear();
        self.softness = softness;
        self.damping = damping;
        self.volume_ml = volume_ml;
        self.condition = cond.as_str().to_owned();
        self.error = None;
        self.settled = false;
        self.render_frame();
        Ok(())
    }

    fn set_motion(&mut self, preset: AnimeMotion) {
        if self.cycle.preset != preset {
            self.cycle = AnimeCycle::build(preset);
            self.cycle_idx = 0;
            self.n3_y_window.clear();
            self.settled = false;
        }
    }

    fn trigger_impulse(&mut self, side: i8, strength: f64) -> u64 {
        self.trials = self.trials.saturating_add(1);
        self.impulse_ticks = 12;
        self.impulse_side = side;
        self.settled = false;
        let primary = -0.34 * strength;
        let coupled = -0.10 * strength;
        match side {
            -1 => {
                self.spring_r.vy += primary;
                self.spring_r.vx -= 0.09 * strength;
                self.spring_l.vy += coupled;
            },
            1 => {
                self.spring_l.vy += primary;
                self.spring_l.vx += 0.09 * strength;
                self.spring_r.vy += coupled;
            },
            _ => {
                self.spring_r.vy += primary;
                self.spring_l.vy += primary;
            },
        }
        self.hair_spring.vx += f64::from(side) * 0.08 * strength;
        self.trials
    }

    fn step_once(&mut self) -> bool {
        if self.settled && !self.drag.active {
            return false;
        }
        let idx = self.cycle_idx % self.cycle.drives.len();
        let mut drive_l = self.cycle.drives[idx];
        let mut drive_r = drive_l;
        let arm = self.cycle.arms[idx];
        let thorax = self.cycle.thorax_xy[idx];

        if self.impulse_ticks > 0 {
            let phase = f64::from(self.impulse_ticks) / 12.0;
            let pulse = 17.5 * (phase * PI).sin();
            match self.impulse_side {
                -1 => {
                    drive_r[1] -= pulse;
                    drive_r[0] -= pulse * 0.22;
                    drive_l[1] -= pulse * 0.28;
                },
                1 => {
                    drive_l[1] -= pulse;
                    drive_l[0] += pulse * 0.22;
                    drive_r[1] -= pulse * 0.28;
                },
                _ => {
                    drive_l[1] -= pulse;
                    drive_r[1] -= pulse;
                },
            }
            self.impulse_ticks -= 1;
        }

        self.cycle_idx = (self.cycle_idx + 1) % self.cycle.drives.len();
        self.frame = self.frame.saturating_add(1);

        let mut peak_disp_m = 0.0f64;
        if let Some(left) = self.left.as_mut()
            && let Ok((dl, _)) = left.step_coords(SIM_DT, drive_l, arm)
        {
            self.left_disp = dl[14];
            let max_d = dl
                .iter()
                .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
                .fold(0.0f64, f64::max);
            self.left_max_mm = max_d * 1000.0;
            peak_disp_m = peak_disp_m.max(max_d);
            if self.n3_y_window.len() >= TRAIL_LEN {
                self.n3_y_window.pop_front();
            }
            self.n3_y_window.push_back(dl[14][1]);
        }
        if let Some(right) = self.right.as_mut()
            && let Ok((dr, _)) = right.step_coords(SIM_DT, drive_r, arm)
        {
            self.right_disp = dr[14];
            for p in &dr {
                peak_disp_m = peak_disp_m.max(p[0].abs().max(p[1].abs()).max(p[2].abs()));
            }
        }

        // Interactive pointer drag target offsets (viewer-space normalized units).
        let (tr_x, tr_y, tl_x, tl_y) = if self.drag.active {
            let dx = ((self.drag.cur_u - self.drag.origin_u) * 0.42).clamp(-0.032, 0.032);
            let dy = ((self.drag.cur_v - self.drag.origin_v) * 0.42).clamp(-0.034, 0.034);
            // Gentle inward press even when held stationary on a dome.
            let press = 0.011;
            match self.drag.side {
                -1 => (dx, dy + press, dx * 0.25, dy * 0.25),
                1 => (dx * 0.25, dy * 0.25, dx, dy + press),
                _ => (dx, dy + press, dx, dy + press),
            }
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        self.spring_r
            .step(SIM_DT, tr_x, tr_y, self.softness, self.damping);
        self.spring_l
            .step(SIM_DT, tl_x, tl_y, self.softness, self.damping);
        self.head_spring
            .step(SIM_DT, thorax[0] * 0.35, -thorax[1] * 0.55, 1.35, 0.72);
        self.hair_spring
            .step(SIM_DT, -thorax[0] * 0.85, -thorax[1] * 0.75, 1.75, 0.42);

        self.render_frame();

        if self.cycle.preset == AnimeMotion::Idle
            && self.impulse_ticks == 0
            && !self.drag.active
            && peak_disp_m < 3e-5
            && self.spring_r.energy() < 1e-4
            && self.spring_l.energy() < 1e-4
            && self.hair_spring.energy() < 1e-4
        {
            self.settled = true;
        }
        true
    }

    fn effective_side_offsets(&self) -> ([f64; 3], [f64; 3]) {
        // Map NatuPy SI displacement (metres: x=character-left -> viewer-right, y=up -> viewer -v, z=forward)
        // into normalized portrait coordinates. Gain calibrated for 384x512 portrait scale (~0.24 m chest width).
        let gain_x = 1.45;
        let gain_y = 1.55;
        let gain_z = 1.15;

        let r_dx = (self.right_disp[0] * gain_x + self.spring_r.x).clamp(-0.044, 0.044);
        let r_dy = (-self.right_disp[1] * gain_y + self.spring_r.y).clamp(-0.048, 0.048);
        let r_dz = (self.right_disp[2] * gain_z).clamp(-0.035, 0.035);

        let l_dx = (self.left_disp[0] * gain_x + self.spring_l.x).clamp(-0.044, 0.044);
        let l_dy = (-self.left_disp[1] * gain_y + self.spring_l.y).clamp(-0.048, 0.048);
        let l_dz = (self.left_disp[2] * gain_z).clamp(-0.035, 0.035);

        ([r_dx, r_dy, r_dz], [l_dx, l_dy, l_dz])
    }

    fn render_frame(&mut self) {
        let asset = portrait_asset();
        let weights = rig_weights();
        let idx = self.cycle_idx % self.cycle.thorax_xy.len();
        let thorax = self.cycle.thorax_xy[idx];
        let (off_r, off_l) = self.effective_side_offsets();

        let body_tx = thorax[0] * 0.45;
        let body_ty = -thorax[1] * 0.65;
        let head_tx = self.head_spring.x;
        let head_ty = self.head_spring.y;
        let hair_tx = self.hair_spring.x;
        let hair_ty = self.hair_spring.y;

        // Volume-preserving squash & stretch per side.
        let squash_r = (off_r[1] * 2.4 - off_r[2] * 1.4).clamp(-0.14, 0.14);
        let squash_l = (off_l[1] * 2.4 - off_l[2] * 1.4).clamp(-0.14, 0.14);

        // 1. Evaluate 33x41 control cage inverse coordinates (src_u, src_v) and subtle shading delta.
        for i in 0..GRID_VERTS {
            let u = f64::from(weights.base_u[i]);
            let v = f64::from(weights.base_v[i]);
            let wr = f64::from(weights.w_r[i]);
            let wl = f64::from(weights.w_l[i]);
            let wt = f64::from(weights.w_torso[i]);
            let wh = f64::from(weights.w_head[i]);
            let whair = f64::from(weights.w_hair[i]);

            let mut du = body_tx * wt + head_tx * wh + hair_tx * whair;
            let mut dv = body_ty * wt + head_ty * wh + hair_ty * whair;
            let mut shade = 0.0;

            if wr > 0.0 {
                let ru = u - ANCHOR_R_X;
                let rv = v - ANCHOR_Y;
                du += (off_r[0] - ru * squash_r) * wr;
                dv += (off_r[1] + rv * squash_r) * wr;
                shade += (-off_r[1] * 1.6 + off_r[2] * 1.8) * wr;
            }
            if wl > 0.0 {
                let lu = u - ANCHOR_L_X;
                let lv = v - ANCHOR_Y;
                du += (off_l[0] - lu * squash_l) * wl;
                dv += (off_l[1] + lv * squash_l) * wl;
                shade += (-off_l[1] * 1.6 + off_l[2] * 1.8) * wl;
            }

            self.grid_src_u[i] = ((u - du).clamp(0.0, 1.0) * ((asset.width - 1) as f64)) as f32;
            self.grid_src_v[i] = ((v - dv).clamp(0.0, 1.0) * ((asset.height - 1) as f64)) as f32;
            self.grid_shade[i] = shade.clamp(-0.075, 0.075) as f32;
        }

        // 2. Rasterize all 32x40 cells with fast linear interpolation + 4-tap bilinear RGB sampling.
        let src = &asset.rgb;
        let sw = asset.width;
        let max_sx = (asset.width - 2) as i32;
        let max_sy = (asset.height - 2) as i32;
        let dst = &mut self.frame_rgba;

        for cy in 0..GRID_Y {
            let y0 = cy * IMG_H / GRID_Y;
            let y1 = (cy + 1) * IMG_H / GRID_Y;
            let row_h = (y1 - y0).max(1) as f32;
            let inv_h = 1.0 / row_h;

            for cx in 0..GRID_X {
                let x0 = cx * IMG_W / GRID_X;
                let x1 = (cx + 1) * IMG_W / GRID_X;
                let cell_w = (x1 - x0).max(1) as f32;
                let inv_w = 1.0 / cell_w;

                let i00 = cy * GRID_COLS + cx;
                let i10 = i00 + 1;
                let i01 = i00 + GRID_COLS;
                let i11 = i01 + 1;

                let u00 = self.grid_src_u[i00];
                let u10 = self.grid_src_u[i10];
                let u01 = self.grid_src_u[i01];
                let u11 = self.grid_src_u[i11];

                let v00 = self.grid_src_v[i00];
                let v10 = self.grid_src_v[i10];
                let v01 = self.grid_src_v[i01];
                let v11 = self.grid_src_v[i11];

                let s00 = self.grid_shade[i00];
                let s10 = self.grid_shade[i10];
                let s01 = self.grid_shade[i01];
                let s11 = self.grid_shade[i11];

                for py in y0..y1 {
                    let ty = (py - y0) as f32 * inv_h;
                    let ul = u00 + (u01 - u00) * ty;
                    let ur = u10 + (u11 - u10) * ty;
                    let vl = v00 + (v01 - v00) * ty;
                    let vr = v10 + (v11 - v10) * ty;
                    let sl = s00 + (s01 - s00) * ty;
                    let sr = s10 + (s11 - s10) * ty;

                    let du_step = (ur - ul) * inv_w;
                    let dv_step = (vr - vl) * inv_w;
                    let ds_step = (sr - sl) * inv_w;
                    let mut su = ul;
                    let mut sv = vl;
                    let mut sh = sl;

                    let mut out_off = (py * IMG_W + x0) * 4;
                    for _px in x0..x1 {
                        let ix = (su as i32).clamp(0, max_sx) as usize;
                        let iy = (sv as i32).clamp(0, max_sy) as usize;
                        let fx = (su - ix as f32).clamp(0.0, 1.0);
                        let fy = (sv - iy as f32).clamp(0.0, 1.0);
                        let w00 = (1.0 - fx) * (1.0 - fy);
                        let w10 = fx * (1.0 - fy);
                        let w01 = (1.0 - fx) * fy;
                        let w11 = fx * fy;

                        let p00 = (iy * sw + ix) * 3;
                        let p10 = p00 + 3;
                        let p01 = p00 + sw * 3;
                        let p11 = p01 + 3;

                        let mul = 1.0 + sh;
                        let r = (f32::from(src[p00]) * w00
                            + f32::from(src[p10]) * w10
                            + f32::from(src[p01]) * w01
                            + f32::from(src[p11]) * w11)
                            * mul;
                        let g = (f32::from(src[p00 + 1]) * w00
                            + f32::from(src[p10 + 1]) * w10
                            + f32::from(src[p01 + 1]) * w01
                            + f32::from(src[p11 + 1]) * w11)
                            * mul;
                        let b = (f32::from(src[p00 + 2]) * w00
                            + f32::from(src[p10 + 2]) * w10
                            + f32::from(src[p01 + 2]) * w01
                            + f32::from(src[p11 + 2]) * w11)
                            * mul;

                        dst[out_off] = r.clamp(0.0, 255.0) as u8;
                        dst[out_off + 1] = g.clamp(0.0, 255.0) as u8;
                        dst[out_off + 2] = b.clamp(0.0, 255.0) as u8;
                        dst[out_off + 3] = 255;

                        out_off += 4;
                        su += du_step;
                        sv += dv_step;
                        sh += ds_step;
                    }
                }
            }
        }
    }

    fn telemetry(&self) -> NatuPyTelemetry {
        let range_mm = if self.n3_y_window.len() >= 2 {
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for &y in &self.n3_y_window {
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            (max_y - min_y) * 1000.0
        } else {
            0.0
        };
        NatuPyTelemetry {
            n3_disp_mm: vec![
                self.left_disp[0] * 1000.0,
                self.left_disp[1] * 1000.0,
                self.left_disp[2] * 1000.0,
            ],
            n3_vertical_range_mm: range_mm,
            max_disp_mm: self.left_max_mm,
            frame: self.frame,
        }
    }
}

/// Computes the `ResizeMode::Contain` destination rectangle `(ox, oy, rw, rh)` for the `384x512` portrait.
fn contain_rect(view_w: f32, view_h: f32) -> (f32, f32, f32, f32) {
    let wf = view_w.max(1.0);
    let hf = view_h.max(1.0);
    let scale = (wf / (IMG_W as f32)).min(hf / (IMG_H as f32));
    let rw = (IMG_W as f32) * scale;
    let rh = (IMG_H as f32) * scale;
    ((wf - rw) * 0.5, (hf - rh) * 0.5, rw, rh)
}

fn pointer_to_uv(px: f64, py: f64, view_w: f32, view_h: f32) -> (f64, f64) {
    let (ox, oy, rw, rh) = contain_rect(view_w, view_h);
    let u = ((px - f64::from(ox)) / f64::from(rw)).clamp(0.0, 1.0);
    let v = ((py - f64::from(oy)) / f64::from(rh)).clamp(0.0, 1.0);
    (u, v)
}

fn parse_side_arg(side: Option<&str>) -> Result<(i8, &'static str), JsError> {
    match side.map(str::trim) {
        None | Some("") | Some("both") | Some("Both") => Ok((0, "both")),
        Some("left") | Some("Left") | Some("L") | Some("l") => Ok((1, "left")),
        Some("right") | Some("Right") | Some("R") | Some("r") => Ok((-1, "right")),
        Some(other) => Err(to_js_error(OpenOppaiError::InvalidArgument(format!(
            "invalid side '{other}'; expected 'left', 'right', or 'both'"
        )))),
    }
}

/// Imperative ref API for [`AnimeView`].
#[derive(Clone)]
pub struct AnimeViewApi {
    runtime: Rc<RefCell<AnimeRuntime>>,
    revision: Signal<u64>,
    scope: Scope<AnimeViewEvent>,
}

#[methods]
impl AnimeViewApi {
    /// Applies a soft-body impulse to `"left"`, `"right"`, or `"both"` (default `"both"`).
    pub fn impulse(&self, side: Option<String>) -> Result<u64, JsError> {
        let (code, label) = parse_side_arg(side.as_deref())?;
        let trials = self.runtime.borrow_mut().trigger_impulse(code, 1.0);
        self.revision.update(|r| *r = r.wrapping_add(1));
        self.scope.emit(AnimeViewEvent::Trial {
            trials,
            side: label.to_owned(),
        });
        Ok(trials)
    }

    /// Resets dynamic state, springs, and interaction counter back to rest.
    pub fn reset(&self) {
        let telemetry = {
            let mut rt = self.runtime.borrow_mut();
            if let Some(m) = rt.left.as_mut() {
                m.reset();
            }
            if let Some(m) = rt.right.as_mut() {
                m.reset();
            }
            rt.left_disp = [0.0; 3];
            rt.right_disp = [0.0; 3];
            rt.left_max_mm = 0.0;
            rt.n3_y_window.clear();
            rt.spring_r = LocalSpring::default();
            rt.spring_l = LocalSpring::default();
            rt.head_spring = LocalSpring::default();
            rt.hair_spring = LocalSpring::default();
            rt.drag = DragState::idle();
            rt.impulse_ticks = 0;
            rt.cycle_idx = 0;
            rt.frame = 0;
            rt.trials = 0;
            rt.settled = rt.cycle.preset == AnimeMotion::Idle;
            rt.render_frame();
            rt.telemetry()
        };
        self.revision.update(|r| *r = r.wrapping_add(1));
        self.scope.emit(AnimeViewEvent::Telemetry { telemetry });
    }

    /// Returns the latest NatuPy FEM telemetry summary.
    pub fn telemetry(&self) -> NatuPyTelemetry {
        self.runtime.borrow().telemetry()
    }
}

/// Interactive 2D anime character soft-body physics showcase component.
#[component(methods = AnimeViewApi)]
pub fn AnimeView(props: AnimeViewProps, cx: Scope<AnimeViewEvent>) -> impl IntoElement {
    let runtime = Rc::new(RefCell::new(AnimeRuntime::new()));
    let revision = signal(0u64);
    let layout_size: Signal<(f32, f32)> = signal((520.0, 560.0));

    cx.methods(AnimeViewApi {
        runtime: Rc::clone(&runtime),
        revision,
        scope: cx,
    });

    // Rebuild NatuPy FEM solvers when volume, condition, or adult confirmation changes.
    {
        let rt_cfg = Rc::clone(&runtime);
        let vol_prop = props.volume_ml;
        let cond_prop = props.condition;
        let adult_prop = props.adult;
        let soft_prop = props.softness;
        let damp_prop = props.damping;
        let cx_cfg = cx;
        effect(move || {
            let vol = vol_prop.get();
            let cond = cond_prop.get();
            let adult = adult_prop.get();
            let soft = soft_prop.get_untracked();
            let damp = damp_prop.get_untracked();
            let err = {
                let mut rt = rt_cfg.borrow_mut();
                match rt.rebuild_models(vol, &cond, adult, soft, damp) {
                    Ok(()) => None,
                    Err(msg) => {
                        rt.left = None;
                        rt.right = None;
                        rt.error = Some(msg.clone());
                        Some(msg)
                    },
                }
            };
            revision.update(|r| *r = r.wrapping_add(1));
            if let Some(message) = err {
                cx_cfg.emit(AnimeViewEvent::Error { message });
            }
        });
    }

    // Live-tune softness and damping without interrupting playback.
    {
        let rt_tune = Rc::clone(&runtime);
        let soft_prop = props.softness;
        let damp_prop = props.damping;
        let cx_tune = cx;
        effect(move || {
            let soft = soft_prop.get();
            let damp = damp_prop.get();
            let err = {
                let mut rt = rt_tune.borrow_mut();
                rt.softness = soft;
                rt.damping = damp;
                let mut res = Ok(());
                if let Some(m) = rt.left.as_mut() {
                    res = res.and_then(|()| m.tune(Some(soft), Some(damp)));
                }
                if let Some(m) = rt.right.as_mut() {
                    res = res.and_then(|()| m.tune(Some(soft), Some(damp)));
                }
                res.err().map(|e| e.to_string())
            };
            if let Some(message) = err {
                cx_tune.emit(AnimeViewEvent::Error { message });
            }
        });
    }

    // Synchronize motion preset.
    {
        let rt_motion = Rc::clone(&runtime);
        let motion_prop = props.motion;
        effect(move || {
            let preset = AnimeMotion::parse(&motion_prop.get());
            rt_motion.borrow_mut().set_motion(preset);
            revision.update(|r| *r = r.wrapping_add(1));
        });
    }

    // 60 FPS fixed-timestep simulation loop.
    {
        let rt_loop = Rc::clone(&runtime);
        let playing_prop = props.playing;
        let cx_loop = cx;
        spawn(async move {
            let mut last_tick = nsh_core::time::now();
            loop {
                let now = next_frame().await;
                let dt = now.saturating_duration_since(last_tick).as_secs_f64().min(0.05);
                last_tick = now;

                if !playing_prop.get_untracked() {
                    continue;
                }

                let mut stepped = false;
                let mut emit_telemetry = None;
                {
                    let mut rt = rt_loop.borrow_mut();
                    if rt.left.is_some() {
                        rt.accum_sec += dt;
                        let mut steps = 0;
                        while rt.accum_sec >= SIM_DT && steps < 2 {
                            rt.accum_sec -= SIM_DT;
                            if rt.step_once() {
                                stepped = true;
                            }
                            steps += 1;
                        }
                        if stepped && rt.frame >= rt.next_telemetry_frame {
                            rt.next_telemetry_frame = (rt.frame / 12 + 1) * 12;
                            emit_telemetry = Some(rt.telemetry());
                        }
                    }
                }
                if stepped {
                    revision.update(|r| *r = r.wrapping_add(1));
                }
                if let Some(telemetry) = emit_telemetry {
                    cx_loop.emit(AnimeViewEvent::Telemetry { telemetry });
                }
            }
        });
    }

    let rt_img = Rc::clone(&runtime);
    let portrait_img = image(move || {
        let _rev = revision.get();
        let bytes = rt_img.borrow().frame_rgba.clone();
        ImageSrc::rgba(IMG_W as u32, IMG_H as u32, bytes)
    })
    .size_full()
    .object_fit(ResizeMode::Contain);

    let rt_overlay = Rc::clone(&runtime);
    let show_mesh_prop = props.show_mesh;
    let overlay_canvas = canvas(move || {
        let _rev = revision.get();
        let show_mesh = show_mesh_prop.get();
        let (w, h) = layout_size.get();
        let rt = rt_overlay.borrow();
        paint_anime_overlay(&rt, w, h, show_mesh)
    })
    .absolute()
    .inset_0()
    .size_full();

    let interactive_prop = props.interactive;
    let rt_down = Rc::clone(&runtime);
    let rt_move = Rc::clone(&runtime);
    let rt_up = Rc::clone(&runtime);
    let rt_leave = Rc::clone(&runtime);
    let rt_touch = Rc::clone(&runtime);
    let rt_press = Rc::clone(&runtime);
    let cx_press = cx;

    view()
        .size_full()
        .relative()
        .overflow_hidden()
        .label("Anime Character Soft-Body Physics Showcase")
        .on_layout(move |bounds: &Bounds<Points>| {
            let w = bounds.size.width.0;
            let h = bounds.size.height.0;
            if w > 1.0 && h > 1.0 && layout_size.get_untracked() != (w, h) {
                layout_size.set((w, h));
            }
        })
        .on_press_down(move |ev: &PressEvent| {
            if !interactive_prop.get_untracked() || ev.clicks == 0 {
                return;
            }
            let (w, h) = layout_size.get_untracked();
            let (u, v) = pointer_to_uv(f64::from(ev.position.x.0), f64::from(ev.position.y.0), w, h);
            let side = if u < 0.48 {
                -1
            } else if u > 0.52 {
                1
            } else {
                0
            };
            let mut rt = rt_down.borrow_mut();
            rt.drag = DragState {
                active: true,
                side,
                origin_u: u,
                origin_v: v,
                cur_u: u,
                cur_v: v,
                dragged: false,
            };
            rt.settled = false;
        })
        .on_mouse_move(move |ev: &MouseEvent| {
            if !interactive_prop.get_untracked() {
                return;
            }
            let (w, h) = layout_size.get_untracked();
            let (u, v) = pointer_to_uv(f64::from(ev.position.x.0), f64::from(ev.position.y.0), w, h);
            let mut rt = rt_move.borrow_mut();
            if rt.drag.active {
                if ev.pressed_button.is_none() {
                    rt.drag.active = false;
                } else {
                    if (u - rt.drag.origin_u).hypot(v - rt.drag.origin_v) > 0.015 {
                        rt.drag.dragged = true;
                    }
                    rt.drag.cur_u = u;
                    rt.drag.cur_v = v;
                    rt.settled = false;
                }
            }
        })
        .on_mouse_up(move |_ev: &MouseEvent| {
            rt_up.borrow_mut().drag.active = false;
        })
        .on_mouse_leave(move |_ev: &MouseEvent| {
            rt_leave.borrow_mut().drag.active = false;
        })
        .on_touch(move |ev: &TouchEvent| {
            if !interactive_prop.get_untracked() {
                return;
            }
            let (w, h) = layout_size.get_untracked();
            let mut rt = rt_touch.borrow_mut();
            match ev.phase {
                TouchPhase::Move => {
                    if rt.drag.active
                        && let Some(pt) = ev.points.first()
                    {
                        let (u, v) =
                            pointer_to_uv(f64::from(pt.location.x.0), f64::from(pt.location.y.0), w, h);
                        if (u - rt.drag.origin_u).hypot(v - rt.drag.origin_v) > 0.015 {
                            rt.drag.dragged = true;
                        }
                        rt.drag.cur_u = u;
                        rt.drag.cur_v = v;
                        rt.settled = false;
                    }
                },
                TouchPhase::End | TouchPhase::Cancel => {
                    rt.drag.active = false;
                },
                TouchPhase::Start => {},
            }
        })
        .on_press(move |ev: &PressEvent| {
            if !interactive_prop.get_untracked() {
                return;
            }
            let (w, h) = layout_size.get_untracked();
            let (u, _v) = pointer_to_uv(f64::from(ev.position.x.0), f64::from(ev.position.y.0), w, h);
            let (code, label) = if ev.clicks == 0 {
                (0, "both")
            } else if u < 0.48 {
                (-1, "right")
            } else if u > 0.52 {
                (1, "left")
            } else {
                (0, "both")
            };
            let trials = {
                let mut rt = rt_press.borrow_mut();
                if rt.drag.dragged {
                    rt.drag.dragged = false;
                    rt.drag.active = false;
                    return;
                }
                rt.drag.active = false;
                rt.trigger_impulse(code, 1.0)
            };
            revision.update(|r| *r = r.wrapping_add(1));
            cx_press.emit(AnimeViewEvent::Trial {
                trials,
                side: label.to_owned(),
            });
        })
        .child(portrait_img)
        .child(overlay_canvas)
}

#[inline]
fn rgba(r: u8, g: u8, b: u8, a: u8) -> Hsla {
    Hsla::from(Rgba {
        r: f32::from(r) / 255.0,
        g: f32::from(g) / 255.0,
        b: f32::from(b) / 255.0,
        a: f32::from(a) / 255.0,
    })
}

fn paint_anime_overlay(rt: &AnimeRuntime, view_w: f32, view_h: f32, show_mesh: bool) -> Painter {
    let mut p = Painter::new();
    if let Some(err) = &rt.error {
        return p
            .font("600 13px sans-serif")
            .fill_color(rgba(0xB4, 0x23, 0x18, 0xFF))
            .fill_text(err, 16.0, 28.0);
    }

    if !show_mesh {
        return p;
    }

    let (ox, oy, rw, rh) = contain_rect(view_w, view_h);
    let weights = rig_weights();
    let (off_r, off_l) = rt.effective_side_offsets();

    // Draw Live2D deformed cage over active soft-body zone (rows 18..32, cols 7..25).
    let row_min = 18usize;
    let row_max = 31usize;
    let col_min = 7usize;
    let col_max = 25usize;

    let forward_xy = |gx: usize, gy: usize| -> (f32, f32) {
        let idx = gy * GRID_COLS + gx;
        let base_u = f64::from(weights.base_u[idx]);
        let base_v = f64::from(weights.base_v[idx]);
        let src_u = f64::from(rt.grid_src_u[idx]) / ((IMG_W - 1) as f64);
        let src_v = f64::from(rt.grid_src_v[idx]) / ((IMG_H - 1) as f64);
        // Forward-displaced cage point reflects where original texture vertex moved.
        let disp_u = base_u + (base_u - src_u);
        let disp_v = base_v + (base_v - src_v);
        (ox + (disp_u as f32) * rw, oy + (disp_v as f32) * rh)
    };

    p = p
        .save()
        .stroke_color(rgba(0x00, 0x69, 0x4E, 0x68))
        .line_width(1.0)
        .begin_path();
    for gy in row_min..=row_max {
        for gx in col_min..=col_max {
            let (x, y) = forward_xy(gx, gy);
            if gx == col_min {
                p = p.move_to(x, y);
            } else {
                p = p.line_to(x, y);
            }
        }
    }
    for gx in col_min..=col_max {
        for gy in row_min..=row_max {
            let (x, y) = forward_xy(gx, gy);
            if gy == row_min {
                p = p.move_to(x, y);
            } else {
                p = p.line_to(x, y);
            }
        }
    }
    p = p.stroke();

    // Draw L and R FEM anchor nodes and instantaneous displacement vectors.
    p = p
        .line_cap(LineCap::Round)
        .line_join(LineJoin::Round)
        .line_width(2.2);
    for (ax, off) in [(ANCHOR_R_X, off_r), (ANCHOR_L_X, off_l)] {
        let x0 = ox + (ax as f32) * rw;
        let y0 = oy + (ANCHOR_Y as f32) * rh;
        let x1 = x0 + (off[0] as f32) * rw * 2.4;
        let y1 = y0 + (off[1] as f32) * rh * 2.4;
        p = p
            .stroke_color(rgba(0xFF, 0x8C, 0x00, 0xE6))
            .begin_path()
            .move_to(x0, y0)
            .line_to(x1, y1)
            .stroke()
            .fill_color(rgba(0x00, 0x7A, 0x5E, 0xFF))
            .begin_path()
            .arc(x0, y0, 4.0, 0.0, 2.0 * std::f32::consts::PI)
            .fill()
            .fill_color(rgba(0xFF, 0xC8, 0x3D, 0xFF))
            .begin_path()
            .arc(x1, y1, 3.2, 0.0, 2.0 * std::f32::consts::PI)
            .fill();
    }

    let tel = rt.telemetry();
    let label = format!(
        "Live2D FEM Cage · {} mL · {} · N3 Δy: {:+.1} mm (range {:.1} mm)",
        rt.volume_ml, rt.condition, tel.n3_disp_mm[1], tel.n3_vertical_range_mm
    );
    p.font("600 11px monospace")
        .fill_color(rgba(0x00, 0x4C, 0x39, 0xEE))
        .fill_text(&label, ox + 10.0, oy + rh - 12.0)
        .restore()
}
