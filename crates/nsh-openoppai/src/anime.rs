//! Live2D-style interactive 2D anime character physics component `<AnimeView />`.
//!
//! Renders an anime character portrait (`asset:/@nsh-openoppai/anime_character.png`) through a
//! GPU-accelerated Canvas 2D [`Painter`] affine-mapped triangle mesh driven in real time by both
//! `openoppai::natupy::SwayModel` (left and right reduced-order FEM solvers) and direct interactive
//! pointer tap/hold-and-drag impulses.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::rc::Rc;
use std::sync::OnceLock;

use nsh_core::TouchPhase;
use nsh_core::canvas::{CanvasGradient, LineCap, LineJoin};
use nsh_core::color::{Hsla, Rgba};
use nsh_core::element::{
    Accessible, Bounds, Event, ImageAsset, Interactive, IntoElement, JsError, MouseEvent, Painter,
    ParentElement, Points, PressEvent, Prop, Props, Scope, Signal, Styled, TouchEvent, canvas, component,
    effect, methods, next_frame, signal, spawn, view,
};
use nsh_core::geometry::{Percentage, Point, Size};
use openoppai::OpenOppaiError;
use openoppai::natupy::{AT_REST, BreastSide, Condition, SwayModel, arm_swing, drive_from_poses};

use crate::bridge::to_js_error;
use crate::natupy::NatuPyTelemetry;

const ANIME_PORTRAIT: ImageAsset = nsh_core::element::asset!("anime_character.png");
const PORTRAIT_ASPECT: f32 = 576.0 / 768.0;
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

// Torso soft-body Live2D triangle mesh grid bounds (perimeter has strictly zero local weight).
const TORSO_U0: f64 = 0.22;
const TORSO_U1: f64 = 0.78;
const TORSO_V0: f64 = 0.44;
const TORSO_V1: f64 = 0.80;
const TORSO_NX: usize = 12;
const TORSO_NY: usize = 9;
const TORSO_COLS: usize = TORSO_NX + 1;
const TORSO_ROWS: usize = TORSO_NY + 1;
const TORSO_VERTS: usize = TORSO_COLS * TORSO_ROWS;

// Flowing lower-hair flank patch dimensions.
const HAIR_NX: usize = 3;
const HAIR_NY: usize = 5;
const HAIR_COLS: usize = HAIR_NX + 1;
const HAIR_ROWS: usize = HAIR_NY + 1;
const HAIR_VERTS: usize = HAIR_COLS * HAIR_ROWS;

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

struct TorsoPatchRig {
    u: [f64; TORSO_VERTS],
    v: [f64; TORSO_VERTS],
    w_r: [f64; TORSO_VERTS],
    w_l: [f64; TORSO_VERTS],
    active_tris: Vec<[usize; 3]>,
}

struct HairPatchRig {
    u: [f64; HAIR_VERTS],
    v: [f64; HAIR_VERTS],
    w: [f64; HAIR_VERTS],
    active_tris: Vec<[usize; 3]>,
}

struct AnimeMeshRig {
    torso: TorsoPatchRig,
    hair_left: HairPatchRig,
    hair_right: HairPatchRig,
}

fn build_hair_patch(u0: f64, u1: f64, v0: f64, v1: f64) -> HairPatchRig {
    let mut u_arr = [0.0f64; HAIR_VERTS];
    let mut v_arr = [0.0f64; HAIR_VERTS];
    let mut w_arr = [0.0f64; HAIR_VERTS];
    for gy in 0..HAIR_ROWS {
        let ty = (gy as f64) / (HAIR_NY as f64);
        let v = v0 + (v1 - v0) * ty;
        let wv = (ty * PI).sin().powi(2);
        for gx in 0..HAIR_COLS {
            let tx = (gx as f64) / (HAIR_NX as f64);
            let u = u0 + (u1 - u0) * tx;
            let wu = (tx * PI).sin().powi(2);
            let idx = gy * HAIR_COLS + gx;
            u_arr[idx] = u;
            v_arr[idx] = v;
            w_arr[idx] = wu * wv;
        }
    }
    let mut active_tris = Vec::with_capacity(HAIR_NX * HAIR_NY * 2);
    for gy in 0..HAIR_NY {
        for gx in 0..HAIR_NX {
            let i00 = gy * HAIR_COLS + gx;
            let i10 = i00 + 1;
            let i01 = i00 + HAIR_COLS;
            let i11 = i01 + 1;
            for tri in [[i00, i10, i11], [i00, i11, i01]] {
                if tri.iter().any(|&idx| w_arr[idx] > 1e-4) {
                    active_tris.push(tri);
                }
            }
        }
    }
    HairPatchRig {
        u: u_arr,
        v: v_arr,
        w: w_arr,
        active_tris,
    }
}

fn anime_mesh_rig() -> &'static AnimeMeshRig {
    static RIG: OnceLock<AnimeMeshRig> = OnceLock::new();
    RIG.get_or_init(|| {
        let mut u_arr = [0.0f64; TORSO_VERTS];
        let mut v_arr = [0.0f64; TORSO_VERTS];
        let mut w_r = [0.0f64; TORSO_VERTS];
        let mut w_l = [0.0f64; TORSO_VERTS];

        for gy in 0..TORSO_ROWS {
            let ty = (gy as f64) / (TORSO_NY as f64);
            let v = TORSO_V0 + (TORSO_V1 - TORSO_V0) * ty;
            for gx in 0..TORSO_COLS {
                let tx = (gx as f64) / (TORSO_NX as f64);
                let u = TORSO_U0 + (TORSO_U1 - TORSO_U0) * tx;
                let idx = gy * TORSO_COLS + gx;
                u_arr[idx] = u;
                v_arr[idx] = v;

                // Strictly zero on the outer perimeter so the patch stitches seamlessly to base draw_image.
                if gx == 0 || gx == TORSO_NX || gy == 0 || gy == TORSO_NY {
                    continue;
                }
                let wr = wendland_ellipse(u, v, ANCHOR_R_X, ANCHOR_Y, ANCHOR_RX, ANCHOR_RY);
                let wl = wendland_ellipse(u, v, ANCHOR_L_X, ANCHOR_Y, ANCHOR_RX, ANCHOR_RY);
                let mask = smoothstep(0.45, 0.51, v)
                    * (1.0 - smoothstep(0.73, 0.79, v))
                    * smoothstep(0.24, 0.30, u)
                    * (1.0 - smoothstep(0.70, 0.76, u));
                w_r[idx] = wr * mask;
                w_l[idx] = wl * mask;
            }
        }

        let mut active_tris = Vec::with_capacity(TORSO_NX * TORSO_NY * 2);
        for gy in 0..TORSO_NY {
            for gx in 0..TORSO_NX {
                let i00 = gy * TORSO_COLS + gx;
                let i10 = i00 + 1;
                let i01 = i00 + TORSO_COLS;
                let i11 = i01 + 1;
                for tri in [[i00, i10, i11], [i00, i11, i01]] {
                    if tri.iter().any(|&idx| w_r[idx] > 1e-4 || w_l[idx] > 1e-4) {
                        active_tris.push(tri);
                    }
                }
            }
        }

        AnimeMeshRig {
            torso: TorsoPatchRig {
                u: u_arr,
                v: v_arr,
                w_r,
                w_l,
                active_tris,
            },
            hair_left: build_hair_patch(0.11, 0.25, 0.48, 0.84),
            hair_right: build_hair_patch(0.75, 0.89, 0.48, 0.84),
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
                let n = 180usize;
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
                    thorax_xy.push([x * 0.30, y * 0.28]);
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
                    thorax_xy.push([0.0, y * 0.32]);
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
                    thorax_xy.push([x * 0.34, y * 0.30]);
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
    side: i8,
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
    left: Option<SwayModel>,
    right: Option<SwayModel>,
    left_disp: [f64; 3],
    right_disp: [f64; 3],
    left_max_mm: f64,
    n3_y_window: VecDeque<f64>,
    spring_r: LocalSpring,
    spring_l: LocalSpring,
    hair_spring: LocalSpring,
    cycle: AnimeCycle,
    cycle_idx: usize,
    frame: u64,
    trials: u64,
    next_telemetry_frame: u64,
    accum_sec: f64,
    impulse_ticks: u32,
    impulse_side: i8,
    settled: bool,
    softness: f64,
    damping: f64,
    volume_ml: f64,
    condition: String,
    drag: DragState,
    error: Option<String>,
}

impl AnimeRuntime {
    fn new() -> Self {
        Self {
            left: None,
            right: None,
            left_disp: [0.0; 3],
            right_disp: [0.0; 3],
            left_max_mm: 0.0,
            n3_y_window: VecDeque::with_capacity(TRAIL_LEN),
            spring_r: LocalSpring::default(),
            spring_l: LocalSpring::default(),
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
        }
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
        self.hair_spring.vx += f64::from(side) * 0.09 * strength;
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

        let (tr_x, tr_y, tl_x, tl_y) = if self.drag.active {
            let dx = ((self.drag.cur_u - self.drag.origin_u) * 0.44).clamp(-0.032, 0.032);
            let dy = ((self.drag.cur_v - self.drag.origin_v) * 0.44).clamp(-0.034, 0.034);
            let press = 0.012;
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
        self.hair_spring
            .step(SIM_DT, -thorax[0] * 0.9, -thorax[1] * 0.7, 1.75, 0.42);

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

fn contain_rect(view_w: f32, view_h: f32) -> (f32, f32, f32, f32) {
    let wf = view_w.max(1.0);
    let hf = view_h.max(1.0);
    let (rw, rh) = if wf / hf > PORTRAIT_ASPECT {
        (hf * PORTRAIT_ASPECT, hf)
    } else {
        (wf, wf / PORTRAIT_ASPECT)
    };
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
            rt.hair_spring = LocalSpring::default();
            rt.drag = DragState::idle();
            rt.impulse_ticks = 0;
            rt.cycle_idx = 0;
            rt.frame = 0;
            rt.trials = 0;
            rt.settled = rt.cycle.preset == AnimeMotion::Idle;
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
    let layout_size: Signal<(f32, f32)> = signal((520.0, 580.0));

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
                        while rt.accum_sec >= SIM_DT && steps < 3 {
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

    let rt_paint = Rc::clone(&runtime);
    let show_mesh_prop = props.show_mesh;
    let stage_canvas = canvas(move || {
        let _rev = revision.get();
        let show_mesh = show_mesh_prop.get();
        let (w, h) = layout_size.get();
        let rt = rt_paint.borrow();
        paint_anime_stage(&rt, w, h, show_mesh)
    })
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
        .child(stage_canvas)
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

#[inline]
fn bounds(x: f32, y: f32, w: f32, h: f32) -> Bounds<Points> {
    Bounds::new(Point::new(Points(x), Points(y)), Size::new(Points(w), Points(h)))
}

#[inline]
fn expand_tri(pts: [(f32, f32); 3], pad_px: f32) -> [(f32, f32); 3] {
    let cx = (pts[0].0 + pts[1].0 + pts[2].0) * (1.0 / 3.0);
    let cy = (pts[0].1 + pts[1].1 + pts[2].1) * (1.0 / 3.0);
    std::array::from_fn(|i| {
        let dx = pts[i].0 - cx;
        let dy = pts[i].1 - cy;
        let len = dx.hypot(dy);
        if len > 1e-3 {
            let s = pad_px / len;
            (pts[i].0 + dx * s, pts[i].1 + dy * s)
        } else {
            pts[i]
        }
    })
}

/// Draws one affine-mapped textured triangle from `ANIME_PORTRAIT` (`0..rw x 0..rh`) onto `dst`.
#[inline]
fn draw_textured_tri(p: Painter, src: [(f32, f32); 3], dst: [(f32, f32); 3], rw: f32, rh: f32) -> Painter {
    let (su0, sv0) = src[0];
    let (su1, sv1) = src[1];
    let (su2, sv2) = src[2];
    let denom = (su1 - su0) * (sv2 - sv0) - (su2 - su0) * (sv1 - sv0);
    if denom.abs() < 1e-4 {
        return p;
    }
    let inv = 1.0 / denom;
    let (dx0, dy0) = dst[0];
    let (dx1, dy1) = dst[1];
    let (dx2, dy2) = dst[2];

    let a = ((dx1 - dx0) * (sv2 - sv0) - (dx2 - dx0) * (sv1 - sv0)) * inv;
    let c = ((dx2 - dx0) * (su1 - su0) - (dx1 - dx0) * (su2 - su0)) * inv;
    let b = ((dy1 - dy0) * (sv2 - sv0) - (dy2 - dy0) * (sv1 - sv0)) * inv;
    let d = ((dy2 - dy0) * (su1 - su0) - (dy1 - dy0) * (su2 - su0)) * inv;
    let e = dx0 - a * su0 - c * sv0;
    let f = dy0 - b * su0 - d * sv0;

    let clip = expand_tri(dst, 0.55);
    p.save()
        .begin_path()
        .move_to(clip[0].0, clip[0].1)
        .line_to(clip[1].0, clip[1].1)
        .line_to(clip[2].0, clip[2].1)
        .close_path()
        .clip()
        .transform([a, b, c, d, e, f])
        .draw_image(ANIME_PORTRAIT.url, bounds(0.0, 0.0, rw, rh))
        .restore()
}

#[inline]
fn linear_grad(x0: f32, y0: f32, x1: f32, y1: f32, stops: &[(f32, Hsla)]) -> CanvasGradient {
    let mut g =
        CanvasGradient::linear(Point::new(Points(x0), Points(y0)), Point::new(Points(x1), Points(y1)));
    for &(off, color) in stops {
        g = g.add_color_stop(Percentage(off), color);
    }
    g
}

fn paint_anime_stage(rt: &AnimeRuntime, view_w: f32, view_h: f32, show_mesh: bool) -> Painter {
    let bg_grad = linear_grad(
        0.0,
        0.0,
        0.0,
        view_h.max(1.0),
        &[
            (0.0, rgba(231, 243, 240, 255)),
            (0.45, rgba(238, 247, 245, 255)),
            (1.0, rgba(228, 243, 238, 255)),
        ],
    );
    let mut p = Painter::new()
        .fill_style(bg_grad)
        .fill_rect(0.0, 0.0, view_w, view_h);

    if let Some(err) = &rt.error {
        return p
            .font("600 13px sans-serif")
            .fill_color(rgba(0xB4, 0x23, 0x18, 0xFF))
            .fill_text(err, 16.0, 28.0);
    }

    let (ox, oy, rw, rh) = contain_rect(view_w, view_h);
    let rig = anime_mesh_rig();
    let idx = rt.cycle_idx % rt.cycle.thorax_xy.len();
    let thorax = rt.cycle.thorax_xy[idx];
    let (off_r, off_l) = rt.effective_side_offsets();

    let body_tx = (thorax[0] * 0.42) as f32;
    let body_ty = (-thorax[1] * 0.55) as f32;
    let base_ox = ox + body_tx * rw;
    let base_oy = oy + body_ty * rh;

    // 1. Base portrait draw (head, face, collar, arms, waist, studio background).
    p = p.draw_image(ANIME_PORTRAIT.url, bounds(base_ox, base_oy, rw, rh));

    // 2. Deformed torso soft-body mesh driven by left + right NatuPy FEM solvers and pointer drag.
    let squash_r = (off_r[1] * 2.3 - off_r[2] * 1.3).clamp(-0.14, 0.14);
    let squash_l = (off_l[1] * 2.3 - off_l[2] * 1.3).clamp(-0.14, 0.14);

    let mut torso_src = [(0.0f32, 0.0f32); TORSO_VERTS];
    let mut torso_dst = [(0.0f32, 0.0f32); TORSO_VERTS];
    for i in 0..TORSO_VERTS {
        let u = rig.torso.u[i];
        let v = rig.torso.v[i];
        let wr = rig.torso.w_r[i];
        let wl = rig.torso.w_l[i];

        let mut du = 0.0;
        let mut dv = 0.0;
        if wr > 0.0 {
            let ru = u - ANCHOR_R_X;
            let rv = v - ANCHOR_Y;
            du += (off_r[0] - ru * squash_r) * wr;
            dv += (off_r[1] + rv * squash_r) * wr;
        }
        if wl > 0.0 {
            let lu = u - ANCHOR_L_X;
            let lv = v - ANCHOR_Y;
            du += (off_l[0] - lu * squash_l) * wl;
            dv += (off_l[1] + lv * squash_l) * wl;
        }

        torso_src[i] = ((u as f32) * rw, (v as f32) * rh);
        torso_dst[i] = (base_ox + ((u + du) as f32) * rw, base_oy + ((v + dv) as f32) * rh);
    }

    for &[a, b, c] in &rig.torso.active_tris {
        p = draw_textured_tri(
            p,
            [torso_src[a], torso_src[b], torso_src[c]],
            [torso_dst[a], torso_dst[b], torso_dst[c]],
            rw,
            rh,
        );
    }

    // 3. Flowing lower hair secondary sway patches.
    let hair_dx = rt.hair_spring.x;
    let hair_dy = rt.hair_spring.y;
    if hair_dx.abs() + hair_dy.abs() > 1e-4 {
        for patch in [&rig.hair_left, &rig.hair_right] {
            let mut h_src = [(0.0f32, 0.0f32); HAIR_VERTS];
            let mut h_dst = [(0.0f32, 0.0f32); HAIR_VERTS];
            for i in 0..HAIR_VERTS {
                let u = patch.u[i];
                let v = patch.v[i];
                let w = patch.w[i];
                h_src[i] = ((u as f32) * rw, (v as f32) * rh);
                h_dst[i] = (
                    base_ox + ((u + hair_dx * w) as f32) * rw,
                    base_oy + ((v + hair_dy * w) as f32) * rh,
                );
            }
            for &[a, b, c] in &patch.active_tris {
                p = draw_textured_tri(
                    p,
                    [h_src[a], h_src[b], h_src[c]],
                    [h_dst[a], h_dst[b], h_dst[c]],
                    rw,
                    rh,
                );
            }
        }
    }

    // 3b. Soft edge feathering so the portrait blends seamlessly into the studio stage background.
    let fade_w = (rw * 0.075).clamp(16.0, 36.0);
    let left_fade = linear_grad(
        base_ox,
        0.0,
        base_ox + fade_w,
        0.0,
        &[(0.0, rgba(233, 245, 241, 255)), (1.0, rgba(233, 245, 241, 0))],
    );
    let right_fade = linear_grad(
        base_ox + rw - fade_w,
        0.0,
        base_ox + rw,
        0.0,
        &[(0.0, rgba(233, 245, 241, 0)), (1.0, rgba(233, 245, 241, 255))],
    );
    p = p
        .fill_style(left_fade)
        .fill_rect(base_ox - 2.0, 0.0, fade_w + 2.0, view_h)
        .fill_style(right_fade)
        .fill_rect(base_ox + rw - fade_w, 0.0, fade_w + 2.0, view_h);

    if !show_mesh {
        return p;
    }

    // 4. Optional Live2D FEM cage + displacement vectors overlay.
    p = p
        .save()
        .stroke_color(rgba(0x00, 0x69, 0x4E, 0x72))
        .line_width(1.0)
        .begin_path();
    for gy in 0..TORSO_ROWS {
        for gx in 0..TORSO_COLS {
            let (x, y) = torso_dst[gy * TORSO_COLS + gx];
            if gx == 0 {
                p = p.move_to(x, y);
            } else {
                p = p.line_to(x, y);
            }
        }
    }
    for gx in 0..TORSO_COLS {
        for gy in 0..TORSO_ROWS {
            let (x, y) = torso_dst[gy * TORSO_COLS + gx];
            if gy == 0 {
                p = p.move_to(x, y);
            } else {
                p = p.line_to(x, y);
            }
        }
    }
    p = p.stroke();

    p = p
        .line_cap(LineCap::Round)
        .line_join(LineJoin::Round)
        .line_width(2.2);
    for (ax, off) in [(ANCHOR_R_X, off_r), (ANCHOR_L_X, off_l)] {
        let x0 = base_ox + (ax as f32) * rw;
        let y0 = base_oy + (ANCHOR_Y as f32) * rh;
        let x1 = x0 + (off[0] as f32) * rw * 2.5;
        let y1 = y0 + (off[1] as f32) * rh * 2.5;
        p = p
            .stroke_color(rgba(0xFF, 0x8C, 0x00, 0xEB))
            .begin_path()
            .move_to(x0, y0)
            .line_to(x1, y1)
            .stroke()
            .fill_color(rgba(0x00, 0x7A, 0x5E, 0xFF))
            .begin_path()
            .arc(x0, y0, 4.2, 0.0, 2.0 * std::f32::consts::PI)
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
    let hud_x = 12.0f32;
    let hud_y = 12.0f32;
    let hud_h = 26.0f32;
    let hud_w = ((label.chars().count() as f32) * 6.75 + 20.0).min((view_w - 24.0).max(120.0));
    p.fill_color(rgba(255, 255, 255, 232))
        .fill_rect(hud_x, hud_y, hud_w, hud_h)
        .stroke_color(rgba(0x00, 0x69, 0x4E, 0x44))
        .line_width(1.0)
        .stroke_rect(bounds(hud_x, hud_y, hud_w, hud_h))
        .font("600 11px monospace")
        .fill_color(rgba(0x00, 0x4C, 0x39, 0xFF))
        .fill_text(&label, hud_x + 10.0, hud_y + 17.0)
        .restore()
}
