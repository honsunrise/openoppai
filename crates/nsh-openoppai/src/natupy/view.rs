//! Interactive 60 FPS 3D surface-mesh visualization component `<NatuPyView />` for NatuPy.
//!
//! Renders left and right 19-point reduced-order FEM breast surfaces in real time on native
//! `canvas(Painter)` with depth-sorted shaded triangles, displacement heat-map coloring,
//! thorax reference frame, `N3` tip motion trail, and pointer-drag 3D orbit camera.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::rc::Rc;

use nsh_core::TouchPhase;
use nsh_core::canvas::{CanvasGradient, LineCap, LineJoin};
use nsh_core::color::{Hsla, Rgba};
use nsh_core::element::{
    Accessible, Bounds, Event, Interactive, IntoElement, JsError, JsObject, MouseEvent, Painter,
    ParentElement, Points, PressEvent, Prop, Props, Scope, Signal, Styled, TouchEvent, canvas, component,
    effect, methods, next_frame, signal, spawn, view,
};
use nsh_core::geometry::{Percentage, Point};
use openoppai::OpenOppaiError;
use openoppai::natupy::subdiv::{MAX_SUBDIVISION, mesh_for_level};
use openoppai::natupy::{AT_REST, BreastSide, Condition, SwayModel, arm_swing, drive_from_poses};
use serde::{Deserialize, Serialize};

use crate::bridge::to_js_error;

const DEFAULT_W: f32 = 880.0;
const DEFAULT_H: f32 = 420.0;
const TRAIL_LEN: usize = 72;
const SIM_FPS: f64 = 60.0;
const SIM_DT: f64 = 1.0 / SIM_FPS;

/// Live telemetry summary emitted by [`NatuPyView`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsObject)]
pub struct NatuPyTelemetry {
    /// Current `N3` tip displacement in millimetres `[x, y, z]`.
    pub n3_disp_mm: Vec<f64>,
    /// Peak-to-peak vertical `N3` range over recent trail window in millimetres.
    pub n3_vertical_range_mm: f64,
    /// Instantaneous maximum displacement magnitude across all 19 points in millimetres.
    pub max_disp_mm: f64,
    /// Number of stepped simulation frames.
    pub frame: u64,
}

/// Props for the [`NatuPyView`] 3D visualization component.
#[derive(Clone, Debug, PartialEq, Props)]
pub struct NatuPyViewProps {
    /// Single-breast volume in `mL` (must be one of `VOLUMES_ML`, default `400.0`).
    #[prop(default = 400.0)]
    pub volume_ml: Prop<f64>,
    /// Garment support condition: `"none"`, `"bra"`, `"sports"`, or `"bikini"` (default `"bra"`).
    #[prop(default = "bra".to_owned())]
    pub condition: Prop<String>,
    /// Must be `true` to run the adult-only NatuPy model.
    #[prop(default = false)]
    pub adult: Prop<bool>,
    /// Built-in thorax motion preset: `"run"`, `"bounce"`, `"dance"`, or `"idle"` (default `"run"`).
    #[prop(default = "run".to_owned())]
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
    /// Render both left and right mirrored surfaces simultaneously (default `true`).
    #[prop(default = true)]
    pub dual_side: Prop<bool>,
    /// Initial horizontal camera orbit angle in radians (default `0.42`).
    #[prop(default = 0.42)]
    pub yaw: Prop<f64>,
    /// Initial vertical camera orbit angle in radians (default `-0.14`).
    #[prop(default = -0.14)]
    pub pitch: Prop<f64>,
    /// Interpolating Loop subdivision level `0..=3` (default `2`: 416 triangles per side / 832 dual-side).
    #[prop(default = 2)]
    pub subdivision: Prop<u32>,
    /// Draw subdivided triangle wireframe edges instead of smooth contour ribs (default `false`).
    #[prop(default = false)]
    pub wireframe: Prop<bool>,
}

/// Events emitted by [`NatuPyView`].
#[derive(Clone, Debug, PartialEq, Event)]
pub enum NatuPyViewEvent {
    /// Periodic telemetry update (~6 Hz while playing, or after manual impulse/reset).
    Telemetry {
        /// Latest telemetry snapshot.
        telemetry: NatuPyTelemetry,
    },
    /// Configuration or model instantiation error.
    Error {
        /// Error description.
        message: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MotionPreset {
    Run,
    Bounce,
    Dance,
    Idle,
}

impl MotionPreset {
    fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "bounce" | "jump" => Self::Bounce,
            "dance" => Self::Dance,
            "idle" | "rest" => Self::Idle,
            _ => Self::Run,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Run => "Run 60fps",
            Self::Bounce => "Vertical Bounce",
            Self::Dance => "Sway Dance",
            Self::Idle => "Idle (Impulse)",
        }
    }
}

struct MotionCycle {
    preset: MotionPreset,
    drives: Vec<[f64; 9]>,
    arms: Vec<f64>,
}

impl MotionCycle {
    fn build(preset: MotionPreset) -> Self {
        match preset {
            MotionPreset::Idle => Self {
                preset,
                drives: vec![AT_REST],
                arms: vec![0.0],
            },
            MotionPreset::Run => {
                let n = 36usize;
                let mut positions = Vec::with_capacity(n);
                let mut rotations = Vec::with_capacity(n);
                let mut arms = Vec::with_capacity(n);
                for i in 0..n {
                    let phase = 2.0 * PI * (i as f64) / (n as f64);
                    positions.push([
                        0.012 * phase.sin(),
                        0.044 * (2.0 * phase).sin(),
                        0.016 * phase.cos(),
                    ]);
                    let yaw = 0.11 * phase.sin();
                    let pitch = 0.045 * (2.0 * phase).cos();
                    let (cy, sy) = (yaw.cos(), yaw.sin());
                    let (cp, sp) = (pitch.cos(), pitch.sin());
                    rotations.push([[cy, sy * sp, sy * cp], [0.0, cp, -sp], [-sy, cy * sp, cy * cp]]);
                    arms.push(arm_swing(32.0 * phase.sin(), -32.0 * phase.sin()));
                }
                let drives =
                    drive_from_poses(&positions, &rotations, SIM_FPS, true).unwrap_or_else(|_| vec![AT_REST]);
                Self { preset, drives, arms }
            },
            MotionPreset::Bounce => {
                let n = 30usize;
                let mut positions = Vec::with_capacity(n);
                let mut rotations = Vec::with_capacity(n);
                let mut arms = Vec::with_capacity(n);
                for i in 0..n {
                    let phase = 2.0 * PI * (i as f64) / (n as f64);
                    positions.push([0.0, 0.052 * phase.sin(), 0.008 * phase.cos()]);
                    let pitch = 0.03 * phase.cos();
                    let (cp, sp) = (pitch.cos(), pitch.sin());
                    rotations.push([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]]);
                    arms.push(0.0);
                }
                let drives =
                    drive_from_poses(&positions, &rotations, SIM_FPS, true).unwrap_or_else(|_| vec![AT_REST]);
                Self { preset, drives, arms }
            },
            MotionPreset::Dance => {
                let n = 48usize;
                let mut positions = Vec::with_capacity(n);
                let mut rotations = Vec::with_capacity(n);
                let mut arms = Vec::with_capacity(n);
                for i in 0..n {
                    let phase = 2.0 * PI * (i as f64) / (n as f64);
                    positions.push([
                        0.035 * phase.sin(),
                        0.022 * (2.0 * phase).sin(),
                        0.012 * (2.0 * phase).cos(),
                    ]);
                    let yaw = 0.18 * phase.sin();
                    let roll = 0.07 * phase.cos();
                    let (cy, sy) = (yaw.cos(), yaw.sin());
                    let (cr, sr) = (roll.cos(), roll.sin());
                    rotations.push([[cy * cr, -cy * sr, sy], [sr, cr, 0.0], [-sy * cr, sy * sr, cy]]);
                    arms.push(arm_swing(20.0 * phase.cos(), -15.0 * phase.sin()));
                }
                let drives =
                    drive_from_poses(&positions, &rotations, SIM_FPS, true).unwrap_or_else(|_| vec![AT_REST]);
                Self { preset, drives, arms }
            },
        }
    }
}

struct DrawTri {
    depth: f32,
    pts: [(f32, f32); 3],
    fill: Hsla,
}

#[derive(Default)]
struct PaintScratch {
    sub_pos: Vec<[f64; 3]>,
    sub_disp: Vec<f64>,
    view_pts: Vec<[f64; 3]>,
    proj: Vec<(f32, f32, f64)>,
    vnorm: Vec<[f64; 3]>,
    tris: Vec<DrawTri>,
    dots: Vec<(f32, f32, bool)>,
    iso_points: Vec<(f32, f32)>,
    iso_lens: Vec<usize>,
    wire_edges: Vec<((f32, f32), (f32, f32))>,
}

struct NatuPyRuntime {
    left: Option<SwayModel>,
    right: Option<SwayModel>,
    left_disp: Option<[[f64; 3]; 19]>,
    right_disp: Option<[[f64; 3]; 19]>,
    left_pos: Option<[[f64; 3]; 19]>,
    right_pos: Option<[[f64; 3]; 19]>,
    n3_trail_l: VecDeque<[f64; 3]>,
    n3_y_window: VecDeque<f64>,
    cycle: MotionCycle,
    cycle_idx: usize,
    frame: u64,
    next_telemetry_frame: u64,
    accum_sec: f64,
    impulse_ticks: u32,
    settled: bool,
    dual_side: bool,
    subdivision: u32,
    wireframe: bool,
    yaw: f64,
    pitch: f64,
    dragging: bool,
    last_drag: (f64, f64),
    error: Option<String>,
    volume_ml: f64,
    condition: String,
    scratch: PaintScratch,
}

impl NatuPyRuntime {
    fn new(yaw: f64, pitch: f64, dual_side: bool, subdivision: u32, wireframe: bool) -> Self {
        Self {
            left: None,
            right: None,
            left_disp: None,
            right_disp: None,
            left_pos: None,
            right_pos: None,
            n3_trail_l: VecDeque::with_capacity(TRAIL_LEN),
            n3_y_window: VecDeque::with_capacity(TRAIL_LEN),
            cycle: MotionCycle::build(MotionPreset::Run),
            cycle_idx: 0,
            frame: 0,
            next_telemetry_frame: 10,
            accum_sec: 0.0,
            impulse_ticks: 0,
            settled: false,
            dual_side,
            subdivision: subdivision.min(MAX_SUBDIVISION),
            wireframe,
            yaw,
            pitch,
            dragging: false,
            last_drag: (0.0, 0.0),
            error: None,
            volume_ml: 400.0,
            condition: "bra".to_owned(),
            scratch: PaintScratch::default(),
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
        self.left_pos = Some(left.rest_coords());
        self.right_pos = Some(right.rest_coords());
        self.left_disp = None;
        self.right_disp = None;
        self.left = Some(left);
        self.right = Some(right);
        self.n3_trail_l.clear();
        self.n3_y_window.clear();
        self.cycle_idx = 0;
        self.frame = 0;
        self.next_telemetry_frame = 10;
        self.settled = self.cycle.preset == MotionPreset::Idle && self.impulse_ticks == 0;
        self.error = None;
        self.volume_ml = volume_ml;
        self.condition = cond.as_str().to_owned();
        Ok(())
    }

    fn set_motion(&mut self, preset: MotionPreset) {
        if self.cycle.preset != preset {
            self.cycle = MotionCycle::build(preset);
            self.cycle_idx = 0;
            self.n3_trail_l.clear();
            self.n3_y_window.clear();
            self.settled =
                preset == MotionPreset::Idle && self.impulse_ticks == 0 && self.left_disp.is_none();
        }
    }

    fn step_once(&mut self) -> bool {
        if self.settled {
            return false;
        }
        let Some(left) = self.left.as_mut() else {
            return false;
        };
        let mut drive = self.cycle.drives[self.cycle_idx % self.cycle.drives.len()];
        let arm = self.cycle.arms[self.cycle_idx % self.cycle.arms.len()];
        if self.impulse_ticks > 0 {
            let phase = f64::from(self.impulse_ticks) / 14.0;
            drive[1] -= 18.0 * (phase * PI).sin();
            self.impulse_ticks -= 1;
        }
        self.cycle_idx = (self.cycle_idx + 1) % self.cycle.drives.len();
        self.frame = self.frame.saturating_add(1);

        let mut peak_disp_m = 0.0f64;
        if let Ok((dl, pl)) = left.step_coords(SIM_DT, drive, arm) {
            let tip = pl[14];
            if self.n3_trail_l.len() >= TRAIL_LEN {
                self.n3_trail_l.pop_front();
            }
            self.n3_trail_l.push_back(tip);
            if self.n3_y_window.len() >= TRAIL_LEN {
                self.n3_y_window.pop_front();
            }
            self.n3_y_window.push_back(dl[14][1]);
            for p in &dl {
                peak_disp_m = peak_disp_m.max(p[0].abs().max(p[1].abs()).max(p[2].abs()));
            }
            self.left_disp = Some(dl);
            self.left_pos = Some(pl);
        }
        if let Some(right) = self.right.as_mut()
            && let Ok((dr, pr)) = right.step_coords(SIM_DT, drive, arm)
        {
            for p in &dr {
                peak_disp_m = peak_disp_m.max(p[0].abs().max(p[1].abs()).max(p[2].abs()));
            }
            self.right_pos = Some(pr);
            self.right_disp = Some(dr);
        }
        if self.cycle.preset == MotionPreset::Idle && self.impulse_ticks == 0 && peak_disp_m < 2e-5 {
            self.settled = true;
        }
        true
    }

    fn telemetry(&self) -> NatuPyTelemetry {
        let (n3_disp_mm, max_disp_mm) = match &self.left_disp {
            Some(disp) => {
                let n3 = disp[14];
                let max_d = disp
                    .iter()
                    .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() * 1000.0)
                    .fold(0.0f64, f64::max);
                (vec![n3[0] * 1000.0, n3[1] * 1000.0, n3[2] * 1000.0], max_d)
            },
            None => (vec![0.0, 0.0, 0.0], 0.0),
        };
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
            n3_disp_mm,
            n3_vertical_range_mm: range_mm,
            max_disp_mm,
            frame: self.frame,
        }
    }
}

/// Imperative ref API for [`NatuPyView`].
#[derive(Clone)]
pub struct NatuPyViewApi {
    runtime: Rc<RefCell<NatuPyRuntime>>,
    revision: Signal<u64>,
    scope: Scope<NatuPyViewEvent>,
}

#[methods]
impl NatuPyViewApi {
    /// Sets the 3D orbit camera angles (`yaw` and `pitch` in radians).
    pub fn set_camera(&self, yaw: f64, pitch: f64) -> Result<(), JsError> {
        if !yaw.is_finite() || !pitch.is_finite() {
            return Err(to_js_error(OpenOppaiError::InvalidArgument(
                "yaw and pitch must be finite".to_owned(),
            )));
        }
        {
            let mut rt = self.runtime.borrow_mut();
            rt.yaw = yaw;
            rt.pitch = pitch.clamp(-1.1, 1.1);
        }
        self.revision.update(|r| *r = r.wrapping_add(1));
        Ok(())
    }

    /// Injects a short vertical thorax impulse (useful in `idle` mode or mid-cycle).
    pub fn trigger_impulse(&self) {
        {
            let mut rt = self.runtime.borrow_mut();
            rt.impulse_ticks = 14;
            rt.settled = false;
        }
        self.revision.update(|r| *r = r.wrapping_add(1));
    }

    /// Resets dynamic model states and clears the motion trail.
    pub fn reset(&self) {
        let telemetry = {
            let mut rt = self.runtime.borrow_mut();
            if let Some(m) = rt.left.as_mut() {
                m.reset();
                rt.left_pos = Some(m.rest_coords());
            }
            if let Some(m) = rt.right.as_mut() {
                m.reset();
                rt.right_pos = Some(m.rest_coords());
            }
            rt.left_disp = None;
            rt.right_disp = None;
            rt.n3_trail_l.clear();
            rt.n3_y_window.clear();
            rt.cycle_idx = 0;
            rt.frame = 0;
            rt.next_telemetry_frame = 10;
            rt.impulse_ticks = 0;
            rt.settled = rt.cycle.preset == MotionPreset::Idle;
            rt.telemetry()
        };
        self.revision.update(|r| *r = r.wrapping_add(1));
        self.scope.emit(NatuPyViewEvent::Telemetry { telemetry });
    }

    /// Returns the latest simulation telemetry.
    pub fn telemetry(&self) -> NatuPyTelemetry {
        self.runtime.borrow().telemetry()
    }
}

/// Real-time 60 FPS 3D visualization component for NatuPy reduced-order FEM breast physics.
#[component(methods = NatuPyViewApi)]
pub fn NatuPyView(props: NatuPyViewProps, cx: Scope<NatuPyViewEvent>) -> impl IntoElement {
    let runtime = Rc::new(RefCell::new(NatuPyRuntime::new(
        props.yaw.get_untracked(),
        props.pitch.get_untracked(),
        props.dual_side.get_untracked(),
        props.subdivision.get_untracked(),
        props.wireframe.get_untracked(),
    )));
    let revision = signal(0u64);
    let layout_size: Signal<Option<(f32, f32)>> = signal(None);

    cx.methods(NatuPyViewApi {
        runtime: Rc::clone(&runtime),
        revision,
        scope: cx,
    });

    // Rebuild models when volume, condition, or adult confirmation changes.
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
                cx_cfg.emit(NatuPyViewEvent::Error { message });
            }
        });
    }

    // Live-tune softness & damping without resetting motion; also recover if initial build failed.
    {
        let rt_tune = Rc::clone(&runtime);
        let vol_prop = props.volume_ml;
        let cond_prop = props.condition;
        let adult_prop = props.adult;
        let soft_prop = props.softness;
        let damp_prop = props.damping;
        let cx_tune = cx;
        effect(move || {
            let soft = soft_prop.get();
            let damp = damp_prop.get();
            let mut recovered = false;
            let err = {
                let mut rt = rt_tune.borrow_mut();
                if rt.left.is_none() {
                    let vol = vol_prop.get_untracked();
                    let cond = cond_prop.get_untracked();
                    let adult = adult_prop.get_untracked();
                    match rt.rebuild_models(vol, &cond, adult, soft, damp) {
                        Ok(()) => {
                            recovered = true;
                            None
                        },
                        Err(msg) => {
                            rt.error = Some(msg.clone());
                            Some(msg)
                        },
                    }
                } else {
                    let mut res = Ok(());
                    if let Some(m) = rt.left.as_mut() {
                        res = res.and_then(|()| m.tune(Some(soft), Some(damp)));
                    }
                    if let Some(m) = rt.right.as_mut() {
                        res = res.and_then(|()| m.tune(Some(soft), Some(damp)));
                    }
                    res.err().map(|e| e.to_string())
                }
            };
            if recovered {
                revision.update(|r| *r = r.wrapping_add(1));
            }
            if let Some(message) = err {
                cx_tune.emit(NatuPyViewEvent::Error { message });
            }
        });
    }

    // Sync motion preset, dual-side toggle, mesh detail, and wireframe without resetting camera orbit.
    {
        let rt_view = Rc::clone(&runtime);
        let motion_prop = props.motion;
        let dual_prop = props.dual_side;
        let subdiv_prop = props.subdivision;
        let wire_prop = props.wireframe;
        effect(move || {
            let preset = MotionPreset::parse(&motion_prop.get());
            let dual = dual_prop.get();
            let subdiv = subdiv_prop.get().min(MAX_SUBDIVISION);
            let wire = wire_prop.get();
            {
                let mut rt = rt_view.borrow_mut();
                rt.set_motion(preset);
                rt.dual_side = dual;
                rt.subdivision = subdiv;
                rt.wireframe = wire;
            }
            revision.update(|r| *r = r.wrapping_add(1));
        });
    }

    // Sync explicit camera orbit props independently so display toggles preserve user drag angles.
    {
        let rt_cam = Rc::clone(&runtime);
        let yaw_prop = props.yaw;
        let pitch_prop = props.pitch;
        effect(move || {
            let yaw = yaw_prop.get();
            let pitch = pitch_prop.get();
            {
                let mut rt = rt_cam.borrow_mut();
                if yaw.is_finite() {
                    rt.yaw = yaw;
                }
                if pitch.is_finite() {
                    rt.pitch = pitch.clamp(-1.1, 1.1);
                }
            }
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
                            rt.next_telemetry_frame = (rt.frame / 10 + 1) * 10;
                            emit_telemetry = Some(rt.telemetry());
                        }
                    }
                }
                if stepped {
                    revision.update(|r| *r = r.wrapping_add(1));
                }
                if let Some(telemetry) = emit_telemetry {
                    cx_loop.emit(NatuPyViewEvent::Telemetry { telemetry });
                }
            }
        });
    }

    let rt_paint = Rc::clone(&runtime);
    let stage = canvas(move || {
        let _rev = revision.get();
        let (w, h) = layout_size.get().unwrap_or((DEFAULT_W, DEFAULT_H));
        let mut rt = rt_paint.borrow_mut();
        paint_natupy_3d(&mut rt, w, h)
    })
    .size_full();

    let rt_down = Rc::clone(&runtime);
    let rt_move = Rc::clone(&runtime);
    let rt_up = Rc::clone(&runtime);
    let rt_leave = Rc::clone(&runtime);
    let rt_touch = Rc::clone(&runtime);

    view()
        .size_full()
        .relative()
        .overflow_hidden()
        .label("NatuPy 3D FEM Visualizer")
        .on_layout(move |bounds: &Bounds<Points>| {
            let w = bounds.size.width.0;
            let h = bounds.size.height.0;
            if w > 1.0 && h > 1.0 && layout_size.get_untracked() != Some((w, h)) {
                layout_size.set(Some((w, h)));
            }
        })
        .on_press_down(move |ev: &PressEvent| {
            let mut rt = rt_down.borrow_mut();
            rt.dragging = true;
            rt.last_drag = (f64::from(ev.position.x.0), f64::from(ev.position.y.0));
        })
        .on_mouse_move(move |ev: &MouseEvent| {
            let mut changed = false;
            {
                let mut rt = rt_move.borrow_mut();
                if rt.dragging {
                    if ev.pressed_button.is_none() {
                        rt.dragging = false;
                    } else {
                        let nx = f64::from(ev.position.x.0);
                        let ny = f64::from(ev.position.y.0);
                        let dx = nx - rt.last_drag.0;
                        let dy = ny - rt.last_drag.1;
                        rt.last_drag = (nx, ny);
                        rt.yaw += dx * 0.008;
                        rt.pitch = (rt.pitch + dy * 0.008).clamp(-1.1, 1.1);
                        changed = true;
                    }
                }
            }
            if changed {
                revision.update(|r| *r = r.wrapping_add(1));
            }
        })
        .on_mouse_up(move |_ev: &MouseEvent| {
            rt_up.borrow_mut().dragging = false;
        })
        .on_mouse_leave(move |_ev: &MouseEvent| {
            rt_leave.borrow_mut().dragging = false;
        })
        .on_touch(move |ev: &TouchEvent| {
            if matches!(ev.phase, TouchPhase::End | TouchPhase::Cancel) {
                rt_touch.borrow_mut().dragging = false;
            }
        })
        .child(stage)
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

/// Maps displacement magnitude `0..=38 mm` to a scientific contour hue (emerald -> cyan -> amber -> coral).
fn heat_color(disp_mm: f64, shade: f64, alpha: f32) -> Hsla {
    let t = (disp_mm / 38.0).clamp(0.0, 1.0);
    let hue = (158.0 - 148.0 * t) / 360.0;
    let light = (0.34 + 0.30 * shade.clamp(0.0, 1.0)) as f32;
    Hsla {
        h: hue as f32,
        s: 0.78,
        l: light,
        a: alpha,
    }
}

/// Quantized Blinn-Phong shaded displacement color enabling consecutive-triangle path batching.
fn heat_color_lit(disp_mm: f64, normal: [f64; 3], alpha: f32) -> Hsla {
    let key = [-0.36, 0.56, 0.746];
    let fill = [0.60, -0.24, 0.763];
    let half = [-0.20, 0.31, 0.929];

    let ndotl = (normal[0] * key[0] + normal[1] * key[1] + normal[2] * key[2]).max(0.0);
    let fill_l = (normal[0] * fill[0] + normal[1] * fill[1] + normal[2] * fill[2]).max(0.0);
    let back_l = (-(normal[0] * key[0] + normal[1] * key[1] + normal[2] * key[2])).max(0.0);
    let spec = (normal[0] * half[0] + normal[1] * half[1] + normal[2] * half[2])
        .max(0.0)
        .powf(22.0);
    let rim = (1.0 - normal[2].abs()).clamp(0.0, 1.0).powf(2.4);

    let t = (disp_mm / 38.0).clamp(0.0, 1.0);
    let hue_q = ((158.0 - 148.0 * t) / 4.0).round() * 4.0 / 360.0;
    let light_raw =
        (0.20 + 0.42 * ndotl + 0.14 * fill_l + 0.08 * back_l + 0.24 * spec + 0.07 * rim).clamp(0.16, 0.88);
    let light_q = (light_raw * 36.0).round() / 36.0;
    let sat_q = ((0.76 - 0.18 * spec).clamp(0.45, 0.82) * 12.0).round() / 12.0;
    Hsla {
        h: hue_q as f32,
        s: sat_q as f32,
        l: light_q as f32,
        a: alpha,
    }
}

/// Expands a 2D triangle slightly away from its centroid so adjacent fills have zero AA seam gaps
/// without requiring an extra `stroke()` call per triangle.
#[inline]
fn expand_triangle(pts: [(f32, f32); 3], pad_px: f32) -> [(f32, f32); 3] {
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

#[inline]
fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
    [v[0] / len, v[1] / len, v[2] / len]
}

struct Camera3D {
    cx: f64,
    cy: f64,
    focal: f64,
    dist: f64,
    cyaw: f64,
    syaw: f64,
    cpitch: f64,
    spitch: f64,
    center: [f64; 3],
}

impl Camera3D {
    fn new(w: f32, h: f32, yaw: f64, pitch: f64, dual: bool) -> Self {
        let min_dim = f64::from(w.min(h));
        Self {
            cx: f64::from(w) * 0.5,
            cy: f64::from(h) * 0.52,
            focal: min_dim * 2.55,
            dist: if dual { 0.86 } else { 0.66 },
            cyaw: yaw.cos(),
            syaw: yaw.sin(),
            cpitch: pitch.cos(),
            spitch: pitch.sin(),
            center: [if dual { 0.0 } else { 0.08 }, 0.025, 0.07],
        }
    }

    fn transform(&self, p: [f64; 3]) -> [f64; 3] {
        let x = p[0] - self.center[0];
        let y = p[1] - self.center[1];
        let z = p[2] - self.center[2];
        // Rotate around Y (yaw), then X (pitch).
        let x1 = x * self.cyaw + z * self.syaw;
        let z1 = -x * self.syaw + z * self.cyaw;
        let y2 = y * self.cpitch - z1 * self.spitch;
        let z2 = y * self.spitch + z1 * self.cpitch;
        [x1, y2, z2]
    }

    fn project(&self, p: [f64; 3]) -> (f32, f32, f64) {
        let [x, y, z] = self.transform(p);
        let depth = (self.dist - z).max(0.15);
        let s = self.focal / depth;
        ((self.cx + x * s) as f32, (self.cy - y * s) as f32, depth)
    }
}

fn paint_natupy_3d(rt: &mut NatuPyRuntime, w: f32, h: f32) -> Painter {
    let mut p = Painter::new()
        .fill_color(rgba(0x0B, 0x13, 0x1A, 0xFF))
        .fill_rect(0.0, 0.0, w, h);

    if let Some(err) = &rt.error {
        return p
            .font("600 14px sans-serif")
            .fill_color(rgba(0xFF, 0x8A, 0x7A, 0xFF))
            .fill_text(err, 20.0, h * 0.5);
    }

    let cam = Camera3D::new(w, h, rt.yaw, rt.pitch, rt.dual_side);

    // Draw 3D thorax reference grid on z = 0.02 plane (chest wall) and midline sternum axis.
    p = p
        .save()
        .stroke_color(rgba(0x38, 0x9C, 0x88, 0x38))
        .line_width(1.0)
        .begin_path();
    for gx in -4..=4 {
        let x = (gx as f64) * 0.045;
        let (x0, y0, _) = cam.project([x, -0.07, 0.02]);
        let (x1, y1, _) = cam.project([x, 0.12, 0.02]);
        p = p.move_to(x0, y0).line_to(x1, y1);
    }
    for gy in -2..=4 {
        let y = -0.04 + (gy as f64) * 0.035;
        let (x0, y0, _) = cam.project([-0.18, y, 0.02]);
        let (x1, y1, _) = cam.project([0.18, y, 0.02]);
        p = p.move_to(x0, y0).line_to(x1, y1);
    }
    let (mx0, my0, _) = cam.project([0.0, -0.07, 0.02]);
    let (mx1, my1, _) = cam.project([0.0, 0.12, 0.02]);
    p = p
        .stroke()
        .stroke_color(rgba(0x64, 0xE2, 0xB7, 0x66))
        .line_width(1.5)
        .begin_path()
        .move_to(mx0, my0)
        .line_to(mx1, my1)
        .stroke()
        .restore();

    let mesh = mesh_for_level(rt.subdivision);
    let dual_side = rt.dual_side;
    let wireframe = rt.wireframe;
    let active_side_count = if dual_side { 2 } else { 1 };
    let total_tris = mesh.triangles.len() * active_side_count;

    let left_pos = rt.left_pos;
    let left_disp = rt.left_disp;
    let right_pos = dual_side.then_some(rt.right_pos).flatten();
    let right_disp = dual_side.then_some(rt.right_disp).flatten();
    let sides = [(left_pos, left_disp, 1.0), (right_pos, right_disp, -1.0)];

    let scratch = &mut rt.scratch;
    scratch.tris.clear();
    scratch.tris.reserve(total_tris);
    scratch.dots.clear();
    scratch.iso_points.clear();
    scratch.iso_lens.clear();
    scratch.wire_edges.clear();

    for (pos_opt, disp_opt, side_sign) in sides {
        let Some(control_pos) = pos_opt else {
            continue;
        };
        let control_disp: [f64; 19] = std::array::from_fn(|i| match disp_opt {
            Some(d) => (d[i][0] * d[i][0] + d[i][1] * d[i][1] + d[i][2] * d[i][2]).sqrt() * 1000.0,
            None => 0.0,
        });

        mesh.evaluate_into(&control_pos, &control_disp, &mut scratch.sub_pos, &mut scratch.sub_disp);
        let vert_count = scratch.sub_pos.len();

        scratch.view_pts.clear();
        scratch.proj.clear();
        scratch.view_pts.reserve(vert_count);
        scratch.proj.reserve(vert_count);
        for &p3 in &scratch.sub_pos {
            let vp = cam.transform(p3);
            let depth = (cam.dist - vp[2]).max(0.15);
            let s = cam.focal / depth;
            scratch.view_pts.push(vp);
            scratch
                .proj
                .push(((cam.cx + vp[0] * s) as f32, (cam.cy - vp[1] * s) as f32, depth));
        }

        scratch.vnorm.clear();
        scratch.vnorm.resize(vert_count, [0.0; 3]);
        for &[a, b, c] in &mesh.triangles {
            let pa = scratch.view_pts[a];
            let pb = scratch.view_pts[b];
            let pc = scratch.view_pts[c];
            let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let fn_raw = [
                (ab[1] * ac[2] - ab[2] * ac[1]) * side_sign,
                (ab[2] * ac[0] - ab[0] * ac[2]) * side_sign,
                (ab[0] * ac[1] - ab[1] * ac[0]) * side_sign,
            ];
            for idx in [a, b, c] {
                scratch.vnorm[idx][0] += fn_raw[0];
                scratch.vnorm[idx][1] += fn_raw[1];
                scratch.vnorm[idx][2] += fn_raw[2];
            }
        }
        for n in &mut scratch.vnorm {
            *n = normalize3(*n);
        }

        for &[a, b, c] in &mesh.triangles {
            let avg_n = normalize3([
                scratch.vnorm[a][0] + scratch.vnorm[b][0] + scratch.vnorm[c][0],
                scratch.vnorm[a][1] + scratch.vnorm[b][1] + scratch.vnorm[c][1],
                scratch.vnorm[a][2] + scratch.vnorm[b][2] + scratch.vnorm[c][2],
            ]);
            let avg_disp = (scratch.sub_disp[a] + scratch.sub_disp[b] + scratch.sub_disp[c]) * (1.0 / 3.0);
            let avg_depth =
                ((scratch.proj[a].2 + scratch.proj[b].2 + scratch.proj[c].2) * (1.0 / 3.0)) as f32;
            let raw_pts = [
                (scratch.proj[a].0, scratch.proj[a].1),
                (scratch.proj[b].0, scratch.proj[b].1),
                (scratch.proj[c].0, scratch.proj[c].1),
            ];
            let pts = if wireframe {
                raw_pts
            } else {
                expand_triangle(raw_pts, 0.42)
            };
            scratch.tris.push(DrawTri {
                depth: avg_depth,
                pts,
                fill: heat_color_lit(avg_disp, avg_n, 0.94),
            });
        }

        if wireframe {
            for &(u, v) in &mesh.unique_edges {
                scratch
                    .wire_edges
                    .push(((scratch.proj[u].0, scratch.proj[u].1), (scratch.proj[v].0, scratch.proj[v].1)));
            }
        } else {
            for poly in &mesh.iso_polylines {
                scratch.iso_lens.push(poly.len());
                for &idx in poly {
                    scratch
                        .iso_points
                        .push((scratch.proj[idx].0, scratch.proj[idx].1));
                }
            }
        }

        for i in 0..19 {
            scratch.dots.push((scratch.proj[i].0, scratch.proj[i].1, i == 14));
        }
    }

    // Painter's algorithm (far -> near) with consecutive same-color path batching.
    scratch.tris.sort_unstable_by(|a, b| b.depth.total_cmp(&a.depth));
    p = p.save();
    let mut active_fill: Option<Hsla> = None;
    for tri in &scratch.tris {
        if active_fill != Some(tri.fill) {
            if active_fill.is_some() {
                p = p.fill();
            }
            active_fill = Some(tri.fill);
            p = p.fill_color(tri.fill).begin_path();
        }
        p = p
            .move_to(tri.pts[0].0, tri.pts[0].1)
            .line_to(tri.pts[1].0, tri.pts[1].1)
            .line_to(tri.pts[2].0, tri.pts[2].1);
    }
    if active_fill.is_some() {
        p = p.fill();
    }

    if wireframe {
        p = p
            .stroke_color(rgba(0xD8, 0xFF, 0xF2, 0x42))
            .line_width(0.65)
            .begin_path();
        for &((x0, y0), (x1, y1)) in &scratch.wire_edges {
            p = p.move_to(x0, y0).line_to(x1, y1);
        }
        p = p.stroke();
    } else if !scratch.iso_lens.is_empty() {
        p = p
            .stroke_color(rgba(0xDC, 0xFF, 0xF2, 0x2A))
            .line_width(0.85)
            .begin_path();
        let mut cursor = 0usize;
        for &len in &scratch.iso_lens {
            for idx in 0..len {
                let (x, y) = scratch.iso_points[cursor + idx];
                if idx == 0 {
                    p = p.move_to(x, y);
                } else {
                    p = p.line_to(x, y);
                }
            }
            cursor += len;
        }
        p = p.stroke();
    }
    p = p.restore();

    // Draw 19 surface keypoints in 2 batched paths (regular nodes + highlighted N3 tips).
    p = p.fill_color(rgba(0xB8, 0xFF, 0xDE, 0xA8)).begin_path();
    for &(x, y, is_tip) in &scratch.dots {
        if !is_tip {
            p = p
                .move_to(x + 1.8, y)
                .arc(x, y, 1.8, 0.0, 2.0 * std::f32::consts::PI);
        }
    }
    p = p.fill().fill_color(rgba(0xFF, 0xC8, 0x3D, 0xFF)).begin_path();
    for &(x, y, is_tip) in &scratch.dots {
        if is_tip {
            p = p
                .move_to(x + 4.4, y)
                .arc(x, y, 4.4, 0.0, 2.0 * std::f32::consts::PI);
        }
    }
    p = p.fill();

    // Draw N3 tip motion trail (left side).
    if rt.n3_trail_l.len() >= 2 {
        p = p
            .save()
            .line_cap(LineCap::Round)
            .line_join(LineJoin::Round)
            .stroke_color(rgba(0xFF, 0xC8, 0x3D, 0xCC))
            .line_width(2.0)
            .begin_path();
        for (idx, &pt3) in rt.n3_trail_l.iter().enumerate() {
            let (px, py, _) = cam.project(pt3);
            if idx == 0 {
                p = p.move_to(px, py);
            } else {
                p = p.line_to(px, py);
            }
        }
        p = p.stroke().restore();
    }

    // HUD overlay (model metadata + live displacement readout + orbit hint).
    let tel = rt.telemetry();
    let header = format!(
        "NatuPy 3D FEM · {} mL · {} · {} · {} tris",
        rt.volume_ml,
        rt.condition,
        rt.cycle.preset.label(),
        total_tris
    );
    let metrics = format!(
        "N3 range: {:.1} mm · N3 disp: ({:+.1}, {:+.1}, {:+.1}) mm · Peak: {:.1} mm",
        tel.n3_vertical_range_mm, tel.n3_disp_mm[0], tel.n3_disp_mm[1], tel.n3_disp_mm[2], tel.max_disp_mm
    );
    p = p
        .save()
        .font("600 13px sans-serif")
        .fill_color(rgba(0xE8, 0xFF, 0xF5, 0xF0))
        .fill_text(&header, 16.0, 24.0)
        .font("12px monospace")
        .fill_color(rgba(0x8C, 0xE5, 0xAE, 0xE8))
        .fill_text(&metrics, 16.0, 44.0)
        .font("11px sans-serif")
        .fill_color(rgba(0x94, 0xA3, 0xB8, 0xC8))
        .fill_text(
            "Drag to orbit 3D view · Loop subdivided FEM surface · yellow trail = N3 tip",
            16.0,
            h - 14.0,
        )
        .restore();

    // Compact displacement legend bar on bottom-right (single gradient fill).
    let bar_w = 110.0f32;
    let bar_x = (w - bar_w - 16.0).max(16.0);
    let bar_y = h - 24.0;
    let legend_grad = CanvasGradient::linear(
        Point::new(Points(bar_x), Points(bar_y)),
        Point::new(Points(bar_x + bar_w), Points(bar_y)),
    )
    .add_color_stop(Percentage(0.0), heat_color(0.0, 0.72, 0.95))
    .add_color_stop(Percentage(0.5), heat_color(19.0, 0.72, 0.95))
    .add_color_stop(Percentage(1.0), heat_color(38.0, 0.72, 0.95));
    p.fill_style(legend_grad)
        .fill_rect(bar_x, bar_y, bar_w, 8.0)
        .font("10px monospace")
        .fill_color(rgba(0xCB, 0xD5, 0xE1, 0xD0))
        .fill_text("0", bar_x, bar_y - 3.0)
        .fill_text("38mm", bar_x + bar_w - 28.0, bar_y - 3.0)
}
