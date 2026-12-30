//! Native Shell (`JsObject` / `JsError`) bridge types converting to and from `openoppai`.

use nsh_core::element::{JsError, JsObject};
use openoppai::OpenOppaiError;
use serde::{Deserialize, Serialize};

/// Converts an [`OpenOppaiError`] into a structured Native Shell [`JsError`].
pub(crate) fn to_js_error(err: OpenOppaiError) -> JsError {
    match err {
        OpenOppaiError::InvalidArgument(msg) | OpenOppaiError::NotAdult(msg) => {
            JsError::Range(msg).with_code("INVALID_ARG")
        },
        OpenOppaiError::CorruptData(msg) | OpenOppaiError::RenderFailed(msg) => {
            JsError::Error(msg).with_code("INTERNAL")
        },
        other => JsError::Error(other.to_string()).with_code("INTERNAL"),
    }
}

/// Configuration parameters for the OpenOPPAI 2D physics simulation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsObject)]
pub struct LabConfig {
    /// Size percentage (`60.0..=140.0`, default `100.0`).
    pub size: f64,
    /// Stiffness value (`1.0..=100.0`, default `20.0`).
    pub stiffness: f64,
    /// Whether reduced-motion critical damping is active.
    pub reduced_motion: bool,
    /// Whether to override reduced-motion and play full oscillations.
    pub full_motion: bool,
    /// Whether the geodesic wireframe mesh overlay is rendered.
    pub show_mesh: bool,
}

impl Default for LabConfig {
    fn default() -> Self {
        openoppai::LabConfig::default().into()
    }
}

impl From<openoppai::LabConfig> for LabConfig {
    fn from(c: openoppai::LabConfig) -> Self {
        Self {
            size: c.size,
            stiffness: c.stiffness,
            reduced_motion: c.reduced_motion,
            full_motion: c.full_motion,
            show_mesh: c.show_mesh,
        }
    }
}

impl From<LabConfig> for openoppai::LabConfig {
    fn from(c: LabConfig) -> Self {
        Self {
            size: c.size,
            stiffness: c.stiffness,
            reduced_motion: c.reduced_motion,
            full_motion: c.full_motion,
            show_mesh: c.show_mesh,
        }
    }
}

/// Geometry descriptor used by gesture recognizers to map coordinates onto the domes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsObject)]
pub struct LabGeometry {
    /// Current dome radius in stage pixels.
    pub radius: f64,
    /// Current dome rest height in stage pixels.
    pub height: f64,
    /// Floor Y coordinate in stage pixels.
    pub floor: f64,
}

impl From<openoppai::LabGeometry> for LabGeometry {
    fn from(g: openoppai::LabGeometry) -> Self {
        Self {
            radius: g.radius,
            height: g.height,
            floor: g.floor,
        }
    }
}

impl From<LabGeometry> for openoppai::LabGeometry {
    fn from(g: LabGeometry) -> Self {
        Self {
            radius: g.radius,
            height: g.height,
            floor: g.floor,
        }
    }
}

/// One fingertip or external contact pressing into a dome.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsObject)]
pub struct ContactPoint {
    /// Target dome side (`"left"` or `"right"`).
    pub side: String,
    /// Normalized horizontal position across the dome (`-1.0..=1.0`).
    pub u: f64,
    /// Normalized contact force (`0.0..=1.0`).
    pub force: f64,
    /// Normalized downward approach speed (`0.0..=1.0`).
    pub speed: f64,
}

impl From<openoppai::ContactPoint> for ContactPoint {
    fn from(c: openoppai::ContactPoint) -> Self {
        Self {
            side: c.side,
            u: c.u,
            force: c.force,
            speed: c.speed,
        }
    }
}

impl From<ContactPoint> for openoppai::ContactPoint {
    fn from(c: ContactPoint) -> Self {
        Self {
            side: c.side,
            u: c.u,
            force: c.force,
            speed: c.speed,
        }
    }
}

/// Serializable telemetry snapshot for one dome.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsObject)]
pub struct DomeSnapshot {
    /// Side label (`"left"` or `"right"`).
    pub side: String,
    /// Lateral normalized displacement.
    pub x: f64,
    /// Vertical normalized displacement.
    pub y: f64,
    /// Lateral normalized velocity.
    pub vx: f64,
    /// Vertical normalized velocity.
    pub vy: f64,
    /// Active single-point hold pressure.
    pub pressure: f64,
    /// Active contact center `u`.
    pub contact: f64,
    /// Blend weight of the multi-touch surface field.
    pub blend: f64,
}

impl From<openoppai::DomeSnapshot> for DomeSnapshot {
    fn from(d: openoppai::DomeSnapshot) -> Self {
        Self {
            side: d.side,
            x: d.x,
            y: d.y,
            vx: d.vx,
            vy: d.vy,
            pressure: d.pressure,
            contact: d.contact,
            blend: d.blend,
        }
    }
}

/// Serializable telemetry snapshot for the full lab state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsObject)]
pub struct LabSnapshot {
    /// Total number of recorded interaction trials.
    pub trials: u64,
    /// Whether the idle poster-diagram preview pose is currently shown.
    pub preview: bool,
    /// Remaining blend weight `[0, 1]` of the preview pose.
    pub preview_weight: f64,
    /// Whether the simulation still has active motion or held contacts.
    pub active: bool,
    /// Left dome telemetry.
    pub left: DomeSnapshot,
    /// Right dome telemetry.
    pub right: DomeSnapshot,
}

impl From<openoppai::LabSnapshot> for LabSnapshot {
    fn from(s: openoppai::LabSnapshot) -> Self {
        Self {
            trials: s.trials,
            preview: s.preview,
            preview_weight: s.preview_weight,
            active: s.active,
            left: s.left.into(),
            right: s.right.into(),
        }
    }
}

/// One 2D landmark point in normalized image coordinates (`[0, 1]`) or stage pixels.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsObject)]
pub struct Point2 {
    /// Horizontal coordinate.
    pub x: f64,
    /// Vertical coordinate.
    pub y: f64,
}

impl From<openoppai::Point2> for Point2 {
    fn from(p: openoppai::Point2) -> Self {
        Self { x: p.x, y: p.y }
    }
}

impl From<Point2> for openoppai::Point2 {
    fn from(p: Point2) -> Self {
        Self { x: p.x, y: p.y }
    }
}

/// Output emitted by [`crate::PinchGesture::sample`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsObject)]
pub struct PinchOutput {
    /// Whether a hand was accepted and tracked on this frame.
    pub tracked: bool,
    /// Whether thumb and index finger are currently pinched.
    pub pinched: bool,
    /// Whether the pinch has been held long enough (`>= 160 ms`) to engage press-and-drag.
    pub holding: bool,
    /// Gesture event action: `"none"`, `"begin"`, `"move"`, `"end"`, or `"cancel"`.
    pub action: String,
    /// Horizontal midpoint of thumb and index tip relative to stage center (`-600..=600`).
    pub stage_x: f64,
    /// Smoothed 21-point hand coordinates in stage space (`1200 x 750`).
    pub hand: Vec<Point2>,
}

impl From<openoppai::PinchOutput> for PinchOutput {
    fn from(o: openoppai::PinchOutput) -> Self {
        Self {
            tracked: o.tracked,
            pinched: o.pinched,
            holding: o.holding,
            action: o.action,
            stage_x: o.stage_x,
            hand: o.hand.into_iter().map(Into::into).collect(),
        }
    }
}

/// Smoothed stage-space hand with per-landmark pressure estimates for freehand overlay rendering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsObject)]
pub struct TrackedHand {
    /// 21 smoothed landmarks in `1200 x 750` stage coordinates.
    pub landmarks: Vec<Point2>,
    /// Per-landmark pressure `[0, 1]` (non-zero on pressing fingertips `4, 8, 12, 16, 20`).
    pub pressures: Vec<f64>,
}

impl From<openoppai::TrackedHand> for TrackedHand {
    fn from(h: openoppai::TrackedHand) -> Self {
        Self {
            landmarks: h.landmarks.into_iter().map(Into::into).collect(),
            pressures: h.pressures,
        }
    }
}

impl From<TrackedHand> for openoppai::TrackedHand {
    fn from(h: TrackedHand) -> Self {
        Self {
            landmarks: h.landmarks.into_iter().map(Into::into).collect(),
            pressures: h.pressures,
        }
    }
}

/// Output emitted by [`crate::FreehandGesture::sample`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsObject)]
pub struct FreehandOutput {
    /// Whether at least one hand was visible.
    pub visible: bool,
    /// Computed fingertip contacts ready to pass into `press_contacts`.
    pub contacts: Vec<ContactPoint>,
    /// Tracked hands in stage coordinates for optional skeleton visualization.
    pub hands: Vec<TrackedHand>,
}

impl From<openoppai::FreehandOutput> for FreehandOutput {
    fn from(o: openoppai::FreehandOutput) -> Self {
        Self {
            visible: o.visible,
            contacts: o.contacts.into_iter().map(Into::into).collect(),
            hands: o.hands.into_iter().map(Into::into).collect(),
        }
    }
}

/// One named 3D breast surface point in thorax coordinates (`m`: `x = left`, `y = up`, `z = forward`).
#[cfg(feature = "natupy")]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsObject)]
pub struct SurfacePoint {
    /// Point identifier (one of `POINTS`, e.g. `"N3"` for the tip).
    pub name: String,
    /// Left axis coordinate (`m`).
    pub x: f64,
    /// Up axis coordinate (`m`).
    pub y: f64,
    /// Forward axis coordinate (`m`).
    pub z: f64,
}

#[cfg(feature = "natupy")]
impl From<openoppai::SurfacePoint> for SurfacePoint {
    fn from(p: openoppai::SurfacePoint) -> Self {
        Self {
            name: p.name,
            x: p.x,
            y: p.y,
            z: p.z,
        }
    }
}

#[cfg(feature = "natupy")]
impl From<SurfacePoint> for openoppai::SurfacePoint {
    fn from(p: SurfacePoint) -> Self {
        Self {
            name: p.name,
            x: p.x,
            y: p.y,
            z: p.z,
        }
    }
}
