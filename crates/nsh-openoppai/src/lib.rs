//! Native Shell (`nsh` `0.11.1`) bindings, hardware-accelerated [`Painter`](nsh_core::element::Painter)
//! renderers, and interactive [`OpenOppai`] / [`NatuPyView`] components backed by [`openoppai`].

#[cfg(feature = "natupy")]
pub mod anime;
pub mod bridge;
pub mod component;
#[cfg(feature = "natupy")]
pub mod natupy;
pub mod painter;

use std::cell::RefCell;

#[cfg(feature = "natupy")]
pub use anime::{AnimeView, AnimeViewApi, AnimeViewEvent, AnimeViewProps};
#[cfg(feature = "natupy")]
pub use bridge::SurfacePoint;
pub use bridge::{
    ContactPoint, DomeSnapshot, FreehandOutput, LabConfig, LabGeometry, LabSnapshot, PinchOutput, Point2,
    TrackedHand,
};
pub use component::{OpenOppai, OpenOppaiApi, OpenOppaiEvent, OpenOppaiProps};
#[cfg(feature = "natupy")]
pub use natupy::{NatuPyTelemetry, NatuPyView, NatuPyViewApi, NatuPyViewEvent, NatuPyViewProps};
use nsh_core::element::{JsError, Registry, class, native_module};
pub use openoppai;
#[cfg(feature = "natupy")]
use openoppai::OpenOppaiError;
#[cfg(feature = "natupy")]
use openoppai::natupy::{
    AT_REST, BreastSide, CONDITIONS, Condition, POINTS, SwayModel, VOLUMES_ML, arm_swing, drive_from_poses,
};
use openoppai::{
    DEFAULT_SIZE, DEFAULT_STIFFNESS, FreehandRecognizer, OpenOppaiPhysics, PinchRecognizer, Side,
    render_lab_rgba,
};
pub use painter::paint_lab_canvas;

use crate::bridge::to_js_error;

#[native_module("nsh-openoppai")]
fn native(registry: &mut Registry) {
    registry.assets(nsh_core::element::assets!());
    registry.class::<OpenOppaiLab>();
    registry.class::<PinchGesture>();
    registry.class::<FreehandGesture>();
    #[cfg(feature = "natupy")]
    registry.class::<NatuPyModel>();
    registry.register::<OpenOppai>();
    #[cfg(feature = "natupy")]
    registry.register::<NatuPyView>();
    #[cfg(feature = "natupy")]
    registry.register::<AnimeView>();
}

/// Headless 2D OpenOPPAI physics lab exposed to JS/TSX and Rust.
#[derive(Debug)]
#[class]
pub struct OpenOppaiLab {
    inner: RefCell<OpenOppaiPhysics>,
}

#[class]
impl OpenOppaiLab {
    /// Creates a new headless OpenOPPAI 2D physics lab.
    pub fn new(
        size: Option<f64>,
        stiffness: Option<f64>,
        show_mesh: Option<bool>,
        reduced_motion: Option<bool>,
        full_motion: Option<bool>,
    ) -> Result<Self, JsError> {
        let cfg = openoppai::LabConfig {
            size: size.unwrap_or(DEFAULT_SIZE),
            stiffness: stiffness.unwrap_or(DEFAULT_STIFFNESS),
            reduced_motion: reduced_motion.unwrap_or(false),
            full_motion: full_motion.unwrap_or(false),
            show_mesh: show_mesh.unwrap_or(true),
        };
        Ok(Self {
            inner: RefCell::new(OpenOppaiPhysics::new(cfg).map_err(to_js_error)?),
        })
    }

    /// Updates simulation configuration parameters.
    pub fn configure(&self, config: LabConfig) -> Result<(), JsError> {
        self.inner
            .borrow_mut()
            .set_config(config.into())
            .map_err(to_js_error)
    }

    /// Returns the active configuration.
    pub fn config(&self) -> LabConfig {
        self.inner.borrow().config().into()
    }

    /// Increments the trial counter and applies a bounce impulse (`"left"`, `"right"`, or `"both"`).
    pub fn bounce(&self, side: Option<String>) -> Result<u64, JsError> {
        let parsed = match side.as_deref() {
            Some(s) => Side::parse(s).map_err(to_js_error)?,
            None => Side::Both,
        };
        let mut inner = self.inner.borrow_mut();
        inner.bounce(parsed);
        Ok(inner.trials())
    }

    /// Applies an impulse without incrementing the trial counter.
    pub fn impulse(&self, side: Option<String>, amount: Option<f64>) -> Result<(), JsError> {
        let parsed = match side.as_deref() {
            Some(s) => Side::parse(s).map_err(to_js_error)?,
            None => Side::Both,
        };
        self.inner.borrow_mut().impulse(parsed, amount.unwrap_or(1.0));
        Ok(())
    }

    /// Starts holding a dome at canonical stage X offset `[-600, 600]`.
    pub fn begin_hold(&self, stage_x: f64) -> u64 {
        let mut inner = self.inner.borrow_mut();
        inner.begin_hold(stage_x);
        inner.trials()
    }

    /// Updates the horizontal contact point while holding a dome.
    pub fn move_hold(&self, stage_x: f64) {
        self.inner.borrow_mut().move_hold(stage_x);
    }

    /// Releases any active single-point or freehand press.
    pub fn release_hold(&self) {
        self.inner.borrow_mut().release_hold();
    }

    /// Applies multi-finger freehand contacts.
    pub fn press_contacts(&self, contacts: Vec<ContactPoint>, visible: Option<bool>) -> Result<(), JsError> {
        let core_contacts: Vec<openoppai::ContactPoint> = contacts.into_iter().map(Into::into).collect();
        self.inner
            .borrow_mut()
            .press_contacts(&core_contacts, visible.unwrap_or(!core_contacts.is_empty()))
            .map_err(to_js_error)
    }

    /// Advances the simulation by `dt` seconds and returns whether motion remains active.
    pub fn step(&self, dt: f64) -> Result<bool, JsError> {
        self.inner.borrow_mut().step(dt).map_err(to_js_error)
    }

    /// Resets the lab to its initial preview pose and clears the trial counter.
    pub fn reset(&self) {
        self.inner.borrow_mut().reset();
    }

    /// Returns the stage geometry used by gesture recognizers.
    pub fn geometry(&self) -> LabGeometry {
        self.inner.borrow().geometry().into()
    }

    /// Returns a snapshot of the simulation state.
    pub fn snapshot(&self) -> LabSnapshot {
        self.inner.borrow().snapshot().into()
    }

    /// Renders the current state into straight RGBA8 pixels (`width * height * 4` bytes).
    pub fn render_rgba(
        &self,
        width: u32,
        height: u32,
        hands: Option<Vec<TrackedHand>>,
    ) -> Result<Vec<u8>, JsError> {
        let inner = self.inner.borrow();
        let tracked: Vec<openoppai::TrackedHand> =
            hands.unwrap_or_default().into_iter().map(Into::into).collect();
        render_lab_rgba(&inner, width, height, &tracked).map_err(to_js_error)
    }
}

/// Stateful single-hand pinch recognizer exposed to JS/TSX.
#[derive(Debug)]
#[class]
pub struct PinchGesture {
    inner: RefCell<PinchRecognizer>,
}

#[class]
impl PinchGesture {
    /// Creates an idle pinch gesture recognizer.
    pub fn new() -> Self {
        Self {
            inner: RefCell::new(PinchRecognizer::new()),
        }
    }

    /// Evaluates one frame of 21 normalized hand landmarks (or `null` when no hand is present).
    pub fn sample(
        &self,
        landmarks: Option<Vec<Point2>>,
        time_ms: f64,
        aspect: f64,
    ) -> Result<PinchOutput, JsError> {
        let core_landmarks: Option<Vec<openoppai::Point2>> =
            landmarks.map(|pts| pts.into_iter().map(Into::into).collect());
        self.inner
            .borrow_mut()
            .sample(core_landmarks.as_deref(), time_ms, aspect)
            .map(Into::into)
            .map_err(to_js_error)
    }

    /// Cancels any active gesture and clears smoothing history.
    pub fn cancel(&self) {
        self.inner.borrow_mut().cancel();
    }
}

impl Default for PinchGesture {
    fn default() -> Self {
        Self::new()
    }
}

/// Stateful multi-hand fingertip press recognizer exposed to JS/TSX.
#[derive(Debug)]
#[class]
pub struct FreehandGesture {
    inner: RefCell<FreehandRecognizer>,
}

#[class]
impl FreehandGesture {
    /// Creates an idle freehand gesture recognizer.
    pub fn new() -> Self {
        Self {
            inner: RefCell::new(FreehandRecognizer::new()),
        }
    }

    /// Evaluates zero, one, or two 21-point normalized hands against `geometry`.
    pub fn sample(
        &self,
        hands: Vec<Vec<Point2>>,
        time_ms: f64,
        geometry: LabGeometry,
    ) -> Result<FreehandOutput, JsError> {
        let core_hands: Vec<Vec<openoppai::Point2>> = hands
            .into_iter()
            .map(|hand| hand.into_iter().map(Into::into).collect())
            .collect();
        self.inner
            .borrow_mut()
            .sample(&core_hands, time_ms, geometry.into())
            .map(Into::into)
            .map_err(to_js_error)
    }

    /// Cancels tracking history.
    pub fn cancel(&self) {
        self.inner.borrow_mut().cancel();
    }
}

impl Default for FreehandGesture {
    fn default() -> Self {
        Self::new()
    }
}

/// Reduced-order FEM 3D breast surface displacement model (NatuPy) exposed to JS/TSX.
#[cfg(feature = "natupy")]
#[derive(Debug)]
#[class]
pub struct NatuPyModel {
    inner: RefCell<SwayModel>,
}

#[cfg(feature = "natupy")]
#[class]
impl NatuPyModel {
    /// Creates a NatuPy 3D model instance. `adult` must be `true`.
    pub fn new(
        volume_ml: f64,
        condition: String,
        adult: bool,
        side: Option<String>,
        softness: Option<f64>,
        damping: Option<f64>,
    ) -> Result<Self, JsError> {
        let cond = Condition::parse(&condition).map_err(to_js_error)?;
        let parsed_side = match side.as_deref() {
            Some(s) => BreastSide::parse(s).map_err(to_js_error)?,
            None => BreastSide::L,
        };
        let model = SwayModel::new(
            volume_ml,
            cond,
            adult,
            parsed_side,
            softness.unwrap_or(1.0),
            damping.unwrap_or(1.0),
        )
        .map_err(to_js_error)?;
        Ok(Self {
            inner: RefCell::new(model),
        })
    }

    /// Lists all supported single-breast volumes in millilitres (`mL`).
    pub fn volumes() -> Vec<f64> {
        VOLUMES_ML.to_vec()
    }

    /// Lists all supported garment condition names.
    pub fn conditions() -> Vec<String> {
        CONDITIONS.iter().map(|&s| s.to_owned()).collect()
    }

    /// Lists all 19 canonical surface point names in output order.
    pub fn point_names() -> Vec<String> {
        POINTS.iter().map(|&s| s.to_owned()).collect()
    }

    /// Returns the standing-still 9-element thorax drive vector.
    pub fn at_rest_drive() -> Vec<f64> {
        AT_REST.to_vec()
    }

    /// Computes normalized arm swing `[-1, 1]` from upper-arm angles in degrees.
    pub fn arm_swing(left_deg: f64, right_deg: f64) -> f64 {
        arm_swing(left_deg, right_deg)
    }

    /// Converts thorax world positions (`[x, y, z]`) and 3x3 rotation matrices into 9-element drives.
    pub fn drive_from_poses(
        positions: Vec<Vec<f64>>,
        rotations: Vec<Vec<Vec<f64>>>,
        fps: f64,
        loop_motion: Option<bool>,
    ) -> Result<Vec<Vec<f64>>, JsError> {
        let pos_arr: Vec<[f64; 3]> = positions
            .into_iter()
            .map(|p| {
                if p.len() != 3 {
                    return Err(OpenOppaiError::InvalidArgument(
                        "each position must have 3 elements [x, y, z]".to_owned(),
                    ));
                }
                Ok([p[0], p[1], p[2]])
            })
            .collect::<Result<_, _>>()
            .map_err(to_js_error)?;
        let rot_arr: Vec<[[f64; 3]; 3]> = rotations
            .into_iter()
            .map(|r| {
                if r.len() != 3 || r.iter().any(|row| row.len() != 3) {
                    return Err(OpenOppaiError::InvalidArgument(
                        "each rotation must be a 3x3 matrix".to_owned(),
                    ));
                }
                Ok([
                    [r[0][0], r[0][1], r[0][2]],
                    [r[1][0], r[1][1], r[1][2]],
                    [r[2][0], r[2][1], r[2][2]],
                ])
            })
            .collect::<Result<_, _>>()
            .map_err(to_js_error)?;
        let drives =
            drive_from_poses(&pos_arr, &rot_arr, fps, loop_motion.unwrap_or(false)).map_err(to_js_error)?;
        Ok(drives.into_iter().map(|d| d.to_vec()).collect())
    }

    /// Returns the standing rest positions of all 19 surface points in metres.
    pub fn rest(&self) -> Vec<SurfacePoint> {
        self.inner.borrow().rest().into_iter().map(Into::into).collect()
    }

    /// Updates `softness` (`1..=2`) and/or `damping` (`0.25..=1`) mid-motion.
    pub fn tune(&self, softness: Option<f64>, damping: Option<f64>) -> Result<(), JsError> {
        self.inner
            .borrow_mut()
            .tune(softness, damping)
            .map_err(to_js_error)
    }

    /// Resets dynamic state back to standing still.
    pub fn reset(&self) {
        self.inner.borrow_mut().reset();
    }

    /// Advances the simulation by `dt` seconds given a 9-element thorax `drive` and optional `arm` swing.
    pub fn step(&self, dt: f64, drive: Vec<f64>, arm: Option<f64>) -> Result<Vec<SurfacePoint>, JsError> {
        if drive.len() != 9 {
            return Err(to_js_error(OpenOppaiError::InvalidArgument(format!(
                "drive must contain 9 numbers, got {}",
                drive.len()
            ))));
        }
        let d: [f64; 9] = drive.try_into().map_err(|_| {
            to_js_error(OpenOppaiError::InvalidArgument("drive must contain 9 numbers".to_owned()))
        })?;
        Ok(self
            .inner
            .borrow_mut()
            .step(dt, d, arm.unwrap_or(0.0))
            .map_err(to_js_error)?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// Adds 19 displacements returned by `step()` onto the standing rest coordinates.
    pub fn positions(&self, displacement: Vec<SurfacePoint>) -> Result<Vec<SurfacePoint>, JsError> {
        if displacement.len() != 19 {
            return Err(to_js_error(OpenOppaiError::InvalidArgument(format!(
                "displacement must contain 19 points, got {}",
                displacement.len()
            ))));
        }
        let core_vec: Vec<openoppai::SurfacePoint> = displacement.into_iter().map(Into::into).collect();
        let arr: [openoppai::SurfacePoint; 19] = core_vec.try_into().map_err(|_| {
            to_js_error(OpenOppaiError::InvalidArgument(
                "displacement must contain 19 points".to_owned(),
            ))
        })?;
        Ok(self
            .inner
            .borrow()
            .positions(&arr)
            .into_iter()
            .map(Into::into)
            .collect())
    }
}
