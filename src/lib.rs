//! Pure-Rust OpenOPPAI 2D dual-dome soft-body physics lab, coordinate-based hand gesture
//! recognizers, optional `tiny-skia` software renderer, and optional NatuPy 3D reduced-order
//! FEM breast surface displacement engine.

pub mod error;
pub mod gesture;
#[cfg(feature = "natupy")]
pub mod natupy;
pub mod physics;
#[cfg(feature = "render")]
pub mod render;

pub use error::OpenOppaiError;
pub use gesture::{
    FreehandOutput, FreehandRecognizer, HAND_LANDMARK_COUNT, PinchOutput, PinchRecognizer, Point2,
    TrackedHand,
};
#[cfg(feature = "natupy")]
pub use natupy::{
    ARM_SWING_DEG, AT_REST, BreastSide, CONDITIONS, Condition, DAMPING_RANGE, GRAVITY, MAX_CALL_DT_SEC,
    MAX_SUBDIVISION, MAX_VOLUME_ML, POINTS, SOFTNESS_RANGE, SubdividedMesh, SurfacePoint, SwayModel,
    VOLUMES_ML, arm_swing, drive_from_poses, mesh_for_level,
};
pub use physics::{
    ContactPoint, DEFAULT_SIZE, DEFAULT_STIFFNESS, DOME_OFFSET_X, DomeBody, DomeSnapshot, FIELD_SAMPLES,
    FLOOR_Y, HemisphereMesh, LabConfig, LabGeometry, LabSnapshot, MAX_SIZE, MAX_STIFFNESS, MIN_SIZE,
    MIN_STIFFNESS, OpenOppaiPhysics, STAGE_HEIGHT, STAGE_WIDTH, Side, viewport_x_to_stage_offset,
};
#[cfg(feature = "render")]
pub use render::{render_lab_rgba, unpremultiply_rgba_in_place};
