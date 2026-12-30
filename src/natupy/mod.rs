//! NatuPy reduced-order FEM breast surface motion model (3D, 19 surface points).
//!
//! Ported from NatuPy v0.1.0 (MIT License, Copyright (c) 2026 るー / `@ru__ru__ru__ru`).
//! Units are SI (`m`, `s`, `rad`) in the thorax frame (`x = left`, `y = up`, `z = forward`).

mod coeffs;
mod drive;
mod model;
pub mod subdiv;

pub use drive::{ARM_SWING_DEG, arm_swing, drive_from_poses};
pub use model::{
    AT_REST, BreastSide, CONDITIONS, Condition, DAMPING_RANGE, GRAVITY, MAX_CALL_DT_SEC, MAX_VOLUME_ML,
    POINTS, SOFTNESS_RANGE, SurfacePoint, SwayModel, VOLUMES_ML,
};
pub use subdiv::{BASE_TRIANGLES, CONTROL_POINTS, MAX_SUBDIVISION, SubdividedMesh, mesh_for_level};
