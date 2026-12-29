//! Canonical world coordinate system and depth convention.
//!
//! Right-handed, Y-up, meters, reversed-Z (`1.0` near plane .. `0.0` infinite far plane).

use glam::Vec3;

pub const WORLD_UP: Vec3 = Vec3::Y;
pub const WORLD_RIGHT: Vec3 = Vec3::X;
pub const WORLD_FORWARD: Vec3 = Vec3::NEG_Z;

pub const METERS_PER_UNIT: f32 = 1.0;

pub const REVERSED_Z_NEAR: f32 = 1.0;
pub const REVERSED_Z_FAR: f32 = 0.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinate_basis_is_right_handed() {
        assert_eq!(WORLD_RIGHT.cross(WORLD_UP), -WORLD_FORWARD);
    }
}
