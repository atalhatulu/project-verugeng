//! Free-fly camera using right-handed Y-up coordinates and infinite reversed-Z.

use glam::{Mat4, Vec3};

use crate::core::coords::WORLD_UP;

const MAX_PITCH_RAD: f32 = 89.0_f32.to_radians();

#[derive(Debug, Clone)]
pub struct FreeCamera {
    pub position: Vec3,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub fov_y_rad: f32,
    pub near_m: f32,
    pub move_speed_mps: f32,
}

impl Default for FreeCamera {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 120.0, 260.0),
            yaw_rad: 0.0,
            pitch_rad: -12.0_f32.to_radians(),
            fov_y_rad: 60.0_f32.to_radians(),
            near_m: 0.25,
            move_speed_mps: 45.0,
        }
    }
}

impl FreeCamera {
    pub fn forward(&self) -> Vec3 {
        let (sin_y, cos_y) = self.yaw_rad.sin_cos();
        let (sin_p, cos_p) = self.pitch_rad.sin_cos();
        Vec3::new(sin_y * cos_p, sin_p, -cos_y * cos_p).normalize()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(WORLD_UP).normalize()
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize()
    }

    pub fn rotate(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.yaw_rad += delta_yaw;
        self.pitch_rad = (self.pitch_rad + delta_pitch).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
    }

    pub fn translate_local(&mut self, forward: f32, right: f32, up: f32, dt_sec: f32) {
        let delta = self.forward() * forward + self.right() * right + WORLD_UP * up;
        if delta.length_squared() > 0.0 {
            self.position += delta.normalize() * (self.move_speed_mps * dt_sec);
        }
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_to_rh(self.position, self.forward(), WORLD_UP)
    }

    /// Infinite reversed-Z projection (`near -> 1.0`, `far -> 0.0`).
    pub fn projection_matrix(&self, aspect_ratio: f32) -> Mat4 {
        Mat4::perspective_infinite_reverse_rh(self.fov_y_rad, aspect_ratio.max(0.01), self.near_m)
    }

    pub fn view_projection(&self, aspect_ratio: f32) -> Mat4 {
        self.projection_matrix(aspect_ratio) * self.view_matrix()
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec4;

    use super::*;

    #[test]
    fn pitch_is_clamped_below_vertical_singularity() {
        let mut cam = FreeCamera::default();
        cam.rotate(0.0, 5.0);
        assert!(cam.pitch_rad <= MAX_PITCH_RAD);
        cam.rotate(0.0, -10.0);
        assert!(cam.pitch_rad >= -MAX_PITCH_RAD);
    }

    #[test]
    fn reversed_z_maps_near_to_one_and_far_toward_zero() {
        let cam = FreeCamera::default();
        let proj = cam.projection_matrix(16.0 / 9.0);

        let near_clip = proj * Vec4::new(0.0, 0.0, -cam.near_m, 1.0);
        let near_ndc_z = near_clip.z / near_clip.w;
        assert!((near_ndc_z - 1.0).abs() < 1e-4);

        let far_clip = proj * Vec4::new(0.0, 0.0, -100_000.0, 1.0);
        let far_ndc_z = far_clip.z / far_clip.w;
        assert!((0.0..1e-4).contains(&far_ndc_z));
    }
}
