//! Free camera with walking (crouch, sprint, jump) and double-space flight modes.

use glam::{Mat4, Vec3};

use crate::core::coords::WORLD_UP;

const MAX_PITCH_RAD: f32 = 89.0_f32.to_radians();

pub const WALK_SPEED_MPS: f32 = 9.0;
pub const SPRINT_SPEED_MPS: f32 = 22.0;
pub const CROUCH_SPEED_MPS: f32 = 4.2;
pub const SWIM_SPEED_MPS: f32 = 5.2;
pub const SWIM_SPRINT_SPEED_MPS: f32 = 8.4;
pub const SWIM_VERTICAL_SPEED_MPS: f32 = 4.2;
pub const SWIM_ENTRY_DEPTH_M: f32 = 1.15;
pub const SWIM_EXIT_DEPTH_M: f32 = 0.95;
const SWIM_SURFACE_EYE_OFFSET_M: f32 = 0.28;
const SWIM_MAX_SURFACE_EYE_OFFSET_M: f32 = 0.35;
const WATER_VERTICAL_DAMPING: f32 = 5.5;
const SHORE_EXIT_JUMP_VELOCITY_MPS: f32 = 6.2;
pub const FLY_SPEED_MPS: f32 = 45.0;
pub const FLY_BOOST_MULTIPLIER: f32 = 3.5;

pub const JUMP_VELOCITY_MPS: f32 = 9.5;
pub const GRAVITY_MPS2: f32 = 24.0;
pub const STANDING_EYE_HEIGHT_M: f32 = 1.75;
pub const CROUCH_EYE_HEIGHT_M: f32 = 1.10;
const CROUCH_TRANSITION_RATE: f32 = 12.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovementMode {
    Walking,
    Flying,
}

impl MovementMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Walking => "WALK",
            Self::Flying => "FLY",
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MovementInput {
    pub forward: f32,
    pub right: f32,
    pub jump_held: bool,
    pub jump_just_pressed: bool,
    pub crouch_held: bool,
    pub sprint_held: bool,
    pub zoom_held: bool,
}

#[derive(Debug, Clone)]
pub struct FreeCamera {
    pub position: Vec3,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub fov_y_rad: f32,
    pub zoom_factor: f32,
    pub near_m: f32,
    pub move_speed_mps: f32,
    pub mode: MovementMode,
    pub vertical_velocity: f32,
    pub is_grounded: bool,
    pub is_crouching: bool,
    pub is_in_water: bool,
    pub is_swimming: bool,
    pub is_underwater: bool,
    pub current_eye_height: f32,
}

impl Default for FreeCamera {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 260.0, 420.0),
            yaw_rad: 0.0,
            pitch_rad: 6.0_f32.to_radians(),
            fov_y_rad: 60.0_f32.to_radians(),
            zoom_factor: 0.0,
            near_m: 0.25,
            move_speed_mps: FLY_SPEED_MPS,
            mode: MovementMode::Flying,
            vertical_velocity: 0.0,
            is_grounded: false,
            is_crouching: false,
            is_in_water: false,
            is_swimming: false,
            is_underwater: false,
            current_eye_height: STANDING_EYE_HEIGHT_M,
        }
    }
}

impl FreeCamera {
    pub fn forward(&self) -> Vec3 {
        let (sin_y, cos_y) = self.yaw_rad.sin_cos();
        let (sin_p, cos_p) = self.pitch_rad.sin_cos();
        Vec3::new(sin_y * cos_p, sin_p, -cos_y * cos_p).normalize()
    }

    pub fn flat_forward(&self) -> Vec3 {
        let (sin_y, cos_y) = self.yaw_rad.sin_cos();
        Vec3::new(sin_y, 0.0, -cos_y).normalize()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(WORLD_UP).normalize()
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize()
    }

    pub fn rotate(&mut self, delta_yaw: f32, delta_pitch: f32) {
        if delta_yaw.is_finite() {
            self.yaw_rad += delta_yaw;
        }
        if delta_pitch.is_finite() {
            self.pitch_rad = (self.pitch_rad + delta_pitch).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        }
    }

    pub fn state_label(&self) -> &'static str {
        match self.mode {
            MovementMode::Flying => "FLY",
            MovementMode::Walking => {
                if self.is_underwater {
                    "DIVE"
                } else if self.is_swimming {
                    "SWIM"
                } else if self.is_in_water {
                    "WADE"
                } else if self.is_crouching {
                    "CROUCH"
                } else {
                    "WALK"
                }
            }
        }
    }

    pub fn toggle_flight_mode(&mut self) {
        self.mode = match self.mode {
            MovementMode::Walking => MovementMode::Flying,
            MovementMode::Flying => MovementMode::Walking,
        };
        self.vertical_velocity = 0.0;
        self.is_grounded = false;
        self.is_crouching = false;
        self.is_in_water = false;
        self.is_swimming = false;
        self.is_underwater = false;
    }

    pub fn snap_to_ground(&mut self, ground_y: f32) {
        self.position.y = ground_y + self.current_eye_height;
        self.vertical_velocity = 0.0;
        self.is_grounded = true;
    }

    pub fn translate_local(&mut self, forward: f32, right: f32, up: f32, dt_sec: f32) {
        let delta = self.forward() * forward + self.right() * right + WORLD_UP * up;
        if delta.length_squared() > 0.0 {
            self.position += delta.normalize() * (self.move_speed_mps * dt_sec);
        }
    }

    pub fn effective_fov_y_rad(&self) -> f32 {
        self.fov_y_rad * (1.0 - 0.65 * self.zoom_factor.clamp(0.0, 1.0))
    }

    pub fn step_movement(&mut self, input: MovementInput, ground_y: f32, dt_sec: f32) {
        self.step_movement_with_water(input, ground_y, None, dt_sec);
    }

    pub fn step_movement_with_water(
        &mut self,
        input: MovementInput,
        ground_y: f32,
        water_level: Option<f32>,
        dt_sec: f32,
    ) {
        let dt = dt_sec.max(0.0);
        let target_zoom = if input.zoom_held { 1.0 } else { 0.0 };
        let z_blend = 1.0 - (-12.0 * dt).exp();
        self.zoom_factor += (target_zoom - self.zoom_factor) * z_blend;
        match self.mode {
            MovementMode::Flying => {
                self.is_crouching = false;
                self.is_grounded = false;
                self.is_in_water = false;
                self.is_swimming = false;
                self.is_underwater = false;
                let up = (input.jump_held as i32 - input.crouch_held as i32) as f32;
                let speed = if input.sprint_held {
                    self.move_speed_mps * FLY_BOOST_MULTIPLIER
                } else {
                    self.move_speed_mps
                };
                let delta =
                    self.forward() * input.forward + self.right() * input.right + WORLD_UP * up;
                if delta.length_squared() > 0.0 {
                    self.position += delta.normalize() * (speed * dt);
                }
            }
            MovementMode::Walking => {
                let feet_y = self.position.y - self.current_eye_height;
                let submersion = water_level.map(|wl| wl - feet_y).unwrap_or(0.0);

                if water_level.is_none() {
                    self.is_swimming = false;
                } else if self.is_swimming {
                    if submersion < SWIM_EXIT_DEPTH_M {
                        self.is_swimming = false;
                    }
                } else if submersion >= SWIM_ENTRY_DEPTH_M {
                    self.is_swimming = true;
                    self.is_grounded = false;
                    self.vertical_velocity *= 0.35;
                }

                if self.is_swimming {
                    let wl = water_level.unwrap();
                    self.is_in_water = true;
                    self.is_grounded = false;
                    self.is_crouching = false;
                    let blend = (CROUCH_TRANSITION_RATE * dt).min(1.0);
                    self.current_eye_height +=
                        (STANDING_EYE_HEIGHT_M - self.current_eye_height) * blend;

                    let speed = if input.sprint_held {
                        SWIM_SPRINT_SPEED_MPS
                    } else {
                        SWIM_SPEED_MPS
                    };

                    let mut dir = self.forward() * input.forward + self.right() * input.right;
                    if self.position.y >= wl + SWIM_SURFACE_EYE_OFFSET_M - 0.10
                        && dir.y > 0.0
                        && !input.jump_held
                    {
                        dir.y = 0.0;
                    }
                    let dir_norm = if dir.length_squared() > 0.0 {
                        let n = dir.normalize();
                        self.position.x += n.x * speed * dt;
                        self.position.z += n.z * speed * dt;
                        Some(n)
                    } else {
                        None
                    };

                    let vert_in = (input.jump_held as i32 - input.crouch_held as i32) as f32;
                    let pitch_vy = dir_norm.map(|n| n.y * speed).unwrap_or(0.0);

                    if input.jump_just_pressed
                        && self.position.y >= wl - 0.35
                        && (wl - ground_y) < 1.8
                    {
                        self.vertical_velocity = SHORE_EXIT_JUMP_VELOCITY_MPS;
                        self.is_swimming = false;
                        let mut next_feet_y = feet_y + self.vertical_velocity * dt;
                        if next_feet_y < ground_y {
                            next_feet_y = ground_y;
                            self.vertical_velocity = 0.0;
                            self.is_grounded = true;
                        }
                        self.position.y = next_feet_y + self.current_eye_height;
                    } else {
                        self.vertical_velocity *= (-WATER_VERTICAL_DAMPING * dt).exp();
                        let desired_vy = vert_in * SWIM_VERTICAL_SPEED_MPS + pitch_vy;
                        if vert_in != 0.0 || pitch_vy.abs() >= 0.05 {
                            let ctrl_blend = (8.0 * dt).min(1.0);
                            self.vertical_velocity +=
                                (desired_vy - self.vertical_velocity) * ctrl_blend;
                        } else {
                            let target_eye_y = wl + SWIM_SURFACE_EYE_OFFSET_M;
                            let buoy_accel =
                                ((target_eye_y - self.position.y) * 5.0).clamp(-3.5, 4.5);
                            self.vertical_velocity += buoy_accel * dt;
                        }

                        let mut next_feet_y = feet_y + self.vertical_velocity * dt;
                        let max_feet_y =
                            wl + SWIM_MAX_SURFACE_EYE_OFFSET_M - self.current_eye_height;
                        if next_feet_y > max_feet_y {
                            next_feet_y = max_feet_y;
                            self.vertical_velocity = self.vertical_velocity.min(0.0);
                        }
                        if next_feet_y < ground_y {
                            next_feet_y = ground_y;
                            self.vertical_velocity = self.vertical_velocity.max(0.0);
                        }
                        self.position.y = next_feet_y + self.current_eye_height;

                        if next_feet_y <= ground_y + 0.02 && (wl - next_feet_y) < SWIM_EXIT_DEPTH_M
                        {
                            self.is_swimming = false;
                            self.is_grounded = true;
                            self.is_in_water = (wl - next_feet_y) > 0.0;
                            self.vertical_velocity = 0.0;
                        }
                    }

                    self.is_underwater = self.position.y < wl;
                } else {
                    let in_water = submersion > 0.0;
                    self.is_in_water = in_water;
                    let wade_t = if in_water {
                        (submersion / SWIM_ENTRY_DEPTH_M).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let speed_mul = 1.0 - 0.52 * wade_t;
                    let gravity_mul = 1.0 - 0.35 * wade_t;

                    self.is_crouching = input.crouch_held;
                    let target_eye = if self.is_crouching {
                        CROUCH_EYE_HEIGHT_M
                    } else {
                        STANDING_EYE_HEIGHT_M
                    };
                    let old_eye = self.current_eye_height;
                    let blend = (CROUCH_TRANSITION_RATE * dt).min(1.0);
                    self.current_eye_height += (target_eye - self.current_eye_height) * blend;
                    let cur_feet_y = self.position.y - old_eye;

                    let base_speed = if self.is_crouching {
                        CROUCH_SPEED_MPS
                    } else if input.sprint_held {
                        SPRINT_SPEED_MPS
                    } else {
                        WALK_SPEED_MPS
                    };
                    let speed = base_speed * speed_mul;

                    let flat_right = self.flat_forward().cross(WORLD_UP).normalize();
                    let horiz = self.flat_forward() * input.forward + flat_right * input.right;
                    if horiz.length_squared() > 0.0 {
                        self.position += horiz.normalize() * (speed * dt);
                    }

                    if input.jump_just_pressed && self.is_grounded {
                        self.vertical_velocity = JUMP_VELOCITY_MPS;
                        self.is_grounded = false;
                    }

                    let mut next_feet_y = cur_feet_y;
                    if !self.is_grounded || next_feet_y > ground_y + 0.05 {
                        self.is_grounded = false;
                        self.vertical_velocity -= GRAVITY_MPS2 * gravity_mul * dt;
                        next_feet_y += self.vertical_velocity * dt;
                    }

                    if next_feet_y <= ground_y {
                        next_feet_y = ground_y;
                        self.vertical_velocity = 0.0;
                        self.is_grounded = true;
                    }

                    self.position.y = next_feet_y + self.current_eye_height;

                    let post_sub = water_level
                        .map(|wl| wl - (self.position.y - self.current_eye_height))
                        .unwrap_or(0.0);
                    self.is_in_water = post_sub > 0.0;
                    self.is_underwater = water_level.is_some_and(|wl| self.position.y < wl);
                    if post_sub >= SWIM_ENTRY_DEPTH_M {
                        self.is_swimming = true;
                        self.is_grounded = false;
                        self.vertical_velocity *= 0.35;
                    }
                }
            }
        }
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_to_rh(self.position, self.forward(), WORLD_UP)
    }

    /// Infinite reversed-Z projection (`near -> 1.0`, `far -> 0.0`).
    pub fn projection_matrix(&self, aspect_ratio: f32) -> Mat4 {
        Mat4::perspective_infinite_reverse_rh(
            self.effective_fov_y_rad(),
            aspect_ratio.max(0.01),
            self.near_m,
        )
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

    #[test]
    fn crouch_lowers_eye_height_and_slows_movement() {
        let mut walk_cam = FreeCamera {
            mode: MovementMode::Walking,
            ..Default::default()
        };
        walk_cam.snap_to_ground(10.0);
        let mut crouch_cam = walk_cam.clone();

        let walk_in = MovementInput {
            forward: 1.0,
            ..Default::default()
        };
        let crouch_in = MovementInput {
            forward: 1.0,
            crouch_held: true,
            ..Default::default()
        };
        walk_cam.step_movement(walk_in, 10.0, 0.5);
        crouch_cam.step_movement(crouch_in, 10.0, 0.5);

        assert!(crouch_cam.current_eye_height < walk_cam.current_eye_height);
        assert!(crouch_cam.position.z > walk_cam.position.z);
    }

    #[test]
    fn sprint_is_faster_than_walk() {
        let mut walk_cam = FreeCamera {
            mode: MovementMode::Walking,
            ..Default::default()
        };
        walk_cam.snap_to_ground(0.0);
        let mut sprint_cam = walk_cam.clone();

        walk_cam.step_movement(
            MovementInput {
                forward: 1.0,
                ..Default::default()
            },
            0.0,
            0.5,
        );
        sprint_cam.step_movement(
            MovementInput {
                forward: 1.0,
                sprint_held: true,
                ..Default::default()
            },
            0.0,
            0.5,
        );

        assert!(sprint_cam.position.z < walk_cam.position.z);
    }

    #[test]
    fn jump_leaves_ground_and_gravity_returns() {
        let mut cam = FreeCamera {
            mode: MovementMode::Walking,
            ..Default::default()
        };
        cam.snap_to_ground(5.0);
        cam.step_movement(
            MovementInput {
                jump_just_pressed: true,
                ..Default::default()
            },
            5.0,
            0.1,
        );
        assert!(!cam.is_grounded);
        assert!(cam.position.y > 5.0 + STANDING_EYE_HEIGHT_M);

        for _ in 0..40 {
            cam.step_movement(MovementInput::default(), 5.0, 0.05);
        }
        assert!(cam.is_grounded);
        assert!((cam.position.y - (5.0 + STANDING_EYE_HEIGHT_M)).abs() < 1e-3);
    }

    #[test]
    fn flight_mode_space_rises_ctrl_descends_shift_boosts() {
        let mut cam = FreeCamera {
            mode: MovementMode::Walking,
            ..Default::default()
        };
        cam.toggle_flight_mode();
        assert_eq!(cam.mode, MovementMode::Flying);

        let y0 = cam.position.y;
        cam.step_movement(
            MovementInput {
                jump_held: true,
                ..Default::default()
            },
            0.0,
            0.2,
        );
        assert!(cam.position.y > y0);

        let y1 = cam.position.y;
        cam.step_movement(
            MovementInput {
                crouch_held: true,
                sprint_held: true,
                ..Default::default()
            },
            0.0,
            0.2,
        );
        assert!(y1 - cam.position.y > y1 - y0);
    }

    #[test]
    fn zoom_narrows_effective_fov_smoothly() {
        let mut cam = FreeCamera::default();
        let base_fov = cam.effective_fov_y_rad();
        assert!((base_fov - cam.fov_y_rad).abs() < 1e-6);

        cam.step_movement(
            MovementInput {
                zoom_held: true,
                ..Default::default()
            },
            0.0,
            0.05,
        );
        let mid_fov = cam.effective_fov_y_rad();
        assert!(mid_fov < base_fov);
        assert!(mid_fov > base_fov * 0.35);

        for _ in 0..30 {
            cam.step_movement(
                MovementInput {
                    zoom_held: true,
                    ..Default::default()
                },
                0.0,
                0.05,
            );
        }
        let zoomed_fov = cam.effective_fov_y_rad();
        assert!((zoomed_fov - base_fov * 0.35).abs() < 1e-3);

        for _ in 0..30 {
            cam.step_movement(MovementInput::default(), 0.0, 0.05);
        }
        assert!((cam.effective_fov_y_rad() - base_fov).abs() < 1e-3);
    }

    #[test]
    fn wading_in_shallow_water_slows_movement_without_swimming() {
        let mut dry_cam = FreeCamera {
            mode: MovementMode::Walking,
            ..Default::default()
        };
        dry_cam.snap_to_ground(194.4);
        let mut wade_cam = dry_cam.clone();
        let fwd = MovementInput {
            forward: 1.0,
            ..Default::default()
        };

        dry_cam.step_movement_with_water(fwd, 194.4, None, 0.25);
        wade_cam.step_movement_with_water(fwd, 194.4, Some(195.0), 0.25);

        assert!(wade_cam.is_in_water);
        assert!(!wade_cam.is_swimming);
        assert!(!wade_cam.is_underwater);
        assert_eq!(wade_cam.state_label(), "WADE");
        let dry_dist = (dry_cam.position.z - 420.0).abs();
        let wade_dist = (wade_cam.position.z - 420.0).abs();
        assert!(wade_dist < dry_dist * 0.9);
    }

    #[test]
    fn entering_deep_water_activates_swimming_and_buoyancy_floats_near_surface() {
        let mut cam = FreeCamera {
            mode: MovementMode::Walking,
            ..Default::default()
        };
        cam.snap_to_ground(190.0);

        for _ in 0..80 {
            cam.step_movement_with_water(MovementInput::default(), 190.0, Some(195.0), 0.05);
        }

        assert!(cam.is_in_water);
        assert!(cam.is_swimming);
        assert!(!cam.is_grounded);
        assert!(!cam.is_underwater);
        assert_eq!(cam.state_label(), "SWIM");
        assert!((cam.position.y - (195.0 + SWIM_SURFACE_EYE_OFFSET_M)).abs() < 0.25);
    }

    #[test]
    fn swimming_dive_and_ascend_respect_seabed_and_surface_ceiling() {
        let mut cam = FreeCamera {
            mode: MovementMode::Walking,
            ..Default::default()
        };
        cam.position.y = 195.0 + SWIM_SURFACE_EYE_OFFSET_M;
        cam.is_swimming = true;
        cam.is_in_water = true;

        for _ in 0..60 {
            cam.step_movement_with_water(
                MovementInput {
                    crouch_held: true,
                    ..Default::default()
                },
                190.0,
                Some(195.0),
                0.05,
            );
        }
        assert!(cam.is_underwater);
        assert_eq!(cam.state_label(), "DIVE");
        assert!(cam.position.y >= 190.0 + STANDING_EYE_HEIGHT_M - 0.01);

        for _ in 0..80 {
            cam.step_movement_with_water(
                MovementInput {
                    jump_held: true,
                    ..Default::default()
                },
                190.0,
                Some(195.0),
                0.05,
            );
        }
        assert!(!cam.is_underwater);
        assert!(cam.position.y <= 195.0 + SWIM_MAX_SURFACE_EYE_OFFSET_M + 0.01);
    }

    #[test]
    fn exiting_water_onto_shore_returns_to_walking_and_grounded() {
        let mut cam = FreeCamera {
            mode: MovementMode::Walking,
            ..Default::default()
        };
        cam.position.y = 195.0 + SWIM_SURFACE_EYE_OFFSET_M;
        cam.is_swimming = true;
        cam.is_in_water = true;

        cam.step_movement_with_water(MovementInput::default(), 196.0, Some(195.0), 0.05);

        assert!(!cam.is_swimming);
        assert!(!cam.is_in_water);
        assert!(cam.is_grounded);
        assert_eq!(cam.state_label(), "WALK");
        assert!((cam.position.y - (196.0 + STANDING_EYE_HEIGHT_M)).abs() < 0.01);
    }

    #[test]
    fn no_water_feature_keeps_normal_walking_at_low_elevation() {
        let mut cam = FreeCamera {
            mode: MovementMode::Walking,
            ..Default::default()
        };
        cam.snap_to_ground(185.0);
        cam.step_movement_with_water(
            MovementInput {
                forward: 1.0,
                ..Default::default()
            },
            185.0,
            None,
            0.2,
        );

        assert!(!cam.is_in_water);
        assert!(!cam.is_swimming);
        assert!(!cam.is_underwater);
        assert!(cam.is_grounded);
        assert_eq!(cam.state_label(), "WALK");
    }
}
