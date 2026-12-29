//! Keyboard and mouse input state for free-fly camera and live sun control.

use std::collections::HashSet;

use winit::event::{ElementState, MouseButton};
use winit::keyboard::{KeyCode, PhysicalKey};

use crate::scene::world::SceneState;

const MOUSE_SENSITIVITY_RAD_PER_PX: f32 = 0.0028;
const SUN_AZIMUTH_SPEED_RAD_PER_SEC: f32 = 0.85;
const SUN_ELEVATION_SPEED_RAD_PER_SEC: f32 = 0.55;

#[derive(Debug, Default)]
pub struct InputState {
    keys: HashSet<KeyCode>,
    right_mouse_down: bool,
    mouse_delta: (f32, f32),
}

impl InputState {
    pub fn on_key(
        &mut self,
        key: PhysicalKey,
        state: ElementState,
        scene: &mut SceneState,
    ) -> bool {
        let PhysicalKey::Code(code) = key else {
            return false;
        };
        match state {
            ElementState::Pressed => {
                if code == KeyCode::Escape {
                    return true;
                }
                if code == KeyCode::KeyG && !self.keys.contains(&code) {
                    scene.show_reference_ground = !scene.show_reference_ground;
                }
                self.keys.insert(code);
            }
            ElementState::Released => {
                self.keys.remove(&code);
            }
        }
        false
    }

    pub fn on_mouse_button(&mut self, button: MouseButton, state: ElementState) {
        if button == MouseButton::Right {
            self.right_mouse_down = state == ElementState::Pressed;
        }
    }

    pub fn on_mouse_motion(&mut self, dx: f64, dy: f64) {
        if self.right_mouse_down {
            self.mouse_delta.0 += dx as f32;
            self.mouse_delta.1 += dy as f32;
        }
    }

    pub fn apply_to_scene(&mut self, scene: &mut SceneState, dt_sec: f32) {
        let (dx, dy) = self.mouse_delta;
        self.mouse_delta = (0.0, 0.0);
        if dx != 0.0 || dy != 0.0 {
            scene.camera.rotate(
                dx * MOUSE_SENSITIVITY_RAD_PER_PX,
                -dy * MOUSE_SENSITIVITY_RAD_PER_PX,
            );
        }

        let mut forward = 0.0;
        let mut right = 0.0;
        let mut up = 0.0;
        if self.keys.contains(&KeyCode::KeyW) {
            forward += 1.0;
        }
        if self.keys.contains(&KeyCode::KeyS) {
            forward -= 1.0;
        }
        if self.keys.contains(&KeyCode::KeyD) {
            right += 1.0;
        }
        if self.keys.contains(&KeyCode::KeyA) {
            right -= 1.0;
        }
        if self.keys.contains(&KeyCode::Space) {
            up += 1.0;
        }
        if self.keys.contains(&KeyCode::ControlLeft) || self.keys.contains(&KeyCode::ControlRight) {
            up -= 1.0;
        }

        let boost = if self.keys.contains(&KeyCode::ShiftLeft)
            || self.keys.contains(&KeyCode::ShiftRight)
        {
            3.5
        } else {
            1.0
        };
        scene
            .camera
            .translate_local(forward, right, up, dt_sec * boost);

        let mut d_az = 0.0;
        let mut d_el = 0.0;
        if self.keys.contains(&KeyCode::ArrowRight) {
            d_az += SUN_AZIMUTH_SPEED_RAD_PER_SEC * dt_sec;
        }
        if self.keys.contains(&KeyCode::ArrowLeft) {
            d_az -= SUN_AZIMUTH_SPEED_RAD_PER_SEC * dt_sec;
        }
        if self.keys.contains(&KeyCode::ArrowUp) {
            d_el += SUN_ELEVATION_SPEED_RAD_PER_SEC * dt_sec;
        }
        if self.keys.contains(&KeyCode::ArrowDown) {
            d_el -= SUN_ELEVATION_SPEED_RAD_PER_SEC * dt_sec;
        }
        if d_az != 0.0 || d_el != 0.0 {
            scene.sun.adjust(d_az, d_el);
        }
    }
}
