//! Keyboard and mouse input state for walking/flying camera, sun, HUD, and hot-reload.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use winit::event::{ElementState, MouseButton};
use winit::keyboard::{KeyCode, PhysicalKey};

use crate::scene::camera::MovementInput;
use crate::scene::world::SceneState;

const MOUSE_SENSITIVITY_RAD_PER_PX: f32 = 0.0028;
const SUN_AZIMUTH_SPEED_RAD_PER_SEC: f32 = 0.85;
const SUN_ELEVATION_SPEED_RAD_PER_SEC: f32 = 0.55;
const DOUBLE_SPACE_WINDOW: Duration = Duration::from_millis(300);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyAction {
    None,
    Exit,
    ToggleHud,
    ReloadShaders,
}

#[derive(Debug, Default)]
pub struct InputState {
    keys: HashSet<KeyCode>,
    right_mouse_down: bool,
    mouse_delta: (f32, f32),
    last_space_press: Option<Instant>,
    pending_jump: bool,
}

impl InputState {
    pub fn on_key(
        &mut self,
        key: PhysicalKey,
        state: ElementState,
        scene: &mut SceneState,
    ) -> KeyAction {
        let PhysicalKey::Code(code) = key else {
            return KeyAction::None;
        };
        match state {
            ElementState::Pressed => {
                let is_fresh = self.keys.insert(code);
                if code == KeyCode::Escape {
                    return KeyAction::Exit;
                }
                if is_fresh {
                    match code {
                        KeyCode::F3 => {
                            scene.show_hud = !scene.show_hud;
                            return KeyAction::ToggleHud;
                        }
                        KeyCode::F5 => {
                            return KeyAction::ReloadShaders;
                        }
                        KeyCode::KeyG => {
                            scene.show_terrain = !scene.show_terrain;
                        }
                        KeyCode::Space => {
                            let now = Instant::now();
                            if let Some(prev) = self.last_space_press
                                && now.duration_since(prev) <= DOUBLE_SPACE_WINDOW
                            {
                                scene.camera.toggle_flight_mode();
                                self.last_space_press = None;
                            } else {
                                self.last_space_press = Some(now);
                                self.pending_jump = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            ElementState::Released => {
                self.keys.remove(&code);
            }
        }
        KeyAction::None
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

        let jump_held = self.keys.contains(&KeyCode::Space);
        let jump_just_pressed = self.pending_jump;
        self.pending_jump = false;
        let crouch_held =
            self.keys.contains(&KeyCode::ControlLeft) || self.keys.contains(&KeyCode::ControlRight);
        let sprint_held =
            self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight);

        let ground_y = scene
            .terrain_heights
            .sample_height_m(scene.camera.position.x, scene.camera.position.z);

        scene.camera.step_movement(
            MovementInput {
                forward,
                right,
                jump_held,
                jump_just_pressed,
                crouch_held,
                sprint_held,
            },
            ground_y,
            dt_sec,
        );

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
