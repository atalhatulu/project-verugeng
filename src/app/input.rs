//! Keyboard and mouse input state for walking/flying camera, cursor lock, sun, HUD, and reload.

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
    UnlockOrExit,
    ToggleCursorLock,
    ToggleHud,
    ToggleMenu,
    ToggleTuningMenu,
    TogglePause,
    TogglePlayStop,
    ReloadShaders,
    ScreenshotClipboard,
}

#[derive(Debug, Default)]
pub struct InputState {
    keys: HashSet<KeyCode>,
    pub cursor_locked: bool,
    pub cursor_pos: (f32, f32),
    left_mouse_down: bool,
    right_mouse_down: bool,
    wheel_delta: f32,
    mouse_delta: (f32, f32),
    last_space_press: Option<Instant>,
    pending_jump: bool,
}

impl InputState {
    pub fn clear_held_inputs(&mut self) {
        self.keys.clear();
        self.left_mouse_down = false;
        self.right_mouse_down = false;
        self.pending_jump = false;
        self.mouse_delta = (0.0, 0.0);
        self.wheel_delta = 0.0;
    }

    pub fn on_key(
        &mut self,
        key: PhysicalKey,
        state: ElementState,
        scene: &mut SceneState,
        runtime_hotkeys: bool,
        track_movement_keys: bool,
    ) -> KeyAction {
        let PhysicalKey::Code(code) = key else {
            return KeyAction::None;
        };
        match state {
            ElementState::Pressed => {
                if code == KeyCode::Escape {
                    return KeyAction::UnlockOrExit;
                }
                if !runtime_hotkeys {
                    if track_movement_keys {
                        self.keys.insert(code);
                    }
                    if code == KeyCode::F5 {
                        return KeyAction::TogglePlayStop;
                    }
                    if code == KeyCode::F6 {
                        return KeyAction::ReloadShaders;
                    }
                    if matches!(code, KeyCode::PrintScreen | KeyCode::F12) {
                        return KeyAction::ScreenshotClipboard;
                    }
                    return KeyAction::None;
                }
                let is_fresh = self.keys.insert(code);
                if is_fresh {
                    match code {
                        KeyCode::Tab => {
                            return KeyAction::ToggleCursorLock;
                        }
                        KeyCode::F2 => {
                            scene.wireframe_mode = !scene.wireframe_mode;
                        }
                        KeyCode::F3 => {
                            scene.show_hud = !scene.show_hud;
                            return KeyAction::ToggleHud;
                        }
                        KeyCode::F4 => {
                            scene.set_tree_lab_mode(!scene.tree_lab_mode);
                        }
                        KeyCode::F5 => {
                            return KeyAction::TogglePlayStop;
                        }
                        KeyCode::F6 => {
                            return KeyAction::ReloadShaders;
                        }
                        KeyCode::PrintScreen | KeyCode::F12 => {
                            return KeyAction::ScreenshotClipboard;
                        }
                        KeyCode::KeyM => {
                            return KeyAction::ToggleMenu;
                        }
                        KeyCode::KeyP => {
                            return KeyAction::TogglePause;
                        }
                        KeyCode::F7 => {
                            return KeyAction::ToggleTuningMenu;
                        }
                        KeyCode::KeyC => {
                            scene.dof_enabled = !scene.dof_enabled;
                            log::info!(
                                "DoF / Autofocus mode (C): {}",
                                if scene.dof_enabled { "ON" } else { "OFF" }
                            );
                        }
                        KeyCode::KeyG => {
                            scene.show_terrain = !scene.show_terrain;
                        }
                        KeyCode::KeyV => {
                            scene.show_foliage = !scene.show_foliage;
                        }
                        KeyCode::KeyB => {
                            scene.wind_storm_mode = !scene.wind_storm_mode;
                        }
                        KeyCode::KeyT => {
                            scene.cycle_time_speed();
                            scene.orbit_auto_enabled = true;
                        }
                        KeyCode::KeyL => {
                            scene.spawn_camera_light();
                            log::info!(
                                "Spawned point light ({} active)",
                                scene.runtime.iter_point_lights().count()
                            );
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

    /// Returns `true` if the left click requests locking the cursor.
    pub fn on_mouse_button(&mut self, button: MouseButton, state: ElementState) -> bool {
        match button {
            MouseButton::Left => {
                self.left_mouse_down = state == ElementState::Pressed;
                state == ElementState::Pressed && !self.cursor_locked
            }
            MouseButton::Right => {
                self.right_mouse_down = state == ElementState::Pressed;
                false
            }
            _ => false,
        }
    }

    pub fn on_mouse_wheel(&mut self, delta_lines: f32) {
        self.wheel_delta += delta_lines;
    }

    pub fn on_mouse_motion(&mut self, dx: f64, dy: f64) {
        if self.cursor_locked || self.right_mouse_down {
            self.mouse_delta.0 += dx as f32;
            self.mouse_delta.1 += dy as f32;
        }
    }

    pub fn on_cursor_moved(&mut self, x: f64, y: f64) {
        self.cursor_pos = (x as f32, y as f32);
    }

    pub fn apply_to_scene(
        &mut self,
        scene: &mut SceneState,
        dt_sec: f32,
        enable_mesh_collision: bool,
        allow_interaction: bool,
    ) {
        let (dx, dy) = self.mouse_delta;
        self.mouse_delta = (0.0, 0.0);
        let wheel = self.wheel_delta;
        self.wheel_delta = 0.0;

        if scene.tree_lab_mode {
            if dx != 0.0 || dy != 0.0 {
                scene.lab.yaw_rad -= dx * 0.008;
                scene.lab.pitch_rad = (scene.lab.pitch_rad + dy * 0.006).clamp(-1.1, 1.25);
                scene.lab.camera_locked = false;
            }
            if wheel != 0.0 {
                scene.lab.distance = (scene.lab.distance - wheel * 0.8).clamp(1.2, 28.0);
                scene.lab.camera_locked = false;
            }
            if !scene.lab.camera_locked {
                scene.lab.sync_camera(&mut scene.camera);
            }
        } else if scene.in_play_mode && scene.camera_rig.is_script_controlling() {
            // Single-authority handoff: Fly camera input yields while a CameraScript owns the view.
            self.pending_jump = false;
        } else {
            if dx != 0.0 || dy != 0.0 {
                let zoom_sens = 1.0 - 0.65 * scene.camera.zoom_factor.clamp(0.0, 1.0);
                scene.camera.rotate(
                    dx * MOUSE_SENSITIVITY_RAD_PER_PX * zoom_sens,
                    -dy * MOUSE_SENSITIVITY_RAD_PER_PX * zoom_sens,
                );
            }

            let ctrl_down = self.keys.contains(&KeyCode::ControlLeft)
                || self.keys.contains(&KeyCode::ControlRight);
            let editor_fly_active = allow_interaction || (self.right_mouse_down && !ctrl_down);

            // Dual mouse wheel in editor: dolly when idle, adjust fly speed while RMB-flying.
            if !allow_interaction && wheel != 0.0 {
                if self.right_mouse_down {
                    scene.camera.move_speed_mps =
                        (scene.camera.move_speed_mps * 1.15_f32.powf(wheel)).clamp(2.0, 240.0);
                } else {
                    let step = (scene.camera.move_speed_mps * 0.12).clamp(0.5, 18.0);
                    scene.camera.position += scene.camera.forward() * (wheel * step);
                }
            }

            let mut forward = 0.0;
            let mut right = 0.0;
            if editor_fly_active {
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
            }

            let jump_held = editor_fly_active
                && (self.keys.contains(&KeyCode::Space)
                    || (!allow_interaction && self.keys.contains(&KeyCode::KeyE)));
            let jump_just_pressed = allow_interaction && self.pending_jump;
            self.pending_jump = false;
            let crouch_held = if allow_interaction {
                ctrl_down
            } else {
                editor_fly_active && self.keys.contains(&KeyCode::KeyQ)
            };
            let sprint_held = editor_fly_active
                && (self.keys.contains(&KeyCode::ShiftLeft)
                    || self.keys.contains(&KeyCode::ShiftRight));
            let zoom_held = editor_fly_active && self.keys.contains(&KeyCode::KeyZ);

            let ground_y = if scene
                .runtime
                .has_feature(crate::scene::runtime::SceneFeature::Terrain)
            {
                scene
                    .terrain_heights
                    .sample_height_m(scene.camera.position.x, scene.camera.position.z)
            } else {
                0.0
            };

            let water_level = scene
                .runtime
                .has_feature(crate::scene::runtime::SceneFeature::Water)
                .then_some(scene.terrain.water_level_m);

            let old_feet = glam::Vec3::new(
                scene.camera.position.x,
                scene.camera.position.y - scene.camera.current_eye_height,
                scene.camera.position.z,
            );
            scene.camera.step_movement_with_water(
                MovementInput {
                    forward,
                    right,
                    jump_held,
                    jump_just_pressed,
                    crouch_held,
                    sprint_held,
                    zoom_held,
                },
                ground_y,
                water_level,
                dt_sec,
            );
            if enable_mesh_collision
                && scene.camera.mode == crate::scene::camera::MovementMode::Walking
            {
                let colliders = crate::scene::collision::collect_box_colliders(&scene.runtime);
                if !colliders.is_empty() {
                    let desired_feet = glam::Vec3::new(
                        scene.camera.position.x,
                        scene.camera.position.y - scene.camera.current_eye_height,
                        scene.camera.position.z,
                    );
                    let (resolved, landed) = crate::scene::collision::resolve_character_motion(
                        old_feet,
                        desired_feet,
                        crate::scene::collision::PLAYER_RADIUS_M,
                        crate::scene::collision::STEP_HEIGHT_M,
                        &colliders,
                    );
                    scene.camera.position.x = resolved.x;
                    scene.camera.position.z = resolved.z;
                    scene.camera.position.y = resolved.y + scene.camera.current_eye_height;
                    if landed {
                        let shallow_or_dry = water_level.is_none_or(|wl| {
                            wl - resolved.y < crate::scene::camera::SWIM_EXIT_DEPTH_M
                        });
                        if !scene.camera.is_swimming || shallow_or_dry {
                            scene.camera.is_swimming = false;
                            scene.camera.is_grounded = true;
                            scene.camera.vertical_velocity = 0.0;
                        } else {
                            scene.camera.vertical_velocity =
                                scene.camera.vertical_velocity.max(0.0);
                        }
                    }
                }
            }
        }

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
            scene.orbit_auto_enabled = false;
            scene.sun.adjust(d_az, d_el);
        }

        scene.update_interaction(
            allow_interaction && self.right_mouse_down && !scene.show_menu,
            dt_sec,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn editor_ctrl_shortcuts_do_not_move_camera_and_clear_held_inputs_resets_state() {
        let mut input = InputState::default();
        let mut scene = SceneState::new(7);
        let start_pos = scene.camera.position;

        // Hold Ctrl + S / D / Z in editor mode (allow_interaction = false).
        input.on_key(
            PhysicalKey::Code(KeyCode::ControlLeft),
            ElementState::Pressed,
            &mut scene,
            false,
            true,
        );
        input.on_key(
            PhysicalKey::Code(KeyCode::KeyS),
            ElementState::Pressed,
            &mut scene,
            false,
            true,
        );
        input.on_key(
            PhysicalKey::Code(KeyCode::KeyD),
            ElementState::Pressed,
            &mut scene,
            false,
            true,
        );
        input.on_key(
            PhysicalKey::Code(KeyCode::KeyZ),
            ElementState::Pressed,
            &mut scene,
            false,
            true,
        );
        input.apply_to_scene(&mut scene, 1.0 / 60.0, false, false);
        assert_eq!(scene.camera.position, start_pos);

        input.on_mouse_button(MouseButton::Right, ElementState::Pressed);
        input.clear_held_inputs();
        assert!(input.keys.is_empty());
        assert!(!input.right_mouse_down);
        assert!(!input.left_mouse_down);
    }

    #[test]
    fn f5_f6_and_editor_rmb_camera_gate() {
        let mut input = InputState::default();
        let mut scene = SceneState::new(7);
        assert_eq!(
            input.on_key(
                PhysicalKey::Code(KeyCode::F5),
                ElementState::Pressed,
                &mut scene,
                false,
                true
            ),
            KeyAction::TogglePlayStop
        );
        assert_eq!(
            input.on_key(
                PhysicalKey::Code(KeyCode::F6),
                ElementState::Pressed,
                &mut scene,
                false,
                true
            ),
            KeyAction::ReloadShaders
        );
        input.clear_held_inputs();

        // Without RMB in editor mode, WASD/E/Q must NOT move the camera.
        let p0 = scene.camera.position;
        for k in [KeyCode::KeyW, KeyCode::KeyE, KeyCode::KeyD] {
            input.on_key(
                PhysicalKey::Code(k),
                ElementState::Pressed,
                &mut scene,
                false,
                true,
            );
        }
        input.apply_to_scene(&mut scene, 1.0 / 60.0, false, false);
        assert_eq!(scene.camera.position, p0);

        // With RMB held in editor mode, WASD/E moves the camera.
        input.on_mouse_button(MouseButton::Right, ElementState::Pressed);
        input.apply_to_scene(&mut scene, 1.0 / 60.0, false, false);
        assert!((scene.camera.position - p0).length() > 0.01);

        // Ctrl + RMB must NOT push the editor camera down.
        input.clear_held_inputs();
        let p_ctrl = scene.camera.position;
        input.on_key(
            PhysicalKey::Code(KeyCode::ControlLeft),
            ElementState::Pressed,
            &mut scene,
            false,
            true,
        );
        input.on_mouse_button(MouseButton::Right, ElementState::Pressed);
        input.apply_to_scene(&mut scene, 1.0 / 60.0, false, false);
        assert_eq!(scene.camera.position.y, p_ctrl.y);

        // Dual wheel: idle wheel dollies position, RMB wheel adjusts move_speed_mps.
        input.clear_held_inputs();
        let speed0 = scene.camera.move_speed_mps;
        let pos0 = scene.camera.position;
        input.on_mouse_wheel(2.0);
        input.apply_to_scene(&mut scene, 1.0 / 60.0, false, false);
        assert_eq!(scene.camera.move_speed_mps, speed0);
        assert!((scene.camera.position - pos0).dot(scene.camera.forward()) > 0.5);

        let pos1 = scene.camera.position;
        input.on_mouse_button(MouseButton::Right, ElementState::Pressed);
        input.on_mouse_wheel(2.0);
        input.apply_to_scene(&mut scene, 1.0 / 60.0, false, false);
        assert!(scene.camera.move_speed_mps > speed0);
        assert!((scene.camera.position - pos1).length() < 1e-4);
    }
}
