//! `winit 0.30` event loop driving the Vulkan 1.3 HDR renderer.

use std::path::PathBuf;
use std::time::Instant;

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::app::input::{InputState, KeyAction};
use crate::core::clock::FixedStepClock;
use crate::core::config::EngineConfig;
use crate::core::error::EngineError;
use crate::gfx::gpu_types::FrameUniforms;
use crate::gfx::vulkan::hud::{CrosshairMode, HudLabel, HudMenuItem, HudMetrics};
use crate::gfx::vulkan::{ScreenshotTarget, VulkanRenderer};
use crate::scene::world::SceneState;

pub struct RunOutcome {
    pub frames_rendered: u32,
    pub validation_errors: u64,
    pub validation_warnings: u64,
}

#[allow(clippy::too_many_arguments)]
pub fn run_windowed(
    config: EngineConfig,
    smoke_frames: Option<u32>,
    screenshot_path: Option<PathBuf>,
    initial_time_hours: Option<f64>,
    camera_override: Option<([f32; 3], f32, f32)>,
    tree_lab: bool,
    enable_dof: bool,
    walk_mode: bool,
    no_crosshair: bool,
    no_hud: bool,
    no_lights: bool,
    open_menu: bool,
    debug_view: Option<crate::scene::world::DebugViewMode>,
    initial_season: Option<crate::scene::world::Season>,
    initial_weather: Option<crate::scene::world::WeatherPreset>,
) -> Result<RunOutcome, EngineError> {
    config.validate()?;
    let event_loop =
        EventLoop::new().map_err(|e| EngineError::Window(format!("EventLoop::new failed: {e}")))?;

    let world_seed = config.world_seed;
    let mut scene = SceneState::new(world_seed);
    if let Some(hours) = initial_time_hours {
        scene.set_time_of_day(hours);
    }
    if tree_lab {
        scene.set_tree_lab_mode(true);
    }
    if enable_dof {
        scene.dof_enabled = true;
    }
    if walk_mode {
        scene.camera.mode = crate::scene::camera::MovementMode::Walking;
    }
    if no_crosshair {
        scene.show_crosshair = false;
    }
    if no_hud {
        scene.show_hud = false;
    }
    if no_lights {
        scene.point_lights_enabled = false;
    }
    if open_menu {
        scene.show_menu = true;
    }
    if let Some(dv) = debug_view {
        scene.debug_view = dv;
    }
    if let Some(season) = initial_season {
        scene.set_season(season);
    }
    if let Some(weather) = initial_weather {
        scene.set_weather_immediate(weather);
    }
    let mut app = VerugengApp {
        config,
        smoke_frames,
        screenshot_path,
        camera_override,
        walk_mode,
        screenshot_taken: false,
        pending_clipboard_shot: false,
        window: None,
        renderer: None,
        scene,
        input: InputState::default(),
        clock: FixedStepClock::default(),
        last_frame: Instant::now(),
        fps_timer: Instant::now(),
        fps_frames: 0,
        smoothed_fps: 60.0,
        smoothed_frame_ms: 16.67,
        total_frames: 0,
        validation_errors: 0,
        validation_warnings: 0,
        error: None,
    };

    event_loop
        .run_app(&mut app)
        .map_err(|e| EngineError::Window(format!("event_loop.run_app failed: {e}")))?;

    if let Some(err) = app.error {
        return Err(err);
    }

    if let Some(renderer) = app.renderer.take() {
        let (e, w) = renderer.validation_counts();
        app.validation_errors = e;
        app.validation_warnings = w;
        drop(renderer);
    }

    if smoke_frames.is_some() && (app.validation_errors > 0 || app.validation_warnings > 0) {
        return Err(EngineError::ValidationFailed {
            errors: app.validation_errors,
            warnings: app.validation_warnings,
        });
    }

    Ok(RunOutcome {
        frames_rendered: app.total_frames,
        validation_errors: app.validation_errors,
        validation_warnings: app.validation_warnings,
    })
}

struct VerugengApp {
    config: EngineConfig,
    smoke_frames: Option<u32>,
    screenshot_path: Option<PathBuf>,
    camera_override: Option<([f32; 3], f32, f32)>,
    walk_mode: bool,
    screenshot_taken: bool,
    pending_clipboard_shot: bool,
    window: Option<Window>,
    renderer: Option<VulkanRenderer>,
    scene: SceneState,
    input: InputState,
    clock: FixedStepClock,
    last_frame: Instant,
    fps_timer: Instant,
    fps_frames: u32,
    smoothed_fps: f32,
    smoothed_frame_ms: f32,
    total_frames: u32,
    validation_errors: u64,
    validation_warnings: u64,
    error: Option<EngineError>,
}

impl VerugengApp {
    fn set_cursor_lock(&mut self, locked: bool) {
        if self.smoke_frames.is_some() {
            return;
        }
        let Some(window) = self.window.as_ref() else {
            return;
        };
        if locked {
            let grabbed = window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
            if grabbed.is_ok() {
                window.set_cursor_visible(false);
                self.input.cursor_locked = true;
            }
        } else {
            let _ = window.set_cursor_grab(CursorGrabMode::None);
            window.set_cursor_visible(true);
            self.input.cursor_locked = false;
        }
    }

    fn capture_validation_and_exit(&mut self, event_loop: &ActiveEventLoop) {
        self.set_cursor_lock(false);
        if let Some(renderer) = self.renderer.take() {
            let (e, w) = renderer.validation_counts();
            self.validation_errors = e;
            self.validation_warnings = w;
            let (used_mib, budget_mib) = renderer.vram_summary_mib();
            let t = renderer.gpu_timings();
            log::info!(
                "GPU pass timings (ms): sky={:.2} shadow={:.2} terrain={:.2} aof={:.2} clouds={:.2} water={:.2} foliage={:.2} post={:.2} total={:.2}",
                t.sky_ms,
                t.shadow_ms,
                t.terrain_ms,
                t.aof_ms,
                t.clouds_ms,
                t.water_ms,
                t.foliage_ms,
                t.post_ms,
                t.total_gpu_ms
            );
            log::info!(
                "Shutting down `{}` after {} frame(s): VRAM {:.1} / {} MiB, validation {} error(s), {} warning(s)",
                renderer.device_name(),
                self.total_frames,
                used_mib,
                budget_mib,
                e,
                w
            );
            drop(renderer);
        }
        event_loop.exit();
    }
}

impl ApplicationHandler for VerugengApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(&self.config.window.title)
            .with_inner_size(LogicalSize::new(
                self.config.window.width as f64,
                self.config.window.height as f64,
            ));

        let window = match event_loop.create_window(attrs) {
            Ok(w) => w,
            Err(e) => {
                self.error = Some(EngineError::Window(format!("create_window failed: {e}")));
                event_loop.exit();
                return;
            }
        };

        let size = window.inner_size();
        let win_handle = match window.window_handle() {
            Ok(h) => h.as_raw(),
            Err(e) => {
                self.error = Some(EngineError::Window(format!("window_handle failed: {e}")));
                event_loop.exit();
                return;
            }
        };
        let disp_handle = match window.display_handle() {
            Ok(h) => h.as_raw(),
            Err(e) => {
                self.error = Some(EngineError::Window(format!("display_handle failed: {e}")));
                event_loop.exit();
                return;
            }
        };

        match VulkanRenderer::new(
            win_handle,
            disp_handle,
            &self.config,
            &self.scene,
            size.width,
            size.height,
        ) {
            Ok(mut renderer) => {
                if let Some(heights) = renderer.take_initial_terrain_heights() {
                    self.scene.set_terrain_heights(heights);
                }
                if let Some((pos, yaw_deg, pitch_deg)) = self.camera_override {
                    self.scene.camera.position = glam::Vec3::from_array(pos);
                    self.scene.camera.yaw_rad = yaw_deg.to_radians();
                    self.scene.camera.pitch_rad = pitch_deg.to_radians();
                    if self.walk_mode {
                        self.scene.camera.mode = crate::scene::camera::MovementMode::Walking;
                        let ground_y = self.scene.terrain_heights.sample_height_m(pos[0], pos[2]);
                        self.scene.camera.snap_to_ground(ground_y);
                    } else {
                        self.scene.camera.mode = crate::scene::camera::MovementMode::Flying;
                    }
                }
                self.renderer = Some(renderer);
                self.window = Some(window);
                self.last_frame = Instant::now();
                self.fps_timer = Instant::now();
            }
            Err(err) => {
                self.error = Some(err);
                event_loop.exit();
            }
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta } = event {
            self.input.on_mouse_motion(delta.0, delta.1);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                self.capture_validation_and_exit(event_loop);
            }
            WindowEvent::Focused(false) => {
                self.set_cursor_lock(false);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                match self
                    .input
                    .on_key(event.physical_key, event.state, &mut self.scene)
                {
                    KeyAction::UnlockOrExit => {
                        if self.scene.show_menu {
                            self.scene.show_menu = false;
                        } else if self.input.cursor_locked {
                            self.set_cursor_lock(false);
                        } else {
                            self.capture_validation_and_exit(event_loop);
                        }
                    }
                    KeyAction::ToggleCursorLock => {
                        self.set_cursor_lock(!self.input.cursor_locked);
                    }
                    KeyAction::ToggleMenu => {
                        self.scene.show_menu = !self.scene.show_menu;
                        if self.scene.show_menu {
                            self.set_cursor_lock(false);
                        }
                    }
                    KeyAction::ReloadShaders => {
                        if let Some(renderer) = self.renderer.as_mut()
                            && let Err(err) = renderer.reload_shaders()
                        {
                            log::error!("shader hot-reload failed (keeping previous):\n{err}");
                        }
                    }
                    KeyAction::ScreenshotClipboard => {
                        self.pending_clipboard_shot = true;
                    }
                    KeyAction::ToggleHud | KeyAction::None => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.input.on_cursor_moved(position.x, position.y);
            }
            WindowEvent::MouseInput { button, state, .. } => {
                if self.scene.show_menu
                    && button == winit::event::MouseButton::Left
                    && state == winit::event::ElementState::Pressed
                    && let Some(sz) = self.window.as_ref().map(|w| w.inner_size())
                {
                    let (cx, cy) = self.input.cursor_pos;
                    let (panel, items) = build_menu_items(sz.width as f32, &self.scene, (cx, cy));
                    let mut hit_action = None;
                    for item in &items {
                        if !item.is_header
                            && cx >= item.x
                            && cx <= item.x + item.w
                            && cy >= item.y
                            && cy <= item.y + item.h
                        {
                            hit_action = item.action;
                            break;
                        }
                    }
                    if let Some(action) = hit_action {
                        if apply_menu_action(action, &mut self.scene)
                            && let Some(renderer) = self.renderer.as_mut()
                            && let Err(err) = renderer.reload_shaders()
                        {
                            log::error!("shader hot-reload failed (keeping previous):\n{err}");
                        }
                        return;
                    }
                    let in_panel = cx >= panel[0]
                        && cx <= panel[0] + panel[2]
                        && cy >= panel[1]
                        && cy <= panel[1] + panel[3];
                    if !in_panel {
                        self.scene.show_menu = false;
                    }
                    return;
                }
                if self.input.on_mouse_button(button, state) {
                    self.set_cursor_lock(true);
                }
            }
            WindowEvent::Resized(size) => {
                if size.width > 0
                    && size.height > 0
                    && let Some(renderer) = self.renderer.as_mut()
                    && let Err(err) = renderer.resize(size.width, size.height)
                {
                    self.error = Some(err);
                    self.capture_validation_and_exit(event_loop);
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = now.duration_since(self.last_frame).as_secs_f64();
                self.last_frame = now;

                if dt > 0.0 && dt.is_finite() {
                    let inst_ms = (dt * 1000.0) as f32;
                    let inst_fps = (1.0 / dt) as f32;
                    self.smoothed_frame_ms = self.smoothed_frame_ms * 0.9 + inst_ms * 0.1;
                    self.smoothed_fps = self.smoothed_fps * 0.9 + inst_fps * 0.1;
                }

                self.input.apply_to_scene(&mut self.scene, dt as f32);
                let step = self.clock.advance(dt);
                for _ in 0..step.steps {
                    self.scene.step_fixed(self.clock.fixed_dt());
                }

                let size = self.window.as_ref().map(|w| w.inner_size());
                if let Some(size) = size
                    && (size.width == 0 || size.height == 0)
                {
                    return;
                }

                if let Some(renderer) = self.renderer.as_mut() {
                    if renderer.needs_resize
                        && let Some(size) = size
                        && let Err(err) = renderer.resize(size.width, size.height)
                    {
                        self.error = Some(err);
                        self.capture_validation_and_exit(event_loop);
                        return;
                    }

                    let (vram_used_mib, vram_budget_mib) = renderer.vram_summary_mib();
                    let status = renderer.shader_status.clone();
                    let asset_tris = renderer.foliage_asset_tris();
                    let tri_strs = [
                        format!("{} TRIS", asset_tris[0]),
                        format!("{} TRIS", asset_tris[1]),
                        format!("{} TRIS", asset_tris[2]),
                        format!("{} TRIS", asset_tris[3]),
                        format!("{} TRIS", asset_tris[4]),
                    ];
                    let mut labels: Vec<HudLabel<'_>> = Vec::new();
                    if self.scene.tree_lab_mode
                        && let Some(sz) = size
                    {
                        let vp =
                            FrameUniforms::unjittered_view_proj(&self.scene, sz.width, sz.height);
                        for (world_pos, text, tri_idx) in [
                            ([-8.0_f32, 11.4, 0.0], "LOD 0", 0usize),
                            ([0.0_f32, 11.4, 0.0], "LOD 1", 1usize),
                            ([8.0_f32, 11.4, 0.0], "LOD 2", 2usize),
                            ([-6.5_f32, 2.4, 9.5], "ROCK A", 3usize),
                            ([-2.8_f32, 2.4, 9.5], "ROCK B", 3usize),
                            ([0.8_f32, 2.4, 9.5], "JUNIPER", 4usize),
                            ([4.2_f32, 2.4, 9.5], "HEATHER", 4usize),
                            ([7.6_f32, 2.4, 9.5], "BIRCH", 4usize),
                        ] {
                            let clip =
                                vp * glam::Vec4::new(world_pos[0], world_pos[1], world_pos[2], 1.0);
                            if clip.w > 0.0 {
                                let ndc = clip / clip.w;
                                let sx = (ndc.x * 0.5 + 0.5) * sz.width as f32;
                                let sy = (ndc.y * 0.5 + 0.5) * sz.height as f32;
                                if sx >= 0.0
                                    && sx <= sz.width as f32
                                    && sy >= 0.0
                                    && sy <= sz.height as f32
                                {
                                    labels.push(HudLabel { x: sx, y: sy, text });
                                    labels.push(HudLabel {
                                        x: sx,
                                        y: sy + 28.0,
                                        text: &tri_strs[tri_idx],
                                    });
                                }
                            }
                        }
                    }
                    let (menu_panel, owned_menu) = if self.scene.show_menu
                        && let Some(sz) = size
                    {
                        build_menu_items(sz.width as f32, &self.scene, self.input.cursor_pos)
                    } else {
                        ([0.0; 4], Vec::new())
                    };
                    let menu_items: Vec<HudMenuItem<'_>> = owned_menu
                        .iter()
                        .map(|m| HudMenuItem {
                            x: m.x,
                            y: m.y,
                            w: m.w,
                            h: m.h,
                            label: m.label,
                            value: m.value.as_str(),
                            active: m.active,
                            hovered: m.hovered,
                            is_header: m.is_header,
                        })
                        .collect();
                    let hud_metrics = HudMetrics {
                        fps: self.smoothed_fps,
                        frame_ms: self.smoothed_frame_ms,
                        mode_label: self.scene.camera.mode.label(),
                        is_crouching: self.scene.camera.is_crouching,
                        pos: self.scene.camera.position.to_array(),
                        sun_el_deg: self.scene.sun.elevation_rad.to_degrees(),
                        sun_az_deg: self.scene.sun.azimuth_rad.to_degrees(),
                        time_hours: self.scene.time_of_day_hours,
                        time_speed: self.scene.time_speed_multiplier(),
                        vram_used_mib,
                        vram_budget_mib,
                        shader_status: &status,
                        wireframe: self.scene.wireframe_mode,
                        show_telemetry: self.scene.show_hud,
                        show_crosshair: self.scene.show_crosshair,
                        crosshair_mode: if self.scene.held_light.is_some() {
                            CrosshairMode::Holding
                        } else if self.scene.hovered_light.is_some() {
                            CrosshairMode::Interactable
                        } else {
                            CrosshairMode::Normal
                        },
                        dof_active: self.scene.is_dof_active(),
                        menu_open: self.scene.show_menu,
                        menu_panel,
                        menu_items: &menu_items,
                        gpu_timings: renderer.gpu_timings(),
                        labels: &labels,
                    };

                    let next_frame_num = self.total_frames + 1;
                    let target_shot_frame = self.smoke_frames.unwrap_or(5);
                    let take_shot = if self.pending_clipboard_shot {
                        self.pending_clipboard_shot = false;
                        Some(ScreenshotTarget::Clipboard)
                    } else if !self.screenshot_taken
                        && self.screenshot_path.is_some()
                        && next_frame_num >= target_shot_frame
                    {
                        self.screenshot_taken = true;
                        self.screenshot_path.as_deref().map(ScreenshotTarget::File)
                    } else {
                        None
                    };

                    if let Err(err) = renderer.render_frame(&self.scene, hud_metrics, take_shot) {
                        self.error = Some(err);
                        self.capture_validation_and_exit(event_loop);
                        return;
                    }

                    self.total_frames += 1;
                    self.fps_frames += 1;

                    let elapsed = self.fps_timer.elapsed().as_secs_f64();
                    if elapsed >= 1.0 {
                        let fps = self.fps_frames as f64 / elapsed;
                        let sun_deg = self.scene.sun.elevation_rad.to_degrees();
                        if let Some(window) = self.window.as_ref() {
                            window.set_title(&format!(
                                "{} | {:.0} FPS | {} | Sun {:.1}° | VRAM {:.1}/{} MiB",
                                self.config.window.title,
                                fps,
                                self.scene.camera.mode.label(),
                                sun_deg,
                                vram_used_mib,
                                vram_budget_mib
                            ));
                        }
                        self.fps_frames = 0;
                        self.fps_timer = Instant::now();
                    }
                }

                if let Some(target) = self.smoke_frames
                    && self.total_frames >= target
                {
                    self.capture_validation_and_exit(event_loop);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

#[derive(Clone, Copy)]
enum MenuAction {
    ToggleFlightMode,
    ToggleTreeLab,
    ToggleDof,
    ToggleCrosshair,
    ToggleHud,
    ToggleTerrain,
    ToggleFoliage,
    ToggleWireframe,
    ToggleWindStorm,
    CycleClouds,
    CycleSeason,
    CycleWeather,
    TogglePointLights,
    SpawnLight,
    CycleDebugView,
    CycleTimeSpeed,
    SetTime(f64),
    ReloadShaders,
}

struct OwnedMenuItem {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    label: &'static str,
    value: String,
    active: bool,
    hovered: bool,
    is_header: bool,
    action: Option<MenuAction>,
}

fn on_off(v: bool) -> String {
    if v { "ON" } else { "OFF" }.to_string()
}

fn build_menu_items(
    viewport_w: f32,
    scene: &SceneState,
    cursor_pos: (f32, f32),
) -> ([f32; 4], Vec<OwnedMenuItem>) {
    let pw = 308.0_f32;
    let px = (viewport_w - pw - 12.0).max(12.0);
    let py = 12.0_f32;
    let pad = 10.0_f32;
    let row_w = pw - pad * 2.0;
    let row_h = 26.0_f32;
    let header_h = 24.0_f32;
    let gap = 4.0_f32;

    let mut y = py + pad;
    let mut items = Vec::with_capacity(20);

    let push_hdr = |items: &mut Vec<OwnedMenuItem>, y: &mut f32, label: &'static str| {
        items.push(OwnedMenuItem {
            x: px + pad,
            y: *y,
            w: row_w,
            h: header_h,
            label,
            value: String::new(),
            active: false,
            hovered: false,
            is_header: true,
            action: None,
        });
        *y += header_h + gap;
    };

    let push_btn = |items: &mut Vec<OwnedMenuItem>,
                    y: &mut f32,
                    label: &'static str,
                    value: String,
                    active: bool,
                    action: MenuAction| {
        let bx = px + pad;
        let hovered = cursor_pos.0 >= bx
            && cursor_pos.0 <= bx + row_w
            && cursor_pos.1 >= *y
            && cursor_pos.1 <= *y + row_h;
        items.push(OwnedMenuItem {
            x: bx,
            y: *y,
            w: row_w,
            h: row_h,
            label,
            value,
            active,
            hovered,
            is_header: false,
            action: Some(action),
        });
        *y += row_h + gap;
    };

    let is_fly = matches!(
        scene.camera.mode,
        crate::scene::camera::MovementMode::Flying
    );

    push_hdr(&mut items, &mut y, "VERUGENG MENU [M]");
    push_hdr(&mut items, &mut y, "CAMERA / VIEW");
    push_btn(
        &mut items,
        &mut y,
        "MODE",
        if is_fly { "FLY" } else { "WALK" }.to_string(),
        is_fly,
        MenuAction::ToggleFlightMode,
    );
    push_btn(
        &mut items,
        &mut y,
        "TREE LAB",
        on_off(scene.tree_lab_mode),
        scene.tree_lab_mode,
        MenuAction::ToggleTreeLab,
    );
    push_btn(
        &mut items,
        &mut y,
        "DOF FOCUS",
        on_off(scene.dof_enabled),
        scene.dof_enabled,
        MenuAction::ToggleDof,
    );
    push_btn(
        &mut items,
        &mut y,
        "CROSSHAIR",
        on_off(scene.show_crosshair),
        scene.show_crosshair,
        MenuAction::ToggleCrosshair,
    );
    push_btn(
        &mut items,
        &mut y,
        "HUD STATS",
        on_off(scene.show_hud),
        scene.show_hud,
        MenuAction::ToggleHud,
    );

    push_hdr(&mut items, &mut y, "WORLD / RENDER");
    push_btn(
        &mut items,
        &mut y,
        "TERRAIN",
        on_off(scene.show_terrain),
        scene.show_terrain,
        MenuAction::ToggleTerrain,
    );
    push_btn(
        &mut items,
        &mut y,
        "FOLIAGE",
        on_off(scene.show_foliage),
        scene.show_foliage,
        MenuAction::ToggleFoliage,
    );
    push_btn(
        &mut items,
        &mut y,
        "WIREFRAME",
        on_off(scene.wireframe_mode),
        scene.wireframe_mode,
        MenuAction::ToggleWireframe,
    );
    push_btn(
        &mut items,
        &mut y,
        "WIND STORM",
        on_off(scene.wind_storm_mode),
        scene.wind_storm_mode,
        MenuAction::ToggleWindStorm,
    );
    push_btn(
        &mut items,
        &mut y,
        "CLOUDS",
        scene.cloud_preset.label().to_string(),
        scene.cloud_preset != crate::scene::world::CloudCoverPreset::Clear,
        MenuAction::CycleClouds,
    );
    push_btn(
        &mut items,
        &mut y,
        "SEASON",
        scene.season.label().to_string(),
        scene.season != crate::scene::world::Season::Summer,
        MenuAction::CycleSeason,
    );
    push_btn(
        &mut items,
        &mut y,
        "WEATHER",
        scene.weather.label().to_string(),
        scene.weather != crate::scene::world::WeatherPreset::Clear,
        MenuAction::CycleWeather,
    );
    push_btn(
        &mut items,
        &mut y,
        "SCENE LIGHTS",
        on_off(scene.point_lights_enabled),
        scene.point_lights_enabled,
        MenuAction::TogglePointLights,
    );
    push_btn(
        &mut items,
        &mut y,
        "SPAWN LIGHT [L]",
        format!(
            "{}/{}",
            scene.point_lights.len(),
            crate::scene::world::MAX_POINT_LIGHTS
        ),
        !scene.point_lights.is_empty(),
        MenuAction::SpawnLight,
    );
    push_btn(
        &mut items,
        &mut y,
        "DEBUG VIEW",
        scene.debug_view.label().to_string(),
        scene.debug_view != crate::scene::world::DebugViewMode::Off,
        MenuAction::CycleDebugView,
    );

    push_hdr(&mut items, &mut y, "TIME / SUN");
    push_btn(
        &mut items,
        &mut y,
        "TIME SPEED",
        format!("{:.0}X", scene.time_speed_multiplier()),
        scene.time_speed_multiplier() > 1.0,
        MenuAction::CycleTimeSpeed,
    );
    push_btn(
        &mut items,
        &mut y,
        "07:33 MORNING",
        String::new(),
        (scene.time_of_day_hours - 7.55).abs() < 0.15,
        MenuAction::SetTime(7.55),
    );
    push_btn(
        &mut items,
        &mut y,
        "12:00 NOON",
        String::new(),
        (scene.time_of_day_hours - 12.0).abs() < 0.15,
        MenuAction::SetTime(12.0),
    );
    push_btn(
        &mut items,
        &mut y,
        "18:45 SUNSET",
        String::new(),
        (scene.time_of_day_hours - 18.75).abs() < 0.15,
        MenuAction::SetTime(18.75),
    );
    push_btn(
        &mut items,
        &mut y,
        "23:30 NIGHT",
        String::new(),
        (scene.time_of_day_hours - 23.5).abs() < 0.15,
        MenuAction::SetTime(23.5),
    );

    push_hdr(&mut items, &mut y, "ENGINE");
    push_btn(
        &mut items,
        &mut y,
        "RELOAD SHADERS",
        "RUN".to_string(),
        false,
        MenuAction::ReloadShaders,
    );

    let ph = y - py + pad - gap;
    ([px, py, pw, ph], items)
}

/// Returns `true` if shaders should be reloaded.
fn apply_menu_action(action: MenuAction, scene: &mut SceneState) -> bool {
    match action {
        MenuAction::ToggleFlightMode => {
            scene.camera.toggle_flight_mode();
        }
        MenuAction::ToggleTreeLab => {
            scene.set_tree_lab_mode(!scene.tree_lab_mode);
        }
        MenuAction::ToggleDof => {
            scene.dof_enabled = !scene.dof_enabled;
        }
        MenuAction::ToggleCrosshair => {
            scene.show_crosshair = !scene.show_crosshair;
        }
        MenuAction::ToggleHud => {
            scene.show_hud = !scene.show_hud;
        }
        MenuAction::ToggleTerrain => {
            scene.show_terrain = !scene.show_terrain;
        }
        MenuAction::ToggleFoliage => {
            scene.show_foliage = !scene.show_foliage;
        }
        MenuAction::ToggleWireframe => {
            scene.wireframe_mode = !scene.wireframe_mode;
        }
        MenuAction::ToggleWindStorm => {
            scene.wind_storm_mode = !scene.wind_storm_mode;
        }
        MenuAction::CycleClouds => {
            scene.cloud_preset = scene.cloud_preset.next();
        }
        MenuAction::CycleSeason => {
            scene.set_season(scene.season.next());
        }
        MenuAction::CycleWeather => {
            let next_w = scene.weather.next();
            scene.weather = next_w;
            scene.wind_storm_mode = next_w == crate::scene::world::WeatherPreset::Storm;
        }
        MenuAction::TogglePointLights => {
            scene.toggle_point_lights();
        }
        MenuAction::SpawnLight => {
            scene.spawn_camera_light();
        }
        MenuAction::CycleDebugView => {
            scene.debug_view = scene.debug_view.next();
        }
        MenuAction::CycleTimeSpeed => {
            scene.cycle_time_speed();
            scene.orbit_auto_enabled = true;
        }
        MenuAction::SetTime(hours) => {
            scene.set_time_of_day(hours);
            scene.orbit_auto_enabled = true;
        }
        MenuAction::ReloadShaders => return true,
    }
    false
}
