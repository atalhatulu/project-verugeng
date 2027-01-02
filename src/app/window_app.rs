//! `winit 0.30` event loop driving the Vulkan 1.3 HDR renderer.

use std::path::PathBuf;
use std::time::Instant;

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::app::editor_ui::{EditorMetrics, EditorState, apply_editor_theme, draw_editor_ui};
use crate::app::input::{InputState, KeyAction};
use crate::core::clock::FixedStepClock;
use crate::core::config::EngineConfig;
use crate::core::error::EngineError;
use crate::core::frame_arena::FrameArena;
use crate::gfx::gpu_types::FrameUniforms;
use crate::gfx::vulkan::hud::{CrosshairMode, HudLabel, HudMenuItem, HudMetrics};
use crate::gfx::vulkan::{EguiFrameData, ScreenshotTarget, VulkanRenderer};
use crate::scene::world::SceneState;

pub struct RunOutcome {
    pub frames_rendered: u32,
    pub validation_errors: u64,
    pub validation_warnings: u64,
}

#[allow(clippy::too_many_arguments)]
pub fn run_windowed(
    mut config: EngineConfig,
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
    open_editor: bool,
    start_play: bool,
    debug_view: Option<crate::scene::world::DebugViewMode>,
    raw_materials: bool,
    fix_triplanar: bool,
    fix_sky_sh: bool,
    initial_season: Option<crate::scene::world::Season>,
    initial_weather: Option<crate::scene::world::WeatherPreset>,
    dump_heightmap_path: Option<PathBuf>,
    terrain_variant: Option<crate::gfx::terrain_variant_table::TerrainVariant>,
) -> Result<RunOutcome, EngineError> {
    config.validate()?;
    let event_loop =
        EventLoop::new().map_err(|e| EngineError::Window(format!("EventLoop::new failed: {e}")))?;

    let mut scene = SceneState::new(config.world_seed);
    let has_empty_cli = std::env::args().any(|a| a.starts_with("--empty-scene="));
    if !has_empty_cli
        && let Ok(raw) = std::fs::read_to_string(crate::app::editor::DEFAULT_TERRAIN_SCENE_PATH)
        && let Ok(asset) = crate::scene::asset::SceneAsset::from_ron_str(&raw)
    {
        scene.apply_terrain_scene_asset(&asset);
        config.world_seed = scene.terrain.seed;
    }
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
        // `--no-hud` means "no overlay at all"; the crosshair keeps its own
        // `--no-crosshair` switch for HUD-on screenshots.
        scene.show_crosshair = false;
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
    scene.raw_materials = raw_materials;
    scene.fix_triplanar = fix_triplanar;
    scene.fix_sky_sh = fix_sky_sh;
    if let Some(season) = initial_season {
        scene.set_season(season);
    }
    if let Some(weather) = initial_weather {
        scene.set_weather_immediate(weather);
    }
    let mut editor = EditorState {
        editor_mode: !start_play && (open_editor || (smoke_frames.is_none() && !no_hud)),
        ..EditorState::default()
    };
    let mut play_snapshot = None;
    if open_editor && open_menu {
        editor.chrome.force_open_scene_menu = true;
    }
    let gltf_bench = std::env::args()
        .any(|a| a.starts_with("--gltf-test=") || a == "--gltf-lod" || a == "--gltf-lineup");
    let args_vec: Vec<String> = std::env::args().collect();
    let preset_cli = crate::scene::presets::ScenePreset::parse_cli_args(&args_vec);
    let water_sim_cli = {
        let mut val: Option<bool> = None;
        for a in &args_vec {
            if a == "--water-sim=on" {
                val = Some(true);
            } else if a == "--water-sim=off" {
                val = Some(false);
            }
        }
        val
    };
    if let Some(preset) = preset_cli {
        scene.active_preset = Some(preset);
        scene.terrain.static_erosion_iterations = 0;
        match preset {
            crate::scene::presets::ScenePreset::WaterLab
            | crate::scene::presets::ScenePreset::Sea5x5
            | crate::scene::presets::ScenePreset::WaterfallLab => {
                scene.water_lab_mode = true;
                scene.water_sim_enabled = water_sim_cli.unwrap_or(true);
            }
            crate::scene::presets::ScenePreset::ClothLab
            | crate::scene::presets::ScenePreset::EmptyScene
            | crate::scene::presets::ScenePreset::FogLab => {
                scene.water_lab_mode = false;
                scene.water_sim_enabled = water_sim_cli.unwrap_or(false);
            }
        }
    } else if let Some(v) = water_sim_cli {
        scene.water_sim_enabled = v;
    }
    for a in std::env::args() {
        if let Some(m) = a.strip_prefix("--water-debug=") {
            scene.water_debug_mode = match m {
                "swe" => 1,
                "height" => 2,
                "foam" => 3,
                "both" => 4,
                _ => 0,
            };
        }
    }
    if tree_lab && gltf_bench {
        scene.lab.item = crate::scene::world::LabItem::SpruceLod0;
        scene.lab.auto_spin = false;
    }
    for arg in std::env::args() {
        if let Some(val) = arg.strip_prefix("--empty-scene=") {
            let bg = if val.eq_ignore_ascii_case("white") {
                crate::scene::asset::EmptyBackground::White
            } else {
                crate::scene::asset::EmptyBackground::Dark
            };
            editor.chrome.add_empty_tab(bg, &mut scene);
        } else if arg == "--wireframe" {
            scene.wireframe_mode = true;
        } else if arg == "--demo-objects" {
            use crate::scene::asset::{PrimitiveKind, TransformData};
            use crate::scene::runtime::PointLightState;
            let parent = scene.runtime.create_entity(
                "Parent Cube",
                None,
                TransformData {
                    position: [-1.2, 0.5, 0.0],
                    rotation_deg: [0.0, 25.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                },
            );
            scene.runtime.set_mesh(parent, Some(PrimitiveKind::Cube));
            let child = scene.runtime.create_entity(
                "Child Sphere",
                Some(parent),
                TransformData {
                    position: [1.6, 0.9, 0.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                },
            );
            scene.runtime.set_mesh(child, Some(PrimitiveKind::Sphere));
            let plane = scene.runtime.create_entity(
                "Ground Plane",
                None,
                TransformData {
                    position: [2.2, 0.02, -1.5],
                    rotation_deg: [0.0, -15.0, 0.0],
                    scale: [1.1, 1.0, 1.1],
                },
            );
            scene.runtime.set_mesh(plane, Some(PrimitiveKind::Plane));
            let light = scene.runtime.create_entity(
                "Warm Light",
                None,
                TransformData {
                    position: [0.8, 2.2, 1.6],
                    ..Default::default()
                },
            );
            scene.runtime.set_point_light(
                light,
                Some(PointLightState {
                    color: [1.0, 0.72, 0.35],
                    intensity: 20.0,
                    radius: 18.0,
                    ground_offset_y: None,
                }),
            );
            editor.chrome.selected_entity = Some(child);
        }
    }
    if let Some(preset) = scene.active_preset {
        crate::scene::presets::setup_preset(&mut scene, preset);
        let p_path = format!("assets/scenes/{}.scene.ron", preset.as_str());
        let path_opt = std::path::Path::new(&p_path).exists().then_some(p_path);
        editor
            .chrome
            .sync_active_tab_identity(preset.as_str(), path_opt, &scene);
    }
    if start_play {
        let (snapshot, warning) = scene.enter_play_mode();
        play_snapshot = Some(snapshot);
        if let Some(msg) = warning {
            log::warn!("{msg}");
            editor.push_log(msg);
        }
        editor.runtime.play_state = crate::app::editor::PlayState::Playing;
    }
    let egui_ctx = egui::Context::default();
    apply_editor_theme(&egui_ctx);
    let mut app = VerugengApp {
        config,
        smoke_frames,
        low_fps_streak: 0,
        cloth_lmb_down: false,
        screenshot_path,
        dump_heightmap_path,
        terrain_variant,
        camera_override,
        walk_mode,
        screenshot_taken: false,
        pending_clipboard_shot: false,
        exit_without_saving: false,
        window: None,
        renderer: None,
        scene,
        play_snapshot,
        editor,
        egui_ctx,
        egui_winit: None,
        input: InputState::default(),
        clock: FixedStepClock::default(),
        last_frame: Instant::now(),
        fps_timer: Instant::now(),
        fps_frames: 0,
        smoothed_fps: 60.0,
        cpu_spans: Vec::new(),
        frame_arena: FrameArena::new(),
        smoothed_frame_ms: 16.67,
        total_frames: 0,
        resize_smoke: std::env::var("VERUGENG_RESIZE_SMOKE").is_ok_and(|v| v == "1"),
        resize_smoke_base: None,
        reload_smoke: std::env::args().any(|a| a == "--reload-smoke"),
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
    low_fps_streak: u32,
    cloth_lmb_down: bool,
    screenshot_path: Option<PathBuf>,
    dump_heightmap_path: Option<PathBuf>,
    terrain_variant: Option<crate::gfx::terrain_variant_table::TerrainVariant>,
    camera_override: Option<([f32; 3], f32, f32)>,
    walk_mode: bool,
    screenshot_taken: bool,
    pending_clipboard_shot: bool,
    /// Set after the first close request with unsaved tabs; a second request discards them.
    exit_without_saving: bool,
    window: Option<Window>,
    renderer: Option<VulkanRenderer>,
    scene: SceneState,
    play_snapshot: Option<SceneState>,
    editor: EditorState,
    egui_ctx: egui::Context,
    egui_winit: Option<egui_winit::State>,
    input: InputState,
    clock: FixedStepClock,
    last_frame: Instant,
    fps_timer: Instant,
    fps_frames: u32,
    smoothed_fps: f32,
    /// CPU scopes drained from the previous frame (see `crate::core::profile`).
    cpu_spans: Vec<(&'static str, u32, f64)>,
    /// Per-frame CPU scratch, rewound once per frame instead of hitting the heap (see
    /// [`crate::core::frame_arena`]).
    frame_arena: FrameArena,
    smoothed_frame_ms: f32,
    total_frames: u32,
    /// `VERUGENG_RESIZE_SMOKE=1`: the smoke harness resizes once and restores, so the
    /// swapchain and render-target rebuild path is exercised by a headless run.
    resize_smoke: bool,
    resize_smoke_base: Option<(u32, u32)>,
    reload_smoke: bool,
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
        // Data-loss guard: never drop unsaved editor tabs on the first close request.
        if self.smoke_frames.is_none()
            && self.editor.chrome.has_unsaved_tabs()
            && !self.exit_without_saving
        {
            self.exit_without_saving = true;
            let msg = "Unsaved changes in editor tabs — close again to discard.".to_string();
            log::warn!("{msg}");
            self.editor.push_log(msg);
            return;
        }
        self.set_cursor_lock(false);
        self.egui_winit = None;
        if let Some(renderer) = self.renderer.take() {
            let (e, w) = renderer.validation_counts();
            self.validation_errors = e;
            self.validation_warnings = w;
            let (used_mib, budget_mib) = renderer.vram_summary_mib();
            let t = renderer.gpu_timings();
            log::info!(
                "CPU frame spans (ms): {}",
                crate::core::profile::format_spans(&self.cpu_spans)
            );
            let arena_stats = self.frame_arena.stats();
            log::info!(
                "frame arena: capacity={} high_water={} bytes_last_frame={} frames={}",
                arena_stats.capacity,
                arena_stats.high_water,
                arena_stats.bytes_allocated,
                arena_stats.frames
            );
            log::info!(
                "GPU pass timings (ms): sky={:.2} shadow={:.2} terrain={:.2} aof={:.2} clouds={:.2} water={:.2} foliage={:.2} (setup={:.2} draw={:.2}) post={:.2} total={:.2}",
                t.sky_ms,
                t.shadow_ms,
                t.terrain_ms,
                t.aof_ms,
                t.clouds_ms,
                t.water_ms,
                t.foliage_ms,
                t.foliage_setup_ms,
                t.foliage_draw_ms,
                t.post_ms,
                t.total_gpu_ms
            );
            if let Some(node) = self.scene.camera_rig.active_node() {
                log::info!(
                    "camera_rig telemetry: id={} name={} script={} playing={} pos=({:.2},{:.2},{:.2})",
                    node.id,
                    node.name,
                    node.script.label(),
                    self.scene.camera_rig.script_playing,
                    node.position.x,
                    node.position.y,
                    node.position.z
                );
            }
            if let Some(fog) = self.scene.fog_sim.as_ref() {
                let (mean, max_d, nans) = fog.stats();
                log::info!(
                    "fog_lab telemetry: mean={:.3} max={:.3} fog_ms={:.2}ms nan={}",
                    mean,
                    max_d,
                    fog.last_step_ms,
                    nans
                );
            }
            if let Some(cloth) = self.scene.cloth_sim.as_ref() {
                let (sag, mean_z, max_v, nans) = cloth.stats();
                log::info!(
                    "cloth_lab telemetry: nodes={}x{} sag={:.3}m wind_z={:.3}m hits={} torn={} cloth_ms={:.2}ms max_vel={:.2}m/s nan={}",
                    cloth.width,
                    cloth.height,
                    sag,
                    mean_z,
                    cloth.last_obstacle_hits,
                    cloth.torn_count,
                    cloth.last_step_ms,
                    max_v,
                    nans
                );
            }
            if self.scene.water_lab_mode {
                let (c0_y, total_y) = self.scene.fft_water_grid.amplitude_stats();
                let sg = self
                    .scene
                    .floating_bodies
                    .first()
                    .map(|(_, _, b)| b.slope_gain)
                    .unwrap_or(0.0);
                log::info!(
                    "water_lab telemetry: frame={} total_impulses={} active_splash={} fft_max_y=({:.3},{:.3})m slope_gain={:.2}",
                    self.total_frames,
                    self.scene.total_water_impulses,
                    self.scene.splash_pool.active_splash_count(),
                    c0_y,
                    total_y,
                    sg
                );
                for (_h, name, b) in &self.scene.floating_bodies {
                    let (yaw, pitch, roll) = b.orientation.to_euler(glam::EulerRot::YXZ);
                    log::info!(
                        "  body={} pos=({:.2},{:.2},{:.2}) vel=({:.2},{:.2},{:.2}) rot=({:.1},{:.1},{:.1})deg sleep={}",
                        name,
                        b.position.x,
                        b.position.y,
                        b.position.z,
                        b.linear_velocity.x,
                        b.linear_velocity.y,
                        b.linear_velocity.z,
                        pitch.to_degrees(),
                        yaw.to_degrees(),
                        roll.to_degrees(),
                        b.sleeping
                    );
                }
            }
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
            .with_decorations(false)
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
            self.terrain_variant,
        ) {
            Ok(mut renderer) => {
                if let Some(heights) = renderer.take_initial_terrain_heights() {
                    if let Some(path) = self.dump_heightmap_path.as_ref() {
                        let bytes: &[u8] = bytemuck::cast_slice(heights.raw_samples());
                        if let Some(parent) = path.parent()
                            && !parent.as_os_str().is_empty()
                        {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        match std::fs::write(path, bytes) {
                            Ok(()) => log::info!(
                                "Dumped raw heightmap ({} samples, {} bytes) to {}",
                                heights.raw_samples().len(),
                                bytes.len(),
                                path.display()
                            ),
                            Err(e) => log::error!("Failed to dump heightmap: {e}"),
                        }
                    }
                    self.scene.set_terrain_heights(heights);
                    if std::env::args().any(|a| a == "--demo-terrain-cube") {
                        let cx = -89.0_f32;
                        let cz = 296.0_f32;
                        let cy = self.scene.terrain_heights.sample_height_m(cx, cz);
                        let cube = self.scene.runtime.create_entity(
                            "Buried Cube",
                            None,
                            crate::scene::asset::TransformData {
                                position: [cx, cy, cz],
                                rotation_deg: [0.0, 28.0, 0.0],
                                scale: [5.0, 5.0, 5.0],
                            },
                        );
                        self.scene
                            .runtime
                            .set_mesh(cube, Some(crate::scene::asset::PrimitiveKind::Cube));
                        self.editor.chrome.selected_entity = Some(cube);
                        let target = glam::Vec3::new(cx, cy + 0.5, cz);
                        let pos = target + glam::Vec3::new(11.0, 6.5, 11.0);
                        let to_target = (target - pos).normalize();
                        self.scene.camera.position = pos;
                        self.scene.camera.yaw_rad = to_target.x.atan2(-to_target.z);
                        self.scene.camera.pitch_rad = to_target.y.clamp(-1.0, 1.0).asin();
                    }
                }
                if let Some((pos, yaw_deg, pitch_deg)) = self.camera_override {
                    self.scene.camera.position = glam::Vec3::from_array(pos);
                    self.scene.camera.yaw_rad = yaw_deg.to_radians();
                    self.scene.camera.pitch_rad = pitch_deg.to_radians();
                    self.scene.lab.camera_locked = true;
                    self.scene.lab.auto_spin = false;
                    if self.walk_mode {
                        self.scene.camera.mode = crate::scene::camera::MovementMode::Walking;
                        let ground_y = self.scene.terrain_heights.sample_height_m(pos[0], pos[2]);
                        self.scene.camera.snap_to_ground(ground_y);
                    } else {
                        self.scene.camera.mode = crate::scene::camera::MovementMode::Flying;
                    }
                }
                self.renderer = Some(renderer);
                self.egui_winit = Some(egui_winit::State::new(
                    self.egui_ctx.clone(),
                    egui::ViewportId::ROOT,
                    &window,
                    Some(window.scale_factor() as f32),
                    None,
                    None,
                ));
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
        if let DeviceEvent::MouseMotion { delta } = event
            && self.editor.runtime.gizmo_dragging_axis.is_none()
        {
            self.input.on_mouse_motion(delta.0, delta.1);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let (Some(w), Some(ew)) = (self.window.as_ref(), self.egui_winit.as_mut()) {
            let resp = ew.on_window_event(w, &event);
            if resp.consumed
                && !matches!(event, WindowEvent::CloseRequested | WindowEvent::Resized(_))
            {
                match &event {
                    WindowEvent::KeyboardInput { event: kev, .. }
                        if kev.state == winit::event::ElementState::Released =>
                    {
                        let _ = self.input.on_key(
                            kev.physical_key,
                            kev.state,
                            &mut self.scene,
                            false,
                            false,
                        );
                    }
                    WindowEvent::MouseInput {
                        state: winit::event::ElementState::Released,
                        button,
                        ..
                    } => {
                        self.input
                            .on_mouse_button(*button, winit::event::ElementState::Released);
                        if *button == winit::event::MouseButton::Left {
                            self.cloth_lmb_down = false;
                        }
                    }
                    _ => {}
                }
                return;
            }
        }
        match event {
            WindowEvent::CloseRequested => {
                self.capture_validation_and_exit(event_loop);
            }
            WindowEvent::Focused(false) => {
                self.input.clear_held_inputs();
                self.cloth_lmb_down = false;
                self.set_cursor_lock(false);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let typing = self.editor.editor_mode && self.egui_ctx.egui_wants_keyboard_input();
                let runtime_hotkeys = !self.editor.editor_mode && !typing;
                if typing && event.state == winit::event::ElementState::Pressed {
                    // Let egui consume text input without triggering gameplay hotkeys.
                    self.input.on_key(
                        event.physical_key,
                        event.state,
                        &mut self.scene,
                        false,
                        false,
                    );
                    return;
                }
                match self.input.on_key(
                    event.physical_key,
                    event.state,
                    &mut self.scene,
                    runtime_hotkeys,
                    !typing,
                ) {
                    KeyAction::UnlockOrExit => {
                        if self.input.cursor_locked {
                            self.set_cursor_lock(false);
                        } else if self.editor.editor_mode {
                            self.editor.runtime.perspective_menu_open = false;
                            self.editor.chrome.add_node_menu_open = false;
                        } else if self.scene.show_tuning_menu {
                            self.scene.show_tuning_menu = false;
                        } else if self.scene.show_menu {
                            self.scene.show_menu = false;
                        }
                    }
                    KeyAction::ToggleCursorLock => {
                        if !self.editor.editor_mode {
                            self.set_cursor_lock(!self.input.cursor_locked);
                        }
                    }
                    KeyAction::ToggleMenu => {
                        self.scene.show_menu = !self.scene.show_menu;
                        if self.scene.show_menu {
                            self.scene.show_tuning_menu = false;
                            self.set_cursor_lock(false);
                        }
                    }
                    KeyAction::ToggleTuningMenu => {
                        self.scene.show_tuning_menu = !self.scene.show_tuning_menu;
                        if self.scene.show_tuning_menu {
                            self.scene.show_menu = false;
                            self.set_cursor_lock(false);
                        }
                    }
                    KeyAction::TogglePlayStop => {
                        if self.editor.editor_mode {
                            self.editor.runtime.gizmo_dragging_axis = None;
                            self.editor.runtime.watchdog_paused = false;
                            self.low_fps_streak = 0;
                            self.cloth_lmb_down = false;
                            self.input.clear_held_inputs();
                            let (snapshot, warning) = self.scene.enter_play_mode();
                            self.play_snapshot = Some(snapshot);
                            if let Some(msg) = warning {
                                log::warn!("{msg}");
                                self.editor.push_log(msg);
                            }
                            self.editor.editor_mode = false;
                            self.editor.runtime.play_state = crate::app::editor::PlayState::Playing;
                            self.set_cursor_lock(true);
                        } else {
                            if let Some(snapshot) = self.play_snapshot.take() {
                                self.scene.exit_play_mode(snapshot);
                            }
                            self.editor.editor_mode = true;
                            self.editor.runtime.play_state = crate::app::editor::PlayState::Editing;
                            self.editor.runtime.live_sim = false;
                            self.editor.runtime.gizmo_dragging_axis = None;
                            self.editor.runtime.watchdog_paused = false;
                            self.low_fps_streak = 0;
                            self.cloth_lmb_down = false;
                            self.input.clear_held_inputs();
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
                    KeyAction::TogglePause => {
                        if !self.editor.editor_mode {
                            match self.editor.runtime.play_state {
                                crate::app::editor::PlayState::Playing => {
                                    self.editor.runtime.play_state =
                                        crate::app::editor::PlayState::Paused;
                                    self.set_cursor_lock(false);
                                    self.editor.push_log("Simulation paused.");
                                }
                                crate::app::editor::PlayState::Paused => {
                                    self.editor.runtime.play_state =
                                        crate::app::editor::PlayState::Playing;
                                    self.set_cursor_lock(true);
                                    self.editor.push_log("Simulation resumed.");
                                }
                                crate::app::editor::PlayState::Editing => {}
                            }
                        }
                    }
                    KeyAction::ToggleHud | KeyAction::None => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.input.on_cursor_moved(position.x, position.y);
                if self.cloth_lmb_down
                    && !self.egui_ctx.egui_wants_pointer_input()
                    && let Some(sz) = self.window.as_ref().map(|w| w.inner_size())
                    && let Some(cloth) = self.scene.cloth_sim.as_mut()
                {
                    let (ro, rd) = screen_ray(
                        &self.scene.camera,
                        (position.x as f32, position.y as f32),
                        sz.width as f32,
                        sz.height as f32,
                    );
                    match cloth.active_tool {
                        crate::scene::cloth::ClothTool::GrabPull => cloth.update_grab(ro, rd),
                        crate::scene::cloth::ClothTool::KnifeCut => {
                            let _ = cloth.cut_near_ray(ro, rd, 0.35);
                        }
                        crate::scene::cloth::ClothTool::ThrowBall => {}
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 40.0,
                };
                self.input.on_mouse_wheel(lines);
            }
            WindowEvent::MouseInput { button, state, .. } => {
                if self.scene.tree_lab_mode && !self.scene.show_menu && !self.scene.show_tuning_menu
                {
                    if button == winit::event::MouseButton::Left
                        && state == winit::event::ElementState::Pressed
                        && let Some(sz) = self.window.as_ref().map(|w| w.inner_size())
                    {
                        let (cx, cy) = self.input.cursor_pos;
                        let (_panel, items) = build_lab_studio_items(
                            sz.width as f32,
                            &self.scene,
                            (cx, cy),
                            self.renderer
                                .as_ref()
                                .map(|r| r.foliage_asset_tris())
                                .unwrap_or([0; 7]),
                        );
                        for item in &items {
                            if !item.is_header
                                && cx >= item.x
                                && cx <= item.x + item.w
                                && cy >= item.y
                                && cy <= item.y + item.h
                                && let Some(action) = item.action
                            {
                                apply_menu_action(action, &mut self.scene, 1.0);
                                return;
                            }
                        }
                    }
                    let _ = self.input.on_mouse_button(button, state);
                    return;
                }
                if self.scene.show_tuning_menu
                    && matches!(
                        button,
                        winit::event::MouseButton::Left | winit::event::MouseButton::Right
                    )
                    && state == winit::event::ElementState::Pressed
                    && let Some(sz) = self.window.as_ref().map(|w| w.inner_size())
                {
                    let (cx, cy) = self.input.cursor_pos;
                    let (panel, items) =
                        build_tuning_menu_items(sz.width as f32, &self.scene, (cx, cy));
                    let dir = if button == winit::event::MouseButton::Left {
                        1.0_f32
                    } else {
                        -1.0_f32
                    };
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
                        apply_menu_action(action, &mut self.scene, dir);
                        return;
                    }
                    let in_panel = cx >= panel[0]
                        && cx <= panel[0] + panel[2]
                        && cy >= panel[1]
                        && cy <= panel[1] + panel[3];
                    if !in_panel {
                        self.scene.show_tuning_menu = false;
                    }
                    return;
                }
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
                        if apply_menu_action(action, &mut self.scene, 1.0)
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
                if self.editor.editor_mode
                    && button == winit::event::MouseButton::Left
                    && state == winit::event::ElementState::Pressed
                    && !self.egui_ctx.egui_wants_pointer_input()
                    && !self.editor.runtime.gizmo_hovered
                    && self.editor.runtime.gizmo_dragging_axis.is_none()
                    && let Some(sz) = self.window.as_ref().map(|w| w.inner_size())
                {
                    let (cx, cy) = self.input.cursor_pos;
                    self.editor.chrome.selected_entity = pick_mesh_at_cursor(
                        &self.scene,
                        (cx, cy),
                        sz.width as f32,
                        sz.height as f32,
                    );
                    // Workbench spawn brushes: place the active brush where the cursor ray
                    // meets the water plane.
                    if let Some(kind) = self.editor.workbench.active_brush {
                        let (ro, rd) = screen_ray(
                            &self.scene.camera,
                            (cx, cy),
                            sz.width as f32,
                            sz.height as f32,
                        );
                        if let Some(hit) = ray_plane_y(ro, rd, self.scene.terrain.water_level_m)
                            && let Some(handle) = self.scene.spawn_brush_at(kind, hit)
                        {
                            self.editor.chrome.selected_entity = Some(handle);
                        }
                    }
                }
                if self.scene.cloth_sim.is_some()
                    && button == winit::event::MouseButton::Left
                    && !self.egui_ctx.egui_wants_pointer_input()
                    && let Some(sz) = self.window.as_ref().map(|w| w.inner_size())
                {
                    let (cx, cy) = self.input.cursor_pos;
                    let (ro, rd) = screen_ray(
                        &self.scene.camera,
                        (cx, cy),
                        sz.width as f32,
                        sz.height as f32,
                    );
                    if let Some(cloth) = self.scene.cloth_sim.as_mut() {
                        if state == winit::event::ElementState::Pressed {
                            self.cloth_lmb_down = true;
                            match cloth.active_tool {
                                crate::scene::cloth::ClothTool::GrabPull => {
                                    let _ = cloth.begin_grab(ro, rd);
                                }
                                crate::scene::cloth::ClothTool::KnifeCut => {
                                    let _ = cloth.cut_near_ray(ro, rd, 0.35);
                                }
                                crate::scene::cloth::ClothTool::ThrowBall => {
                                    cloth.throw_projectile(
                                        ro + rd * 0.6,
                                        rd * 12.0 + glam::Vec3::new(0.0, 1.5, 0.0),
                                        0.38,
                                    );
                                }
                            }
                        } else {
                            self.cloth_lmb_down = false;
                            cloth.end_grab();
                        }
                    }
                    return;
                }
                if self.input.on_mouse_button(button, state)
                    && !self.editor.editor_mode
                    && self.editor.runtime.play_state == crate::app::editor::PlayState::Playing
                {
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
                let _frame_scope = crate::core::profile::scope("frame");
                let now = Instant::now();
                let dt = now.duration_since(self.last_frame).as_secs_f64();
                self.last_frame = now;

                if dt > 0.0 && dt.is_finite() {
                    let inst_ms = (dt * 1000.0) as f32;
                    self.smoothed_frame_ms = self.smoothed_frame_ms * 0.9 + inst_ms * 0.1;
                    self.smoothed_fps = if self.smoothed_frame_ms > 0.001 {
                        1000.0 / self.smoothed_frame_ms
                    } else {
                        0.0
                    };
                }

                let mode = self.editor.engine_mode();
                let enable_mesh_collision = mode == crate::app::editor::EngineMode::Play;
                let allow_interaction = !self.editor.editor_mode;
                if mode.allows_camera_input() {
                    self.input.apply_to_scene(
                        &mut self.scene,
                        dt as f32,
                        enable_mesh_collision,
                        allow_interaction,
                    );
                }
                let sim_active = mode.allows_sim();
                if self.smoke_frames.is_none()
                    && self.total_frames >= 12
                    && !self.editor.is_paused()
                    && sim_active
                {
                    if dt > 0.25 {
                        self.low_fps_streak += 1;
                        if self.low_fps_streak >= 3 {
                            self.editor.runtime.watchdog_paused = true;
                            self.editor.runtime.live_sim = false;
                            if !self.editor.editor_mode {
                                self.editor.runtime.play_state =
                                    crate::app::editor::PlayState::Paused;
                                self.set_cursor_lock(false);
                            }
                            self.low_fps_streak = 0;
                            log::warn!(
                                "Low FPS watchdog triggered (dt={:.3}s); simulation paused to prevent lockup",
                                dt
                            );
                        }
                    } else {
                        self.low_fps_streak = 0;
                    }
                }
                if !self.editor.is_paused() && sim_active {
                    let step = self.clock.advance(dt);
                    for _ in 0..step.steps {
                        self.scene.step_fixed(self.clock.fixed_dt());
                    }
                } else if let Some(preset) = self.scene.active_preset
                    && !self.scene.preset_spawned
                {
                    crate::scene::presets::setup_preset(&mut self.scene, preset);
                } else if self.scene.water_lab_mode && !self.scene.water_lab_spawned {
                    self.scene.setup_water_lab();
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

                    // One frame's worth of scratch: rewind the bump cursor (keeps the
                    // backing store, so steady-state frames do no heap work).
                    self.frame_arena.reset();
                    let (vram_used_mib, vram_budget_mib) = renderer.vram_summary_mib();
                    // Was `renderer.shader_status.clone()` — a per-frame heap String for a
                    // 2–7 byte status label. Now a copy into the frame arena.
                    let status = self.frame_arena.alloc_str(&renderer.shader_status);
                    let asset_tris = renderer.foliage_asset_tris();
                    let tri_strs = [
                        format!("{} TRIS", asset_tris[0]),
                        format!("{} TRIS", asset_tris[1]),
                        format!("{} TRIS", asset_tris[2]),
                        format!("{} TRIS", asset_tris[3]),
                        format!("{} TRIS", asset_tris[4]),
                        format!("{} TRIS", asset_tris[5]),
                        format!("{} TRIS", asset_tris[6]),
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
                            ([-15.0_f32, 10.6, 1.5], "OAK", 5usize),
                            ([15.0_f32, 11.4, 1.5], "BIRCH", 6usize),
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
                    let (menu_panel, owned_menu) = if self.editor.editor_mode {
                        ([0.0; 4], Vec::new())
                    } else if self.scene.show_tuning_menu
                        && let Some(sz) = size
                    {
                        build_tuning_menu_items(sz.width as f32, &self.scene, self.input.cursor_pos)
                    } else if self.scene.show_menu
                        && let Some(sz) = size
                    {
                        build_menu_items(sz.width as f32, &self.scene, self.input.cursor_pos)
                    } else if self.scene.tree_lab_mode
                        && self.scene.show_hud
                        && let Some(sz) = size
                    {
                        build_lab_studio_items(
                            sz.width as f32,
                            &self.scene,
                            self.input.cursor_pos,
                            asset_tris,
                        )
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
                        mode_label: self.scene.camera.state_label(),
                        is_crouching: self.scene.camera.is_crouching,
                        pos: self.scene.camera.position.to_array(),
                        sun_el_deg: self.scene.sun.elevation_rad.to_degrees(),
                        sun_az_deg: self.scene.sun.azimuth_rad.to_degrees(),
                        time_hours: self.scene.time_of_day_hours,
                        time_speed: self.scene.time_speed_multiplier(),
                        vram_used_mib,
                        vram_budget_mib,
                        shader_status: status,
                        wireframe: self.scene.wireframe_mode,
                        show_telemetry: self.scene.show_hud && !self.editor.editor_mode,
                        show_crosshair: self.scene.show_crosshair && !self.editor.editor_mode,
                        crosshair_mode: if self.scene.held_light.is_some() {
                            CrosshairMode::Holding
                        } else if self.scene.hovered_light.is_some() {
                            CrosshairMode::Interactable
                        } else {
                            CrosshairMode::Normal
                        },
                        dof_active: self.scene.is_dof_active(),
                        menu_open: !self.editor.editor_mode
                            && (self.scene.show_menu
                                || self.scene.show_tuning_menu
                                || (self.scene.tree_lab_mode && self.scene.show_hud)),
                        menu_panel,
                        menu_items: &menu_items,
                        gpu_timings: renderer.gpu_timings(),
                        labels: &labels,
                    };

                    let mut defer_unlock_cursor = false;
                    let mut defer_lock_cursor = false;
                    let egui_data = if let (Some(w), Some(ew)) =
                        (self.window.as_ref(), self.egui_winit.as_mut())
                    {
                        let raw_input = ew.take_egui_input(w);
                        let metrics = EditorMetrics {
                            fps: self.smoothed_fps,
                            frame_ms: self.smoothed_frame_ms,
                            vram_used_mib,
                            vram_budget_mib,
                            gpu_timings: renderer.gpu_timings(),
                            asset_tris,
                            cpu_spans: self.cpu_spans.clone(),
                        };
                        let mut editor_actions = crate::app::editor_ui::EditorActions::default();
                        let full_output = {
                            let _egui_scope = crate::core::profile::scope("egui");
                            self.egui_ctx.run_ui(raw_input, |ui| {
                                editor_actions =
                                    draw_editor_ui(ui, &mut self.editor, &mut self.scene, &metrics);
                            })
                        };
                        if self.editor.engine_mode().allows_undo_sync() {
                            self.editor.chrome.sync_document(&self.scene);
                        }
                        ew.handle_platform_output(w, full_output.platform_output);
                        if editor_actions.quit_requested {
                            self.capture_validation_and_exit(event_loop);
                            return;
                        }
                        if editor_actions.minimize_window {
                            w.set_minimized(true);
                        }
                        if editor_actions.toggle_maximize_window {
                            w.set_maximized(!w.is_maximized());
                        }
                        if editor_actions.start_window_drag {
                            let _ = w.drag_window();
                        }
                        if editor_actions.enter_play {
                            self.editor.runtime.gizmo_dragging_axis = None;
                            self.editor.runtime.watchdog_paused = false;
                            self.low_fps_streak = 0;
                            self.cloth_lmb_down = false;
                            let (snapshot, warning) = self.scene.enter_play_mode();
                            self.play_snapshot = Some(snapshot);
                            if let Some(msg) = warning {
                                log::warn!("{msg}");
                                self.editor.push_log(msg);
                            }
                            self.editor.editor_mode = false;
                            defer_lock_cursor = true;
                        }
                        if editor_actions.stop_play {
                            if let Some(snapshot) = self.play_snapshot.take() {
                                self.scene.exit_play_mode(snapshot);
                            }
                            self.editor.editor_mode = true;
                            self.editor.runtime.play_state = crate::app::editor::PlayState::Editing;
                            self.editor.runtime.live_sim = false;
                            self.editor.runtime.gizmo_dragging_axis = None;
                            self.editor.runtime.watchdog_paused = false;
                            self.low_fps_streak = 0;
                            self.cloth_lmb_down = false;
                            defer_unlock_cursor = true;
                            defer_lock_cursor = false;
                        }
                        if editor_actions.pause_play {
                            self.editor.push_log("Simulation paused.");
                            defer_unlock_cursor = true;
                            defer_lock_cursor = false;
                        }
                        if editor_actions.resume_play {
                            self.editor.push_log("Simulation resumed.");
                            defer_lock_cursor = true;
                            defer_unlock_cursor = false;
                        }
                        if editor_actions.reload_shaders
                            && let Err(err) = renderer.reload_shaders()
                        {
                            let msg = format!("Shader yenileme hatası: {err}");
                            log::error!("{msg}");
                            self.editor.push_log(msg);
                        }
                        if editor_actions.take_screenshot {
                            self.pending_clipboard_shot = true;
                        }
                        let pixels_per_point = full_output.pixels_per_point;
                        let primitives = self
                            .egui_ctx
                            .tessellate(full_output.shapes, pixels_per_point);
                        Some(EguiFrameData {
                            primitives,
                            textures_delta: full_output.textures_delta,
                            pixels_per_point,
                        })
                    } else {
                        None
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

                    let render_res = {
                        let _render_scope = crate::core::profile::scope("render");
                        renderer.render_frame(&mut self.scene, hud_metrics, egui_data, take_shot)
                    };
                    if let Err(err) = render_res {
                        self.error = Some(err);
                        self.capture_validation_and_exit(event_loop);
                        return;
                    }
                    self.cpu_spans = crate::core::profile::take_frame();

                    self.total_frames += 1;
                    self.fps_frames += 1;

                    if self.reload_smoke
                        && let Some(target) = self.smoke_frames
                        && target >= 8
                        && self.total_frames == target / 2
                    {
                        let t0 = Instant::now();
                        match renderer.reload_shaders() {
                            Ok(()) => {
                                log::info!(
                                    "--reload-smoke frame {}: Ok in {:.1} ms",
                                    self.total_frames,
                                    t0.elapsed().as_secs_f64() * 1000.0
                                );
                            }
                            Err(err) => {
                                log::warn!(
                                    "--reload-smoke frame {}: Err in {:.1} ms (keeping previous pipelines): {err}",
                                    self.total_frames,
                                    t0.elapsed().as_secs_f64() * 1000.0
                                );
                            }
                        }
                    }

                    if self.resize_smoke
                        && let Some(target) = self.smoke_frames
                        && target >= 8
                    {
                        let current = renderer.extent();
                        let resized = if self.total_frames == target - 3 {
                            self.resize_smoke_base = Some((current.width, current.height));
                            Some(((current.width / 2).max(64), (current.height / 2).max(64)))
                        } else if self.total_frames == target - 1 {
                            self.resize_smoke_base
                        } else {
                            None
                        };
                        if let Some((w, h)) = resized {
                            log::info!("resize smoke: {w}x{h} at frame {}", self.total_frames);
                            if let Err(err) = renderer.resize(w, h) {
                                self.error = Some(err);
                                self.capture_validation_and_exit(event_loop);
                                return;
                            }
                        }
                    }

                    let elapsed = self.fps_timer.elapsed().as_secs_f64();
                    if elapsed >= 1.0 {
                        if let Some(window) = self.window.as_ref() {
                            window.set_title("Verugeng");
                        }
                        self.fps_frames = 0;
                        self.fps_timer = Instant::now();
                        if std::env::var("VERUGENG_PROFILE").is_ok_and(|v| v == "1") {
                            log::info!(
                                "CPU frame (ms): {}",
                                crate::core::profile::format_spans(&self.cpu_spans)
                            );
                        }
                    }
                    if defer_unlock_cursor {
                        self.set_cursor_lock(false);
                    } else if defer_lock_cursor {
                        self.set_cursor_lock(true);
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
        let target = if self.smoke_frames.is_some() {
            std::time::Duration::from_millis(4)
        } else if self.editor.editor_mode
            && self.editor.runtime.play_state != crate::app::editor::PlayState::Playing
        {
            std::time::Duration::from_micros(33_333)
        } else {
            std::time::Duration::from_micros(16_667)
        };
        let elapsed = self.last_frame.elapsed();
        if elapsed < target {
            std::thread::sleep(target - elapsed);
        }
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
    OpenTuningMenu,
    BackToMainMenu,
    AdjustFogDensity,
    AdjustFogHeight,
    AdjustFogBlur,
    AdjustCloudCover,
    AdjustCloudSpeed,
    AdjustWaterRipple,
    AdjustWaterRefl,
    AdjustExposure,
    SaveCustomTuning,
    LoadCustomTuning,
    ResetTuningDefaults,
    LabPrevItem,
    LabNextItem,
    LabToggleSpin,
    LabSelectItem(crate::scene::world::LabItem),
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

fn screen_ray(
    cam: &crate::scene::camera::FreeCamera,
    cursor: (f32, f32),
    width: f32,
    height: f32,
) -> (glam::Vec3, glam::Vec3) {
    let ndc_x = (2.0 * cursor.0 / width.max(1.0)) - 1.0;
    let ndc_y = 1.0 - (2.0 * cursor.1 / height.max(1.0));
    let tan_half_fov = (cam.fov_y_rad * 0.5).tan();
    let aspect = width.max(1.0) / height.max(1.0);
    let fwd = cam.forward();
    let right = cam.right();
    let up = right.cross(fwd).normalize_or(glam::Vec3::Y);
    let dir = (fwd + right * (ndc_x * tan_half_fov * aspect) + up * (ndc_y * tan_half_fov))
        .normalize_or(fwd);
    (cam.position, dir)
}

/// Intersects a ray with the horizontal plane `y = plane_y`, returning the hit point in front
/// of the origin (used by the workbench spawn brushes).
fn ray_plane_y(origin: glam::Vec3, dir: glam::Vec3, plane_y: f32) -> Option<glam::Vec3> {
    let denom = dir.y;
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (plane_y - origin.y) / denom;
    if t <= 0.0 {
        return None;
    }
    Some(origin + dir * t)
}

fn pick_mesh_at_cursor(
    scene: &SceneState,
    cursor: (f32, f32),
    width: f32,
    height: f32,
) -> Option<crate::scene::runtime::EntityHandle> {
    if width <= 1.0 || height <= 1.0 {
        return None;
    }
    let cam = &scene.camera;
    let ndc_x = (2.0 * cursor.0 / width) - 1.0;
    let ndc_y = 1.0 - (2.0 * cursor.1 / height);
    let tan_half_fov = (cam.fov_y_rad * 0.5).tan();
    let aspect = width / height;
    let fwd = cam.forward();
    let right = cam.right();
    let up = right.cross(fwd).normalize_or(glam::Vec3::Y);
    let ray_dir =
        (fwd + right * (ndc_x * tan_half_fov * aspect) + up * (ndc_y * tan_half_fov)).normalize();
    let ray_orig = cam.position;

    let mut best: Option<(f32, crate::scene::runtime::EntityHandle)> = None;
    for (handle, _kind, world_mat) in scene.runtime.iter_meshes() {
        if scene.runtime.is_locked(handle) {
            continue;
        }
        if world_mat.determinant().abs() <= 1e-8 {
            continue;
        }
        let inv = world_mat.inverse();
        let ro = inv.transform_point3(ray_orig);
        let rd = inv.transform_vector3(ray_dir);
        let mut t_min = 0.0_f32;
        let mut t_max = f32::MAX;
        let mut hit = true;
        for axis in 0..3 {
            let o = ro[axis];
            let d = rd[axis];
            if d.abs() < 1e-6 {
                if !(-0.5..=0.5).contains(&o) {
                    hit = false;
                    break;
                }
            } else {
                let mut t1 = (-0.5 - o) / d;
                let mut t2 = (0.5 - o) / d;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                t_min = t_min.max(t1);
                t_max = t_max.min(t2);
                if t_min > t_max {
                    hit = false;
                    break;
                }
            }
        }
        if hit && t_min > 0.05 && best.is_none_or(|(bt, _)| t_min < bt) {
            best = Some((t_min, handle));
        }
    }
    if let Some((_, h)) = best {
        return Some(h);
    }

    // Ray-sphere test helper for non-mesh gizmo handles (lights, cameras, player start)
    let ray_sphere = |center: glam::Vec3, radius: f32| -> Option<f32> {
        let oc = ray_orig - center;
        let b = oc.dot(ray_dir);
        let c = oc.length_squared() - radius * radius;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let t = -b - disc.sqrt();
        (t > 0.1).then_some(t)
    };

    for (handle, pos, _light) in scene.runtime.iter_point_lights() {
        if scene.runtime.is_locked(handle) {
            continue;
        }
        let dist = (pos - ray_orig).length().max(0.5);
        let r = (dist * 0.035).clamp(0.45, 3.5);
        if let Some(t) = ray_sphere(pos, r)
            && best.is_none_or(|(bt, _)| t < bt)
        {
            best = Some((t, handle));
        }
    }

    for i in 0..scene.runtime.ids.len() {
        if !scene.runtime.alive[i] {
            continue;
        }
        let feat = scene.runtime.features[i];
        if !matches!(
            feat,
            Some(
                crate::scene::runtime::SceneFeature::Camera
                    | crate::scene::runtime::SceneFeature::PlayerStart
            )
        ) {
            continue;
        }
        let handle = crate::scene::runtime::EntityHandle {
            index: i as u32,
            generation: scene.runtime.generations[i],
        };
        if scene.runtime.is_locked(handle) || !scene.runtime.visible.get(i).copied().unwrap_or(true)
        {
            continue;
        }
        let pos = scene.runtime.world_transforms[i].w_axis.truncate();
        let dist = (pos - ray_orig).length();
        if dist < 0.8 {
            continue;
        }
        let r = (dist * 0.04).clamp(0.5, 3.5);
        if let Some(t) = ray_sphere(pos, r)
            && best.is_none_or(|(bt, _)| t < bt)
        {
            best = Some((t, handle));
        }
    }

    if let Some((_, h)) = best {
        return Some(h);
    }

    // Test Water vs. Terrain and pick whichever surface is closer along the ray.
    let mut best_env: Option<(f32, crate::scene::runtime::EntityHandle)> = None;
    let find_feature = |target: crate::scene::runtime::SceneFeature| -> Option<crate::scene::runtime::EntityHandle> {
        for i in 0..scene.runtime.ids.len() {
            if scene.runtime.alive[i]
                && scene.runtime.features[i] == Some(target)
                && scene.runtime.visible.get(i).copied().unwrap_or(true)
                && !scene.runtime.locked.get(i).copied().unwrap_or(false)
            {
                return Some(crate::scene::runtime::EntityHandle {
                    index: i as u32,
                    generation: scene.runtime.generations[i],
                });
            }
        }
        None
    };

    if ray_dir.y < -1e-4
        && let Some(wh) = find_feature(crate::scene::runtime::SceneFeature::Water)
    {
        let wl = scene.terrain.water_level_m;
        let t = (wl - ray_orig.y) / ray_dir.y;
        if t > 0.1 && t < 1600.0 {
            let hit_p = ray_orig + ray_dir * t;
            if scene.terrain_heights.sample_height_m(hit_p.x, hit_p.z) <= wl + 0.5 {
                best_env = Some((t, wh));
            }
        }
    }

    if scene.show_terrain
        && !scene.terrain_heights.is_empty()
        && let Some(th) = find_feature(crate::scene::runtime::SceneFeature::Terrain)
    {
        let mut t = 1.0_f32;
        let mut prev_t = t;
        while t < 1200.0 {
            let p = ray_orig + ray_dir * t;
            let ty = scene.terrain_heights.sample_height_m(p.x, p.z);
            if p.y <= ty {
                let mut lo = prev_t;
                let mut hi = t;
                for _ in 0..5 {
                    let mid = 0.5 * (lo + hi);
                    let mp = ray_orig + ray_dir * mid;
                    if mp.y <= scene.terrain_heights.sample_height_m(mp.x, mp.z) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                if best_env.is_none_or(|(bt, _)| hi < bt) {
                    best_env = Some((hi, th));
                }
                break;
            }
            prev_t = t;
            t += (t * 0.02).clamp(0.5, 16.0);
        }
    }

    best_env.map(|(_, h)| h)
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
    let light_count = scene.runtime.iter_point_lights().count();
    push_btn(
        &mut items,
        &mut y,
        "SPAWN LIGHT [L]",
        format!("{}/{}", light_count, crate::scene::world::MAX_POINT_LIGHTS),
        light_count > 0,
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
        "TUNING LAB [F7]",
        "OPEN".to_string(),
        false,
        MenuAction::OpenTuningMenu,
    );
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

fn build_tuning_menu_items(
    viewport_w: f32,
    scene: &SceneState,
    cursor_pos: (f32, f32),
) -> ([f32; 4], Vec<OwnedMenuItem>) {
    let pw = 324.0_f32;
    let px = (viewport_w - pw - 12.0).max(12.0);
    let py = 12.0_f32;
    let pad = 10.0_f32;
    let row_w = pw - pad * 2.0;
    let row_h = 26.0_f32;
    let header_h = 24.0_f32;
    let gap = 4.0_f32;

    let mut y = py + pad;
    let mut items = Vec::with_capacity(18);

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

    let t = &scene.tuning;
    push_hdr(&mut items, &mut y, "TUNING LAB [F7]");
    push_hdr(&mut items, &mut y, "LMB + / RMB -");
    push_btn(
        &mut items,
        &mut y,
        "FOG DENSITY",
        format!("{:.2}X", t.fog_density_scale),
        (t.fog_density_scale - 1.0).abs() > 1e-3,
        MenuAction::AdjustFogDensity,
    );
    push_btn(
        &mut items,
        &mut y,
        "FOG HEIGHT",
        format!("{:+.0}M", t.fog_height_bias),
        t.fog_height_bias.abs() > 1e-3,
        MenuAction::AdjustFogHeight,
    );
    push_btn(
        &mut items,
        &mut y,
        "FOG BLUR",
        format!("{:.2}X", t.fog_blur_scale),
        (t.fog_blur_scale - 1.0).abs() > 1e-3,
        MenuAction::AdjustFogBlur,
    );
    push_btn(
        &mut items,
        &mut y,
        "CLOUD COVER",
        format!("{:+.2}", t.cloud_coverage_offset),
        t.cloud_coverage_offset.abs() > 1e-3,
        MenuAction::AdjustCloudCover,
    );
    push_btn(
        &mut items,
        &mut y,
        "CLOUD SPEED",
        format!("{:.2}X", t.cloud_speed_scale),
        (t.cloud_speed_scale - 1.0).abs() > 1e-3,
        MenuAction::AdjustCloudSpeed,
    );
    push_btn(
        &mut items,
        &mut y,
        "WATER RIPPLE",
        format!("{:.2}X", t.water_ripple_scale),
        (t.water_ripple_scale - 1.0).abs() > 1e-3,
        MenuAction::AdjustWaterRipple,
    );
    push_btn(
        &mut items,
        &mut y,
        "WATER REFL",
        format!("{:.2}X", t.water_refl_scale),
        (t.water_refl_scale - 1.0).abs() > 1e-3,
        MenuAction::AdjustWaterRefl,
    );
    push_btn(
        &mut items,
        &mut y,
        "EXPOSURE EV",
        format!("{:+.2}", t.exposure_offset),
        t.exposure_offset.abs() > 1e-3,
        MenuAction::AdjustExposure,
    );

    push_hdr(&mut items, &mut y, "PRESETS");
    push_btn(
        &mut items,
        &mut y,
        "SAVE CUSTOM",
        "CFG".to_string(),
        false,
        MenuAction::SaveCustomTuning,
    );
    push_btn(
        &mut items,
        &mut y,
        "LOAD CUSTOM",
        "CFG".to_string(),
        false,
        MenuAction::LoadCustomTuning,
    );
    push_btn(
        &mut items,
        &mut y,
        "RESET DEFAULTS",
        "RUN".to_string(),
        false,
        MenuAction::ResetTuningDefaults,
    );
    push_btn(
        &mut items,
        &mut y,
        "BACK TO MENU [M]",
        "ESC".to_string(),
        false,
        MenuAction::BackToMainMenu,
    );

    let ph = y - py + pad - gap;
    ([px, py, pw, ph], items)
}

const CUSTOM_TUNING_PATH: &str = "presets/custom_tuning.cfg";

fn build_lab_studio_items(
    viewport_w: f32,
    scene: &SceneState,
    cursor_pos: (f32, f32),
    asset_tris: [u32; 7],
) -> ([f32; 4], Vec<OwnedMenuItem>) {
    use crate::scene::world::LabItem;
    let pw = 292.0_f32;
    let px = (viewport_w - pw - 12.0).max(12.0);
    let py = 12.0_f32;
    let pad = 10.0_f32;
    let row_w = pw - pad * 2.0;
    let row_h = 24.0_f32;
    let header_h = 22.0_f32;
    let gap = 3.0_f32;

    let mut y = py + pad;
    let mut items = Vec::with_capacity(24);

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

    push_hdr(&mut items, &mut y, "INSPECTOR STUDIO [F4]");
    push_hdr(&mut items, &mut y, "DRAG ROTATE / SCROLL ZOOM");
    push_btn(
        &mut items,
        &mut y,
        "PREV ITEM",
        "<".to_string(),
        false,
        MenuAction::LabPrevItem,
    );
    push_btn(
        &mut items,
        &mut y,
        "NEXT ITEM",
        ">".to_string(),
        false,
        MenuAction::LabNextItem,
    );
    push_btn(
        &mut items,
        &mut y,
        "AUTO SPIN",
        on_off(scene.lab.auto_spin),
        scene.lab.auto_spin,
        MenuAction::LabToggleSpin,
    );

    push_hdr(&mut items, &mut y, "2K PBR MATERIALS");
    for item in [
        LabItem::MatGranite,
        LabItem::MatTundra,
        LabItem::MatScree,
        LabItem::MatBark,
        LabItem::MatFloor,
        LabItem::MatSnow,
        LabItem::MatSlate,
        LabItem::MatHeather,
    ] {
        push_btn(
            &mut items,
            &mut y,
            item.label(),
            "2K".to_string(),
            scene.lab.item == item,
            MenuAction::LabSelectItem(item),
        );
    }

    push_hdr(&mut items, &mut y, "3D ASSETS");
    for (item, tri) in [
        (LabItem::SpruceLod0, asset_tris[0]),
        (LabItem::SpruceLod1, asset_tris[1]),
        (LabItem::SpruceLod2, asset_tris[2]),
        (LabItem::AncientOak, asset_tris[5]),
        (LabItem::SilverBirch, asset_tris[6]),
        (LabItem::GraniteRock, asset_tris[3]),
        (LabItem::NordicShrub, asset_tris[4]),
        (LabItem::MeadowGrass, 0),
    ] {
        let val = if tri > 0 {
            format!("{tri}T")
        } else {
            "CARD".to_string()
        };
        push_btn(
            &mut items,
            &mut y,
            item.label(),
            val,
            scene.lab.item == item,
            MenuAction::LabSelectItem(item),
        );
    }

    push_btn(
        &mut items,
        &mut y,
        "EXIT STUDIO [F4]",
        "ESC".to_string(),
        false,
        MenuAction::ToggleTreeLab,
    );

    let ph = y - py + pad - gap;
    ([px, py, pw, ph], items)
}

/// Returns `true` if shaders should be reloaded.
fn apply_menu_action(action: MenuAction, scene: &mut SceneState, dir: f32) -> bool {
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
        MenuAction::OpenTuningMenu => {
            scene.show_menu = false;
            scene.show_tuning_menu = true;
        }
        MenuAction::BackToMainMenu => {
            scene.show_tuning_menu = false;
            scene.show_menu = true;
        }
        MenuAction::AdjustFogDensity => {
            scene.tuning.fog_density_scale += 0.10 * dir;
            scene.tuning.clamp_all();
        }
        MenuAction::AdjustFogHeight => {
            scene.tuning.fog_height_bias += 5.0 * dir;
            scene.tuning.clamp_all();
        }
        MenuAction::AdjustFogBlur => {
            scene.tuning.fog_blur_scale += 0.10 * dir;
            scene.tuning.clamp_all();
        }
        MenuAction::AdjustCloudCover => {
            scene.tuning.cloud_coverage_offset += 0.05 * dir;
            scene.tuning.clamp_all();
        }
        MenuAction::AdjustCloudSpeed => {
            scene.tuning.cloud_speed_scale += 0.25 * dir;
            scene.tuning.clamp_all();
        }
        MenuAction::AdjustWaterRipple => {
            scene.tuning.water_ripple_scale += 0.10 * dir;
            scene.tuning.clamp_all();
        }
        MenuAction::AdjustWaterRefl => {
            scene.tuning.water_refl_scale += 0.10 * dir;
            scene.tuning.clamp_all();
        }
        MenuAction::AdjustExposure => {
            scene.tuning.exposure_offset += 0.10 * dir;
            scene.tuning.clamp_all();
        }
        MenuAction::SaveCustomTuning => {
            if let Some(parent) = std::path::Path::new(CUSTOM_TUNING_PATH).parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            match std::fs::write(CUSTOM_TUNING_PATH, scene.tuning.to_cfg_string()) {
                Ok(()) => {
                    scene.tuning_status = format!("Saved {CUSTOM_TUNING_PATH}");
                    log::info!("{}", scene.tuning_status);
                }
                Err(e) => {
                    scene.tuning_status = format!("Save failed: {e}");
                    log::error!("{}", scene.tuning_status);
                }
            }
        }
        MenuAction::LoadCustomTuning => match std::fs::read_to_string(CUSTOM_TUNING_PATH) {
            Ok(raw) => {
                scene.tuning = crate::scene::world::TuningParams::from_cfg_str(&raw);
                scene.tuning_status = format!("Loaded {CUSTOM_TUNING_PATH}");
                log::info!("{}", scene.tuning_status);
            }
            Err(e) => {
                scene.tuning_status = format!("Load failed: {e}");
                log::error!("{}", scene.tuning_status);
            }
        },
        MenuAction::ResetTuningDefaults => {
            scene.tuning = crate::scene::world::TuningParams::default();
            scene.tuning_status = "Reset tuning defaults".to_string();
            log::info!("{}", scene.tuning_status);
        }
        MenuAction::LabPrevItem => {
            let next = scene.lab.item.prev();
            scene.lab.select(next);
            scene.lab.sync_camera(&mut scene.camera);
        }
        MenuAction::LabNextItem => {
            let next = scene.lab.item.next();
            scene.lab.select(next);
            scene.lab.sync_camera(&mut scene.camera);
        }
        MenuAction::LabToggleSpin => {
            scene.lab.auto_spin = !scene.lab.auto_spin;
        }
        MenuAction::LabSelectItem(item) => {
            scene.lab.select(item);
            scene.lab.sync_camera(&mut scene.camera);
        }
        MenuAction::ReloadShaders => return true,
    }
    false
}

#[cfg(test)]
mod tests {
    use super::ray_plane_y;
    use glam::Vec3;

    #[test]
    fn ray_plane_y_hits_in_front_and_misses_behind() {
        let hit = ray_plane_y(Vec3::new(0.0, 10.0, 0.0), Vec3::NEG_Y, 2.0).expect("hits plane");
        assert!((hit.y - 2.0).abs() < 1e-6);
        assert!((hit.x).abs() < 1e-6 && (hit.z).abs() < 1e-6);

        // Ray pointing away from the plane must not produce a hit behind the camera.
        assert!(ray_plane_y(Vec3::new(0.0, 10.0, 0.0), Vec3::Y, 2.0).is_none());
        // Parallel ray.
        assert!(ray_plane_y(Vec3::new(0.0, 10.0, 0.0), Vec3::X, 2.0).is_none());
        // Diagonal ray lands where expected.
        let diag = ray_plane_y(Vec3::ZERO, Vec3::new(1.0, -1.0, 0.0), -4.0).expect("diagonal");
        assert!((diag.x - 4.0).abs() < 1e-6 && (diag.y + 4.0).abs() < 1e-6);
    }
}
