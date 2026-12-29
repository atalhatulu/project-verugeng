//! `winit 0.30` event loop driving the Vulkan 1.3 HDR renderer.

use std::time::Instant;

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

use crate::app::input::{InputState, KeyAction};
use crate::core::clock::FixedStepClock;
use crate::core::config::EngineConfig;
use crate::core::error::EngineError;
use crate::gfx::vulkan::VulkanRenderer;
use crate::gfx::vulkan::hud::HudMetrics;
use crate::scene::world::SceneState;

pub struct RunOutcome {
    pub frames_rendered: u32,
    pub validation_errors: u64,
    pub validation_warnings: u64,
}

pub fn run_windowed(
    config: EngineConfig,
    smoke_frames: Option<u32>,
) -> Result<RunOutcome, EngineError> {
    config.validate()?;
    let event_loop =
        EventLoop::new().map_err(|e| EngineError::Window(format!("EventLoop::new failed: {e}")))?;

    let world_seed = config.world_seed;
    let mut app = VerugengApp {
        config,
        smoke_frames,
        window: None,
        renderer: None,
        scene: SceneState::new(world_seed),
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
    fn capture_validation_and_exit(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(renderer) = self.renderer.take() {
            let (e, w) = renderer.validation_counts();
            self.validation_errors = e;
            self.validation_warnings = w;
            let (used_mib, budget_mib) = renderer.vram_summary_mib();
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
            WindowEvent::KeyboardInput { event, .. } => {
                match self
                    .input
                    .on_key(event.physical_key, event.state, &mut self.scene)
                {
                    KeyAction::Exit => self.capture_validation_and_exit(event_loop),
                    KeyAction::ReloadShaders => {
                        if let Some(renderer) = self.renderer.as_mut()
                            && let Err(err) = renderer.reload_shaders()
                        {
                            log::error!("shader hot-reload failed (keeping previous):\n{err}");
                        }
                    }
                    KeyAction::ToggleHud | KeyAction::None => {}
                }
            }
            WindowEvent::MouseInput { button, state, .. } => {
                self.input.on_mouse_button(button, state);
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
                    let hud_metrics = HudMetrics {
                        fps: self.smoothed_fps,
                        frame_ms: self.smoothed_frame_ms,
                        mode_label: self.scene.camera.mode.label(),
                        is_crouching: self.scene.camera.is_crouching,
                        pos: self.scene.camera.position.to_array(),
                        sun_el_deg: self.scene.sun.elevation_rad.to_degrees(),
                        sun_az_deg: self.scene.sun.azimuth_rad.to_degrees(),
                        vram_used_mib,
                        vram_budget_mib,
                        shader_status: &status,
                    };

                    if let Err(err) = renderer.render_frame(&self.scene, hud_metrics) {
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
