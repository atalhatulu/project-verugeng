//! Application orchestration layer wiring `core`, `scene`, and `gfx`.

pub mod editor;
pub mod editor_ui;
pub mod input;
pub mod window_app;

use crate::core::clock::FixedStepClock;
use crate::core::config::EngineConfig;
use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::frame::RenderTargetPlan;
use crate::gfx::gpu_types::FrameUniforms;
use crate::scene::world::SceneState;

#[derive(Debug, Clone, Copy)]
pub struct BootstrapReport {
    pub width: u32,
    pub height: u32,
    pub base_targets_mib: f64,
    pub budget_mib: u64,
    pub clipmap_coverage_m: f32,
    pub uniform_size_bytes: usize,
}

pub fn run_bootstrap_check(config: EngineConfig) -> Result<BootstrapReport, EngineError> {
    config.validate()?;

    let mut scene = SceneState::new(config.world_seed);
    scene.terrain.validate()?;

    let mut clock = FixedStepClock::default();
    let step = clock.advance(1.0 / 60.0);
    for _ in 0..step.steps {
        scene.step_fixed(clock.fixed_dt());
    }

    let plan = RenderTargetPlan::new(config.window.width, config.window.height);
    let base_bytes = plan.estimated_base_vram_bytes();

    let mut budget = VramBudgetTracker::from_config(&config.vram);
    budget.allocate(VramCategory::HdrTargets, base_bytes)?;

    let _uniforms = FrameUniforms::from_scene(&scene, config.window.width, config.window.height);

    let report = BootstrapReport {
        width: config.window.width,
        height: config.window.height,
        base_targets_mib: base_bytes as f64 / (1024.0 * 1024.0),
        budget_mib: config.vram.usable_budget_mib,
        clipmap_coverage_m: scene.terrain.world_coverage_m(),
        uniform_size_bytes: std::mem::size_of::<FrameUniforms>(),
    };

    log::info!(
        "Verugeng Phase 0 bootstrap OK: {}x{}, base targets {:.1} MiB / {} MiB budget, clipmap {:.0} m, FrameUniforms {} B",
        report.width,
        report.height,
        report.base_targets_mib,
        report.budget_mib,
        report.clipmap_coverage_m,
        report.uniform_size_bytes,
    );

    Ok(report)
}
