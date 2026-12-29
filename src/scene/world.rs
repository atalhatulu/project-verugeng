//! Aggregated GPU-independent scene state.

use crate::scene::atmosphere::{AtmosphereParams, SunState};
use crate::scene::camera::FreeCamera;
use crate::scene::terrain::TerrainConfig;

#[derive(Debug, Clone)]
pub struct SceneState {
    pub camera: FreeCamera,
    pub sun: SunState,
    pub atmosphere: AtmosphereParams,
    pub terrain: TerrainConfig,
    pub elapsed_sec: f64,
}

impl SceneState {
    pub fn new(world_seed: u64) -> Self {
        Self {
            camera: FreeCamera::default(),
            sun: SunState::default(),
            atmosphere: AtmosphereParams::default(),
            terrain: TerrainConfig {
                seed: world_seed,
                ..TerrainConfig::default()
            },
            elapsed_sec: 0.0,
        }
    }

    pub fn step_fixed(&mut self, dt_sec: f64) {
        self.elapsed_sec += dt_sec.max(0.0);
    }
}
