//! Aggregated GPU-independent scene state.

use crate::scene::atmosphere::{AtmosphereParams, SunState};
use crate::scene::camera::FreeCamera;
use crate::scene::terrain::{TerrainConfig, TerrainHeightField};

#[derive(Debug, Clone)]
pub struct SceneState {
    pub camera: FreeCamera,
    pub sun: SunState,
    pub atmosphere: AtmosphereParams,
    pub terrain: TerrainConfig,
    pub terrain_heights: TerrainHeightField,
    pub show_reference_ground: bool,
    pub show_terrain: bool,
    pub show_hud: bool,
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
            terrain_heights: TerrainHeightField::default(),
            show_reference_ground: false,
            show_terrain: true,
            show_hud: true,
            elapsed_sec: 0.0,
        }
    }

    pub fn set_terrain_heights(&mut self, heights: TerrainHeightField) {
        self.terrain_heights = heights;
        let ground_y = self
            .terrain_heights
            .sample_height_m(self.camera.position.x, self.camera.position.z);
        self.camera.snap_to_ground(ground_y);
    }

    pub fn step_fixed(&mut self, dt_sec: f64) {
        self.elapsed_sec += dt_sec.max(0.0);
    }
}
