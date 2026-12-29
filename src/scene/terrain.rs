//! Geometry Clipmap terrain configuration and static geological shaping settings.

use crate::core::error::EngineError;

#[derive(Debug, Clone)]
pub struct TerrainConfig {
    pub clipmap_rings: u32,
    pub ring_grid_size: u32,
    pub base_cell_size_m: f32,
    pub max_elevation_m: f32,
    pub static_erosion_iterations: u32,
    pub seed: u64,
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            clipmap_rings: 6,
            ring_grid_size: 128,
            base_cell_size_m: 1.0,
            max_elevation_m: 1200.0,
            static_erosion_iterations: 64,
            seed: 2026_1229,
        }
    }
}

impl TerrainConfig {
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.clipmap_rings < 4 {
            return Err(EngineError::InvalidConfig(
                "clipmap_rings must be at least 4".to_string(),
            ));
        }
        if self.ring_grid_size < 32 {
            return Err(EngineError::InvalidConfig(
                "ring_grid_size must be at least 32".to_string(),
            ));
        }
        if self.base_cell_size_m <= 0.0 || self.max_elevation_m <= 0.0 {
            return Err(EngineError::InvalidConfig(
                "terrain cell size and max elevation must be positive".to_string(),
            ));
        }
        Ok(())
    }

    /// Side length in meters covered by the outermost clipmap ring.
    pub fn world_coverage_m(&self) -> f32 {
        let scale = 2_f32.powi((self.clipmap_rings.saturating_sub(1)) as i32);
        self.ring_grid_size as f32 * self.base_cell_size_m * scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_terrain_is_valid_and_covers_multi_kilometer_span() {
        let cfg = TerrainConfig::default();
        cfg.validate().expect("default terrain valid");
        assert!(cfg.world_coverage_m() >= 4000.0);
    }

    #[test]
    fn fewer_than_four_rings_is_rejected() {
        let cfg = TerrainConfig {
            clipmap_rings: 2,
            ..TerrainConfig::default()
        };
        assert!(cfg.validate().is_err());
    }
}
