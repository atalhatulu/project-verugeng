//! Geometry Clipmap terrain configuration and CPU-side height query field.

use crate::core::error::EngineError;

#[derive(Debug, Clone)]
pub struct TerrainConfig {
    pub clipmap_rings: u32,
    pub ring_grid_size: u32,
    pub base_cell_size_m: f32,
    pub max_elevation_m: f32,
    pub water_level_m: f32,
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
            water_level_m: 195.0,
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

/// CPU-side height field populated once at startup from the GPU eroded heightmap.
/// Used exclusively for walking/jumping ground contact (no per-frame GPU readback).
#[derive(Debug, Clone, Default)]
pub struct TerrainHeightField {
    resolution: u32,
    world_size_m: f32,
    heights: Vec<f32>,
}

impl TerrainHeightField {
    pub fn from_samples(resolution: u32, world_size_m: f32, heights: Vec<f32>) -> Self {
        let expected = (resolution as usize) * (resolution as usize);
        if resolution < 2 || world_size_m <= 0.0 || heights.len() != expected {
            return Self::default();
        }
        Self {
            resolution,
            world_size_m,
            heights,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.heights.is_empty()
    }

    pub fn raw_samples(&self) -> &[f32] {
        &self.heights
    }

    pub fn sample_height_m(&self, x: f32, z: f32) -> f32 {
        if self.heights.is_empty() || self.resolution < 2 {
            return 0.0;
        }
        let half = self.world_size_m * 0.5;
        let u = ((x + half) / self.world_size_m).clamp(0.0, 1.0);
        let v = ((z + half) / self.world_size_m).clamp(0.0, 1.0);
        let max_idx = (self.resolution - 1) as f32;
        // Match Vulkan `VK_FILTER_LINEAR` texel-center addressing (`uv * N - 0.5`).
        let fx = (u * self.resolution as f32 - 0.5).clamp(0.0, max_idx);
        let fz = (v * self.resolution as f32 - 0.5).clamp(0.0, max_idx);

        let x0 = fx.floor() as u32;
        let z0 = fz.floor() as u32;
        let x1 = (x0 + 1).min(self.resolution - 1);
        let z1 = (z0 + 1).min(self.resolution - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;

        let res = self.resolution as usize;
        let h00 = self.heights[z0 as usize * res + x0 as usize];
        let h10 = self.heights[z0 as usize * res + x1 as usize];
        let h01 = self.heights[z1 as usize * res + x0 as usize];
        let h11 = self.heights[z1 as usize * res + x1 as usize];

        let hx0 = h00 + (h10 - h00) * tx;
        let hx1 = h01 + (h11 - h01) * tx;
        hx0 + (hx1 - hx0) * tz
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

    #[test]
    fn heightfield_bilinear_sampling_and_clamping() {
        let field = TerrainHeightField::from_samples(2, 100.0, vec![0.0, 10.0, 20.0, 30.0]);
        // Texel centers for N=2 lie at u = 0.25 (-25 m) and u = 0.75 (+25 m).
        assert!((field.sample_height_m(-50.0, -50.0) - 0.0).abs() < 1e-4);
        assert!((field.sample_height_m(-25.0, -25.0) - 0.0).abs() < 1e-4);
        assert!((field.sample_height_m(25.0, 25.0) - 30.0).abs() < 1e-4);
        assert!((field.sample_height_m(50.0, 50.0) - 30.0).abs() < 1e-4);
        assert!((field.sample_height_m(0.0, 0.0) - 15.0).abs() < 1e-4);
        assert!((field.sample_height_m(999.0, -999.0) - 10.0).abs() < 1e-4);
    }
}
