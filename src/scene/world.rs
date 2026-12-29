//! Aggregated GPU-independent scene state.

use crate::scene::atmosphere::{AtmosphereParams, GAME_DAY_SECONDS, SunState, TIME_SPEED_PRESETS};
use crate::scene::camera::FreeCamera;
use crate::scene::terrain::{TerrainConfig, TerrainHeightField};

const INITIAL_TIME_OF_DAY_HOURS: f64 = 7.55;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DebugViewMode {
    #[default]
    Off = 0,
    Albedo = 1,
    Normal = 2,
    Roughness = 3,
    Ao = 4,
    Wear = 5,
}

impl DebugViewMode {
    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::Albedo,
            Self::Albedo => Self::Normal,
            Self::Normal => Self::Roughness,
            Self::Roughness => Self::Ao,
            Self::Ao => Self::Wear,
            Self::Wear => Self::Off,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::Albedo => "ALBEDO",
            Self::Normal => "NORMAL",
            Self::Roughness => "ROUGH",
            Self::Ao => "AO",
            Self::Wear => "WEAR",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CloudCoverPreset {
    Clear,
    Partly,
    #[default]
    Cloudy,
    Overcast,
}

impl CloudCoverPreset {
    pub fn next(self) -> Self {
        match self {
            Self::Clear => Self::Partly,
            Self::Partly => Self::Cloudy,
            Self::Cloudy => Self::Overcast,
            Self::Overcast => Self::Clear,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Clear => "CLEAR",
            Self::Partly => "PARTLY",
            Self::Cloudy => "CLOUDY",
            Self::Overcast => "OVERCAST",
        }
    }

    pub fn coverage_boost(self) -> f32 {
        match self {
            Self::Clear => -0.14,
            Self::Partly => 0.0,
            Self::Cloudy => 0.22,
            Self::Overcast => 0.44,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SceneState {
    pub camera: FreeCamera,
    pub sun: SunState,
    pub atmosphere: AtmosphereParams,
    pub terrain: TerrainConfig,
    pub terrain_heights: TerrainHeightField,
    pub show_reference_ground: bool,
    pub show_terrain: bool,
    pub show_foliage: bool,
    pub tree_lab_mode: bool,
    pub dof_enabled: bool,
    pub enable_physics_sim: bool,
    pub show_hud: bool,
    pub show_menu: bool,
    pub show_crosshair: bool,
    pub wireframe_mode: bool,
    pub wind_storm_mode: bool,
    pub debug_view: DebugViewMode,
    pub cloud_preset: CloudCoverPreset,
    pub time_of_day_hours: f64,
    pub time_speed_index: usize,
    pub orbit_auto_enabled: bool,
    pub elapsed_sec: f64,
}

impl SceneState {
    pub fn new(world_seed: u64) -> Self {
        let mut sun = SunState::default();
        sun.set_from_time_of_day(INITIAL_TIME_OF_DAY_HOURS);
        Self {
            camera: FreeCamera::default(),
            sun,
            atmosphere: AtmosphereParams::default(),
            terrain: TerrainConfig {
                seed: world_seed,
                ..TerrainConfig::default()
            },
            terrain_heights: TerrainHeightField::default(),
            show_reference_ground: false,
            show_terrain: true,
            show_foliage: true,
            tree_lab_mode: false,
            dof_enabled: false,
            enable_physics_sim: false,
            show_hud: true,
            show_menu: false,
            show_crosshair: true,
            wireframe_mode: false,
            wind_storm_mode: false,
            debug_view: DebugViewMode::Off,
            cloud_preset: CloudCoverPreset::Cloudy,
            time_of_day_hours: INITIAL_TIME_OF_DAY_HOURS,
            time_speed_index: 0,
            orbit_auto_enabled: true,
            elapsed_sec: 0.0,
        }
    }

    pub fn time_speed_multiplier(&self) -> f64 {
        TIME_SPEED_PRESETS[self.time_speed_index % TIME_SPEED_PRESETS.len()]
    }

    pub fn cycle_time_speed(&mut self) {
        self.time_speed_index = (self.time_speed_index + 1) % TIME_SPEED_PRESETS.len();
    }

    pub fn is_dof_active(&self) -> bool {
        self.tree_lab_mode || self.dof_enabled
    }

    pub fn set_tree_lab_mode(&mut self, enabled: bool) {
        self.tree_lab_mode = enabled;
        self.show_reference_ground = enabled;
        self.show_terrain = !enabled;
        self.show_foliage = true;
        if enabled {
            self.camera.position = glam::Vec3::new(0.0, 5.5, 23.0);
            self.camera.yaw_rad = 0.0;
            self.camera.pitch_rad = -2.0_f32.to_radians();
            self.camera.mode = crate::scene::camera::MovementMode::Flying;
        }
    }

    pub fn set_time_of_day(&mut self, hours: f64) {
        if hours.is_finite() {
            self.time_of_day_hours = hours.rem_euclid(24.0);
            self.sun.set_from_time_of_day(self.time_of_day_hours);
        }
    }

    pub fn set_terrain_heights(&mut self, heights: TerrainHeightField) {
        self.terrain_heights = heights;
        if self.tree_lab_mode {
            return;
        }
        let ground_y = self
            .terrain_heights
            .sample_height_m(self.camera.position.x, self.camera.position.z);
        if self.camera.mode == crate::scene::camera::MovementMode::Walking {
            self.camera.snap_to_ground(ground_y);
        } else {
            self.camera.position.y = self.camera.position.y.max(ground_y + 65.0);
        }
    }

    pub fn step_fixed(&mut self, dt_sec: f64) {
        let dt = dt_sec.max(0.0);
        self.elapsed_sec += dt;
        if self.orbit_auto_enabled {
            let hours_delta = dt * self.time_speed_multiplier() * (24.0 / GAME_DAY_SECONDS);
            self.time_of_day_hours = (self.time_of_day_hours + hours_delta).rem_euclid(24.0);
            self.sun.set_from_time_of_day(self.time_of_day_hours);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day_wraps_in_48_minutes_at_1x_and_12_seconds_at_240x() {
        let mut s1 = SceneState::new(42);
        let start = s1.time_of_day_hours;
        s1.step_fixed(GAME_DAY_SECONDS);
        assert!((s1.time_of_day_hours - start).abs() < 1e-6);

        let mut s2 = SceneState::new(42);
        s2.cycle_time_speed();
        assert_eq!(s2.time_speed_multiplier(), 60.0);
        s2.cycle_time_speed();
        assert_eq!(s2.time_speed_multiplier(), 240.0);
        s2.step_fixed(12.0);
        assert!((s2.time_of_day_hours - start).abs() < 1e-6);

        s2.cycle_time_speed();
        assert_eq!(s2.time_speed_multiplier(), 1.0);
    }
}
