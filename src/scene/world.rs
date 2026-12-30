//! Aggregated GPU-independent scene state.

use crate::scene::atmosphere::{AtmosphereParams, GAME_DAY_SECONDS, SunState, TIME_SPEED_PRESETS};
use crate::scene::camera::FreeCamera;
use crate::scene::terrain::{TerrainConfig, TerrainHeightField};

const INITIAL_TIME_OF_DAY_HOURS: f64 = 7.55;
pub const MAX_POINT_LIGHTS: usize = 8;
pub const INTERACT_RANGE_M: f32 = 5.0;
pub const ORB_HIT_RADIUS_M: f32 = 0.42;
pub const HOLD_DIST_MIN_M: f32 = 1.8;
pub const HOLD_DIST_MAX_M: f32 = 4.2;

#[derive(Debug, Clone, Copy)]
pub struct PointLight {
    pub position: glam::Vec3,
    pub radius: f32,
    pub color: glam::Vec3,
    pub intensity: f32,
}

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
pub enum Season {
    Spring,
    #[default]
    Summer,
    Autumn,
    Winter,
}

impl Season {
    pub fn next(self) -> Self {
        match self {
            Self::Spring => Self::Summer,
            Self::Summer => Self::Autumn,
            Self::Autumn => Self::Winter,
            Self::Winter => Self::Spring,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Spring => "SPRING",
            Self::Summer => "SUMMER",
            Self::Autumn => "AUTUMN",
            Self::Winter => "WINTER",
        }
    }

    pub fn as_f32(self) -> f32 {
        match self {
            Self::Spring => 0.0,
            Self::Summer => 1.0,
            Self::Autumn => 2.0,
            Self::Winter => 3.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeatherPreset {
    #[default]
    Clear,
    Rain,
    Snow,
    Storm,
}

impl WeatherPreset {
    pub fn next(self) -> Self {
        match self {
            Self::Clear => Self::Rain,
            Self::Rain => Self::Snow,
            Self::Snow => Self::Storm,
            Self::Storm => Self::Clear,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Clear => "CLEAR",
            Self::Rain => "RAIN",
            Self::Snow => "SNOW",
            Self::Storm => "STORM",
        }
    }

    pub fn target_rain(self) -> f32 {
        match self {
            Self::Clear | Self::Snow => 0.0,
            Self::Rain => 0.78,
            Self::Storm => 1.0,
        }
    }

    pub fn target_snow(self) -> f32 {
        match self {
            Self::Clear | Self::Rain => 0.0,
            Self::Snow => 0.82,
            Self::Storm => 0.0,
        }
    }

    pub fn cloud_boost(self) -> f32 {
        match self {
            Self::Clear => 0.0,
            Self::Rain => 0.24,
            Self::Snow => 0.20,
            Self::Storm => 0.42,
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
    pub season: Season,
    pub weather: WeatherPreset,
    pub rain_intensity: f32,
    pub snow_intensity: f32,
    pub ground_wetness: f32,
    pub point_lights: Vec<PointLight>,
    pub point_lights_enabled: bool,
    pub hovered_light: Option<usize>,
    pub held_light: Option<usize>,
    pub held_light_dist: f32,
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
            season: Season::Summer,
            weather: WeatherPreset::Clear,
            rain_intensity: 0.0,
            snow_intensity: 0.0,
            ground_wetness: 0.0,
            point_lights: Vec::new(),
            point_lights_enabled: true,
            hovered_light: None,
            held_light: None,
            held_light_dist: 3.0,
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

    pub fn spawn_camera_light(&mut self) {
        let pos = self.camera.position + self.camera.forward() * 3.5;
        let palette = [
            (glam::Vec3::new(1.0, 0.94, 0.82), 24.0, 18.0),
            (glam::Vec3::new(1.0, 0.45, 0.12), 22.0, 16.0),
            (glam::Vec3::new(0.48, 0.86, 1.0), 28.0, 22.0),
        ];
        let (color, radius, intensity) = palette[self.point_lights.len() % palette.len()];
        if self.point_lights.len() >= MAX_POINT_LIGHTS {
            self.point_lights.remove(0);
            self.hovered_light = match self.hovered_light {
                Some(0) | None => None,
                Some(i) => Some(i - 1),
            };
            self.held_light = match self.held_light {
                Some(0) | None => None,
                Some(i) => Some(i - 1),
            };
        }
        self.point_lights.push(PointLight {
            position: pos,
            radius,
            color,
            intensity,
        });
        self.point_lights_enabled = true;
    }

    pub fn raycast_point_light(&self, max_dist: f32) -> Option<(usize, f32)> {
        if !self.point_lights_enabled {
            return None;
        }
        let ro = self.camera.position;
        let rd = self.camera.forward().normalize_or_zero();
        let r_sq = ORB_HIT_RADIUS_M * ORB_HIT_RADIUS_M;
        let mut best: Option<(usize, f32)> = None;
        for (i, light) in self.point_lights.iter().enumerate() {
            let oc = light.position - ro;
            let proj = oc.dot(rd);
            if proj < 0.0 || proj > max_dist + ORB_HIT_RADIUS_M {
                continue;
            }
            let perp_sq = oc.length_squared() - proj * proj;
            if perp_sq > r_sq {
                continue;
            }
            let hit_dist = (proj - (r_sq - perp_sq).sqrt()).max(0.0);
            if hit_dist <= max_dist && best.is_none_or(|(_, d)| hit_dist < d) {
                best = Some((i, hit_dist));
            }
        }
        best
    }

    pub fn update_interaction(&mut self, grab_held: bool, dt_sec: f32) {
        if !self.point_lights_enabled {
            self.hovered_light = None;
            self.held_light = None;
            return;
        }
        if self
            .held_light
            .is_some_and(|i| i >= self.point_lights.len())
        {
            self.held_light = None;
        }
        if grab_held {
            if self.held_light.is_none()
                && let Some((idx, hit_dist)) = self.raycast_point_light(INTERACT_RANGE_M)
            {
                self.held_light = Some(idx);
                self.held_light_dist = hit_dist.clamp(HOLD_DIST_MIN_M, HOLD_DIST_MAX_M);
            }
            if let Some(idx) = self.held_light {
                let mut target =
                    self.camera.position + self.camera.forward() * self.held_light_dist;
                target.y = target
                    .y
                    .max(self.terrain_heights.sample_height_m(target.x, target.z) + 0.35);
                let alpha = (1.0 - (-18.0 * dt_sec.max(0.0)).exp()).clamp(0.0, 1.0);
                self.point_lights[idx].position =
                    self.point_lights[idx].position.lerp(target, alpha);
                self.hovered_light = Some(idx);
            } else {
                self.hovered_light = self.raycast_point_light(INTERACT_RANGE_M).map(|(i, _)| i);
            }
        } else {
            self.held_light = None;
            self.hovered_light = self.raycast_point_light(INTERACT_RANGE_M).map(|(i, _)| i);
        }
    }

    pub fn toggle_point_lights(&mut self) {
        self.point_lights_enabled = !self.point_lights_enabled;
    }

    pub fn set_season(&mut self, season: Season) {
        self.season = season;
        if season == Season::Winter && self.weather == WeatherPreset::Rain {
            self.set_weather_immediate(WeatherPreset::Snow);
        }
    }

    pub fn set_weather_immediate(&mut self, weather: WeatherPreset) {
        self.weather = weather;
        let winter = self.season == Season::Winter;
        if winter && matches!(weather, WeatherPreset::Rain | WeatherPreset::Storm) {
            self.rain_intensity = 0.0;
            self.snow_intensity = if weather == WeatherPreset::Storm {
                1.0
            } else {
                0.82
            };
            self.ground_wetness = 0.35;
        } else {
            self.rain_intensity = weather.target_rain();
            self.snow_intensity = weather.target_snow();
            self.ground_wetness = if self.rain_intensity > 0.05 {
                0.85
            } else if self.snow_intensity > 0.05 {
                0.35
            } else {
                0.0
            };
        }
        self.wind_storm_mode = weather == WeatherPreset::Storm;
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
        if self.point_lights.is_empty() {
            let fg_y = self.terrain_heights.sample_height_m(-89.0, 307.0);
            let shore_y = self.terrain_heights.sample_height_m(-72.0, 280.0);
            let head_y = self.terrain_heights.sample_height_m(-18.0, 165.0);
            self.point_lights.push(PointLight {
                position: glam::Vec3::new(-89.0, fg_y + 1.15, 307.0),
                radius: 24.0,
                color: glam::Vec3::new(1.0, 0.94, 0.82),
                intensity: 18.0,
            });
            self.point_lights.push(PointLight {
                position: glam::Vec3::new(-72.0, shore_y + 0.75, 280.0),
                radius: 22.0,
                color: glam::Vec3::new(1.0, 0.45, 0.12),
                intensity: 16.0,
            });
            self.point_lights.push(PointLight {
                position: glam::Vec3::new(-18.0, head_y + 2.0, 165.0),
                radius: 36.0,
                color: glam::Vec3::new(0.48, 0.86, 1.0),
                intensity: 28.0,
            });
        }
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
        let dt_f = dt as f32;
        let winter = self.season == Season::Winter;
        let target_rain = if winter {
            0.0
        } else {
            self.weather.target_rain()
        };
        let target_snow =
            if winter && matches!(self.weather, WeatherPreset::Rain | WeatherPreset::Storm) {
                if self.weather == WeatherPreset::Storm {
                    1.0
                } else {
                    0.82
                }
            } else {
                self.weather.target_snow()
            };
        let lerp_w = (1.0 - (-1.2 * dt_f).exp()).clamp(0.0, 1.0);
        self.rain_intensity += (target_rain - self.rain_intensity) * lerp_w;
        self.snow_intensity += (target_snow - self.snow_intensity) * lerp_w;

        let target_wet = if self.rain_intensity > 0.05 {
            self.rain_intensity
        } else if self.snow_intensity > 0.05 {
            0.35
        } else {
            0.0
        };
        let wet_rate = if target_wet > self.ground_wetness {
            0.22 * dt_f
        } else {
            0.06 * dt_f
        };
        if target_wet > self.ground_wetness {
            self.ground_wetness = (self.ground_wetness + wet_rate).min(target_wet);
        } else {
            self.ground_wetness = (self.ground_wetness - wet_rate).max(target_wet);
        }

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

    #[test]
    fn raycast_hits_point_light_within_range_and_misses_beyond() {
        let mut s = SceneState::new(42);
        s.camera.position = glam::Vec3::new(0.0, 2.0, 0.0);
        s.camera.yaw_rad = 0.0;
        s.camera.pitch_rad = 0.0;
        let fwd = s.camera.forward();
        s.point_lights.push(PointLight {
            position: s.camera.position + fwd * 3.5,
            radius: 20.0,
            color: glam::Vec3::ONE,
            intensity: 15.0,
        });

        let hit = s.raycast_point_light(INTERACT_RANGE_M);
        assert!(hit.is_some());
        assert_eq!(hit.unwrap().0, 0);

        s.point_lights[0].position = s.camera.position + fwd * 7.0;
        assert!(s.raycast_point_light(INTERACT_RANGE_M).is_none());

        s.point_lights[0].position = s.camera.position + fwd * 3.5;
        s.camera.yaw_rad = std::f32::consts::FRAC_PI_2;
        assert!(s.raycast_point_light(INTERACT_RANGE_M).is_none());

        s.camera.yaw_rad = 0.0;
        s.point_lights_enabled = false;
        assert!(s.raycast_point_light(INTERACT_RANGE_M).is_none());
    }

    #[test]
    fn gravity_gun_grab_moves_orb_and_leaves_it_on_release() {
        let mut s = SceneState::new(42);
        s.camera.position = glam::Vec3::new(0.0, 5.0, 0.0);
        s.camera.yaw_rad = 0.0;
        s.camera.pitch_rad = 0.0;
        let start_pos = s.camera.position + s.camera.forward() * 3.0;
        s.point_lights.push(PointLight {
            position: start_pos,
            radius: 20.0,
            color: glam::Vec3::ONE,
            intensity: 15.0,
        });

        s.update_interaction(true, 0.1);
        assert_eq!(s.held_light, Some(0));

        s.camera.yaw_rad = 0.6;
        s.update_interaction(true, 0.5);
        let carried_pos = s.point_lights[0].position;
        assert!((carried_pos - start_pos).length() > 0.5);

        s.update_interaction(false, 0.1);
        assert_eq!(s.held_light, None);

        s.camera.position += glam::Vec3::new(4.0, 0.0, -3.0);
        s.camera.yaw_rad = -0.8;
        s.update_interaction(false, 0.5);
        assert!((s.point_lights[0].position - carried_pos).length() < 1e-5);
    }

    #[test]
    fn season_and_weather_update_wetness_and_winter_snow() {
        let mut s = SceneState::new(42);
        s.weather = WeatherPreset::Rain;
        for _ in 0..40 {
            s.step_fixed(0.1);
        }
        assert!(s.rain_intensity > 0.7);
        assert!(s.ground_wetness > 0.6);

        s.set_season(Season::Winter);
        assert_eq!(s.rain_intensity, 0.0);
        assert!(s.snow_intensity > 0.7);
    }
}
