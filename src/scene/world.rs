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
    pub ground_offset_y: Option<f32>,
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuningParams {
    pub fog_density_scale: f32,
    pub fog_height_bias: f32,
    pub fog_blur_scale: f32,
    pub cloud_coverage_offset: f32,
    pub cloud_speed_scale: f32,
    pub water_ripple_scale: f32,
    pub water_refl_scale: f32,
    pub exposure_offset: f32,
}

impl Default for TuningParams {
    fn default() -> Self {
        Self {
            fog_density_scale: 1.0,
            fog_height_bias: 0.0,
            fog_blur_scale: 1.0,
            cloud_coverage_offset: 0.0,
            cloud_speed_scale: 1.0,
            water_ripple_scale: 1.0,
            water_refl_scale: 1.0,
            exposure_offset: 0.0,
        }
    }
}

impl TuningParams {
    pub fn clamp_all(&mut self) {
        self.fog_density_scale = self.fog_density_scale.clamp(0.0, 3.0);
        self.fog_height_bias = self.fog_height_bias.clamp(-60.0, 80.0);
        self.fog_blur_scale = self.fog_blur_scale.clamp(0.0, 2.0);
        self.cloud_coverage_offset = self.cloud_coverage_offset.clamp(-0.4, 0.5);
        self.cloud_speed_scale = self.cloud_speed_scale.clamp(0.0, 4.0);
        self.water_ripple_scale = self.water_ripple_scale.clamp(0.2, 2.5);
        self.water_refl_scale = self.water_refl_scale.clamp(0.2, 1.8);
        self.exposure_offset = self.exposure_offset.clamp(-2.0, 2.0);
    }

    pub fn to_cfg_string(&self) -> String {
        format!(
            "fog_density_scale={:.3}\n\
fog_height_bias={:.3}\n\
fog_blur_scale={:.3}\n\
cloud_coverage_offset={:.3}\n\
cloud_speed_scale={:.3}\n\
water_ripple_scale={:.3}\n\
water_refl_scale={:.3}\n\
exposure_offset={:.3}\n",
            self.fog_density_scale,
            self.fog_height_bias,
            self.fog_blur_scale,
            self.cloud_coverage_offset,
            self.cloud_speed_scale,
            self.water_ripple_scale,
            self.water_refl_scale,
            self.exposure_offset
        )
    }

    pub fn from_cfg_str(raw: &str) -> Self {
        let mut out = Self::default();
        for line in raw.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = line.split_once('=')
                && let Ok(val) = v.trim().parse::<f32>()
                && val.is_finite()
            {
                match k.trim() {
                    "fog_density_scale" => out.fog_density_scale = val,
                    "fog_height_bias" => out.fog_height_bias = val,
                    "fog_blur_scale" => out.fog_blur_scale = val,
                    "cloud_coverage_offset" => out.cloud_coverage_offset = val,
                    "cloud_speed_scale" => out.cloud_speed_scale = val,
                    "water_ripple_scale" => out.water_ripple_scale = val,
                    "water_refl_scale" => out.water_refl_scale = val,
                    "exposure_offset" => out.exposure_offset = val,
                    _ => {}
                }
            }
        }
        out.clamp_all();
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LabItem {
    #[default]
    MatGranite,
    MatTundra,
    MatScree,
    MatBark,
    MatFloor,
    MatSnow,
    MatSlate,
    MatHeather,
    SpruceLod0,
    SpruceLod1,
    SpruceLod2,
    AncientOak,
    SilverBirch,
    GraniteRock,
    NordicShrub,
    MeadowGrass,
}

impl LabItem {
    pub const ALL: [LabItem; 16] = [
        Self::MatGranite,
        Self::MatTundra,
        Self::MatScree,
        Self::MatBark,
        Self::MatFloor,
        Self::MatSnow,
        Self::MatSlate,
        Self::MatHeather,
        Self::SpruceLod0,
        Self::SpruceLod1,
        Self::SpruceLod2,
        Self::AncientOak,
        Self::SilverBirch,
        Self::GraniteRock,
        Self::NordicShrub,
        Self::MeadowGrass,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::MatGranite => "MAT GRANITE",
            Self::MatTundra => "MAT TUNDRA",
            Self::MatScree => "MAT SCREE",
            Self::MatBark => "MAT BARK",
            Self::MatFloor => "MAT FLOOR",
            Self::MatSnow => "MAT SNOW",
            Self::MatSlate => "MAT SLATE",
            Self::MatHeather => "MAT HEATHER",
            Self::SpruceLod0 => "SPRUCE LOD0",
            Self::SpruceLod1 => "SPRUCE LOD1",
            Self::SpruceLod2 => "SPRUCE LOD2",
            Self::AncientOak => "ANCIENT OAK",
            Self::SilverBirch => "SILVER BIRCH",
            Self::GraniteRock => "GRANITE ROCK",
            Self::NordicShrub => "NORDIC SHRUB",
            Self::MeadowGrass => "MEADOW GRASS",
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&it| it == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        let idx = Self::ALL.iter().position(|&it| it == self).unwrap_or(0);
        Self::ALL[(idx + Self::ALL.len() - 1) % Self::ALL.len()]
    }

    pub fn pbr_layer(self) -> Option<u32> {
        match self {
            Self::MatGranite => Some(0),
            Self::MatTundra => Some(1),
            Self::MatScree => Some(2),
            Self::MatBark => Some(3),
            Self::MatFloor => Some(4),
            Self::MatSnow => Some(5),
            Self::MatSlate => Some(6),
            Self::MatHeather => Some(7),
            _ => None,
        }
    }

    pub fn center_y(self) -> f32 {
        match self {
            Self::MatGranite
            | Self::MatTundra
            | Self::MatScree
            | Self::MatBark
            | Self::MatFloor
            | Self::MatSnow
            | Self::MatSlate
            | Self::MatHeather => 2.0,
            Self::SpruceLod0 | Self::SpruceLod1 | Self::SpruceLod2 | Self::SilverBirch => 5.8,
            Self::AncientOak => 5.0,
            Self::GraniteRock => 1.1,
            Self::NordicShrub | Self::MeadowGrass => 0.6,
        }
    }

    pub fn default_distance(self) -> f32 {
        match self {
            Self::MatGranite
            | Self::MatTundra
            | Self::MatScree
            | Self::MatBark
            | Self::MatFloor
            | Self::MatSnow
            | Self::MatSlate
            | Self::MatHeather => 4.8,
            Self::SpruceLod0
            | Self::SpruceLod1
            | Self::SpruceLod2
            | Self::AncientOak
            | Self::SilverBirch => 16.0,
            Self::GraniteRock => 5.2,
            Self::NordicShrub => 3.4,
            Self::MeadowGrass => 2.4,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LabInspectorState {
    pub item: LabItem,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub distance: f32,
    pub auto_spin: bool,
}

impl Default for LabInspectorState {
    fn default() -> Self {
        Self {
            item: LabItem::MatGranite,
            yaw_rad: 0.45,
            pitch_rad: 0.22,
            distance: 4.8,
            auto_spin: false,
        }
    }
}

impl LabInspectorState {
    pub fn select(&mut self, item: LabItem) {
        self.item = item;
        self.distance = item.default_distance();
    }

    pub fn sync_camera(&self, cam: &mut FreeCamera) {
        let target = glam::Vec3::new(0.0, self.item.center_y(), 0.0);
        let cp = self.pitch_rad.cos();
        let offset = glam::Vec3::new(
            cp * self.yaw_rad.sin(),
            self.pitch_rad.sin(),
            cp * self.yaw_rad.cos(),
        ) * self.distance;
        cam.position = target + offset;
        let to_target = (target - cam.position).normalize_or_zero();
        cam.yaw_rad = to_target.x.atan2(-to_target.z);
        cam.pitch_rad = to_target.y.clamp(-1.0, 1.0).asin();
        cam.mode = crate::scene::camera::MovementMode::Flying;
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
    pub lab: LabInspectorState,
    pub dof_enabled: bool,
    pub enable_physics_sim: bool,
    pub show_hud: bool,
    pub show_menu: bool,
    pub show_tuning_menu: bool,
    pub tuning: TuningParams,
    pub tuning_status: String,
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
    pub environment_mode: crate::scene::asset::EnvironmentMode,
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
            lab: LabInspectorState::default(),
            dof_enabled: false,
            enable_physics_sim: false,
            show_hud: true,
            show_menu: false,
            show_tuning_menu: false,
            tuning: TuningParams::default(),
            tuning_status: String::new(),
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
            environment_mode: crate::scene::asset::EnvironmentMode::Procedural,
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
            ground_offset_y: None,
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
        self.dof_enabled
    }

    pub fn set_tree_lab_mode(&mut self, enabled: bool) {
        self.tree_lab_mode = enabled;
        self.show_reference_ground = enabled;
        self.show_terrain = !enabled;
        self.show_foliage = true;
        if enabled {
            self.lab.sync_camera(&mut self.camera);
        }
    }

    pub fn set_time_of_day(&mut self, hours: f64) {
        if hours.is_finite() {
            self.time_of_day_hours = hours.rem_euclid(24.0);
            self.sun.set_from_time_of_day(self.time_of_day_hours);
        }
    }

    /// Applies terrain config, world seed, and `PointLight` entities from a parsed `SceneAsset`.
    pub fn apply_terrain_scene_asset(&mut self, asset: &crate::scene::asset::SceneAsset) {
        use crate::scene::asset::ComponentData;

        if let Some(t) = asset.terrain.as_ref() {
            self.terrain.seed = t.seed;
            self.terrain.clipmap_rings = t.clipmap_rings;
            self.terrain.ring_grid_size = t.ring_grid_size;
            self.terrain.base_cell_size_m = t.base_cell_size_m;
            self.terrain.max_elevation_m = t.max_elevation_m;
            self.terrain.water_level_m = t.water_level_m;
            self.terrain.static_erosion_iterations = t.static_erosion_iterations;
        }
        let mut lights = Vec::new();
        for ent in &asset.entities {
            let mut pos = glam::Vec3::ZERO;
            let mut light_opt = None;
            for comp in &ent.components {
                match comp {
                    ComponentData::Transform(tr) => pos = glam::Vec3::from_array(tr.position),
                    ComponentData::PointLight {
                        color,
                        intensity,
                        radius,
                        ground_relative_y,
                    } => {
                        light_opt = Some((*color, *intensity, *radius, *ground_relative_y));
                    }
                    _ => {}
                }
            }
            if let Some((color, intensity, radius, ground_relative_y)) = light_opt {
                lights.push(PointLight {
                    position: pos,
                    radius,
                    color: glam::Vec3::from_array(color),
                    intensity,
                    ground_offset_y: if ground_relative_y { Some(pos.y) } else { None },
                });
            }
        }
        if !lights.is_empty() {
            self.point_lights = lights;
        }
    }

    pub fn set_terrain_heights(&mut self, heights: TerrainHeightField) {
        self.terrain_heights = heights;
        for light in &mut self.point_lights {
            if let Some(offset_y) = light.ground_offset_y {
                light.position.y = self
                    .terrain_heights
                    .sample_height_m(light.position.x, light.position.z)
                    + offset_y;
            }
        }
        if self.tree_lab_mode
            || matches!(
                self.environment_mode,
                crate::scene::asset::EnvironmentMode::Empty { .. }
            )
        {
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

        if self.tree_lab_mode && self.lab.auto_spin {
            self.lab.yaw_rad += 0.45 * dt_f;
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
            ground_offset_y: None,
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
            ground_offset_y: None,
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

    #[test]
    fn tuning_params_defaults_and_cfg_round_trip() {
        let def = TuningParams::default();
        assert_eq!(def.fog_density_scale, 1.0);
        assert_eq!(def.fog_height_bias, 0.0);
        assert_eq!(def.fog_blur_scale, 1.0);
        assert_eq!(def.cloud_coverage_offset, 0.0);
        assert_eq!(def.cloud_speed_scale, 1.0);
        assert_eq!(def.water_ripple_scale, 1.0);
        assert_eq!(def.water_refl_scale, 1.0);
        assert_eq!(def.exposure_offset, 0.0);

        let custom = TuningParams {
            fog_density_scale: 1.75,
            fog_height_bias: -15.0,
            fog_blur_scale: 0.4,
            cloud_coverage_offset: 0.25,
            cloud_speed_scale: 2.5,
            water_ripple_scale: 1.6,
            water_refl_scale: 0.8,
            exposure_offset: -0.3,
        };
        let parsed = TuningParams::from_cfg_str(&custom.to_cfg_string());
        assert!((parsed.fog_density_scale - 1.75).abs() < 1e-3);
        assert!((parsed.fog_height_bias + 15.0).abs() < 1e-3);
        assert!((parsed.fog_blur_scale - 0.4).abs() < 1e-3);
        assert!((parsed.cloud_coverage_offset - 0.25).abs() < 1e-3);
        assert!((parsed.cloud_speed_scale - 2.5).abs() < 1e-3);
        assert!((parsed.water_ripple_scale - 1.6).abs() < 1e-3);
        assert!((parsed.water_refl_scale - 0.8).abs() < 1e-3);
        assert!((parsed.exposure_offset + 0.3).abs() < 1e-3);

        let clamped = TuningParams::from_cfg_str("fog_density_scale=99.0\nexposure_offset=-9.0\n");
        assert_eq!(clamped.fog_density_scale, 3.0);
        assert_eq!(clamped.exposure_offset, -2.0);
    }

    #[test]
    fn lab_inspector_sync_camera_aims_at_item_center() {
        let mut cam = FreeCamera::default();
        let mut lab = LabInspectorState::default();
        for item in LabItem::ALL {
            lab.select(item);
            lab.sync_camera(&mut cam);
            let target = glam::Vec3::new(0.0, item.center_y(), 0.0);
            let dir = (target - cam.position).normalize();
            assert!(
                cam.forward().dot(dir) > 0.999,
                "sync_camera mismatch for {}",
                item.label()
            );
        }
    }
}
