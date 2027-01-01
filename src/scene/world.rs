//! Aggregated GPU-independent scene state.

use serde::{Deserialize, Serialize};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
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
        let s = |v: f32, def: f32, lo: f32, hi: f32| {
            if v.is_finite() { v.clamp(lo, hi) } else { def }
        };
        let d = Self::default();
        self.fog_density_scale = s(self.fog_density_scale, d.fog_density_scale, 0.0, 3.0);
        self.fog_height_bias = s(self.fog_height_bias, d.fog_height_bias, -60.0, 80.0);
        self.fog_blur_scale = s(self.fog_blur_scale, d.fog_blur_scale, 0.0, 2.0);
        self.cloud_coverage_offset = s(
            self.cloud_coverage_offset,
            d.cloud_coverage_offset,
            -0.4,
            0.5,
        );
        self.cloud_speed_scale = s(self.cloud_speed_scale, d.cloud_speed_scale, 0.0, 4.0);
        self.water_ripple_scale = s(self.water_ripple_scale, d.water_ripple_scale, 0.2, 2.5);
        self.water_refl_scale = s(self.water_refl_scale, d.water_refl_scale, 0.2, 1.8);
        self.exposure_offset = s(self.exposure_offset, d.exposure_offset, -2.0, 2.0);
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
    pub camera_locked: bool,
}

impl Default for LabInspectorState {
    fn default() -> Self {
        Self {
            item: LabItem::MatGranite,
            yaw_rad: 0.45,
            pitch_rad: 0.22,
            distance: 4.8,
            auto_spin: false,
            camera_locked: false,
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

#[derive(Debug, Clone, Copy)]
pub struct WaterfallEmitter {
    pub plunge_xz: [f32; 2],
    pub width_m: f32,
    pub flow_speed: f32,
    pub plunge_radius_m: f32,
    pub tick_counter: u32,
}

#[derive(Debug, Clone)]
pub struct WaterWorkbenchState {
    pub seed_locked: bool,
    pub swe_impulse_gain: f32,
    pub sleep_linear_thresh: f32,
    pub sleep_angular_thresh: f32,
}

impl Default for WaterWorkbenchState {
    fn default() -> Self {
        Self {
            seed_locked: false,
            swe_impulse_gain: 1.0,
            sleep_linear_thresh: 0.03,
            sleep_angular_thresh: 0.03,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct WaterSettings {
    pub infinite_ocean: bool,
    pub extent_m: f32,
    pub deep_color: [f32; 3],
    pub shallow_color: [f32; 3],
    pub clarity: f32,
    pub wave_amplitude: f32,
    pub foam_intensity: f32,
    pub reflection_strength: f32,
    pub density_kg_m3: f32,
}

impl Default for WaterSettings {
    fn default() -> Self {
        Self {
            infinite_ocean: true,
            extent_m: 256.0,
            deep_color: [0.007, 0.018, 0.019],
            shallow_color: [0.04, 0.14, 0.16],
            clarity: 1.0,
            wave_amplitude: 1.0,
            foam_intensity: 1.0,
            reflection_strength: 1.0,
            density_kg_m3: 1025.0,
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
    pub water_lab_mode: bool,
    pub water_sim_enabled: bool,
    pub water_debug_mode: u32,
    pub water_settings: WaterSettings,
    pub water_lab_spawned: bool,
    pub active_preset: Option<crate::scene::presets::ScenePreset>,
    pub preset_spawned: bool,
    pub swe_origin_xz: [f32; 2],
    pub total_water_impulses: usize,
    pub pending_water_impulses: Vec<crate::scene::buoyancy::WaterImpulse>,
    pub splash_pool: crate::scene::buoyancy::SplashPool,
    pub waterfall_emitter: Option<WaterfallEmitter>,
    pub workbench: WaterWorkbenchState,
    pub floating_bodies: Vec<(
        crate::scene::runtime::EntityHandle,
        String,
        crate::scene::buoyancy::FloatingBody,
    )>,
    pub fft_water_grid: crate::scene::buoyancy::FftDisplacementGrid,
    pub cloth_sim: Option<crate::scene::cloth::ClothSim>,
    pub cloth_projectile_handles: Vec<crate::scene::runtime::EntityHandle>,
    pub fog_sim: Option<crate::scene::fog::FogSim>,
    pub camera_rig: crate::scene::camera_script::CameraRig,
    pub show_camera_gizmos: bool,
    pub base_terrain_heights: Option<TerrainHeightField>,
    pub in_play_mode: bool,
    pub tree_lab_mode: bool,
    pub lab: LabInspectorState,
    pub dof_enabled: bool,
    pub show_hud: bool,
    pub show_menu: bool,
    pub show_tuning_menu: bool,
    pub tuning: TuningParams,
    pub tuning_status: String,
    pub show_crosshair: bool,
    pub wireframe_mode: bool,
    pub wind_storm_mode: bool,
    pub debug_view: DebugViewMode,
    pub raw_materials: bool,
    pub fix_triplanar: bool,
    pub fix_sky_sh: bool,
    pub cloud_preset: CloudCoverPreset,
    pub season: Season,
    pub weather: WeatherPreset,
    pub rain_intensity: f32,
    pub snow_intensity: f32,
    pub ground_wetness: f32,
    pub runtime: crate::scene::runtime::RuntimeScene,
    /// Document parts that the runtime cannot rebuild from its own tables (sub-scene prefab
    /// instances, connections, exposed ports) captured when a scene file was opened, so that
    /// saving an edited scene keeps its prefab structure instead of flattening it.
    pub prefab_doc: Option<Box<crate::scene::asset::SceneAsset>>,
    /// `res://` path of the file `prefab_doc` came from; sub-scene `path` entries resolve
    /// relative to the project root, not to this file, but it anchors reloads/diagnostics.
    pub prefab_source: Option<String>,
    pub point_lights_enabled: bool,
    pub hovered_light: Option<crate::scene::runtime::EntityHandle>,
    pub held_light: Option<crate::scene::runtime::EntityHandle>,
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
            water_lab_mode: false,
            water_sim_enabled: false,
            water_debug_mode: 0,
            water_settings: WaterSettings::default(),
            water_lab_spawned: false,
            active_preset: None,
            preset_spawned: false,
            swe_origin_xz: [0.0, 295.0],
            total_water_impulses: 0,
            pending_water_impulses: Vec::new(),
            splash_pool: crate::scene::buoyancy::SplashPool::new(),
            waterfall_emitter: None,
            workbench: WaterWorkbenchState::default(),
            floating_bodies: Vec::new(),
            fft_water_grid: crate::scene::buoyancy::FftDisplacementGrid::new_flat(
                128, 240.0, 195.0, 1.0,
            ),
            cloth_sim: None,
            cloth_projectile_handles: Vec::new(),
            fog_sim: None,
            camera_rig: {
                let mut rig = crate::scene::camera_script::CameraRig::default();
                rig.ensure_default_camera(
                    glam::Vec3::new(0.0, 290.0, 420.0),
                    0.0,
                    -12.0_f32.to_radians(),
                    60.0,
                );
                rig
            },
            in_play_mode: false,
            show_camera_gizmos: true,
            base_terrain_heights: None,
            tree_lab_mode: false,
            lab: LabInspectorState::default(),
            dof_enabled: false,
            show_hud: true,
            show_menu: false,
            show_tuning_menu: false,
            tuning: TuningParams::default(),
            tuning_status: String::new(),
            show_crosshair: true,
            wireframe_mode: false,
            wind_storm_mode: false,
            debug_view: DebugViewMode::Off,
            raw_materials: false,
            fix_triplanar: true,
            fix_sky_sh: true,
            cloud_preset: CloudCoverPreset::Cloudy,
            season: Season::Summer,
            weather: WeatherPreset::Clear,
            rain_intensity: 0.0,
            snow_intensity: 0.0,
            ground_wetness: 0.0,
            runtime: crate::scene::runtime::RuntimeScene::default(),
            prefab_doc: None,
            prefab_source: None,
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

    pub fn spawn_camera_light(&mut self) -> crate::scene::runtime::EntityHandle {
        let pos = self.camera.position + self.camera.forward() * 3.5;
        let palette = [
            ([1.0, 0.94, 0.82], 24.0, 18.0),
            ([1.0, 0.45, 0.12], 22.0, 16.0),
            ([0.48, 0.86, 1.0], 28.0, 22.0),
        ];
        let count = self.runtime.iter_point_lights().count();
        let (color, radius, intensity) = palette[count % palette.len()];
        let h = self.runtime.create_entity(
            "Point Light",
            None,
            crate::scene::asset::TransformData {
                position: pos.to_array(),
                ..Default::default()
            },
        );
        self.runtime.set_point_light(
            h,
            Some(crate::scene::runtime::PointLightState {
                color,
                intensity,
                radius,
                ground_offset_y: None,
            }),
        );
        self.point_lights_enabled = true;
        h
    }

    pub fn raycast_point_light(
        &self,
        max_dist: f32,
    ) -> Option<(crate::scene::runtime::EntityHandle, f32)> {
        if !self.point_lights_enabled {
            return None;
        }
        let ro = self.camera.position;
        let rd = self.camera.forward().normalize_or_zero();
        let r_sq = ORB_HIT_RADIUS_M * ORB_HIT_RADIUS_M;
        let mut best: Option<(crate::scene::runtime::EntityHandle, f32)> = None;
        for (h, pos, _) in self.runtime.iter_point_lights() {
            let oc = pos - ro;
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
                best = Some((h, hit_dist));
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
        if self.held_light.is_some_and(|h| !self.runtime.is_alive(h)) {
            self.held_light = None;
        }
        if grab_held {
            if self.held_light.is_none()
                && let Some((h, hit_dist)) = self.raycast_point_light(INTERACT_RANGE_M)
            {
                self.held_light = Some(h);
                self.held_light_dist = hit_dist.clamp(HOLD_DIST_MIN_M, HOLD_DIST_MAX_M);
            }
            if let Some(h) = self.held_light {
                let mut target =
                    self.camera.position + self.camera.forward() * self.held_light_dist;
                target.y = target
                    .y
                    .max(self.terrain_heights.sample_height_m(target.x, target.z) + 0.35);
                let alpha = (1.0 - (-18.0 * dt_sec.max(0.0)).exp()).clamp(0.0, 1.0);
                if let Some(mut tr) = self.runtime.local_transform(h) {
                    let cur = glam::Vec3::from_array(tr.position);
                    tr.position = cur.lerp(target, alpha).to_array();
                    self.runtime.set_local_transform(h, tr);
                }
                self.hovered_light = Some(h);
            } else {
                self.hovered_light = self.raycast_point_light(INTERACT_RANGE_M).map(|(h, _)| h);
            }
        } else {
            self.held_light = None;
            self.hovered_light = self.raycast_point_light(INTERACT_RANGE_M).map(|(h, _)| h);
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

    pub fn attach_floating_bodies_from_runtime(&mut self, swe_origin: [f32; 2]) {
        self.clear_water_lab();
        self.water_lab_mode = true;
        self.water_lab_spawned = true;
        self.water_sim_enabled = true;
        self.swe_origin_xz = swe_origin;
        self.fft_water_grid.water_level_m = self.terrain.water_level_m;
        let defs = [
            ("wood_log", 600.0_f32, 0.85_f32, 0.25_f32, 0.22_f32),
            ("hollow_crate", 320.0_f32, 1.05_f32, 0.15_f32, 0.65_f32),
            ("granite_rock", 2400.0_f32, 0.80_f32, 0.05_f32, 0.45_f32),
        ];
        for (id_str, density, cd, cl, ang_damp) in defs {
            let pid = crate::scene::runtime::PersistentId::new(Vec::new(), id_str);
            if let Some(h) = self.runtime.handle_by_id(&pid)
                && let Some(t) = self.runtime.local_transform(h)
            {
                let pos = glam::Vec3::from_array(t.position);
                let he = glam::Vec3::from_array(t.scale) * 0.5;
                let mut body = crate::scene::buoyancy::FloatingBody::from_box_preset(
                    pos, he, density, cd, cl, ang_damp,
                );
                if id_str == "hollow_crate" {
                    body.righting_stiffness = 1.8;
                    body.slope_gain = body.slope_gain.min(0.50);
                }
                self.floating_bodies.push((h, id_str.to_string(), body));
            }
        }
    }

    pub fn sync_floating_body_from_runtime(&mut self, handle: crate::scene::runtime::EntityHandle) {
        let Some(t) = self.runtime.local_transform(handle) else {
            return;
        };
        if let Some((_h, _name, body)) = self
            .floating_bodies
            .iter_mut()
            .find(|(h, _, _)| *h == handle)
        {
            let pos = glam::Vec3::from_array(t.position);
            let he = glam::Vec3::from_array(t.scale).max(glam::Vec3::splat(0.1)) * 0.5;
            let mut next = crate::scene::buoyancy::FloatingBody::from_box_preset(
                pos,
                he,
                body.density_kg_m3,
                body.drag_coeff,
                body.lift_coeff,
                body.angular_damping,
            );
            next.orientation = glam::Quat::from_euler(
                glam::EulerRot::YXZ,
                t.rotation_deg[1].to_radians(),
                t.rotation_deg[0].to_radians(),
                t.rotation_deg[2].to_radians(),
            );
            *body = next;
        }
    }

    pub fn spawn_brush_at(
        &mut self,
        kind: crate::scene::buoyancy::SpawnBrushKind,
        world_pos: glam::Vec3,
    ) -> Option<crate::scene::runtime::EntityHandle> {
        use crate::scene::buoyancy::{FloatingBody, SpawnBrushKind, WaterImpulse};
        if kind == SpawnBrushKind::WaterSplash {
            let imp = WaterImpulse {
                world_xz: [world_pos.x, world_pos.z],
                radius_m: 1.6,
                delta_h: (-0.28 * self.workbench.swe_impulse_gain).clamp(-0.35, 0.35),
            };
            self.pending_water_impulses.push(imp);
            self.splash_pool.spawn_burst(
                glam::Vec3::new(world_pos.x, self.terrain.water_level_m, world_pos.z),
                3.2,
                12,
                self.total_water_impulses as u32,
            );
            self.total_water_impulses += 1;
            return None;
        }
        let spawn_pos = glam::Vec3::new(world_pos.x, self.terrain.water_level_m + 1.6, world_pos.z);
        let (name, body) = match kind {
            SpawnBrushKind::WoodLog => {
                ("spawned_log", FloatingBody::wood_log(spawn_pos, 4.0, 0.35))
            }
            SpawnBrushKind::HollowCrate => (
                "spawned_crate",
                FloatingBody::hollow_crate(spawn_pos, glam::Vec3::splat(0.6)),
            ),
            SpawnBrushKind::GraniteRock => (
                "spawned_rock",
                FloatingBody::granite_rock(spawn_pos, glam::Vec3::splat(0.45)),
            ),
            SpawnBrushKind::WaterSplash => unreachable!(),
        };
        let t = crate::scene::asset::TransformData {
            position: body.position.to_array(),
            rotation_deg: [0.0; 3],
            scale: (body.half_extents * 2.0).to_array(),
        };
        let h = self.runtime.create_entity(name, None, t);
        self.runtime
            .set_mesh(h, Some(crate::scene::asset::PrimitiveKind::Cube));
        self.floating_bodies.push((h, name.to_string(), body));
        Some(h)
    }

    pub fn reset_water_lab_bodies(&mut self) {
        for (h, _, _) in self.floating_bodies.drain(..) {
            self.runtime.delete_entity(h);
        }
        self.pending_water_impulses.clear();
        self.splash_pool = crate::scene::buoyancy::SplashPool::new();
        self.water_lab_spawned = false;
        self.setup_water_lab();
    }

    pub fn clear_water_lab(&mut self) {
        self.water_lab_mode = false;
        self.water_lab_spawned = false;
        self.water_sim_enabled = false;
        self.floating_bodies.clear();
        self.pending_water_impulses.clear();
        self.splash_pool = crate::scene::buoyancy::SplashPool::new();
        self.waterfall_emitter = None;
    }

    pub fn setup_water_lab(&mut self) {
        self.water_lab_spawned = true;
        let wl = self.terrain.water_level_m;
        self.fft_water_grid.water_level_m = wl;
        let mut center = [0.0_f32, 310.0_f32];
        let mut found = false;
        'search: for z in (240..=360).step_by(6) {
            for x in (-40..=40).step_by(6) {
                let d = wl - self.terrain_heights.sample_height_m(x as f32, z as f32);
                if (4.0..=18.0).contains(&d) {
                    center = [x as f32, z as f32];
                    found = true;
                    break 'search;
                }
            }
        }
        if !found {
            center = [0.0, 295.0];
        }
        self.swe_origin_xz = center;

        let specs = [
            (
                "wood_log",
                crate::scene::buoyancy::FloatingBody::wood_log(
                    glam::Vec3::new(center[0] - 4.0, wl + 2.4, center[1]),
                    4.0,
                    0.35,
                ),
            ),
            (
                "hollow_crate",
                crate::scene::buoyancy::FloatingBody::hollow_crate(
                    glam::Vec3::new(center[0], wl + 1.8, center[1] - 1.5),
                    glam::Vec3::splat(0.6),
                ),
            ),
            (
                "granite_rock",
                crate::scene::buoyancy::FloatingBody::granite_rock(
                    glam::Vec3::new(center[0] + 4.0, wl + 2.0, center[1]),
                    glam::Vec3::splat(0.45),
                ),
            ),
        ];

        self.floating_bodies.clear();
        for (name, body) in specs {
            let t = crate::scene::asset::TransformData {
                position: body.position.to_array(),
                rotation_deg: [0.0; 3],
                scale: (body.half_extents * 2.0).to_array(),
            };
            let h = self.runtime.create_entity(name, None, t);
            self.runtime
                .set_mesh(h, Some(crate::scene::asset::PrimitiveKind::Cube));
            self.floating_bodies.push((h, name.to_string(), body));
        }

        let target = glam::Vec3::new(center[0], wl + 0.5, center[1]);
        let cam_pos = glam::Vec3::new(center[0], wl + 5.5, center[1] + 16.0);
        let dir = (target - cam_pos).normalize();
        self.camera.position = cam_pos;
        self.camera.yaw_rad = dir.x.atan2(-dir.z);
        self.camera.pitch_rad = dir.y.clamp(-1.0, 1.0).asin();
        self.camera.mode = crate::scene::camera::MovementMode::Flying;
        log::info!(
            "water_lab initialized at cove center ({:.1}, {:.1}), water_level={:.1}m, depth={:.1}m",
            center[0],
            center[1],
            wl,
            wl - self.terrain_heights.sample_height_m(center[0], center[1])
        );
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

    /// Applies terrain config, world seed, and all scene entities from a parsed `SceneAsset`.
    pub fn apply_terrain_scene_asset(&mut self, asset: &crate::scene::asset::SceneAsset) {
        // Build the runtime first: if the asset is rejected (duplicate id, parent cycle, ...)
        // the previous scene must stay intact instead of ending up half-applied.
        let rt = match crate::scene::runtime::RuntimeScene::from_asset(asset) {
            Ok(rt) => rt,
            Err(err) => {
                log::error!("scene asset rejected, keeping the previous scene: {err}");
                return;
            }
        };
        if let Some(t) = asset.terrain.as_ref() {
            self.terrain.seed = t.seed;
            self.terrain.clipmap_rings = t.clipmap_rings;
            self.terrain.ring_grid_size = t.ring_grid_size;
            self.terrain.base_cell_size_m = t.base_cell_size_m;
            self.terrain.max_elevation_m = t.max_elevation_m;
            self.terrain.water_level_m = t.water_level_m;
            self.terrain.static_erosion_iterations = t.static_erosion_iterations;
        }
        self.runtime = rt;
        self.hovered_light = None;
        self.held_light = None;
    }

    pub fn set_terrain_heights(&mut self, heights: TerrainHeightField) {
        if heights.raw_samples().len() > 4 {
            self.base_terrain_heights = Some(heights.clone());
        }
        self.terrain_heights = heights;
        let hf = &self.terrain_heights;
        self.runtime
            .resolve_ground_relative_lights(|x, z| hf.sample_height_m(x, z));
        if self.tree_lab_mode
            || !self
                .runtime
                .has_feature(crate::scene::runtime::SceneFeature::Terrain)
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

    pub fn restore_base_terrain_heights(&mut self) {
        if let Some(base) = self.base_terrain_heights.as_ref() {
            self.terrain_heights = base.clone();
        }
    }

    pub fn enter_play_mode(&mut self) -> (SceneState, Option<String>) {
        let snapshot = self.clone();
        self.in_play_mode = true;
        let warning = if let Some((_h, pos, yaw)) = self.runtime.find_player_start() {
            self.camera_rig.script_playing = false;
            self.camera.position = pos;
            self.camera.yaw_rad = yaw;
            self.camera.pitch_rad = 0.0;
            self.camera.mode = crate::scene::camera::MovementMode::Walking;
            if self
                .runtime
                .has_feature(crate::scene::runtime::SceneFeature::Terrain)
            {
                let gy = self.terrain_heights.sample_height_m(pos.x, pos.z);
                self.camera.snap_to_ground(gy);
            }
            None
        } else if let Some(cam) = self.camera_rig.active_node().cloned() {
            self.camera.position = cam.position;
            self.camera.yaw_rad = cam.yaw_rad;
            self.camera.pitch_rad = cam.pitch_rad;
            self.camera.fov_y_rad = cam.fov_y_deg.clamp(25.0, 110.0).to_radians();
            self.camera.mode = crate::scene::camera::MovementMode::Flying;
            None
        } else {
            Some(
                "Warning: No Main Camera or PlayerStart in scene; starting from editor camera."
                    .to_string(),
            )
        };
        (snapshot, warning)
    }

    pub fn exit_play_mode(&mut self, snapshot: SceneState) {
        *self = snapshot;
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

        if let Some(preset) = self.active_preset
            && !self.preset_spawned
        {
            crate::scene::presets::setup_preset(self, preset);
        } else if self.water_lab_mode && !self.water_lab_spawned {
            self.setup_water_lab();
        }
        if self.tree_lab_mode && self.lab.auto_spin {
            self.lab.yaw_rad += 0.45 * dt_f;
        }
        if self.water_sim_enabled && !self.floating_bodies.is_empty() {
            self.floating_bodies
                .retain(|(h, _, _)| self.runtime.is_alive(*h));
            self.fft_water_grid.water_level_m = self.terrain.water_level_m;
            self.pending_water_impulses.clear();
            let hf = &self.terrain_heights;
            let t = self.elapsed_sec as f32;
            let wl = self.terrain.water_level_m;
            for (_handle, _label, body) in &mut self.floating_bodies {
                body.sleep_linear_thresh = self.workbench.sleep_linear_thresh;
                body.sleep_angular_thresh = self.workbench.sleep_angular_thresh;
                let mut imps = crate::scene::buoyancy::step_body(
                    body,
                    &self.fft_water_grid,
                    |x, z| hf.sample_height_m(x, z),
                    t,
                    dt_f,
                    crate::scene::buoyancy::DEFAULT_SUBSTEPS,
                );
                let mut splash_bursts = 0usize;
                for imp in &mut imps {
                    imp.delta_h =
                        (imp.delta_h * self.workbench.swe_impulse_gain).clamp(-0.18, 0.18);
                    if imp.delta_h.abs() >= 0.06 && splash_bursts < 2 {
                        self.splash_pool.spawn_burst(
                            glam::Vec3::new(imp.world_xz[0], wl, imp.world_xz[1]),
                            (imp.delta_h.abs() * 25.0).clamp(1.2, 5.5),
                            3,
                            self.total_water_impulses as u32,
                        );
                        splash_bursts += 1;
                    }
                }
                self.total_water_impulses += imps.len();
                self.pending_water_impulses.extend(imps);
            }
            if let Some(em) = self.waterfall_emitter.as_mut() {
                em.tick_counter = em.tick_counter.wrapping_add(1);
                let gain = self.workbench.swe_impulse_gain;
                if em.tick_counter.is_multiple_of(3) {
                    let dh = (-0.11 * (0.85 + 0.15 * (t * 7.0).sin()) * gain).clamp(-0.18, 0.18);
                    for sign in [-1.0_f32, 1.0_f32] {
                        self.pending_water_impulses
                            .push(crate::scene::buoyancy::WaterImpulse {
                                world_xz: [
                                    em.plunge_xz[0] + sign * em.width_m * 0.28,
                                    em.plunge_xz[1],
                                ],
                                radius_m: 1.35,
                                delta_h: dh,
                            });
                    }
                    self.total_water_impulses += 2;
                }
                if em.tick_counter.is_multiple_of(4) {
                    for sign in [-1.0_f32, 1.0_f32] {
                        self.splash_pool.spawn_burst(
                            glam::Vec3::new(
                                em.plunge_xz[0] + sign * em.width_m * 0.22,
                                wl + 0.05,
                                em.plunge_xz[1],
                            ),
                            2.8,
                            2,
                            em.tick_counter
                                .wrapping_add(if sign < 0.0 { 17 } else { 53 }),
                        );
                    }
                }
                for (_h, _label, body) in &mut self.floating_bodies {
                    if body.sleeping {
                        continue;
                    }
                    let dx = body.position.x - em.plunge_xz[0];
                    let dz = body.position.z - em.plunge_xz[1];
                    let dist = (dx * dx + dz * dz).sqrt();
                    if dist < em.plunge_radius_m && body.position.y <= wl + 1.2 {
                        let dir = if dist > 0.25 {
                            glam::Vec3::new(dx / dist, 0.0, dz / dist)
                        } else {
                            glam::Vec3::Z
                        };
                        let atten = 1.0 / (1.0 + dist * 0.45);
                        let weight =
                            if body.density_kg_m3 >= crate::scene::buoyancy::WATER_DENSITY_KG_M3 {
                                0.25
                            } else {
                                1.0
                            };
                        body.linear_velocity += dir * (em.flow_speed * atten * weight * dt_f);
                    }
                }
            }
            if self.floating_bodies.len() >= 2 {
                let n_bodies = self.floating_bodies.len();
                for i in 0..n_bodies {
                    let (head, tail) = self.floating_bodies.split_at_mut(i + 1);
                    let a = &mut head[i].2;
                    for other in tail.iter_mut() {
                        crate::scene::buoyancy::resolve_body_pair(a, &mut other.2);
                    }
                }
            }
            if self.pending_water_impulses.len() > 16 {
                self.pending_water_impulses.sort_by(|a, b| {
                    b.delta_h
                        .abs()
                        .partial_cmp(&a.delta_h.abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                self.pending_water_impulses.truncate(16);
            }
            self.splash_pool.step(dt_f, wl);
            for (handle, _label, body) in &self.floating_bodies {
                let (yaw, pitch, roll) = body.orientation.to_euler(glam::EulerRot::YXZ);
                self.runtime.set_local_transform_deferred(
                    *handle,
                    crate::scene::asset::TransformData {
                        position: body.position.to_array(),
                        rotation_deg: [pitch.to_degrees(), yaw.to_degrees(), roll.to_degrees()],
                        scale: (body.half_extents * 2.0).to_array(),
                    },
                );
            }
            if !self.floating_bodies.is_empty() {
                let _ = self.runtime.compute_world_transforms();
            }
        }
        if let Some(cloth) = self.cloth_sim.as_mut() {
            let substeps = cloth.recommended_substeps();
            cloth.step(self.elapsed_sec as f32, dt_f, substeps);
            let want = cloth.projectiles.len();
            while self.cloth_projectile_handles.len() > want {
                if let Some(h) = self.cloth_projectile_handles.pop() {
                    self.runtime.delete_entity(h);
                }
            }
            while self.cloth_projectile_handles.len() < want {
                let h = self.runtime.create_entity(
                    "cloth_ball",
                    None,
                    crate::scene::asset::TransformData::default(),
                );
                self.runtime
                    .set_mesh(h, Some(crate::scene::asset::PrimitiveKind::Sphere));
                self.cloth_projectile_handles.push(h);
            }
            for (h, proj) in self
                .cloth_projectile_handles
                .iter()
                .zip(cloth.projectiles.iter())
            {
                let d = proj.radius * 2.0;
                self.runtime.set_local_transform_deferred(
                    *h,
                    crate::scene::asset::TransformData {
                        position: proj.pos.to_array(),
                        rotation_deg: [0.0; 3],
                        scale: [d, d, d],
                    },
                );
            }
            if !self.cloth_projectile_handles.is_empty() {
                let _ = self.runtime.compute_world_transforms();
            }
        }
        if let Some(fog) = self.fog_sim.as_mut() {
            let ext_wind = self
                .cloth_sim
                .as_ref()
                .map(|c| c.wind_base)
                .unwrap_or(fog.wind_vel * self.tuning.cloud_speed_scale.max(0.2));
            fog.step(self.elapsed_sec as f32, dt_f, ext_wind);
        }
        // General gravity + buoyancy + ground contact step for Dynamic RigidBody3D entities not owned by floating_bodies.
        {
            let has_terrain = self
                .runtime
                .has_feature(crate::scene::runtime::SceneFeature::Terrain);
            let has_water = self
                .runtime
                .has_feature(crate::scene::runtime::SceneFeature::Water);
            if has_water {
                self.fft_water_grid.water_level_m = self.terrain.water_level_m;
                if self.floating_bodies.is_empty() {
                    self.pending_water_impulses.clear();
                }
            }
            let rho_water = self.water_settings.density_kg_m3.clamp(500.0, 2000.0);
            let t_now = self.elapsed_sec as f32;
            let mut moved = false;
            let count = self.runtime.ids.len();
            for i in 0..count {
                if !self.runtime.alive[i] {
                    continue;
                }
                let Some(rb) = self.runtime.rigid_bodies.get(i).copied().flatten() else {
                    continue;
                };
                if rb.body_type != crate::scene::asset::BodyType::Dynamic {
                    continue;
                }
                let h = crate::scene::runtime::EntityHandle {
                    index: i as u32,
                    generation: self.runtime.generations[i],
                };
                if self.floating_bodies.iter().any(|(fh, _, _)| *fh == h) {
                    continue;
                }
                let mut pos = glam::Vec3::from(self.runtime.local_transforms[i].position);
                let mut vel = self
                    .runtime
                    .body_velocities
                    .get(i)
                    .copied()
                    .unwrap_or(glam::Vec3::ZERO);
                if !pos.is_finite() || !vel.is_finite() {
                    vel = glam::Vec3::ZERO;
                    continue;
                }
                let g = if rb.gravity_scale.is_finite() {
                    rb.gravity_scale.clamp(-3.0, 4.0)
                } else {
                    1.0
                };
                let drag = if rb.linear_drag.is_finite() {
                    rb.linear_drag.clamp(0.0, 5.0)
                } else {
                    0.15
                };
                vel.y -= 9.81 * g * dt_f;
                vel *= (1.0 - drag * dt_f).max(0.0);

                let scale = self.runtime.local_transforms[i].scale;
                let half_y = (scale[1].abs() * 0.5).max(0.05);
                let ground_y = if has_terrain {
                    self.terrain_heights.sample_height_m(pos.x, pos.z)
                } else {
                    0.0
                };

                if has_water && rb.use_buoyancy {
                    use crate::scene::buoyancy::WaterSurface;
                    let ws = self.fft_water_grid.sample(pos.x, pos.z, t_now, ground_y);
                    let water_y = if ws.height_m.is_finite() {
                        ws.height_m
                    } else {
                        self.terrain.water_level_m
                    };
                    if !has_terrain || water_y > ground_y + 0.05 {
                        let sub = ((water_y - (pos.y - half_y)) / (2.0 * half_y)).clamp(0.0, 1.0);
                        if sub > 0.0 {
                            let rho_body = if rb.density_kg_m3.is_finite() {
                                rb.density_kg_m3.clamp(50.0, 10000.0)
                            } else {
                                600.0
                            };
                            let buoy_acc = 9.81 * g.max(0.0) * (rho_water / rho_body) * sub;
                            vel.y += buoy_acc * dt_f;
                            vel.y *= (1.0 - (2.8 * sub) * dt_f).clamp(0.0, 1.0);
                            vel.x *= (1.0 - (1.8 * sub) * dt_f).clamp(0.0, 1.0);
                            vel.z *= (1.0 - (1.8 * sub) * dt_f).clamp(0.0, 1.0);

                            // Live surface ripple impulse & splash burst for any dynamic RigidBody3D
                            let entry_speed = (-vel.y).max(0.0);
                            let horiz_speed = glam::Vec2::new(vel.x, vel.z).length();
                            if entry_speed > 0.35 || horiz_speed > 0.45 {
                                self.water_sim_enabled = true;
                                if !self.water_lab_mode
                                    && ((pos.x - self.swe_origin_xz[0]).abs() > 48.0
                                        || (pos.z - self.swe_origin_xz[1]).abs() > 48.0)
                                {
                                    self.swe_origin_xz = [pos.x, pos.z];
                                }
                                let imp_r =
                                    (scale[0].abs().max(scale[2].abs()) * 0.75).clamp(0.45, 3.5);
                                let dh = (-(entry_speed * 0.055 + horiz_speed * 0.025)
                                    * self.workbench.swe_impulse_gain)
                                    .clamp(-0.18, -0.015);
                                self.pending_water_impulses.push(
                                    crate::scene::buoyancy::WaterImpulse {
                                        world_xz: [pos.x, pos.z],
                                        radius_m: imp_r,
                                        delta_h: dh,
                                    },
                                );
                                self.total_water_impulses =
                                    self.total_water_impulses.saturating_add(1);
                            }
                            if entry_speed > 1.2 || horiz_speed > 2.0 {
                                self.splash_pool.spawn_burst(
                                    glam::Vec3::new(pos.x, water_y + 0.05, pos.z),
                                    (entry_speed + horiz_speed * 0.5).clamp(1.5, 8.0),
                                    8,
                                    self.total_water_impulses as u32,
                                );
                            }

                            // Gentle wave-slope rocking from surface normal
                            if ws.normal.is_finite() {
                                let target_pitch = (ws.normal.z)
                                    .atan2(ws.normal.y.max(0.1))
                                    .to_degrees()
                                    .clamp(-28.0, 28.0);
                                let target_roll = (-ws.normal.x)
                                    .atan2(ws.normal.y.max(0.1))
                                    .to_degrees()
                                    .clamp(-28.0, 28.0);
                                let k = (3.5 * sub * dt_f).clamp(0.0, 1.0);
                                let rot = &mut self.runtime.local_transforms[i].rotation_deg;
                                rot[0] += (target_pitch - rot[0]) * k;
                                rot[2] += (target_roll - rot[2]) * k;
                            }
                        }
                    }
                }

                vel = vel.clamp_length_max(60.0);
                pos += vel * dt_f;

                if pos.y - half_y < ground_y {
                    pos.y = ground_y + half_y;
                    if vel.y < 0.0 {
                        vel.y = 0.0;
                    }
                    vel.x *= (1.0 - 4.0 * dt_f).max(0.0);
                    vel.z *= (1.0 - 4.0 * dt_f).max(0.0);
                }
                if pos.is_finite() && vel.is_finite() {
                    self.runtime.local_transforms[i].position = pos.to_array();
                    if let Some(v) = self.runtime.body_velocities.get_mut(i) {
                        *v = vel;
                    }
                    moved = true;
                }
            }
            if moved {
                let _ = self.runtime.compute_world_transforms();
            }
            if has_water
                && self.floating_bodies.is_empty()
                && self.splash_pool.active_splash_count() > 0
            {
                self.splash_pool.step(dt_f, self.terrain.water_level_m);
            }
        }
        if self.in_play_mode && self.camera_rig.is_script_controlling() {
            let mut entities: Vec<(String, glam::Vec3)> = self
                .floating_bodies
                .iter()
                .map(|(_, name, b)| (name.clone(), b.position))
                .collect();
            for (h, _kind, wm) in self.runtime.iter_meshes() {
                if let Some(name) = self.runtime.names.get(h.index as usize) {
                    entities.push((name.clone(), wm.w_axis.truncate()));
                }
            }
            let ctx = crate::scene::camera_script::CameraScriptCtx {
                entities: &entities,
            };
            if let Some((pos, yaw, pitch, fov_rad)) = self.camera_rig.step(&ctx, dt_f)
                && pos.is_finite()
                && yaw.is_finite()
                && pitch.is_finite()
                && fov_rad.is_finite()
            {
                self.camera.position = pos;
                self.camera.yaw_rad = yaw;
                self.camera.pitch_rad = pitch;
                self.camera.fov_y_rad = fov_rad;
            }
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
        let h = s.runtime.create_entity(
            "Light",
            None,
            crate::scene::asset::TransformData {
                position: (s.camera.position + fwd * 3.5).to_array(),
                ..Default::default()
            },
        );
        s.runtime.set_point_light(
            h,
            Some(crate::scene::runtime::PointLightState {
                color: [1.0, 1.0, 1.0],
                intensity: 15.0,
                radius: 20.0,
                ground_offset_y: None,
            }),
        );

        let hit = s.raycast_point_light(INTERACT_RANGE_M);
        assert!(hit.is_some());
        assert_eq!(hit.unwrap().0, h);

        s.runtime.set_local_transform(
            h,
            crate::scene::asset::TransformData {
                position: (s.camera.position + fwd * 7.0).to_array(),
                ..Default::default()
            },
        );
        assert!(s.raycast_point_light(INTERACT_RANGE_M).is_none());

        s.runtime.set_local_transform(
            h,
            crate::scene::asset::TransformData {
                position: (s.camera.position + fwd * 3.5).to_array(),
                ..Default::default()
            },
        );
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
        let h = s.runtime.create_entity(
            "Orb",
            None,
            crate::scene::asset::TransformData {
                position: start_pos.to_array(),
                ..Default::default()
            },
        );
        s.runtime.set_point_light(
            h,
            Some(crate::scene::runtime::PointLightState {
                color: [1.0, 1.0, 1.0],
                intensity: 15.0,
                radius: 20.0,
                ground_offset_y: None,
            }),
        );

        s.update_interaction(true, 0.1);
        assert_eq!(s.held_light, Some(h));

        s.camera.yaw_rad = 0.6;
        s.update_interaction(true, 0.5);
        let carried_pos = s.runtime.world_position(h).unwrap();
        assert!((carried_pos - start_pos).length() > 0.5);

        s.update_interaction(false, 0.1);
        assert_eq!(s.held_light, None);

        s.camera.position += glam::Vec3::new(4.0, 0.0, -3.0);
        s.camera.yaw_rad = -0.8;
        s.update_interaction(false, 0.5);
        assert!((s.runtime.world_position(h).unwrap() - carried_pos).length() < 1e-5);
    }

    #[test]
    fn play_and_stop_do_not_mutate_edited_scene() {
        let mut s = SceneState::new(42);
        let orig_pos = glam::Vec3::new(12.0, 34.0, 56.0);
        s.camera.position = orig_pos;
        let (ps, _) = s.runtime.ensure_single_player_start(
            "PlayerStart",
            crate::scene::asset::TransformData {
                position: [1.0, 2.0, 3.0],
                rotation_deg: [0.0, 45.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
        );
        let (snapshot, warn) = s.enter_play_mode();
        assert!(warn.is_none());
        assert!((s.camera.position - glam::Vec3::new(1.0, 2.0, 3.0)).length() < 1e-3);

        // Mutate during Play mode.
        s.camera.position = glam::Vec3::new(99.0, 99.0, 99.0);
        s.runtime.delete_entity(ps);
        assert!(s.runtime.find_player_start().is_none());

        s.exit_play_mode(snapshot);
        assert!((s.camera.position - orig_pos).length() < 1e-4);
        assert!(s.runtime.find_player_start().is_some());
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

    #[test]
    fn deleted_floating_body_is_pruned_and_player_start_disables_camera_script() {
        let mut scene = SceneState::new(7);
        crate::scene::presets::setup_preset(
            &mut scene,
            crate::scene::presets::ScenePreset::WaterLab,
        );
        assert_eq!(scene.floating_bodies.len(), 3);
        let victim = scene.floating_bodies[0].0;
        assert!(scene.runtime.delete_entity(victim));
        scene.step_fixed(1.0 / 60.0);
        assert_eq!(scene.floating_bodies.len(), 2);

        // PlayerStart takes single authority over CameraScript on enter_play_mode.
        let mut s2 = SceneState::new(7);
        let ps =
            s2.runtime
                .create_entity("Spawn", None, crate::scene::asset::TransformData::default());
        s2.runtime
            .set_feature(ps, Some(crate::scene::runtime::SceneFeature::PlayerStart));
        s2.camera_rig.script_playing = true;
        let (snap, _warn) = s2.enter_play_mode();
        assert!(!s2.camera_rig.script_playing);
        assert_eq!(s2.camera.mode, crate::scene::camera::MovementMode::Walking);
        s2.exit_play_mode(snap);
        assert!(s2.camera_rig.script_playing);
    }

    #[test]
    fn dynamic_rigidbody3d_falls_with_gravity_and_lands_without_nan() {
        let mut scene = SceneState::new(7);
        let h = scene.runtime.create_entity(
            "FallingBox",
            None,
            crate::scene::asset::TransformData {
                position: [0.0, 5.0, 0.0],
                rotation_deg: [0.0; 3],
                scale: [1.0; 3],
            },
        );
        scene
            .runtime
            .set_mesh(h, Some(crate::scene::asset::PrimitiveKind::Cube));
        scene.runtime.set_rigid_body(
            h,
            Some(crate::scene::asset::RigidBody3DData {
                body_type: crate::scene::asset::BodyType::Dynamic,
                ..Default::default()
            }),
        );
        for _ in 0..120 {
            scene.step_fixed(1.0 / 60.0);
        }
        let pos = scene.runtime.local_transforms[h.index as usize].position;
        let vel = scene.runtime.body_velocities[h.index as usize];
        assert!(pos.iter().all(|v| v.is_finite()) && vel.is_finite());
        assert!(
            pos[1] < 1.0,
            "expected box to land near ground, got y={}",
            pos[1]
        );
        assert!(vel.y.abs() < 0.1);
    }

    #[test]
    fn rigidbody3d_buoyancy_floats_light_and_sinks_heavy() {
        let mut scene = SceneState::new(1);
        let water_h = scene.runtime.create_entity(
            "FFT Water",
            None,
            crate::scene::asset::TransformData::default(),
        );
        scene
            .runtime
            .set_feature(water_h, Some(crate::scene::runtime::SceneFeature::Water));
        scene.terrain.water_level_m = 195.0;
        scene.fft_water_grid.water_level_m = 195.0;

        let light = scene.runtime.create_entity(
            "Light Cube",
            None,
            crate::scene::asset::TransformData {
                position: [0.0, 198.0, 0.0],
                rotation_deg: [0.0; 3],
                scale: [1.0; 3],
            },
        );
        scene.runtime.set_rigid_body(
            light,
            Some(crate::scene::asset::RigidBody3DData {
                body_type: crate::scene::asset::BodyType::Dynamic,
                gravity_scale: 1.0,
                density_kg_m3: 500.0,
                linear_drag: 0.15,
                use_buoyancy: true,
            }),
        );

        let heavy = scene.runtime.create_entity(
            "Heavy Cube",
            None,
            crate::scene::asset::TransformData {
                position: [3.0, 198.0, 0.0],
                rotation_deg: [0.0; 3],
                scale: [1.0; 3],
            },
        );
        scene.runtime.set_rigid_body(
            heavy,
            Some(crate::scene::asset::RigidBody3DData {
                body_type: crate::scene::asset::BodyType::Dynamic,
                gravity_scale: 1.0,
                density_kg_m3: 2400.0,
                linear_drag: 0.15,
                use_buoyancy: true,
            }),
        );

        for _ in 0..240 {
            scene.step_fixed(1.0 / 60.0);
        }

        let ly = scene.runtime.local_transforms[light.index as usize].position[1];
        let hy = scene.runtime.local_transforms[heavy.index as usize].position[1];
        assert!(ly.is_finite() && hy.is_finite());
        assert!(
            ly > 193.5 && ly < 196.5,
            "expected light cube to float near 195.0, got y={ly}"
        );
        assert!(
            hy < 190.0,
            "expected heavy cube to sink below water, got y={hy}"
        );
        assert!(
            scene.total_water_impulses > 0,
            "expected water impact to emit ripple impulses"
        );
    }
}
