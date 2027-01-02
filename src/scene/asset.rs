//! Authoring/recipe format for scenes (`serde` + `RON`), completely GPU-independent.

use serde::{Deserialize, Serialize};

use crate::core::reflect::Reflect;
use crate::scene::world::{CloudCoverPreset, Season, WeatherPreset};

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum EmptyBackground {
    #[default]
    Dark,
    White,
}

impl EmptyBackground {
    pub fn clear_rgb_f32(self) -> [f32; 3] {
        match self {
            // #1A1A1A in linear sRGB (approx)
            Self::Dark => [0.0103, 0.0103, 0.0103],
            // #F2F2F2 in linear sRGB (approx)
            Self::White => [0.896, 0.896, 0.896],
        }
    }

    pub fn is_white(self) -> bool {
        matches!(self, Self::White)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum EnvironmentMode {
    #[default]
    Procedural,
    Empty {
        background: EmptyBackground,
    },
}

/// Global environment settings kept separate from entity tables
/// (foliage scatter instances are never individual scene entities).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvironmentSection {
    #[serde(default)]
    pub mode: EnvironmentMode,
    pub time_hours: f64,
    pub exposure_ev: f32,
    pub fog_density: f32,
    pub wind_speed: f32,
    #[serde(default)]
    pub cloud_coverage_offset: f32,
    #[serde(default)]
    pub fog_height_bias: f32,
    #[serde(default)]
    pub cloud_preset: CloudCoverPreset,
    #[serde(default)]
    pub season: Season,
    #[serde(default)]
    pub weather: WeatherPreset,
    #[serde(default)]
    pub dof_enabled: bool,
    #[serde(default = "default_true")]
    pub show_terrain: bool,
    #[serde(default = "default_true")]
    pub show_foliage: bool,
    #[serde(default = "default_true")]
    pub point_lights_enabled: bool,
    /// Fog blur multiplier (`TuningParams::fog_blur_scale`).
    #[serde(default = "default_one")]
    pub fog_blur_scale: f32,
    /// Water ripple strength multiplier (`TuningParams::water_ripple_scale`).
    #[serde(default = "default_one")]
    pub water_ripple_scale: f32,
    /// Water reflection strength multiplier (`TuningParams::water_refl_scale`).
    #[serde(default = "default_one")]
    pub water_refl_scale: f32,
    /// SWE shallow-water simulation toggle (lab scenes).
    #[serde(default)]
    pub water_sim_enabled: bool,
    /// Editor camera-path gizmo visibility.
    #[serde(default = "default_true")]
    pub show_camera_gizmos: bool,
}

/// Procedural terrain configuration and world seed stored in `*.scene.ron`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TerrainSection {
    pub seed: u64,
    pub clipmap_rings: u32,
    pub ring_grid_size: u32,
    pub base_cell_size_m: f32,
    pub max_elevation_m: f32,
    pub water_level_m: f32,
    pub static_erosion_iterations: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransformData {
    pub position: [f32; 3],
    #[serde(default)]
    pub rotation_deg: [f32; 3],
    #[serde(default = "default_scale")]
    pub scale: [f32; 3],
}

fn default_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

impl Default for TransformData {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PrimitiveKind {
    #[default]
    Cube,
    Sphere,
    Plane,
}

impl PrimitiveKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cube => "Cube",
            Self::Sphere => "Sphere",
            Self::Plane => "Plane",
        }
    }
}

fn default_light_radius() -> f32 {
    24.0
}

fn default_one() -> f32 {
    1.0
}

fn default_density() -> f32 {
    600.0
}

fn default_drag() -> f32 {
    0.15
}

/// Surface parameters edited by the Inspector's Mesh3D card; `Reflect` feeds the same fields
/// through `verugeng::reflect` (name + kind + get/set) so UI rows can be generated later.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Reflect)]
pub struct MaterialData {
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
}

impl Default for MaterialData {
    fn default() -> Self {
        Self {
            albedo: [0.58, 0.60, 0.63],
            roughness: 0.55,
            metallic: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Mesh3DData {
    pub shape: PrimitiveKind,
    #[serde(default)]
    pub material: MaterialData,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum ColliderShape {
    #[default]
    Auto,
    Box {
        half_extents: [f32; 3],
    },
    Sphere {
        radius: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Collider3DData {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub shape: ColliderShape,
    #[serde(default)]
    pub is_trigger: bool,
}

impl Default for Collider3DData {
    fn default() -> Self {
        Self {
            enabled: true,
            shape: ColliderShape::Auto,
            is_trigger: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BodyType {
    #[default]
    Static,
    Dynamic,
    Kinematic,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RigidBody3DData {
    #[serde(default)]
    pub body_type: BodyType,
    #[serde(default = "default_one")]
    pub gravity_scale: f32,
    #[serde(default = "default_density")]
    pub density_kg_m3: f32,
    #[serde(default = "default_drag")]
    pub linear_drag: f32,
    #[serde(default)]
    pub use_buoyancy: bool,
}

impl Default for RigidBody3DData {
    fn default() -> Self {
        Self {
            body_type: BodyType::Static,
            gravity_scale: 1.0,
            density_kg_m3: 600.0,
            linear_drag: 0.15,
            use_buoyancy: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ComponentData {
    Transform(TransformData),
    Mesh(PrimitiveKind),
    Mesh3D(Mesh3DData),
    Collider3D(Collider3DData),
    RigidBody3D(RigidBody3DData),
    SunAndSky,
    Clouds,
    VolumetricFog,
    Water,
    Terrain,
    Foliage,
    Camera,
    PlayerStart,
    Button {
        pressed: bool,
    },
    Door {
        open: bool,
    },
    PointLight {
        color: [f32; 3],
        intensity: f32,
        #[serde(default = "default_light_radius")]
        radius: f32,
        #[serde(default)]
        ground_relative_y: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityDef {
    /// Persistent local ID unique within this scene file.
    pub id: String,
    /// Display name (never used for identity or connections).
    pub name: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub components: Vec<ComponentData>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExposedField {
    pub entity_id: String,
    pub field: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExposedPort {
    pub entity_id: String,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum OverrideValue {
    Bool(bool),
    Float(f32),
    Vec3([f32; 3]),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldOverride {
    pub target_id: String,
    pub field: String,
    pub value: OverrideValue,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubSceneInstance {
    pub instance_id: String,
    pub path: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub transform: TransformData,
    #[serde(default)]
    pub overrides: Vec<FieldOverride>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConnectionDef {
    /// Persistent source entity ID (or `"instance_id/local_id"`).
    pub source_id: String,
    pub signal: String,
    /// Persistent target entity ID (or `"instance_id/local_id"`).
    pub target_id: String,
    pub slot: String,
}

fn default_version() -> u32 {
    1
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneAsset {
    #[serde(default = "default_version")]
    pub version: u32,
    pub name: String,
    #[serde(default)]
    pub environment: Option<EnvironmentSection>,
    #[serde(default)]
    pub terrain: Option<TerrainSection>,
    #[serde(default)]
    pub camera: Option<TransformData>,
    #[serde(default)]
    pub exposed: Vec<ExposedField>,
    #[serde(default)]
    pub exposed_signals: Vec<ExposedPort>,
    #[serde(default)]
    pub exposed_slots: Vec<ExposedPort>,
    #[serde(default)]
    pub entities: Vec<EntityDef>,
    #[serde(default)]
    pub sub_scenes: Vec<SubSceneInstance>,
    #[serde(default)]
    pub connections: Vec<ConnectionDef>,
}

impl SceneAsset {
    pub fn from_ron_str(src: &str) -> Result<Self, ron::error::SpannedError> {
        ron::from_str(src)
    }

    pub fn to_ron_string(&self) -> Result<String, ron::Error> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_data_reflect_round_trips_inspector_fields() {
        use crate::core::reflect::{FieldDesc, FieldKind, FieldValue, ReflectError};
        // `fields()` is what a generated Inspector would walk: name + kind in declaration
        // order, matching the Mesh3D card's hand-written rows.
        assert_eq!(
            MaterialData::fields(),
            &[
                FieldDesc::new("albedo", FieldKind::Vec3),
                FieldDesc::new("roughness", FieldKind::F32),
                FieldDesc::new("metallic", FieldKind::F32),
            ]
        );
        let mut mat = MaterialData::default();
        assert_eq!(
            mat.get_field("albedo"),
            Some(FieldValue::Vec3([0.58, 0.60, 0.63]))
        );
        assert_eq!(mat.get_field("roughness"), Some(FieldValue::F32(0.55)));
        assert_eq!(mat.get_field("metallic"), Some(FieldValue::F32(0.0)));

        mat.set_field("albedo", FieldValue::Vec3([0.9, 0.1, 0.2]))
            .unwrap();
        mat.set_field("roughness", FieldValue::F32(0.2)).unwrap();
        mat.set_field("metallic", FieldValue::F32(1.0)).unwrap();
        assert_eq!(
            mat,
            MaterialData {
                albedo: [0.9, 0.1, 0.2],
                roughness: 0.2,
                metallic: 1.0,
            }
        );

        // Type checking: wrong kind is rejected and leaves the value untouched.
        let err = mat
            .set_field("roughness", FieldValue::Bool(true))
            .unwrap_err();
        assert_eq!(
            err,
            ReflectError::TypeMismatch {
                field: "roughness",
                expected: FieldKind::F32,
                found: FieldKind::Bool,
            }
        );
        assert_eq!(mat.roughness, 0.2);
        assert!(mat.set_field("sheen", FieldValue::F32(0.0)).is_err());
    }

    #[test]
    fn scene_asset_round_trips_procedural_and_empty_modes() {
        let terrain_src = include_str!("../../assets/scenes/terrain.scene.ron");
        let terrain = SceneAsset::from_ron_str(terrain_src).expect("parse terrain.scene.ron");
        assert_eq!(terrain.version, 1);
        assert_eq!(
            terrain.environment.as_ref().map(|e| e.mode),
            Some(EnvironmentMode::Procedural)
        );
        let tcfg = terrain.terrain.as_ref().expect("terrain section present");
        assert_eq!(tcfg.seed, 2026_1229);
        assert_eq!(tcfg.clipmap_rings, 6);
        assert_eq!(tcfg.ring_grid_size, 128);
        assert!((tcfg.base_cell_size_m - 1.0).abs() < 1e-6);
        assert!((tcfg.max_elevation_m - 1200.0).abs() < 1e-4);
        assert!((tcfg.water_level_m - 195.0).abs() < 1e-4);
        assert_eq!(tcfg.static_erosion_iterations, 64);
        let light_count = terrain
            .entities
            .iter()
            .filter(|e| {
                e.components
                    .iter()
                    .any(|c| matches!(c, ComponentData::PointLight { .. }))
            })
            .count();
        assert_eq!(light_count, 3);
        let written = terrain.to_ron_string().expect("serialize terrain");
        let reloaded = SceneAsset::from_ron_str(&written).expect("reparse terrain");
        assert_eq!(terrain, reloaded);

        let empty = SceneAsset {
            version: 1,
            name: "untitled".into(),
            environment: Some(EnvironmentSection {
                mode: EnvironmentMode::Empty {
                    background: EmptyBackground::White,
                },
                time_hours: 12.0,
                exposure_ev: 0.0,
                fog_density: 0.0,
                wind_speed: 0.0,
                cloud_coverage_offset: 0.0,
                fog_height_bias: 0.0,
                cloud_preset: Default::default(),
                season: Default::default(),
                weather: Default::default(),
                dof_enabled: false,
                show_terrain: true,
                show_foliage: true,
                point_lights_enabled: true,
                fog_blur_scale: 1.0,
                water_ripple_scale: 1.0,
                water_refl_scale: 1.0,
                water_sim_enabled: false,
                show_camera_gizmos: true,
            }),
            terrain: None,
            camera: Some(TransformData {
                position: [5.0, 4.0, 6.0],
                rotation_deg: [-22.0, 38.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            }),
            exposed: Vec::new(),
            exposed_signals: Vec::new(),
            exposed_slots: Vec::new(),
            entities: vec![EntityDef {
                id: "test_cube".into(),
                name: "Test Cube".into(),
                parent: None,
                components: vec![ComponentData::Transform(TransformData::default())],
            }],
            sub_scenes: Vec::new(),
            connections: Vec::new(),
        };
        let empty_ron = empty.to_ron_string().expect("serialize empty");
        let empty_back = SceneAsset::from_ron_str(&empty_ron).expect("reparse empty");
        assert_eq!(empty, empty_back);
    }
}
