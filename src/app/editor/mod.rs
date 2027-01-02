//! Modular native `egui` Editor for Verugeng (split into panel submodules).

pub mod bottom_panel;
pub mod create_node_modal;
pub mod inspector;
pub mod left_panel;
pub mod theme;
pub mod top_bar;
pub mod viewport;
pub mod widgets;
pub mod workbench;

use std::path::Path;
use std::time::{Duration, Instant};

use crate::gfx::vulkan::hud::GpuPassTimings;
use crate::scene::asset::{
    EmptyBackground, EnvironmentMode, EnvironmentSection, SceneAsset, TerrainSection, TransformData,
};
use crate::scene::runtime::{EntityHandle, RuntimeScene};
use crate::scene::world::{SceneState, TuningParams};

pub use self::theme::apply_editor_theme;

pub const DEFAULT_TERRAIN_SCENE_PATH: &str = "assets/scenes/terrain.scene.ron";
const MAX_UNDO_STEPS: usize = 64;
const EDIT_COALESCE_WINDOW: Duration = Duration::from_millis(400);
const UNDO_RECORD_DELAY: Duration = Duration::from_millis(180);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HierarchyNode {
    #[default]
    SunAndSky,
    Clouds,
    VolumetricFog,
    FftWater,
    Terrain,
    Forest,
    PointLights,
    Camera,
    Environment,
    TestCube,
}

impl HierarchyNode {
    pub fn label(self) -> &'static str {
        match self {
            Self::SunAndSky => "Sun & Sky",
            Self::Clouds => "Volumetric Clouds",
            Self::VolumetricFog => "Volumetric Fog",
            Self::FftWater => "FFT Water",
            Self::Terrain => "Terrain & Erosion",
            Self::Forest => "Foliage",
            Self::PointLights => "Point Lights",
            Self::Camera => "Camera",
            Self::Environment => "Environment",
            Self::TestCube => "Test Cube",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DrawerTab {
    #[default]
    Output,
    Performance,
}

#[derive(Debug, Clone)]
pub struct SceneTab {
    pub name: String,
    pub path: Option<String>,
    pub mode: EnvironmentMode,
    pub dirty: bool,
    /// In-memory document saved while this tab is inactive (preserves unsaved edits).
    pub draft: Option<Box<SceneAsset>>,
    /// Last document state written to disk (used for dirty detection).
    pub saved_doc: Option<Box<SceneAsset>>,
    /// Last observed document state (used for undo/redo change detection).
    pub last_doc: Option<Box<SceneAsset>>,
    pub undo_stack: Vec<Box<SceneAsset>>,
    pub redo_stack: Vec<Box<SceneAsset>>,
}

impl SceneTab {
    fn new(name: String, path: Option<String>, mode: EnvironmentMode) -> Self {
        Self {
            name,
            path,
            mode,
            dirty: false,
            draft: None,
            saved_doc: None,
            last_doc: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct FsEntry {
    pub name: String,
    pub path: String,
    pub is_dir: bool,
    pub children: Vec<FsEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlayState {
    #[default]
    Editing,
    Playing,
    Paused,
}

/// Layer 1: Fixed editor shell state (never moves or hides during runtime).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LogLevel {
    Info,
    Warn,
    Error,
}

#[derive(Clone, Debug)]
pub struct LogEntry {
    pub timestamp: String,
    pub level: LogLevel,
    pub category: &'static str,
    pub message: String,
}

pub const LOG_CAPACITY: usize = 500;

#[derive(Clone, Copy, Debug)]
pub struct ClampedDockRanges {
    pub left_min: f32,
    pub left_max: f32,
    pub right_min: f32,
    pub right_max: f32,
    pub bottom_min: f32,
    pub bottom_max: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct DockLayout {
    pub left_width: f32,
    pub right_width: f32,
    pub bottom_height: f32,
    pub left_split_ratio: f32,
    pub top_bar_height: f32,
    pub status_bar_height: f32,
}

impl DockLayout {
    pub const MIN_VIEWPORT_W: f32 = 320.0;
    pub const MIN_VIEWPORT_H: f32 = 200.0;
    pub const LEFT_MIN: f32 = 200.0;
    pub const LEFT_MAX: f32 = 380.0;
    pub const RIGHT_MIN: f32 = 250.0;
    pub const RIGHT_MAX: f32 = 440.0;
    pub const BOTTOM_MIN: f32 = 96.0;
    pub const BOTTOM_MAX: f32 = 360.0;

    pub fn clamped_ranges(
        &self,
        screen_w: f32,
        screen_h: f32,
        left_pinned: bool,
        right_pinned: bool,
    ) -> ClampedDockRanges {
        let usable_w = (screen_w - Self::MIN_VIEWPORT_W).max(0.0);
        let (left_min, left_max, right_min, right_max) = match (left_pinned, right_pinned) {
            (true, true) => {
                let l_cap = (usable_w - self.right_width.clamp(Self::RIGHT_MIN, Self::RIGHT_MAX))
                    .max(Self::LEFT_MIN.min(usable_w * 0.45));
                let r_cap = (usable_w - self.left_width.clamp(Self::LEFT_MIN, Self::LEFT_MAX))
                    .max(Self::RIGHT_MIN.min(usable_w * 0.55));
                let l_max = Self::LEFT_MAX.min(l_cap).max(0.0);
                let r_max = Self::RIGHT_MAX.min(r_cap).max(0.0);
                let l_min = Self::LEFT_MIN.min(l_max);
                let r_min = Self::RIGHT_MIN.min(r_max);
                (l_min, l_max, r_min, r_max)
            }
            (true, false) => {
                let l_max = Self::LEFT_MAX.min(usable_w).max(0.0);
                (Self::LEFT_MIN.min(l_max), l_max, 0.0, Self::RIGHT_MAX)
            }
            (false, true) => {
                let r_max = Self::RIGHT_MAX.min(usable_w).max(0.0);
                (0.0, Self::LEFT_MAX, Self::RIGHT_MIN.min(r_max), r_max)
            }
            (false, false) => (0.0, Self::LEFT_MAX, 0.0, Self::RIGHT_MAX),
        };
        let usable_h =
            (screen_h - self.top_bar_height - self.status_bar_height - Self::MIN_VIEWPORT_H)
                .max(Self::BOTTOM_MIN);
        let bottom_max = Self::BOTTOM_MAX.min(usable_h).max(Self::BOTTOM_MIN);
        ClampedDockRanges {
            left_min,
            left_max,
            right_min,
            right_max,
            bottom_min: Self::BOTTOM_MIN,
            bottom_max,
        }
    }
}

impl Default for DockLayout {
    fn default() -> Self {
        Self {
            left_width: 244.0,
            right_width: 304.0,
            bottom_height: 164.0,
            left_split_ratio: 0.50,
            top_bar_height: 36.0,
            status_bar_height: 24.0,
        }
    }
}

fn format_log_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let h = (secs / 3600) % 24;
    let m = (secs / 60) % 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn classify_log_message(msg: &str) -> (LogLevel, &'static str) {
    let lower = msg.to_ascii_lowercase();
    let level = if lower.contains("failed") || lower.contains("error") {
        LogLevel::Error
    } else if lower.contains("cannot") || lower.contains("warn") {
        LogLevel::Warn
    } else {
        LogLevel::Info
    };
    let category = if msg == "Undo" || msg == "Redo" || lower.contains("history") {
        "History"
    } else if lower.contains("saved")
        || lower.contains("opened")
        || lower.contains("added")
        || lower.contains("removed")
        || lower.contains("instanced")
    {
        "Scene"
    } else {
        "Editor"
    };
    (level, category)
}

#[derive(Debug, Clone)]
pub struct EngineChromeState {
    pub selected: HierarchyNode,
    pub selected_entity: Option<EntityHandle>,
    pub search_query: String,
    pub inspector_filter: String,
    pub fs_filter: String,
    pub fs_cache: Vec<FsEntry>,
    pub selected_fs_path: String,
    pub drawer_open: bool,
    pub drawer_pinned: bool,
    pub drawer_tab: DrawerTab,
    pub dock: DockLayout,
    pub log_show_info: bool,
    pub log_show_warn: bool,
    pub log_show_error: bool,
    pub log_filter: String,
    pub left_pinned: bool,
    pub left_hover_open: bool,
    pub right_pinned: bool,
    pub right_hover_open: bool,
    pub add_node_menu_open: bool,
    pub add_node_search: String,
    pub add_node_selected: &'static str,
    pub add_node_favorites: Vec<&'static str>,
    pub add_node_recent: Vec<&'static str>,
    pub add_node_attach_child: bool,
    pub add_node_just_opened: bool,
    pub force_open_scene_menu: bool,
    pub tabs: Vec<SceneTab>,
    pub active_tab: usize,
    pub logs: Vec<LogEntry>,
    pub save_as_path: Option<String>,
    pub pending_close_tab: Option<usize>,
    pub last_edit_at: Option<Instant>,
    pub last_undo_record_at: Option<Instant>,
}

impl Default for EngineChromeState {
    fn default() -> Self {
        let mut c = Self {
            selected: HierarchyNode::SunAndSky,
            selected_entity: None,
            search_query: String::new(),
            inspector_filter: String::new(),
            fs_filter: String::new(),
            fs_cache: Vec::new(),
            selected_fs_path: "res://".to_string(),
            drawer_open: false,
            drawer_pinned: false,
            drawer_tab: DrawerTab::Output,
            dock: DockLayout::default(),
            log_show_info: true,
            log_show_warn: true,
            log_show_error: true,
            log_filter: String::new(),
            left_pinned: true,
            left_hover_open: false,
            right_pinned: true,
            right_hover_open: false,
            add_node_menu_open: false,
            add_node_search: String::new(),
            add_node_selected: "Node3D",
            add_node_favorites: vec!["Mesh3D", "PointLight3D", "Camera3D"],
            add_node_recent: Vec::new(),
            add_node_attach_child: false,
            add_node_just_opened: false,
            force_open_scene_menu: false,
            tabs: vec![SceneTab::new(
                "terrain".to_string(),
                Some(DEFAULT_TERRAIN_SCENE_PATH.to_string()),
                EnvironmentMode::Procedural,
            )],
            active_tab: 0,
            logs: vec![LogEntry {
                timestamp: format_log_timestamp(),
                level: LogLevel::Info,
                category: "Editor",
                message: "Ready.".to_string(),
            }],
            save_as_path: None,
            pending_close_tab: None,
            last_edit_at: None,
            last_undo_record_at: None,
        };
        c.refresh_fs_cache();
        c
    }
}

pub fn environment_from_scene(scene: &SceneState) -> EnvironmentSection {
    EnvironmentSection {
        mode: scene.environment_mode,
        time_hours: scene.time_of_day_hours,
        exposure_ev: scene.tuning.exposure_offset,
        fog_density: scene.tuning.fog_density_scale,
        wind_speed: scene.tuning.cloud_speed_scale,
        cloud_coverage_offset: scene.tuning.cloud_coverage_offset,
        fog_height_bias: scene.tuning.fog_height_bias,
        cloud_preset: scene.cloud_preset,
        season: scene.season,
        weather: scene.weather,
        dof_enabled: scene.dof_enabled,
        show_terrain: scene.show_terrain,
        show_foliage: scene.show_foliage,
        point_lights_enabled: scene.point_lights_enabled,
        fog_blur_scale: scene.tuning.fog_blur_scale,
        water_ripple_scale: scene.tuning.water_ripple_scale,
        water_refl_scale: scene.tuning.water_refl_scale,
        water_sim_enabled: scene.water_sim_enabled,
        show_camera_gizmos: scene.show_camera_gizmos,
    }
}

pub fn apply_environment_to_scene(scene: &mut SceneState, env: &EnvironmentSection) {
    scene.environment_mode = env.mode;
    scene.set_time_of_day(if env.time_hours.is_finite() {
        env.time_hours
    } else {
        12.0
    });
    scene.tuning.exposure_offset = env.exposure_ev;
    scene.tuning.fog_density_scale = env.fog_density;
    scene.tuning.cloud_speed_scale = env.wind_speed;
    scene.tuning.cloud_coverage_offset = env.cloud_coverage_offset;
    scene.tuning.fog_height_bias = env.fog_height_bias;
    scene.tuning.clamp_all();
    scene.cloud_preset = env.cloud_preset;
    scene.season = env.season;
    scene.set_weather_immediate(env.weather);
    scene.dof_enabled = env.dof_enabled;
    scene.show_terrain = env.show_terrain;
    scene.show_foliage = env.show_foliage;
    scene.point_lights_enabled = env.point_lights_enabled;
    scene.tuning.fog_blur_scale = env.fog_blur_scale;
    scene.tuning.water_ripple_scale = env.water_ripple_scale;
    scene.tuning.water_refl_scale = env.water_refl_scale;
    scene.water_sim_enabled = env.water_sim_enabled;
    scene.show_camera_gizmos = env.show_camera_gizmos;
    scene.tuning.clamp_all();
}

pub fn terrain_section_from_scene(scene: &SceneState) -> Option<TerrainSection> {
    if matches!(scene.environment_mode, EnvironmentMode::Procedural) {
        Some(TerrainSection {
            seed: scene.terrain.seed,
            clipmap_rings: scene.terrain.clipmap_rings,
            ring_grid_size: scene.terrain.ring_grid_size,
            base_cell_size_m: scene.terrain.base_cell_size_m,
            max_elevation_m: scene.terrain.max_elevation_m,
            water_level_m: scene.terrain.water_level_m,
            static_erosion_iterations: scene.terrain.static_erosion_iterations,
        })
    } else {
        None
    }
}

/// Builds a serializable `SceneAsset` from the live `SceneState`.
pub fn build_scene_asset(scene: &SceneState, name: &str, include_camera: bool) -> SceneAsset {
    let cam_tr = include_camera.then(|| TransformData {
        position: scene.camera.position.to_array(),
        rotation_deg: [
            scene.camera.pitch_rad.to_degrees(),
            scene.camera.yaw_rad.to_degrees(),
            0.0,
        ],
        scale: [1.0, 1.0, 1.0],
    });
    let mut asset =
        scene
            .runtime
            .to_scene_asset(name.to_string(), terrain_section_from_scene(scene), cam_tr);
    asset.environment = Some(environment_from_scene(scene));
    // The runtime only owns the root entity tables. Prefab instances, connections and exposed
    // ports are document-level and are carried over from the opened file unchanged, otherwise
    // saving an edited scene would flatten every prefab into loose root entities.
    if let Some(doc) = scene.prefab_doc.as_deref() {
        asset.exposed = doc.exposed.clone();
        asset.exposed_signals = doc.exposed_signals.clone();
        asset.exposed_slots = doc.exposed_slots.clone();
        asset.sub_scenes = doc.sub_scenes.clone();
        asset.connections = doc.connections.clone();
        // Write back only what actually differs from the prefab defaults: an opened door or a
        // moved prefab part becomes an `overrides` entry on its instance, untouched fields stay
        // with the prefab.
        let live = scene.runtime.collect_prefab_overrides();
        for inst in asset.sub_scenes.iter_mut() {
            inst.overrides = live
                .iter()
                .filter(|(instance, ..)| *instance == inst.instance_id)
                .map(
                    |(_, target_id, field, value)| crate::scene::asset::FieldOverride {
                        target_id: target_id.clone(),
                        field: field.clone(),
                        value: value.clone(),
                    },
                )
                .collect();
        }
    }
    asset
}

/// `res://` form of a filesystem scene path (`assets/scenes/x.scene.ron` -> `res://...`).
pub fn res_scene_path(path: &str) -> String {
    if path.starts_with("res://") {
        path.to_string()
    } else {
        format!("res://{}", path.trim_start_matches("./"))
    }
}

/// Serves the in-memory document for the root scene and the filesystem for its sub-scenes, so a
/// document with prefab instances expands against real prefab files without losing unsaved root
/// edits (undo/redo snapshots go through this too).
struct DocumentSource {
    root: String,
    root_ron: String,
    disk: crate::scene::runtime::FsSceneSource,
}

impl crate::scene::runtime::SceneSource for DocumentSource {
    fn load_ron(&self, path: &str) -> Result<String, crate::scene::runtime::SceneError> {
        if path == self.root {
            return Ok(self.root_ron.clone());
        }
        self.disk.load_ron(path)
    }
}

fn runtime_from_document(
    asset: &SceneAsset,
    root: Option<&str>,
) -> Result<crate::scene::runtime::RuntimeScene, String> {
    if asset.sub_scenes.is_empty() {
        return crate::scene::runtime::RuntimeScene::from_asset(asset).map_err(|e| e.to_string());
    }
    let Some(root) = root else {
        return Err(format!(
            "scene `{}` has {} prefab instance(s) but no source path; prefabs are skipped",
            asset.name,
            asset.sub_scenes.len()
        ));
    };
    let root_ron = asset.to_ron_string().map_err(|e| e.to_string())?;
    let source = DocumentSource {
        root: root.to_string(),
        root_ron,
        disk: crate::scene::runtime::FsSceneSource::new("."),
    };
    crate::scene::runtime::RuntimeScene::load_root(root, &source).map_err(|e| e.to_string())
}

/// Captures a document snapshot used for undo/redo/dirty comparison (camera excluded).
fn capture_doc_asset(scene: &SceneState, name: &str) -> Box<SceneAsset> {
    Box::new(build_scene_asset(scene, name, false))
}

/// Applies a parsed `SceneAsset` to the live scene without destroying terrain height data.
pub fn apply_asset_to_scene(scene: &mut SceneState, asset: &SceneAsset) {
    let mode = asset
        .environment
        .as_ref()
        .map(|e| e.mode)
        .unwrap_or(EnvironmentMode::Procedural);
    if let Some(env) = asset.environment.as_ref() {
        apply_environment_to_scene(scene, env);
    }
    scene.environment_mode = mode;
    if let Some(t) = asset.terrain.as_ref() {
        scene.terrain.seed = t.seed;
        scene.terrain.clipmap_rings = t.clipmap_rings;
        scene.terrain.ring_grid_size = t.ring_grid_size;
        scene.terrain.base_cell_size_m = t.base_cell_size_m;
        scene.terrain.max_elevation_m = t.max_elevation_m;
        scene.terrain.water_level_m = t.water_level_m;
        scene.terrain.static_erosion_iterations = t.static_erosion_iterations;
    }
    if asset.sub_scenes.is_empty() {
        scene.prefab_doc = None;
        scene.prefab_source = None;
    } else {
        scene.prefab_doc = Some(Box::new(asset.clone()));
    }
    match runtime_from_document(asset, scene.prefab_source.as_deref()) {
        Ok(rt) => scene.runtime = rt,
        Err(err) => {
            log::warn!("scene asset has invalid runtime references: {err}");
            scene.runtime = RuntimeScene::from_asset(asset).unwrap_or_default();
        }
    }
    scene.hovered_light = None;
    scene.held_light = None;
    scene.tree_lab_mode = false;
    crate::scene::presets::clear_lab_state(scene);
    scene.clear_water_lab();
    scene.camera_rig.clear();
    if scene
        .runtime
        .has_feature(crate::scene::runtime::SceneFeature::Terrain)
    {
        scene.restore_base_terrain_heights();
    }
    if let Some(cam) = asset.camera.as_ref() {
        let p = glam::Vec3::from(cam.position);
        if p.is_finite() {
            scene.camera.position = p;
        }
        let pitch = cam.rotation_deg[0];
        if pitch.is_finite() {
            scene.camera.pitch_rad = pitch.clamp(-88.8, 88.8).to_radians();
        }
        let yaw = cam.rotation_deg[1];
        if yaw.is_finite() {
            scene.camera.yaw_rad = yaw.to_radians();
        }
    }
}

fn scene_name_from_path(path: &str) -> Option<String> {
    let file = Path::new(path).file_name()?.to_string_lossy();
    let name = file
        .strip_suffix(".scene.ron")
        .or_else(|| file.strip_suffix(".ron"))
        .unwrap_or(&file);
    (!name.is_empty()).then(|| name.to_string())
}

impl EngineChromeState {
    pub fn push_log(&mut self, msg: impl Into<String>) {
        let message = msg.into();
        let (level, category) = classify_log_message(&message);
        self.push_log_entry(level, category, message);
    }

    pub fn push_log_entry(
        &mut self,
        level: LogLevel,
        category: &'static str,
        msg: impl Into<String>,
    ) {
        self.logs.push(LogEntry {
            timestamp: format_log_timestamp(),
            level,
            category,
            message: msg.into(),
        });
        if self.logs.len() > LOG_CAPACITY {
            let overflow = self.logs.len() - LOG_CAPACITY;
            self.logs.drain(0..overflow);
        }
    }

    pub fn log_counts(&self) -> (usize, usize, usize) {
        let (mut info, mut warn, mut error) = (0, 0, 0);
        for entry in &self.logs {
            match entry.level {
                LogLevel::Info => info += 1,
                LogLevel::Warn => warn += 1,
                LogLevel::Error => error += 1,
            }
        }
        (info, warn, error)
    }

    pub fn last_status_message(&self) -> &str {
        self.logs
            .last()
            .map(|e| e.message.as_str())
            .unwrap_or("Ready.")
    }

    pub fn active_tab(&self) -> Option<&SceneTab> {
        self.tabs.get(self.active_tab)
    }

    pub fn active_tab_mut(&mut self) -> Option<&mut SceneTab> {
        self.tabs.get_mut(self.active_tab)
    }

    pub fn refresh_fs_cache(&mut self) {
        self.fs_cache = ["assets", "shaders", "presets"]
            .into_iter()
            .filter_map(|root| left_panel::scan_dir(Path::new(root), 0, 2))
            .collect();
    }

    /// Captures live document changes into undo history and updates the dirty flag.
    pub fn sync_document(&mut self, scene: &SceneState) {
        let Some(tab) = self.tabs.get_mut(self.active_tab) else {
            return;
        };
        let current = capture_doc_asset(scene, &tab.name);
        let Some(last) = tab.last_doc.as_deref() else {
            if tab.saved_doc.is_none() {
                tab.saved_doc = Some(current.clone());
            }
            tab.last_doc = Some(current);
            return;
        };
        if *last == *current {
            return;
        }
        let now = Instant::now();
        let coalesce = self
            .last_edit_at
            .is_some_and(|t| now.duration_since(t) < EDIT_COALESCE_WINDOW);
        if !coalesce {
            tab.undo_stack.push(Box::new(last.clone()));
            if tab.undo_stack.len() > MAX_UNDO_STEPS {
                tab.undo_stack.remove(0);
            }
            self.last_undo_record_at = Some(now);
        } else if self.last_undo_record_at.is_some_and(|t| {
            now.duration_since(t) > UNDO_RECORD_DELAY && !tab.undo_stack.is_empty()
        }) {
            // Keep coalescing continuous drags/slider edits into one history step.
        }
        tab.redo_stack.clear();
        tab.last_doc = Some(current.clone());
        tab.dirty = tab.saved_doc.as_deref() != Some(&*current);
        self.last_edit_at = Some(now);
    }

    /// True when any editor tab has edits that were never written to disk.
    pub fn has_unsaved_tabs(&self) -> bool {
        self.tabs.iter().any(|t| t.dirty)
    }

    fn store_active_draft(&mut self, scene: &SceneState) {
        self.sync_document(scene);
        let Some(tab) = self.tabs.get_mut(self.active_tab) else {
            return;
        };
        tab.draft = Some(Box::new(build_scene_asset(scene, &tab.name, true)));
    }

    fn activate_tab(&mut self, index: usize, scene: &mut SceneState) {
        let Some(tab) = self.tabs.get(index) else {
            return;
        };
        let draft = tab.draft.clone();
        let path = tab.path.clone();
        let name = tab.name.clone();
        if let Some(asset) = draft {
            apply_asset_to_scene(scene, &asset);
            if let Some(preset) = crate::scene::presets::ScenePreset::from_name(&name) {
                scene.active_preset = Some(preset);
                // Lab preset tabs are template-owned: `setup_preset` rebuilds lab runtime state
                // (floating bodies, cloth/fog sim, camera rig) that the .scene.ron does not carry.
                // Entity edits made inside a preset tab are therefore rebuilt from the template.
                if !asset.entities.is_empty() {
                    log::warn!(
                        "preset tab '{name}' rebuilt from template; its saved entities are replaced"
                    );
                }
                crate::scene::presets::setup_preset(scene, preset);
            }
            if let Some(tab) = self.tabs.get_mut(index) {
                tab.mode = asset
                    .environment
                    .as_ref()
                    .map(|e| e.mode)
                    .unwrap_or(EnvironmentMode::Procedural);
                let current = capture_doc_asset(scene, &tab.name);
                tab.last_doc = Some(current.clone());
                if tab.saved_doc.is_none() {
                    tab.saved_doc = Some(current.clone());
                }
                tab.dirty = tab.saved_doc.as_deref() != Some(&*current);
            }
            return;
        }
        if let Some(path) = path {
            match std::fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|raw| SceneAsset::from_ron_str(&raw).map_err(|e| e.to_string()))
            {
                Ok(asset) => {
                    apply_asset_to_scene(scene, &asset);
                    if let Some(preset) = crate::scene::presets::ScenePreset::from_name(&name) {
                        scene.active_preset = Some(preset);
                        crate::scene::presets::setup_preset(scene, preset);
                    }
                    if let Some(tab) = self.tabs.get_mut(index) {
                        tab.mode = asset
                            .environment
                            .as_ref()
                            .map(|e| e.mode)
                            .unwrap_or(EnvironmentMode::Procedural);
                        let current = capture_doc_asset(scene, &tab.name);
                        tab.last_doc = Some(current.clone());
                        tab.saved_doc = Some(current);
                        tab.dirty = false;
                    }
                }
                Err(e) => self.push_log(format!("Open failed ({path}): {e}")),
            }
        } else if let Some(tab) = self.tabs.get_mut(index) {
            let _ = name;
            tab.dirty = false;
        }
    }

    pub fn add_empty_tab(&mut self, background: EmptyBackground, scene: &mut SceneState) {
        self.store_active_draft(scene);
        let mode = EnvironmentMode::Empty { background };
        crate::scene::presets::clear_lab_state(scene);
        scene.clear_water_lab();
        scene.camera_rig.clear();
        scene.runtime = RuntimeScene::default();
        scene.environment_mode = mode;
        scene.tree_lab_mode = false;
        scene.tuning = TuningParams::default();
        scene.set_time_of_day(12.0);
        scene.season = Default::default();
        scene.weather = Default::default();
        scene.cloud_preset = Default::default();
        scene.dof_enabled = false;
        scene.show_terrain = true;
        scene.show_foliage = true;
        scene.point_lights_enabled = true;
        scene.wireframe_mode = false;
        scene.hovered_light = None;
        scene.held_light = None;
        let pos = glam::Vec3::new(5.5, 4.0, 6.5);
        let target = glam::Vec3::new(0.0, 0.5, 0.0);
        let to_target = (target - pos).normalize();
        scene.camera.position = pos;
        scene.camera.yaw_rad = to_target.x.atan2(-to_target.z);
        scene.camera.pitch_rad = to_target.y.clamp(-1.0, 1.0).asin();
        let doc = capture_doc_asset(scene, "untitled");
        let mut tab = SceneTab::new("untitled".to_string(), None, mode);
        tab.saved_doc = Some(doc.clone());
        tab.last_doc = Some(doc);
        self.tabs.push(tab);
        self.active_tab = self.tabs.len() - 1;
        self.selected_entity = None;
        self.last_edit_at = None;
    }

    pub fn switch_tab(&mut self, index: usize, scene: &mut SceneState) {
        if index == self.active_tab || index >= self.tabs.len() {
            return;
        }
        self.store_active_draft(scene);
        self.active_tab = index;
        self.selected_entity = None;
        self.last_edit_at = None;
        self.activate_tab(index, scene);
    }

    pub fn close_tab(&mut self, index: usize, scene: &mut SceneState) {
        if self.tabs.len() <= 1 || index >= self.tabs.len() {
            return;
        }
        if index == self.active_tab {
            self.tabs.remove(index);
            let next = index.min(self.tabs.len() - 1);
            self.active_tab = next;
            self.selected_entity = None;
            self.last_edit_at = None;
            self.activate_tab(next, scene);
        } else {
            self.tabs.remove(index);
            if index < self.active_tab {
                self.active_tab -= 1;
            }
        }
    }

    pub fn request_close_tab(&mut self, index: usize, scene: &mut SceneState) {
        let dirty = self.tabs.get(index).is_some_and(|t| t.dirty);
        if dirty {
            self.pending_close_tab = Some(index);
        } else {
            self.close_tab(index, scene);
        }
    }

    fn step_history(&mut self, scene: &mut SceneState, undo: bool) -> bool {
        let Some(tab) = self.tabs.get_mut(self.active_tab) else {
            return false;
        };
        let snapshot = if undo {
            tab.undo_stack.pop()
        } else {
            tab.redo_stack.pop()
        };
        let Some(snapshot) = snapshot else {
            return false;
        };
        let current = capture_doc_asset(scene, &tab.name);
        if undo {
            tab.redo_stack.push(current);
        } else {
            tab.undo_stack.push(current);
        }
        apply_asset_to_scene(scene, &snapshot);
        let fresh = capture_doc_asset(scene, &tab.name);
        tab.last_doc = Some(fresh.clone());
        tab.dirty = tab.saved_doc.as_deref() != Some(&*fresh);
        self.last_edit_at = None;
        if let Some(h) = self.selected_entity
            && !scene.runtime.is_alive(h)
        {
            self.selected_entity = None;
        }
        true
    }

    pub fn undo(&mut self, scene: &mut SceneState) -> bool {
        self.step_history(scene, true)
    }

    pub fn redo(&mut self, scene: &mut SceneState) -> bool {
        self.step_history(scene, false)
    }

    fn write_asset_to_disk(asset: &SceneAsset, target_path: &str) -> Result<(), String> {
        if let Some(parent) = Path::new(target_path).parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let ron = asset.to_ron_string().map_err(|e| e.to_string())?;
        std::fs::write(target_path, ron).map_err(|e| e.to_string())
    }

    pub fn save_active_scene(&mut self, scene: &SceneState, path_override: Option<String>) -> bool {
        let Some(tab) = self.tabs.get(self.active_tab) else {
            return false;
        };
        let target_path = path_override
            .clone()
            .or_else(|| tab.path.clone())
            .unwrap_or_else(|| format!("assets/scenes/{}.scene.ron", tab.name));
        let new_name = if path_override.is_some() {
            scene_name_from_path(&target_path).unwrap_or_else(|| tab.name.clone())
        } else {
            tab.name.clone()
        };
        let asset = build_scene_asset(scene, &new_name, true);
        let saved = Self::write_asset_to_disk(&asset, &target_path);
        match saved {
            Ok(()) => {
                let doc = capture_doc_asset(scene, &new_name);
                if let Some(tab) = self.tabs.get_mut(self.active_tab) {
                    tab.name = new_name;
                    tab.path = Some(target_path.clone());
                    tab.saved_doc = Some(doc.clone());
                    tab.last_doc = Some(doc);
                    tab.dirty = false;
                }
                self.last_edit_at = None;
                self.refresh_fs_cache();
                self.push_log(format!("Saved {target_path}"));
                true
            }
            Err(e) => {
                self.push_log(format!("Save failed: {e}"));
                false
            }
        }
    }

    pub fn save_tab(
        &mut self,
        index: usize,
        scene: &SceneState,
        path_override: Option<String>,
    ) -> bool {
        if index == self.active_tab {
            return self.save_active_scene(scene, path_override);
        }
        let Some(tab) = self.tabs.get(index) else {
            return false;
        };
        let target_path = path_override
            .or_else(|| tab.path.clone())
            .unwrap_or_else(|| format!("assets/scenes/{}.scene.ron", tab.name));
        let new_name = scene_name_from_path(&target_path).unwrap_or_else(|| tab.name.clone());
        let Some(draft) = tab.draft.as_ref() else {
            self.push_log("Save failed: tab has no document draft".to_string());
            return false;
        };
        let mut asset = (**draft).clone();
        asset.name = new_name.clone();
        let saved = Self::write_asset_to_disk(&asset, &target_path);
        match saved {
            Ok(()) => {
                let mut doc = asset;
                doc.camera = None;
                if let Some(tab) = self.tabs.get_mut(index) {
                    tab.name = new_name;
                    tab.path = Some(target_path.clone());
                    tab.saved_doc = Some(Box::new(doc.clone()));
                    tab.last_doc = Some(Box::new(doc));
                    tab.dirty = false;
                }
                self.refresh_fs_cache();
                self.push_log(format!("Saved {target_path}"));
                true
            }
            Err(e) => {
                self.push_log(format!("Save failed: {e}"));
                false
            }
        }
    }

    pub fn sync_active_tab_identity(
        &mut self,
        name: &str,
        path: Option<String>,
        scene: &SceneState,
    ) {
        if let Some(tab) = self.tabs.get_mut(self.active_tab) {
            let doc = capture_doc_asset(scene, name);
            tab.name = name.to_string();
            tab.path = path;
            tab.mode = scene.environment_mode;
            tab.saved_doc = Some(doc.clone());
            tab.last_doc = Some(doc);
            tab.draft = None;
            tab.dirty = false;
        }
    }

    /// Removes a prefab instance link (and the connections that referenced it) and reloads the
    /// runtime. Its nodes disappear because they belong to the prefab file, not to this document.
    pub fn remove_prefab_instance(&mut self, scene: &mut SceneState, instance_id: &str) -> bool {
        let Some(doc) = scene.prefab_doc.as_deref().cloned() else {
            return false;
        };
        let mut doc = doc;
        let before = doc.sub_scenes.len();
        doc.sub_scenes.retain(|s| s.instance_id != instance_id);
        if doc.sub_scenes.len() == before {
            return false;
        }
        let prefix = format!("{instance_id}/");
        doc.connections
            .retain(|c| !c.source_id.starts_with(&prefix) && !c.target_id.starts_with(&prefix));
        apply_asset_to_scene(scene, &doc);
        true
    }

    /// Adds another instance of the same prefab file next to `instance_id` (same path and
    /// overrides, transform shifted 2 m along X) with a fresh unique instance id.
    pub fn duplicate_prefab_instance(
        &mut self,
        scene: &mut SceneState,
        instance_id: &str,
    ) -> Option<String> {
        let mut doc = scene.prefab_doc.as_deref().cloned()?;
        let source = doc
            .sub_scenes
            .iter()
            .find(|s| s.instance_id == instance_id)?
            .clone();
        let stem = instance_id
            .trim_end_matches(|c: char| c.is_ascii_digit() || c == '_')
            .to_string();
        let stem = if stem.is_empty() {
            "prefab".to_string()
        } else {
            stem
        };
        let mut n = 1usize;
        let new_id = loop {
            let candidate = format!("{stem}_{n}");
            if doc.sub_scenes.iter().all(|s| s.instance_id != candidate) {
                break candidate;
            }
            n += 1;
        };
        let mut copy = source;
        copy.instance_id = new_id.clone();
        copy.transform.position[0] += 2.0;
        doc.sub_scenes.push(copy);
        apply_asset_to_scene(scene, &doc);
        Some(new_id)
    }

    /// Duplicates what the node represents: a plain node copies its entity, a prefab instance
    /// root adds another instance of the same prefab file. Nodes inside a prefab cannot be
    /// duplicated on their own. Returns the log line when something was duplicated.
    pub fn duplicate_node(
        &mut self,
        scene: &mut SceneState,
        handle: EntityHandle,
    ) -> Option<String> {
        let pid = scene.runtime.ids.get(handle.index as usize)?.clone();
        if pid.chain.is_empty() {
            let copy = scene.runtime.duplicate_entity(handle)?;
            self.selected_entity = Some(copy);
            return Some("Duplicated node.".to_string());
        }
        if pid.local_id == "__root__" && pid.chain.len() == 1 {
            let new_id = self.duplicate_prefab_instance(scene, &pid.chain[0])?;
            self.selected_entity = None;
            return Some(format!("Duplicated prefab instance as {new_id}."));
        }
        self.push_log("Nodes inside a prefab cannot be duplicated on their own.".to_string());
        None
    }

    /// Deletes what the node owns. Plain nodes are deleted from the runtime; a prefab instance
    /// root removes the whole sub-scene link; nodes inside a prefab cannot be deleted one by one
    /// because they live in the prefab file (they would return on the next load).
    /// Returns the log line when something was removed.
    pub fn delete_node(&mut self, scene: &mut SceneState, handle: EntityHandle) -> Option<String> {
        let pid = scene.runtime.ids.get(handle.index as usize)?.clone();
        if pid.chain.is_empty() {
            scene.runtime.delete_entity(handle);
            return Some("Deleted node.".to_string());
        }
        if pid.local_id == "__root__" {
            let inst = pid.chain[0].clone();
            return self
                .remove_prefab_instance(scene, &inst)
                .then(|| format!("Removed prefab instance {inst}."));
        }
        self.push_log(format!(
            "`{}` belongs to prefab instance {}: edit the prefab file or remove the instance.",
            pid.local_id,
            pid.chain.join("/")
        ));
        None
    }

    /// Scene files that can be dropped into the active document as prefab instances.
    pub fn prefab_candidates(&self) -> Vec<String> {
        let active = self
            .active_tab()
            .and_then(|t| t.path.clone())
            .map(|p| p.trim_start_matches("./").to_string());
        let mut out = Vec::new();
        for dir in ["assets/prefabs", "assets/scenes"] {
            let Ok(rd) = std::fs::read_dir(dir) else {
                continue;
            };
            for entry in rd.flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if !name.ends_with(".scene.ron") {
                    continue;
                }
                let rel = format!("{dir}/{name}");
                if active.as_deref() == Some(rel.as_str()) {
                    continue; // never instance the document being edited into itself
                }
                out.push(rel);
            }
        }
        out.sort();
        out
    }

    /// Instances `prefab_path` as a sub-scene of the active document and reloads the runtime so
    /// the prefab's entities show up immediately. The link stays live: saving writes a
    /// `sub_scenes` entry, not a copy of the prefab's entities. Returns the new instance id.
    pub fn instantiate_prefab(
        &mut self,
        scene: &mut SceneState,
        prefab_path: &str,
    ) -> Option<String> {
        let disk_path = prefab_path.trim_start_matches("res://");
        let raw = std::fs::read_to_string(disk_path).ok()?;
        // Only link files that parse as a scene document.
        SceneAsset::from_ron_str(&raw).ok()?;
        let name = self
            .active_tab()
            .map(|t| t.name.clone())
            .unwrap_or_else(|| "untitled".into());
        let mut doc = build_scene_asset(scene, &name, true);
        let stem = Path::new(prefab_path)
            .file_name()?
            .to_string_lossy()
            .replace(".scene.ron", "");
        let mut n = 1usize;
        let instance_id = loop {
            let candidate = format!("{stem}_{n}");
            if doc.sub_scenes.iter().all(|s| s.instance_id != candidate) {
                break candidate;
            }
            n += 1;
        };
        let pos = scene.camera.position + scene.camera.forward() * 6.0;
        doc.sub_scenes.push(crate::scene::asset::SubSceneInstance {
            instance_id: instance_id.clone(),
            path: res_scene_path(prefab_path),
            parent: None,
            transform: TransformData {
                position: pos.to_array(),
                rotation_deg: [0.0; 3],
                scale: [1.0; 3],
            },
            overrides: Vec::new(),
        });
        if scene.prefab_source.is_none() {
            scene.prefab_source = Some(
                self.active_tab()
                    .and_then(|t| t.path.clone())
                    .map(|p| res_scene_path(&p))
                    .unwrap_or_else(|| format!("res://__editor_unsaved__/{name}.scene.ron")),
            );
        }
        apply_asset_to_scene(scene, &doc);
        self.push_log(format!("Instanced {prefab_path} as {instance_id}"));
        Some(instance_id)
    }

    pub fn load_scene_from_path(&mut self, path: &str, scene: &mut SceneState) {
        fn norm(p: &str) -> &str {
            p.trim_start_matches("./")
        }
        if let Some(existing) = self
            .tabs
            .iter()
            .position(|t| t.path.as_deref().is_some_and(|tp| norm(tp) == norm(path)))
        {
            let mismatched = existing == self.active_tab
                && ((self.tabs[existing].name == "terrain"
                    && !scene
                        .runtime
                        .has_feature(crate::scene::runtime::SceneFeature::Terrain))
                    || scene
                        .active_preset
                        .is_some_and(|p| p.as_str() != self.tabs[existing].name));
            if !mismatched {
                self.switch_tab(existing, scene);
                return;
            }
        }
        let raw = match std::fs::read_to_string(path) {
            Ok(r) => r,
            Err(e) => {
                self.push_log(format!("Open failed: {e}"));
                return;
            }
        };
        let asset = match SceneAsset::from_ron_str(&raw) {
            Ok(a) => a,
            Err(e) => {
                self.push_log(format!("Parse failed: {e}"));
                return;
            }
        };
        self.store_active_draft(scene);
        let mode = asset
            .environment
            .as_ref()
            .map(|e| e.mode)
            .unwrap_or(EnvironmentMode::Procedural);
        if asset.sub_scenes.is_empty() {
            scene.prefab_source = None;
        } else {
            scene.prefab_source = Some(res_scene_path(path));
        }
        apply_asset_to_scene(scene, &asset);
        if let Some(preset) = crate::scene::presets::ScenePreset::from_name(&asset.name) {
            scene.active_preset = Some(preset);
            crate::scene::presets::setup_preset(scene, preset);
        } else {
            scene.camera_rig.ensure_default_camera(
                scene.camera.position,
                scene.camera.yaw_rad,
                scene.camera.pitch_rad,
                scene.camera.fov_y_rad.to_degrees(),
            );
        }
        self.selected_entity = None;
        let mut tab = SceneTab::new(asset.name.clone(), Some(path.to_string()), mode);
        let doc = capture_doc_asset(scene, &asset.name);
        tab.saved_doc = Some(doc.clone());
        tab.last_doc = Some(doc);
        self.tabs.push(tab);
        self.active_tab = self.tabs.len() - 1;
        self.last_edit_at = None;
        self.push_log(format!("Opened {path}"));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    EditFrozen,
    EditLive,
    Play,
    Paused,
}

impl EngineMode {
    pub fn allows_sim(self) -> bool {
        matches!(self, Self::EditLive | Self::Play)
    }

    pub fn allows_undo_sync(self) -> bool {
        matches!(self, Self::EditFrozen)
    }

    pub fn allows_camera_input(self) -> bool {
        !matches!(self, Self::Paused)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GizmoMode {
    #[default]
    All,
    Translate,
    Rotate,
    Scale,
}

impl GizmoMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Translate => "Move",
            Self::Rotate => "Rotate",
            Self::Scale => "Scale",
        }
    }
}

/// Layer 3: Runtime & viewport overlay state (Play/Pause/Stop + cursor lock + view menu).
/// Layer 2 (World/Scene data) lives exclusively in `crate::scene::world::SceneState`.
#[derive(Debug, Clone)]
pub struct RuntimeOverlayState {
    pub play_state: PlayState,
    pub live_sim: bool,
    pub watchdog_paused: bool,
    pub mouse_locked: bool,
    pub perspective_menu_open: bool,
    pub gizmo_mode: GizmoMode,
    pub gizmo_active_op: GizmoMode,
    pub gizmo_hovered: bool,
    pub gizmo_snap: bool,
    pub snap_translate: f32,
    pub snap_rotate_deg: f32,
    pub snap_scale: f32,
    pub viewport_popup: Option<u8>,
    pub gizmo_dragging_axis: Option<usize>,
    pub gizmo_drag_start: Option<TransformData>,
    pub gizmo_drag_world_origin: Option<glam::Vec3>,
    pub gizmo_drag_accum: f32,
}

impl Default for RuntimeOverlayState {
    fn default() -> Self {
        Self {
            play_state: PlayState::default(),
            live_sim: false,
            watchdog_paused: false,
            mouse_locked: false,
            perspective_menu_open: false,
            gizmo_mode: GizmoMode::default(),
            gizmo_active_op: GizmoMode::default(),
            gizmo_hovered: false,
            gizmo_snap: false,
            snap_translate: 0.5,
            snap_rotate_deg: 15.0,
            snap_scale: 0.1,
            viewport_popup: None,
            gizmo_dragging_axis: None,
            gizmo_drag_start: None,
            gizmo_drag_world_origin: None,
            gizmo_drag_accum: 0.0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct EditorState {
    pub editor_mode: bool,
    pub workbench: workbench::WorkbenchUiState,
    pub chrome: EngineChromeState,
    pub runtime: RuntimeOverlayState,
}

impl EditorState {
    pub fn engine_mode(&self) -> EngineMode {
        if self.editor_mode {
            if self.runtime.live_sim {
                EngineMode::EditLive
            } else {
                EngineMode::EditFrozen
            }
        } else if self.runtime.play_state == PlayState::Paused {
            EngineMode::Paused
        } else {
            EngineMode::Play
        }
    }

    pub fn push_log(&mut self, msg: impl Into<String>) {
        self.chrome.push_log(msg);
    }

    pub fn is_paused(&self) -> bool {
        self.runtime.play_state == PlayState::Paused
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct EditorActions {
    pub enter_play: bool,
    pub stop_play: bool,
    pub pause_play: bool,
    pub resume_play: bool,
    pub reload_shaders: bool,
    pub take_screenshot: bool,
    pub minimize_window: bool,
    pub toggle_maximize_window: bool,
    pub start_window_drag: bool,
    pub quit_requested: bool,
}

pub struct EditorMetrics {
    pub fps: f32,
    pub frame_ms: f32,
    pub vram_used_mib: f64,
    pub vram_budget_mib: u64,
    pub gpu_timings: GpuPassTimings,
    pub asset_tris: [u32; 7],
    /// Last drained CPU scopes `(name, calls, total_ms)`, heaviest first.
    pub cpu_spans: Vec<(&'static str, u32, f64)>,
}

fn focus_camera_on_entity(scene: &mut SceneState, handle: EntityHandle) {
    let Some(pos) = scene.runtime.world_position(handle) else {
        return;
    };
    let scale = scene
        .runtime
        .local_transform(handle)
        .map(|t| {
            t.scale[0]
                .abs()
                .max(t.scale[1].abs())
                .max(t.scale[2].abs())
                .max(1.0)
        })
        .unwrap_or(1.0);
    let dist = (scale * 4.0).clamp(3.0, 45.0);
    let fwd = scene.camera.forward().normalize_or_zero();
    let fwd = if fwd.length_squared() < 1e-6 {
        glam::Vec3::NEG_Z
    } else {
        fwd
    };
    scene.camera.position = pos - fwd * dist;
}

pub fn handle_shortcuts(ctx: &egui::Context, editor: &mut EditorState, scene: &mut SceneState) {
    if !editor.editor_mode
        || ctx.egui_wants_keyboard_input()
        || editor.chrome.add_node_menu_open
        || editor.chrome.save_as_path.is_some()
        || editor.chrome.pending_close_tab.is_some()
    {
        return;
    }
    let (cmd, shift, save, undo, redo, dup, del, focus, tool) = ctx.input(|i| {
        let rmb_down = i.pointer.secondary_down();
        let tool = if !i.modifiers.command && !rmb_down {
            if i.key_pressed(egui::Key::Num0) || i.key_pressed(egui::Key::T) {
                Some(GizmoMode::All)
            } else if i.key_pressed(egui::Key::Num1) || i.key_pressed(egui::Key::W) {
                Some(GizmoMode::Translate)
            } else if i.key_pressed(egui::Key::Num2) || i.key_pressed(egui::Key::E) {
                Some(GizmoMode::Rotate)
            } else if i.key_pressed(egui::Key::Num3) || i.key_pressed(egui::Key::R) {
                Some(GizmoMode::Scale)
            } else {
                None
            }
        } else {
            None
        };
        (
            i.modifiers.command,
            i.modifiers.shift,
            i.key_pressed(egui::Key::S),
            i.key_pressed(egui::Key::Z),
            i.key_pressed(egui::Key::Y),
            i.key_pressed(egui::Key::D),
            !rmb_down && i.key_pressed(egui::Key::Delete),
            !i.modifiers.command && !rmb_down && i.key_pressed(egui::Key::F),
            tool,
        )
    });
    if let Some(mode) = tool {
        editor.runtime.gizmo_mode = mode;
    }
    if cmd && save {
        if shift {
            let name = editor
                .chrome
                .active_tab()
                .map(|t| t.name.clone())
                .unwrap_or_else(|| "untitled".to_string());
            editor.chrome.save_as_path = Some(format!("assets/scenes/{name}_copy.scene.ron"));
        } else {
            editor.chrome.save_active_scene(scene, None);
        }
    } else if cmd && undo {
        if shift {
            if editor.chrome.redo(scene) {
                editor.push_log("Redo");
            }
        } else if editor.chrome.undo(scene) {
            editor.push_log("Undo");
        }
    } else if cmd && redo {
        if editor.chrome.redo(scene) {
            editor.push_log("Redo");
        }
    } else if cmd && dup {
        if let Some(handle) = editor.chrome.selected_entity
            && scene.runtime.is_alive(handle)
            && let Some(msg) = editor.chrome.duplicate_node(scene, handle)
        {
            editor.push_log(msg);
        }
    } else if del && !cmd {
        if let Some(handle) = editor.chrome.selected_entity
            && scene.runtime.is_alive(handle)
            && let Some(msg) = editor.chrome.delete_node(scene, handle)
        {
            editor.chrome.selected_entity = None;
            editor.push_log(msg);
        }
    } else if focus
        && !cmd
        && let Some(handle) = editor.chrome.selected_entity
    {
        focus_camera_on_entity(scene, handle);
    }
}

fn draw_editor_dialogs(ctx: &egui::Context, editor: &mut EditorState, scene: &mut SceneState) {
    if let Some(mut path) = editor.chrome.save_as_path.clone() {
        let mut commit = false;
        let mut cancel = false;
        egui::Window::new("Save Scene As")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label("Scene path (relative to project root):");
                ui.add(egui::TextEdit::singleline(&mut path).desired_width(380.0));
                ui.add_space(theme::SPACE_XS);
                ui.horizontal(|ui| {
                    if widgets::action_button(ui, "Save", false, 72.0).clicked() {
                        commit = true;
                    }
                    if widgets::action_button(ui, "Cancel", false, 72.0).clicked() {
                        cancel = true;
                    }
                });
            });
        if commit {
            let mut trimmed = path.trim().to_string();
            if !trimmed.is_empty() && !trimmed.ends_with(".scene.ron") {
                trimmed.push_str(".scene.ron");
            }
            if trimmed.is_empty() {
                editor.push_log("Save As cancelled: empty path.");
                editor.chrome.save_as_path = None;
            } else {
                editor.chrome.save_as_path = None;
                editor.chrome.save_active_scene(scene, Some(trimmed));
            }
        } else if cancel {
            editor.chrome.save_as_path = None;
        } else {
            editor.chrome.save_as_path = Some(path);
        }
    }

    if let Some(index) = editor.chrome.pending_close_tab {
        if index >= editor.chrome.tabs.len() {
            editor.chrome.pending_close_tab = None;
        } else {
            let name = editor.chrome.tabs[index].name.clone();
            let mut choice = 0u8;
            egui::Window::new("Unsaved Changes")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(format!(
                        "Scene `{name}` has unsaved changes. Save before closing?"
                    ));
                    ui.add_space(theme::SPACE_XS);
                    ui.horizontal(|ui| {
                        if widgets::action_button(ui, "Save", false, 72.0).clicked() {
                            choice = 1;
                        }
                        if widgets::action_button(ui, "Discard", false, 72.0).clicked() {
                            choice = 2;
                        }
                        if widgets::action_button(ui, "Cancel", false, 72.0).clicked() {
                            choice = 3;
                        }
                    });
                });
            match choice {
                1 => {
                    if editor.chrome.save_tab(index, scene, None) {
                        editor.chrome.pending_close_tab = None;
                        editor.chrome.close_tab(index, scene);
                    } else {
                        editor.chrome.pending_close_tab = None;
                    }
                }
                2 => {
                    editor.chrome.pending_close_tab = None;
                    editor.chrome.close_tab(index, scene);
                }
                3 => editor.chrome.pending_close_tab = None,
                _ => {}
            }
        }
    }
}

pub fn draw_editor_ui(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    metrics: &EditorMetrics,
) -> EditorActions {
    let ctx = ui.ctx().clone();
    let mut actions = EditorActions::default();

    if !editor.editor_mode {
        let paused = editor.runtime.play_state == PlayState::Paused;
        if scene.show_hud || paused {
            egui::Area::new(egui::Id::new("play_mode_pill"))
                .anchor(egui::Align2::CENTER_TOP, [0.0, 12.0])
                .show(&ctx, |ui| {
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgba_unmultiplied(16, 16, 18, 200))
                        .stroke(egui::Stroke::new(1.0, theme::HAIRLINE))
                        .corner_radius(egui::CornerRadius::same(12))
                        .inner_margin(egui::Margin::symmetric(12, 5))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let label = if paused {
                                    "Paused — P to resume, ESC to unlock mouse"
                                } else {
                                    "Playing — ESC releases mouse, P pauses"
                                };
                                ui.label(
                                    egui::RichText::new(label)
                                        .size(11.5)
                                        .color(theme::TEXT_PRIMARY),
                                );
                                if paused {
                                    if widgets::action_button(ui, "Resume", false, 58.0).clicked() {
                                        editor.runtime.play_state = PlayState::Playing;
                                        actions.resume_play = true;
                                    }
                                } else if widgets::action_button(ui, "Pause", false, 48.0).clicked()
                                {
                                    editor.runtime.play_state = PlayState::Paused;
                                    actions.pause_play = true;
                                }
                                if widgets::action_button(ui, "Stop", false, 48.0).clicked() {
                                    editor.runtime.play_state = PlayState::Editing;
                                    actions.stop_play = true;
                                }
                            });
                        });
                });
        }
        if editor.runtime.watchdog_paused {
            egui::Area::new(egui::Id::new("low_fps_watchdog_banner"))
                .anchor(egui::Align2::CENTER_TOP, [0.0, 52.0])
                .order(egui::Order::Foreground)
                .show(&ctx, |ui| {
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgba_unmultiplied(72, 22, 22, 230))
                        .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(235, 95, 85)))
                        .corner_radius(egui::CornerRadius::same(8))
                        .inner_margin(egui::Margin::symmetric(12, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(
                                        "Low FPS Watchdog (<4 FPS) — Simulation Paused",
                                    )
                                    .size(11.5)
                                    .color(egui::Color32::from_rgb(255, 225, 220)),
                                );
                                if ui.small_button("Resume").clicked() {
                                    editor.runtime.watchdog_paused = false;
                                    editor.runtime.play_state = PlayState::Playing;
                                    actions.resume_play = true;
                                }
                            });
                        });
                });
        }
        if scene.cloth_sim.is_some() {
            workbench::draw_cloth_play_hud(&ctx, scene);
        }
        if scene.water_debug_mode > 0 {
            workbench::draw_buoyancy_points_overlay(&ctx, scene, ctx.content_rect());
        }
        return actions;
    }

    handle_shortcuts(&ctx, editor, scene);
    let top_before = ui.available_rect_before_wrap().top();
    top_bar::draw_top_bar(ui, editor, scene, metrics, &mut actions);
    let measured_top_h = (ui.available_rect_before_wrap().top() - top_before).max(24.0);
    editor.chrome.dock.top_bar_height = measured_top_h;
    bottom_panel::draw_status_bar(ui, editor, scene, metrics);
    left_panel::draw_left_panel(ui, editor, scene);
    inspector::draw_inspector_panel(ui, editor, scene, metrics);
    bottom_panel::draw_bottom_drawer(ui, editor, scene, metrics);
    let vp_rect = ui.available_rect_before_wrap();
    let vp_rect = if vp_rect.width() >= 20.0 && vp_rect.height() >= 20.0 {
        vp_rect
    } else {
        ctx.content_rect()
    };
    workbench::draw_workbench_overlays(&ctx, &editor.workbench, scene, metrics, vp_rect);
    viewport::draw_runtime_viewport_overlay(
        &ctx,
        vp_rect,
        &mut editor.runtime,
        scene,
        editor.chrome.selected_entity,
        &mut actions,
    );
    draw_editor_dialogs(&ctx, editor, scene);
    create_node_modal::draw_create_node_modal(&ctx, editor, scene);
    actions
}

#[cfg(test)]
mod tests {
    use super::widgets::{format_hhmm, parse_hhmm};
    use super::*;

    fn temp_scene_path(label: &str) -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir()
            .join(format!("verugeng_editor_test_{label}_{nanos}.scene.ron"))
            .to_string_lossy()
            .to_string()
    }

    /// Measures the per-frame document snapshot the editor takes for undo/dirty detection.
    /// The bound is deliberately loose: the point is to catch accidental super-linear growth
    /// (the measured cost at 500 entities is ~0.2 ms in a debug build), not to police micro-cost.
    #[test]
    fn capture_doc_asset_cost_for_a_large_scene() {
        let mut scene = SceneState::new(7);
        for i in 0..500 {
            scene.runtime.create_entity(
                format!("entity_{i}"),
                None,
                TransformData {
                    position: [i as f32, 0.0, 0.0],
                    rotation_deg: [0.0; 3],
                    scale: [1.0; 3],
                },
            );
        }
        let started = std::time::Instant::now();
        for _ in 0..10 {
            let doc = capture_doc_asset(&scene, "bench");
            std::hint::black_box(doc);
        }
        let per_capture = started.elapsed() / 10;
        eprintln!("capture_doc_asset(500 entities) = {per_capture:?}");
        assert!(
            per_capture < std::time::Duration::from_millis(20),
            "document snapshot became far too slow: {per_capture:?}"
        );
    }

    #[test]
    fn dock_layout_clamps_panels_to_preserve_min_viewport() {
        let dock = DockLayout::default();
        let wide = dock.clamped_ranges(1920.0, 1080.0, true, true);
        assert!(wide.left_max >= wide.left_min);
        assert!(wide.right_max >= wide.right_min);
        assert!(wide.bottom_max >= wide.bottom_min);
        assert!(1920.0 - wide.left_min - wide.right_min >= DockLayout::MIN_VIEWPORT_W);
        assert!(
            1080.0 - dock.top_bar_height - dock.status_bar_height - wide.bottom_max
                >= DockLayout::MIN_VIEWPORT_H
        );

        let narrow = dock.clamped_ranges(900.0, 600.0, true, true);
        assert!(900.0 - narrow.left_min - narrow.right_min >= DockLayout::MIN_VIEWPORT_W - 0.1);
        assert!(narrow.bottom_max >= narrow.bottom_min);
    }

    #[test]
    fn structured_log_entries_classify_and_count_levels() {
        let mut chrome = EngineChromeState::default();
        chrome.logs.clear();
        chrome.push_log("Saved res://assets/scenes/terrain.scene.ron");
        chrome.push_log("Undo");
        chrome.push_log("Nodes inside a prefab cannot be duplicated on their own.");
        chrome.push_log("Save failed: disk full");
        assert_eq!(chrome.log_counts(), (2, 1, 1));
        assert_eq!(chrome.logs[0].category, "Scene");
        assert_eq!(chrome.logs[1].category, "History");
        assert_eq!(chrome.logs[2].level, LogLevel::Warn);
        assert_eq!(chrome.logs[3].level, LogLevel::Error);

        for i in 0..LOG_CAPACITY + 20 {
            chrome.push_log(format!("entry {i}"));
        }
        assert_eq!(chrome.logs.len(), LOG_CAPACITY);
    }

    #[test]
    fn format_hhmm_rounds_safely_without_60_minutes_or_24_hours() {
        assert_eq!(format_hhmm(0.0), "00:00");
        assert_eq!(format_hhmm(9.5), "09:30");
        assert_eq!(format_hhmm(9.51), "09:31");
        assert_eq!(format_hhmm(9.999), "10:00");
        assert_eq!(format_hhmm(23.9833), "23:59");
        assert_eq!(format_hhmm(23.999), "23:59");
        assert_eq!(format_hhmm(24.0), "23:59");
        assert_eq!(format_hhmm(-1.0), "00:00");
        assert_eq!(format_hhmm(f64::NAN), "00:00");
    }

    #[test]
    fn parse_hhmm_rejects_invalid_and_out_of_range_inputs() {
        assert_eq!(parse_hhmm("09:30"), Some(9.5));
        assert_eq!(parse_hhmm("23:59"), Some(23.0 + 59.0 / 60.0));
        assert_eq!(parse_hhmm("09:60"), None);
        assert_eq!(parse_hhmm("24:00"), None);
        assert_eq!(parse_hhmm("25:00"), None);
        assert_eq!(parse_hhmm("abc"), None);
    }

    #[test]
    fn saving_a_scene_with_prefab_instances_keeps_links_and_expands_on_load() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = format!("target/verugeng_prefab_test_{nanos}");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(
            "tests/fixtures/button.scene.ron",
            format!("{dir}/button.scene.ron"),
        )
        .unwrap();
        std::fs::copy(
            "tests/fixtures/door.scene.ron",
            format!("{dir}/door.scene.ron"),
        )
        .unwrap();
        let room = format!(
            r#"(
            name: "PrefabRoom",
            entities: [
                (
                    id: "room_light",
                    name: "Ceiling Lamp",
                    components: [
                        Transform((position: (0.0, 3.0, 0.0))),
                        PointLight(color: (1.0, 0.92, 0.8), intensity: 2.5),
                    ],
                ),
            ],
            sub_scenes: [
                (instance_id: "main_door", path: "res://{dir}/door.scene.ron", transform: (position: (4.0, 0.0, 0.0))),
                (instance_id: "wall_btn", path: "res://{dir}/button.scene.ron", transform: (position: (3.2, 0.0, 0.5))),
            ],
            connections: [
                (source_id: "wall_btn/btn_switch", signal: "pressed", target_id: "main_door/door_body", slot: "open"),
            ],
        )"#
        );
        let room_path = format!("{dir}/room.scene.ron");
        std::fs::write(&room_path, &room).unwrap();

        let mut scene = SceneState::new(7);
        let mut chrome = EngineChromeState::default();
        chrome.load_scene_from_path(&room_path, &mut scene);

        let door_pid =
            crate::scene::runtime::PersistentId::new(vec!["main_door".to_owned()], "door_body");
        let btn_pid =
            crate::scene::runtime::PersistentId::new(vec!["wall_btn".to_owned()], "btn_switch");
        let door_h = scene
            .runtime
            .handle_by_id(&door_pid)
            .expect("door_body expanded from the prefab file");
        assert_eq!(scene.runtime.door_is_open(door_h), Some(false));

        // Saving an edited scene keeps the prefab structure instead of flattening it.
        assert!(chrome.save_active_scene(&scene, None));
        let saved_raw = std::fs::read_to_string(&room_path).unwrap();
        let saved = SceneAsset::from_ron_str(&saved_raw).unwrap();
        let ids: Vec<&str> = saved.entities.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["room_light"]);
        assert_eq!(saved.sub_scenes.len(), 2);
        assert_eq!(saved.connections.len(), 1);
        assert_eq!(saved.connections[0].source_id, "wall_btn/btn_switch");

        // Reopening the saved file expands both prefabs again and the connection still fires.
        let mut reloaded = SceneState::new(7);
        let mut chrome2 = EngineChromeState::default();
        chrome2.load_scene_from_path(&room_path, &mut reloaded);
        let btn = reloaded
            .runtime
            .handle_by_id(&btn_pid)
            .expect("btn_switch after reload");
        let door2 = reloaded
            .runtime
            .handle_by_id(&door_pid)
            .expect("door_body after reload");
        let mut queue = crate::scene::runtime::EventQueue::default();
        queue.emit(btn, "pressed");
        queue.flush(&mut reloaded.runtime);
        assert_eq!(reloaded.runtime.door_is_open(door2), Some(true));

        // Undo snapshots replay the same document loader: the root document comes from memory
        // while prefab instances still resolve from their files.
        let snapshot = capture_doc_asset(&reloaded, "PrefabRoom");
        let mut undone = SceneState::new(7);
        undone.prefab_source = reloaded.prefab_source.clone();
        apply_asset_to_scene(&mut undone, &snapshot);
        let door3 = undone
            .runtime
            .handle_by_id(&door_pid)
            .expect("prefab expansion survives an undo snapshot replay");
        // The snapshot carries the live state as an override, so replaying it keeps the open door.
        assert_eq!(undone.runtime.door_is_open(door3), Some(true));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn instantiate_prefab_links_a_sub_scene_and_expands_it_in_the_runtime() {
        let mut editor = EditorState::default();
        let mut scene = SceneState::new(7);
        let first = editor
            .chrome
            .instantiate_prefab(&mut scene, "tests/fixtures/door.scene.ron")
            .expect("first instance");
        assert_eq!(first, "door_1");
        let door1 =
            crate::scene::runtime::PersistentId::new(vec!["door_1".to_owned()], "door_body");
        assert!(scene.runtime.handle_by_id(&door1).is_some());
        assert_eq!(
            scene.prefab_doc.as_ref().map(|d| d.sub_scenes.len()),
            Some(1),
            "the link lives in the document, not in flattened entities"
        );
        assert!(
            scene
                .runtime
                .to_scene_asset("x".into(), None, None)
                .entities
                .iter()
                .all(|e| !e.id.contains("door_1"))
        );

        let second = editor
            .chrome
            .instantiate_prefab(&mut scene, "tests/fixtures/door.scene.ron")
            .expect("second instance");
        assert_eq!(second, "door_2");
        assert!(scene.runtime.handle_by_id(&door1).is_some());
        let door2 =
            crate::scene::runtime::PersistentId::new(vec!["door_2".to_owned()], "door_body");
        assert!(scene.runtime.handle_by_id(&door2).is_some());
        // The edited document round-trips both links.
        let saved = build_scene_asset(&scene, "untitled", true);
        let ids: Vec<&str> = saved
            .sub_scenes
            .iter()
            .map(|s| s.instance_id.as_str())
            .collect();
        assert_eq!(ids, vec!["door_1", "door_2"]);
    }

    #[test]
    fn prefab_edits_are_saved_as_field_overrides_only_where_values_differ() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = format!("target/verugeng_prefab_ov_{nanos}");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(
            "tests/fixtures/button.scene.ron",
            format!("{dir}/button.scene.ron"),
        )
        .unwrap();
        std::fs::copy(
            "tests/fixtures/door.scene.ron",
            format!("{dir}/door.scene.ron"),
        )
        .unwrap();
        let room = format!(
            r#"(
            name: "OverrideRoom",
            sub_scenes: [
                (instance_id: "main_door", path: "res://{dir}/door.scene.ron", transform: (position: (4.0, 0.0, 0.0))),
                (
                    instance_id: "side_door",
                    path: "res://{dir}/door.scene.ron",
                    transform: (position: (-4.0, 0.0, 0.0)),
                    overrides: [ (target_id: "door_body", field: "door.open", value: Bool(true)) ],
                ),
                (instance_id: "wall_btn", path: "res://{dir}/button.scene.ron", transform: (position: (3.2, 0.0, 0.5))),
            ],
            connections: [
                (source_id: "wall_btn/btn_switch", signal: "pressed", target_id: "main_door/door_body", slot: "open"),
            ],
        )"#
        );
        let room_path = format!("{dir}/room.scene.ron");
        std::fs::write(&room_path, &room).unwrap();

        let pid = |inst: &str, local: &str| {
            crate::scene::runtime::PersistentId::new(vec![inst.to_owned()], local)
        };
        let mut scene = SceneState::new(7);
        let mut chrome = EngineChromeState::default();
        chrome.load_scene_from_path(&room_path, &mut scene);

        // Nothing was edited yet: only the override the file already declared differs.
        let live = scene.runtime.collect_prefab_overrides();
        assert_eq!(live.len(), 1, "{live:?}");
        assert_eq!(live[0].0, "side_door");
        assert_eq!(live[0].2, "door.open");
        assert_eq!(live[0].3, crate::scene::asset::OverrideValue::Bool(true));

        // Open the main door through the scene connection.
        let btn = scene
            .runtime
            .handle_by_id(&pid("wall_btn", "btn_switch"))
            .unwrap();
        let mut queue = crate::scene::runtime::EventQueue::default();
        queue.emit(btn, "pressed");
        queue.flush(&mut scene.runtime);
        let main_door_body = scene
            .runtime
            .handle_by_id(&pid("main_door", "door_body"))
            .unwrap();
        assert_eq!(scene.runtime.door_is_open(main_door_body), Some(true));

        assert!(chrome.save_active_scene(&scene, None));
        let saved =
            SceneAsset::from_ron_str(&std::fs::read_to_string(&room_path).unwrap()).unwrap();
        let inst = |id: &str| {
            saved
                .sub_scenes
                .iter()
                .find(|s| s.instance_id == id)
                .unwrap()
        };
        let main_ov = &inst("main_door").overrides;
        assert_eq!(main_ov.len(), 1, "only door.open changed: {main_ov:?}");
        assert!(main_ov.iter().any(|o| o.target_id == "door_body"
            && o.field == "door.open"
            && o.value == crate::scene::asset::OverrideValue::Bool(true)));
        assert_eq!(inst("side_door").overrides.len(), 1);
        assert!(
            inst("wall_btn").overrides.is_empty(),
            "untouched prefab writes no override"
        );

        // Reopening reproduces the edited state from the overrides alone.
        let mut reloaded = SceneState::new(7);
        let mut chrome2 = EngineChromeState::default();
        chrome2.load_scene_from_path(&room_path, &mut reloaded);
        let door = reloaded
            .runtime
            .handle_by_id(&pid("main_door", "door_body"))
            .unwrap();
        assert_eq!(reloaded.runtime.door_is_open(door), Some(true));
        let side = reloaded
            .runtime
            .handle_by_id(&pid("side_door", "door_body"))
            .unwrap();
        assert_eq!(reloaded.runtime.door_is_open(side), Some(true));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn deleting_nodes_respects_prefab_ownership() {
        let mut editor = EditorState::default();
        let mut scene = SceneState::new(7);
        let inst = editor
            .chrome
            .instantiate_prefab(&mut scene, "tests/fixtures/door.scene.ron")
            .expect("instance");
        let pid = |local: &str| crate::scene::runtime::PersistentId::new(vec![inst.clone()], local);
        let part = scene.runtime.handle_by_id(&pid("door_body")).unwrap();

        // A prefab-owned part cannot be deleted on its own: it would return on the next load.
        assert!(editor.chrome.delete_node(&mut scene, part).is_none());
        assert!(scene.runtime.is_alive(part));
        assert!(
            editor
                .chrome
                .logs
                .last()
                .unwrap()
                .message
                .contains("prefab instance"),
            "log must explain why nothing was deleted"
        );

        // A connection that pointed into the instance goes away with it.
        scene
            .prefab_doc
            .as_mut()
            .unwrap()
            .connections
            .push(crate::scene::asset::ConnectionDef {
                source_id: format!("{inst}/door_body"),
                signal: "pressed".into(),
                target_id: format!("{inst}/door_body"),
                slot: "open".into(),
            });

        let root = scene.runtime.handle_by_id(&pid("__root__")).unwrap();
        let msg = editor
            .chrome
            .delete_node(&mut scene, root)
            .expect("instance root removes the link");
        assert!(msg.contains("Removed prefab instance"), "{msg}");
        assert!(scene.prefab_doc.is_none(), "no prefab links left");
        assert!(scene.runtime.handle_by_id(&pid("door_body")).is_none());
        assert!(scene.runtime.handle_by_id(&pid("__root__")).is_none());
    }

    #[test]
    fn duplicating_a_prefab_instance_root_copies_the_link_and_offsets_it() {
        let mut editor = EditorState::default();
        let mut scene = SceneState::new(7);
        let inst = editor
            .chrome
            .instantiate_prefab(&mut scene, "tests/fixtures/door.scene.ron")
            .unwrap();
        let pid = |i: &str, local: &str| {
            crate::scene::runtime::PersistentId::new(vec![i.to_owned()], local)
        };
        let root = scene.runtime.handle_by_id(&pid(&inst, "__root__")).unwrap();
        let msg = editor
            .chrome
            .duplicate_node(&mut scene, root)
            .expect("instance duplicated");
        assert!(msg.contains("door_2"), "{msg}");
        assert_eq!(scene.prefab_doc.as_ref().unwrap().sub_scenes.len(), 2);
        assert!(
            scene
                .runtime
                .handle_by_id(&pid("door_2", "door_body"))
                .is_some()
        );
        let a = scene.prefab_doc.as_ref().unwrap().sub_scenes[0].clone();
        let b = scene.prefab_doc.as_ref().unwrap().sub_scenes[1].clone();
        assert_eq!(a.path, b.path);
        assert!((b.transform.position[0] - a.transform.position[0] - 2.0).abs() < 1e-6);

        // A part inside the prefab cannot be duplicated on its own, a plain node still can.
        let part = scene
            .runtime
            .handle_by_id(&pid("door_1", "door_body"))
            .unwrap();
        assert!(editor.chrome.duplicate_node(&mut scene, part).is_none());
        let plain = scene
            .runtime
            .create_entity("Cube", None, TransformData::default());
        assert_eq!(
            editor.chrome.duplicate_node(&mut scene, plain).as_deref(),
            Some("Duplicated node.")
        );
    }

    #[test]
    fn loading_saved_empty_scene_keeps_entities_and_mode() {
        let path = temp_scene_path("empty_roundtrip");
        let mut src_scene = SceneState::new(7);
        src_scene.environment_mode = EnvironmentMode::Empty {
            background: EmptyBackground::White,
        };
        let cube = src_scene.runtime.create_entity(
            "Test Cube",
            None,
            TransformData {
                position: [1.0, 2.0, 3.0],
                ..Default::default()
            },
        );
        src_scene
            .runtime
            .set_mesh(cube, Some(crate::scene::asset::PrimitiveKind::Cube));
        src_scene.camera.position = glam::Vec3::new(4.0, 5.0, 6.0);

        let mut chrome = EngineChromeState::default();
        assert!(chrome.save_active_scene(&src_scene, Some(path.clone())));
        let raw = std::fs::read_to_string(&path).unwrap();
        // Saved asset name is derived from the temp filename.
        assert!(raw.contains("\"Test Cube\""));

        let mut dst_scene = SceneState::new(7);
        let mut dst_chrome = EngineChromeState::default();
        dst_chrome.load_scene_from_path(&path, &mut dst_scene);

        assert!(matches!(
            dst_scene.environment_mode,
            EnvironmentMode::Empty {
                background: EmptyBackground::White
            }
        ));
        let roots = dst_scene.runtime.children_of(None);
        assert_eq!(roots.len(), 1);
        assert_eq!(
            dst_scene.runtime.names[roots[0].index as usize],
            "Test Cube"
        );
        assert!((dst_scene.camera.position - glam::Vec3::new(4.0, 5.0, 6.0)).length() < 1e-3);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn switching_tabs_preserves_unsaved_edits_in_both_directions() {
        let mut chrome = EngineChromeState::default();
        let mut scene = SceneState::new(7);
        chrome.sync_document(&scene);
        let cube = scene
            .runtime
            .create_entity("Unsaved Cube", None, TransformData::default());
        scene
            .runtime
            .set_mesh(cube, Some(crate::scene::asset::PrimitiveKind::Cube));
        chrome.sync_document(&scene);
        assert!(chrome.tabs[0].dirty);

        chrome.add_empty_tab(EmptyBackground::Dark, &mut scene);
        assert_eq!(chrome.tabs.len(), 2);
        assert!(scene.runtime.children_of(None).is_empty());

        chrome.switch_tab(0, &mut scene);
        assert_eq!(scene.runtime.children_of(None).len(), 1);
        assert_eq!(scene.runtime.names[0], "Unsaved Cube");
        assert!(chrome.tabs[0].dirty);

        chrome.switch_tab(1, &mut scene);
        assert!(scene.runtime.children_of(None).is_empty());
        assert!(matches!(
            scene.environment_mode,
            EnvironmentMode::Empty {
                background: EmptyBackground::Dark
            }
        ));
    }

    #[test]
    fn undo_redo_restores_runtime_edits_and_tracks_dirty_state() {
        let mut chrome = EngineChromeState::default();
        let mut scene = SceneState::new(7);
        chrome.sync_document(&scene);
        chrome.tabs[0].saved_doc = Some(capture_doc_asset(&scene, &chrome.tabs[0].name));
        chrome.tabs[0].dirty = false;

        let cube = scene
            .runtime
            .create_entity("Cube", None, TransformData::default());
        scene
            .runtime
            .set_mesh(cube, Some(crate::scene::asset::PrimitiveKind::Cube));
        chrome.last_edit_at = None;
        chrome.sync_document(&scene);
        assert!(chrome.tabs[0].dirty);
        assert_eq!(chrome.tabs[0].undo_stack.len(), 1);

        assert!(chrome.undo(&mut scene));
        assert!(scene.runtime.children_of(None).is_empty());
        assert!(!chrome.tabs[0].dirty);
        assert_eq!(chrome.tabs[0].redo_stack.len(), 1);

        assert!(chrome.redo(&mut scene));
        assert_eq!(scene.runtime.children_of(None).len(), 1);
        assert!(chrome.tabs[0].dirty);
    }

    #[test]
    fn save_as_updates_tab_name_path_and_environment_fields() {
        let path = temp_scene_path("save_as_tuning");
        let mut chrome = EngineChromeState::default();
        let mut scene = SceneState::new(7);
        scene.tuning.cloud_coverage_offset = 0.25;
        scene.tuning.fog_height_bias = 12.0;
        scene.tuning.exposure_offset = 0.5;
        scene.dof_enabled = true;
        scene.show_foliage = false;
        scene.season = crate::scene::world::Season::Winter;
        scene.set_weather_immediate(crate::scene::world::WeatherPreset::Snow);
        chrome.sync_document(&scene);

        assert!(chrome.save_active_scene(&scene, Some(path.clone())));
        assert!(
            chrome
                .active_tab()
                .unwrap()
                .name
                .starts_with("verugeng_editor_test_save_as_tuning_")
        );
        assert_eq!(
            chrome.active_tab().unwrap().path.as_deref(),
            Some(path.as_str())
        );
        assert!(!chrome.active_tab().unwrap().dirty);

        let mut loaded_scene = SceneState::new(7);
        let mut loaded_chrome = EngineChromeState::default();
        loaded_chrome.load_scene_from_path(&path, &mut loaded_scene);
        assert!((loaded_scene.tuning.cloud_coverage_offset - 0.25).abs() < 1e-6);
        assert!((loaded_scene.tuning.fog_height_bias - 12.0).abs() < 1e-6);
        assert!((loaded_scene.tuning.exposure_offset - 0.5).abs() < 1e-6);
        assert!(loaded_scene.dof_enabled);
        assert!(!loaded_scene.show_foliage);
        assert_eq!(loaded_scene.season, crate::scene::world::Season::Winter);
        assert_eq!(
            loaded_scene.weather,
            crate::scene::world::WeatherPreset::Snow
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn closing_clean_tab_switches_to_neighbor_document() {
        let mut chrome = EngineChromeState::default();
        let mut scene = SceneState::new(7);
        chrome.sync_document(&scene);
        scene
            .runtime
            .create_entity("Keep", None, TransformData::default());
        chrome.sync_document(&scene);
        chrome.add_empty_tab(EmptyBackground::Dark, &mut scene);
        let empty_idx = chrome.active_tab;
        chrome.switch_tab(0, &mut scene);
        chrome.close_tab(empty_idx, &mut scene);
        assert_eq!(chrome.tabs.len(), 1);
        assert_eq!(scene.runtime.children_of(None).len(), 1);
    }

    #[test]
    fn lab_and_tab_switches_isolate_state_and_preserve_terrain_heights() {
        let mut scene = SceneState::new(7);
        let t_ent = scene
            .runtime
            .create_entity("Terrain", None, TransformData::default());
        scene
            .runtime
            .set_feature(t_ent, Some(crate::scene::runtime::SceneFeature::Terrain));
        let hf = crate::scene::terrain::TerrainHeightField::from_samples(4, 100.0, vec![42.0; 16]);
        scene.set_terrain_heights(hf);
        let mut chrome = EngineChromeState::default();
        chrome.sync_document(&scene);

        chrome.load_scene_from_path("assets/scenes/water_lab.scene.ron", &mut scene);
        assert_eq!(scene.floating_bodies.len(), 3);
        scene.water_debug_mode = 2;

        chrome.load_scene_from_path("assets/scenes/cloth_lab.scene.ron", &mut scene);
        assert!(scene.cloth_sim.is_some());
        assert_eq!(scene.water_debug_mode, 0);
        assert!(scene.floating_bodies.is_empty());

        chrome.load_scene_from_path("assets/scenes/fog_lab.scene.ron", &mut scene);
        assert!(scene.fog_sim.is_some());
        assert!(scene.cloth_sim.is_none());

        chrome.add_empty_tab(EmptyBackground::Dark, &mut scene);
        assert!(scene.fog_sim.is_none());
        assert!(scene.cloth_sim.is_none());
        assert!(scene.cloth_projectile_handles.is_empty());
        assert!(scene.floating_bodies.is_empty());
        assert!(!scene.camera_rig.script_playing);

        // Return to terrain tab: original heightmap is preserved.
        chrome.switch_tab(0, &mut scene);
        assert!((scene.terrain_heights.sample_height_m(0.0, 0.0) - 42.0).abs() < 1e-3);

        // Return to cloth_lab tab: physics simulation is restored.
        let cloth_idx = chrome
            .tabs
            .iter()
            .position(|t| t.name == "cloth_lab")
            .expect("cloth_lab tab exists");
        chrome.switch_tab(cloth_idx, &mut scene);
        assert!(scene.cloth_sim.is_some());
    }

    #[test]
    fn scene_ron_round_trip_and_nan_inf_guards() {
        let mut scene = SceneState::new(7);
        let mut asset = SceneAsset {
            version: 1,
            name: "bad_test".into(),
            environment: Some(EnvironmentSection {
                mode: EnvironmentMode::Procedural,
                time_hours: f64::NAN,
                exposure_ev: f32::INFINITY,
                fog_density: f32::NAN,
                wind_speed: -50.0,
                cloud_coverage_offset: f32::NAN,
                fog_height_bias: f32::NEG_INFINITY,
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
                position: [f32::NAN, 10.0, 0.0],
                rotation_deg: [90.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            }),
            entities: Vec::new(),
            exposed: Vec::new(),
            exposed_signals: Vec::new(),
            exposed_slots: Vec::new(),
            sub_scenes: Vec::new(),
            connections: Vec::new(),
        };
        let _ = &mut asset;
        apply_asset_to_scene(&mut scene, &asset);
        assert!(scene.camera.position.is_finite());
        assert!(scene.camera.pitch_rad.abs() < std::f32::consts::FRAC_PI_2);
        assert!(scene.camera.right().is_finite());
        assert!(scene.tuning.fog_density_scale.is_finite());
        assert!(scene.tuning.exposure_offset.is_finite());
        assert!(scene.tuning.cloud_speed_scale >= 0.0);

        let mut t = TuningParams {
            fog_density_scale: f32::NAN,
            exposure_offset: f32::INFINITY,
            ..Default::default()
        };
        t.clamp_all();
        assert!(t.fog_density_scale.is_finite());
        assert!(t.exposure_offset.is_finite());

        let mut cam = crate::scene::camera::FreeCamera::default();
        let yaw_before = cam.yaw_rad;
        let pitch_before = cam.pitch_rad;
        cam.rotate(f32::NAN, f32::INFINITY);
        assert_eq!(cam.yaw_rad, yaw_before);
        assert_eq!(cam.pitch_rad, pitch_before);

        // Double round-trip of ground-relative PointLight must keep Y constant.
        let mut s2 = SceneState::new(7);
        let hf = crate::scene::terrain::TerrainHeightField::from_samples(2, 100.0, vec![50.0; 4]);
        let light_asset = SceneAsset {
            version: 1,
            name: "light_rt".into(),
            environment: None,
            terrain: None,
            camera: None,
            entities: vec![crate::scene::asset::EntityDef {
                id: "lantern".into(),
                name: "Lantern".into(),
                parent: None,
                components: vec![
                    crate::scene::asset::ComponentData::Transform(TransformData {
                        position: [0.0, 2.0, 0.0],
                        rotation_deg: [0.0; 3],
                        scale: [1.0; 3],
                    }),
                    crate::scene::asset::ComponentData::PointLight {
                        color: [1.0, 0.8, 0.5],
                        intensity: 10.0,
                        radius: 8.0,
                        ground_relative_y: true,
                    },
                ],
            }],
            exposed: Vec::new(),
            exposed_signals: Vec::new(),
            exposed_slots: Vec::new(),
            sub_scenes: Vec::new(),
            connections: Vec::new(),
        };
        s2.runtime = RuntimeScene::from_asset(&light_asset).unwrap();
        s2.set_terrain_heights(hf.clone());
        let h = s2
            .runtime
            .handle_by_id(&crate::scene::runtime::PersistentId::new(
                Vec::new(),
                "lantern",
            ))
            .unwrap();
        let y1 = s2.runtime.local_transforms[h.index as usize].position[1];
        assert!((y1 - 52.0).abs() < 1e-3);

        let rt_asset = s2.runtime.to_scene_asset("light_rt".into(), None, None);
        s2.runtime = RuntimeScene::from_asset(&rt_asset).unwrap();
        s2.set_terrain_heights(hf);
        let h2 = s2
            .runtime
            .handle_by_id(&crate::scene::runtime::PersistentId::new(
                Vec::new(),
                "lantern",
            ))
            .unwrap();
        let y2 = s2.runtime.local_transforms[h2.index as usize].position[1];
        assert!(
            (y2 - 52.0).abs() < 1e-3,
            "ground_relative_y double-added: y1={y1} y2={y2}"
        );
    }

    #[test]
    fn terrain_inspector_edits_persist_across_scene_asset_and_sync() {
        let mut scene = SceneState::new(7);
        let raw = std::fs::read_to_string("assets/scenes/terrain.scene.ron").unwrap();
        let asset = SceneAsset::from_ron_str(&raw).unwrap();
        apply_asset_to_scene(&mut scene, &asset);
        scene.camera_rig.ensure_default_camera(
            scene.camera.position,
            scene.camera.yaw_rad,
            scene.camera.pitch_rad,
            scene.camera.fov_y_rad.to_degrees(),
        );
        let mut chrome = EngineChromeState::default();
        chrome.sync_document(&scene);

        // 1. Main Camera Transform -> SceneState::camera + CameraRig + SceneAsset.
        let cam_h = scene
            .runtime
            .handle_by_id(&crate::scene::runtime::PersistentId::new(
                Vec::new(),
                "main_camera",
            ))
            .expect("main_camera exists");
        inspector::apply_inspector_transform(
            &mut scene,
            cam_h,
            TransformData {
                position: [12.0, 310.0, 380.0],
                rotation_deg: [-15.0, 25.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
        );
        assert!((scene.camera.position - glam::Vec3::new(12.0, 310.0, 380.0)).length() < 1e-3);
        assert!((scene.camera.yaw_rad - 25.0_f32.to_radians()).abs() < 1e-4);
        assert!(
            (scene.camera_rig.active_node().unwrap().position
                - glam::Vec3::new(12.0, 310.0, 380.0))
            .length()
                < 1e-3
        );
        chrome.sync_document(&scene);
        assert!(chrome.active_tab().unwrap().dirty);

        // 2. FFT Water Transform.Y -> terrain.water_level_m + TerrainUniforms.
        let water_h = scene
            .runtime
            .handle_by_id(&crate::scene::runtime::PersistentId::new(
                Vec::new(),
                "fft_water",
            ))
            .expect("fft_water exists");
        inspector::apply_inspector_transform(
            &mut scene,
            water_h,
            TransformData {
                position: [0.0, 210.0, 0.0],
                rotation_deg: [0.0; 3],
                scale: [1.0; 3],
            },
        );
        assert!((scene.terrain.water_level_m - 210.0).abs() < 1e-3);
        let tu = crate::gfx::gpu_types::TerrainUniforms::from_scene(&scene, 2048);
        assert!((tu.detail_params[3] - 210.0).abs() < 1e-3);

        // 3. PointLight Transform + Params -> ShadowUniforms GPU UBO + SceneAsset.
        let light_h = scene
            .runtime
            .handle_by_id(&crate::scene::runtime::PersistentId::new(
                Vec::new(),
                "fg_lantern",
            ))
            .expect("fg_lantern exists");
        inspector::apply_inspector_transform(
            &mut scene,
            light_h,
            TransformData {
                position: [-50.0, 120.0, 200.0],
                rotation_deg: [0.0; 3],
                scale: [1.0; 3],
            },
        );
        inspector::apply_inspector_point_light(
            &mut scene,
            light_h,
            crate::scene::runtime::PointLightState {
                color: [0.2, 0.9, 1.5], // clamped to 1.0
                intensity: 42.0,
                radius: 55.0,
                ground_offset_y: None,
            },
        );
        scene.point_lights_enabled = true;
        let su = crate::gfx::gpu_types::ShadowUniforms::from_scene(&scene, 1920, 1080);
        assert!(
            su.point_lights_col_int
                .iter()
                .any(|c| (c[3] - 42.0).abs() < 1e-3 && (c[2] - 1.0).abs() < 1e-3)
        );
        assert!(
            su.point_lights_pos_rad
                .iter()
                .any(|p| (p[0] + 50.0).abs() < 1e-3 && (p[3] - 55.0).abs() < 1e-3)
        );

        let asset = build_scene_asset(&scene, "terrain", true);
        assert!(asset.entities.iter().any(|e| e.id == "fg_lantern"));

        // 4. Season transition under Rain converts rain to snow immediately.
        scene.set_weather_immediate(crate::scene::world::WeatherPreset::Rain);
        scene.set_season(crate::scene::world::Season::Winter);
        assert_eq!(scene.rain_intensity, 0.0);
        assert!(scene.snow_intensity > 0.0);
    }

    #[test]
    fn engine_mode_contract_truth_table() {
        let mut ed = EditorState {
            editor_mode: true,
            ..EditorState::default()
        };
        assert_eq!(ed.engine_mode(), EngineMode::EditFrozen);
        assert!(!ed.engine_mode().allows_sim());
        assert!(ed.engine_mode().allows_undo_sync());
        assert!(ed.engine_mode().allows_camera_input());

        ed.runtime.live_sim = true;
        assert_eq!(ed.engine_mode(), EngineMode::EditLive);
        assert!(ed.engine_mode().allows_sim());
        assert!(!ed.engine_mode().allows_undo_sync());
        assert!(ed.engine_mode().allows_camera_input());

        ed.editor_mode = false;
        ed.runtime.play_state = PlayState::Playing;
        assert_eq!(ed.engine_mode(), EngineMode::Play);
        assert!(ed.engine_mode().allows_sim());
        assert!(!ed.engine_mode().allows_undo_sync());
        assert!(ed.engine_mode().allows_camera_input());

        ed.runtime.play_state = PlayState::Paused;
        assert_eq!(ed.engine_mode(), EngineMode::Paused);
        assert!(!ed.engine_mode().allows_sim());
        assert!(!ed.engine_mode().allows_undo_sync());
        assert!(!ed.engine_mode().allows_camera_input());
    }

    #[test]
    fn tab_identity_sync_prevents_terrain_fallback_mismatch() {
        let mut scene = SceneState::new(7);
        let mut chrome = EngineChromeState::default();
        crate::scene::presets::setup_preset(
            &mut scene,
            crate::scene::presets::ScenePreset::EmptyScene,
        );
        chrome.sync_active_tab_identity(
            "empty_scene",
            Some("assets/scenes/empty_scene.scene.ron".into()),
            &scene,
        );
        assert_eq!(chrome.active_tab().unwrap().name, "empty_scene");
        assert!(!chrome.active_tab().unwrap().dirty);

        // Loading terrain.scene.ron opens a clean terrain tab without studio_floor/center_marker.
        chrome.load_scene_from_path("assets/scenes/terrain.scene.ron", &mut scene);
        assert_eq!(chrome.active_tab().unwrap().name, "terrain");
        assert!(
            scene
                .runtime
                .has_feature(crate::scene::runtime::SceneFeature::Terrain)
        );
        assert!(
            scene
                .runtime
                .has_feature(crate::scene::runtime::SceneFeature::Water)
        );
        assert!(
            scene
                .runtime
                .has_feature(crate::scene::runtime::SceneFeature::Camera)
        );
        assert!(
            !scene
                .runtime
                .names
                .iter()
                .any(|n| n == "studio_floor" || n == "center_marker")
        );
    }

    #[test]
    fn environment_section_persists_tuning_water_and_gizmo_fields() {
        let mut scene = SceneState::new(11);
        scene.tuning.fog_blur_scale = 0.35;
        scene.tuning.water_ripple_scale = 1.8;
        scene.tuning.water_refl_scale = 0.6;
        scene.water_sim_enabled = true;
        scene.show_camera_gizmos = false;

        let section = environment_from_scene(&scene);
        let mut restored = SceneState::new(11);
        apply_environment_to_scene(&mut restored, &section);

        assert!((restored.tuning.fog_blur_scale - 0.35).abs() < 1e-6);
        assert!((restored.tuning.water_ripple_scale - 1.8).abs() < 1e-6);
        assert!((restored.tuning.water_refl_scale - 0.6).abs() < 1e-6);
        assert!(restored.water_sim_enabled);
        assert!(!restored.show_camera_gizmos);
    }

    #[test]
    fn old_environment_section_ron_uses_defaults_for_new_fields() {
        // A scene written before these fields existed must still deserialize.
        let legacy = r#"(
            mode: Procedural,
            time_hours: 9.5,
            exposure_ev: 0.25,
            fog_density: 1.0,
            wind_speed: 1.0,
        )"#;
        let env: EnvironmentSection =
            ron::from_str(legacy).expect("legacy environment section must parse");
        assert!((env.time_hours - 9.5).abs() < 1e-9);
        assert!((env.fog_blur_scale - 1.0).abs() < 1e-6);
        assert!((env.water_ripple_scale - 1.0).abs() < 1e-6);
        assert!((env.water_refl_scale - 1.0).abs() < 1e-6);
        assert!(!env.water_sim_enabled);
        assert!(env.show_camera_gizmos);
    }
}
