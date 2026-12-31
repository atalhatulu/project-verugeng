//! Modular native `egui` Editor for Verugeng (split into panel submodules).

pub mod bottom_panel;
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
    pub add_node_menu_open: bool,
    pub force_open_scene_menu: bool,
    pub tabs: Vec<SceneTab>,
    pub active_tab: usize,
    pub logs: Vec<String>,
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
            add_node_menu_open: false,
            force_open_scene_menu: false,
            tabs: vec![SceneTab::new(
                "terrain".to_string(),
                Some(DEFAULT_TERRAIN_SCENE_PATH.to_string()),
                EnvironmentMode::Procedural,
            )],
            active_tab: 0,
            logs: vec!["Ready.".to_string()],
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
    }
}

pub fn apply_environment_to_scene(scene: &mut SceneState, env: &EnvironmentSection) {
    scene.environment_mode = env.mode;
    scene.set_time_of_day(env.time_hours);
    scene.tuning.exposure_offset = env.exposure_ev;
    scene.tuning.fog_density_scale = env.fog_density;
    scene.tuning.cloud_speed_scale = env.wind_speed;
    scene.tuning.cloud_coverage_offset = env.cloud_coverage_offset;
    scene.tuning.fog_height_bias = env.fog_height_bias;
    scene.cloud_preset = env.cloud_preset;
    scene.season = env.season;
    scene.set_weather_immediate(env.weather);
    scene.dof_enabled = env.dof_enabled;
    scene.show_terrain = env.show_terrain;
    scene.show_foliage = env.show_foliage;
    scene.point_lights_enabled = env.point_lights_enabled;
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
    let mut asset = scene
        .runtime
        .to_scene_asset(name.to_string(), terrain_section_from_scene(scene), cam_tr);
    asset.environment = Some(environment_from_scene(scene));
    // Editor currently owns only runtime tables; sub-scenes/connections are flattened on save.
    asset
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
    match RuntimeScene::from_asset(asset) {
        Ok(rt) => scene.runtime = rt,
        Err(err) => {
            log::warn!("scene asset has invalid runtime references: {err}");
            scene.runtime = RuntimeScene::default();
        }
    }
    scene.hovered_light = None;
    scene.held_light = None;
    scene.tree_lab_mode = false;
    if asset.name == "water_lab" {
        scene.attach_floating_bodies_from_runtime([-40.0, 258.0]);
    } else {
        scene.clear_water_lab();
    }
    if let Some(cam) = asset.camera.as_ref() {
        scene.camera.position = glam::Vec3::from(cam.position);
        scene.camera.pitch_rad = cam.rotation_deg[0].to_radians();
        scene.camera.yaw_rad = cam.rotation_deg[1].to_radians();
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
        self.logs.push(msg.into());
        if self.logs.len() > 32 {
            let overflow = self.logs.len() - 32;
            self.logs.drain(0..overflow);
        }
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
        } else if self
            .last_undo_record_at
            .is_some_and(|t| now.duration_since(t) > UNDO_RECORD_DELAY && !tab.undo_stack.is_empty())
        {
            // Keep coalescing continuous drags/slider edits into one history step.
        }
        tab.redo_stack.clear();
        tab.last_doc = Some(current.clone());
        tab.dirty = tab.saved_doc.as_deref() != Some(&*current);
        self.last_edit_at = Some(now);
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
        scene.clear_water_lab();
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

    pub fn save_active_scene(
        &mut self,
        scene: &SceneState,
        path_override: Option<String>,
    ) -> bool {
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

    pub fn save_tab(&mut self, index: usize, scene: &SceneState, path_override: Option<String>) -> bool {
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

    pub fn load_scene_from_path(&mut self, path: &str, scene: &mut SceneState) {
        if let Some(existing) = self
            .tabs
            .iter()
            .position(|t| t.path.as_deref() == Some(path))
        {
            self.switch_tab(existing, scene);
            return;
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
#[derive(Debug, Clone, Default)]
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
    pub gizmo_dragging_axis: Option<usize>,
    pub gizmo_drag_start: Option<TransformData>,
    pub gizmo_drag_world_origin: Option<glam::Vec3>,
    pub gizmo_drag_accum: f32,
}

#[derive(Debug, Clone, Default)]
pub struct EditorState {
    pub editor_mode: bool,
    pub workbench: workbench::WorkbenchUiState,
    pub chrome: EngineChromeState,
    pub runtime: RuntimeOverlayState,
}

impl EditorState {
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
    pub quit_requested: bool,
}

pub struct EditorMetrics {
    pub fps: f32,
    pub frame_ms: f32,
    pub vram_used_mib: f64,
    pub vram_budget_mib: u64,
    pub gpu_timings: GpuPassTimings,
    pub asset_tris: [u32; 7],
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

pub fn handle_shortcuts(
    ctx: &egui::Context,
    editor: &mut EditorState,
    scene: &mut SceneState,
) {
    if !editor.editor_mode || ctx.egui_wants_keyboard_input() {
        return;
    }
    let (cmd, shift, save, undo, redo, dup, del, focus, tool) = ctx.input(|i| {
        let tool = if i.key_pressed(egui::Key::Num0) {
            Some(GizmoMode::All)
        } else if i.key_pressed(egui::Key::Num1) {
            Some(GizmoMode::Translate)
        } else if i.key_pressed(egui::Key::Num2) {
            Some(GizmoMode::Rotate)
        } else if i.key_pressed(egui::Key::Num3) {
            Some(GizmoMode::Scale)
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
            i.key_pressed(egui::Key::Delete),
            i.key_pressed(egui::Key::F),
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
            editor.chrome.save_as_path =
                Some(format!("assets/scenes/{name}_copy.scene.ron"));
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
            && let Some(copy) = scene.runtime.duplicate_entity(handle)
        {
            editor.chrome.selected_entity = Some(copy);
            editor.push_log("Duplicated node.");
        }
    } else if del && !cmd {
        if let Some(handle) = editor.chrome.selected_entity
            && scene.runtime.is_alive(handle)
        {
            scene.runtime.delete_entity(handle);
            editor.chrome.selected_entity = None;
            editor.push_log("Deleted node.");
        }
    } else if focus && !cmd {
        if let Some(handle) = editor.chrome.selected_entity {
            focus_camera_on_entity(scene, handle);
        }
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
                ui.add(
                    egui::TextEdit::singleline(&mut path).desired_width(380.0),
                );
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
                                    if widgets::action_button(ui, "Resume", false, 58.0)
                                        .clicked()
                                    {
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
                                    egui::RichText::new("Low FPS Watchdog (<4 FPS) — Simulation Paused")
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
    top_bar::draw_top_bar(ui, editor, scene, metrics, &mut actions);
    bottom_panel::draw_bottom_panel(ui, editor, scene, metrics);
    left_panel::draw_left_panel(ui, editor, scene);
    inspector::draw_inspector_panel(ui, editor, scene, metrics);
    let screen = ctx.content_rect();
    let vp_rect = egui::Rect::from_min_max(
        egui::pos2(screen.left() + 240.0, screen.top() + 36.0),
        egui::pos2(screen.right() - 290.0, screen.bottom() - 44.0),
    );
    workbench::draw_workbench_overlays(&ctx, &editor.workbench, scene, metrics, vp_rect);
    viewport::draw_runtime_viewport_overlay(
        &ctx,
        &mut editor.runtime,
        scene,
        editor.chrome.selected_entity,
        &mut actions,
    );
    draw_editor_dialogs(&ctx, editor, scene);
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
        assert_eq!(dst_scene.runtime.names[roots[0].index as usize], "Test Cube");
        assert!(
            (dst_scene.camera.position - glam::Vec3::new(4.0, 5.0, 6.0)).length() < 1e-3
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn switching_tabs_preserves_unsaved_edits_in_both_directions() {
        let mut chrome = EngineChromeState::default();
        let mut scene = SceneState::new(7);
        chrome.sync_document(&scene);
        let cube = scene.runtime.create_entity(
            "Unsaved Cube",
            None,
            TransformData::default(),
        );
        scene.runtime.set_mesh(cube, Some(crate::scene::asset::PrimitiveKind::Cube));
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
        scene.runtime.set_mesh(cube, Some(crate::scene::asset::PrimitiveKind::Cube));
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
        assert!(chrome.active_tab().unwrap().name.starts_with("verugeng_editor_test_save_as_tuning_"));
        assert_eq!(chrome.active_tab().unwrap().path.as_deref(), Some(path.as_str()));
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
        assert_eq!(loaded_scene.weather, crate::scene::world::WeatherPreset::Snow);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn closing_clean_tab_switches_to_neighbor_document() {
        let mut chrome = EngineChromeState::default();
        let mut scene = SceneState::new(7);
        chrome.sync_document(&scene);
        scene.runtime.create_entity("Keep", None, TransformData::default());
        chrome.sync_document(&scene);
        chrome.add_empty_tab(EmptyBackground::Dark, &mut scene);
        let empty_idx = chrome.active_tab;
        chrome.switch_tab(0, &mut scene);
        chrome.close_tab(empty_idx, &mut scene);
        assert_eq!(chrome.tabs.len(), 1);
        assert_eq!(scene.runtime.children_of(None).len(), 1);
    }
}
