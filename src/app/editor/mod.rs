//! Modular native `egui` Editor for Verugeng (split into panel submodules).

pub mod bottom_panel;
pub mod inspector;
pub mod left_panel;
pub mod theme;
pub mod top_bar;
pub mod viewport;
pub mod widgets;

use std::path::Path;

use crate::gfx::vulkan::hud::GpuPassTimings;
use crate::scene::asset::{
    EmptyBackground, EnvironmentMode, EnvironmentSection, PrimitiveKind, SceneAsset,
    TerrainSection, TransformData,
};
use crate::scene::runtime::{EntityHandle, RuntimeScene};
use crate::scene::world::SceneState;

pub use self::theme::apply_editor_theme;

pub const DEFAULT_TERRAIN_SCENE_PATH: &str = "assets/scenes/terrain.scene.ron";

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
            tabs: vec![SceneTab {
                name: "terrain".to_string(),
                path: Some(DEFAULT_TERRAIN_SCENE_PATH.to_string()),
                mode: EnvironmentMode::Procedural,
            }],
            active_tab: 0,
            logs: vec!["Ready.".to_string()],
        };
        c.refresh_fs_cache();
        c
    }
}

impl EngineChromeState {
    pub fn push_log(&mut self, msg: impl Into<String>) {
        self.logs.push(msg.into());
        if self.logs.len() > 32 {
            let overflow = self.logs.len() - 32;
            self.logs.drain(0..overflow);
        }
    }

    pub fn refresh_fs_cache(&mut self) {
        self.fs_cache = ["assets", "shaders", "presets"]
            .into_iter()
            .filter_map(|root| left_panel::scan_dir(Path::new(root), 0, 2))
            .collect();
    }

    pub fn add_empty_tab(&mut self, background: EmptyBackground, scene: &mut SceneState) {
        let mode = EnvironmentMode::Empty { background };
        self.tabs.push(SceneTab {
            name: "untitled".to_string(),
            path: None,
            mode,
        });
        self.active_tab = self.tabs.len() - 1;
        apply_tab_mode(self, scene, mode);
    }

    pub fn switch_tab(&mut self, index: usize, scene: &mut SceneState) {
        if let Some(tab) = self.tabs.get(index) {
            let mode = tab.mode;
            self.active_tab = index;
            apply_tab_mode(self, scene, mode);
        }
    }

    pub fn close_tab(&mut self, index: usize, scene: &mut SceneState) {
        if self.tabs.len() <= 1 || index >= self.tabs.len() {
            return;
        }
        self.tabs.remove(index);
        if self.active_tab >= self.tabs.len() {
            self.active_tab = self.tabs.len() - 1;
        }
        let mode = self.tabs[self.active_tab].mode;
        apply_tab_mode(self, scene, mode);
    }

    pub fn save_active_scene(&mut self, scene: &SceneState, path_override: Option<String>) {
        let tab = match self.tabs.get_mut(self.active_tab) {
            Some(t) => t,
            None => return,
        };
        let target_path = path_override
            .or_else(|| tab.path.clone())
            .unwrap_or_else(|| format!("assets/scenes/{}.scene.ron", tab.name));
        let terrain_sec = if matches!(scene.environment_mode, EnvironmentMode::Procedural) {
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
        };
        let cam_tr = Some(TransformData {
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
            .to_scene_asset(tab.name.clone(), terrain_sec, cam_tr);
        asset.environment = Some(EnvironmentSection {
            mode: scene.environment_mode,
            time_hours: scene.time_of_day_hours,
            exposure_ev: scene.tuning.exposure_offset,
            fog_density: scene.tuning.fog_density_scale,
            wind_speed: scene.tuning.cloud_speed_scale,
        });
        if let Some(parent) = Path::new(&target_path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match asset
            .to_ron_string()
            .map_err(|e| e.to_string())
            .and_then(|s| std::fs::write(&target_path, s).map_err(|e| e.to_string()))
        {
            Ok(()) => {
                tab.path = Some(target_path.clone());
                self.push_log(format!("Saved {target_path}"));
            }
            Err(e) => {
                self.push_log(format!("Save failed: {e}"));
            }
        }
    }

    pub fn load_scene_from_path(&mut self, path: &str, scene: &mut SceneState) {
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
        let mode = asset
            .environment
            .as_ref()
            .map(|e| e.mode)
            .unwrap_or(EnvironmentMode::Procedural);
        if let Some(env) = asset.environment.as_ref() {
            scene.set_time_of_day(env.time_hours);
            scene.tuning.exposure_offset = env.exposure_ev;
            scene.tuning.fog_density_scale = env.fog_density;
            scene.tuning.cloud_speed_scale = env.wind_speed;
        }
        if matches!(mode, EnvironmentMode::Procedural) {
            scene.apply_terrain_scene_asset(&asset);
        } else if let Ok(rt) = RuntimeScene::from_asset(&asset) {
            scene.runtime = rt;
        }
        chrome_select_none(self);
        if let Some(cam) = asset.camera {
            scene.camera.position = glam::Vec3::from(cam.position);
            scene.camera.pitch_rad = cam.rotation_deg[0].to_radians();
            scene.camera.yaw_rad = cam.rotation_deg[1].to_radians();
        }
        self.tabs.push(SceneTab {
            name: asset.name,
            path: Some(path.to_string()),
            mode,
        });
        self.active_tab = self.tabs.len() - 1;
        apply_tab_mode(self, scene, mode);
        self.push_log(format!("Opened {path}"));
    }
}

fn apply_tab_mode(chrome: &mut EngineChromeState, scene: &mut SceneState, mode: EnvironmentMode) {
    scene.environment_mode = mode;
    scene.tree_lab_mode = false;
    if let Some(tab) = chrome.tabs.get_mut(chrome.active_tab) {
        tab.mode = mode;
    }
    match mode {
        EnvironmentMode::Procedural => {
            if matches!(
                chrome.selected,
                HierarchyNode::Environment | HierarchyNode::TestCube
            ) {
                chrome.selected = HierarchyNode::SunAndSky;
            }
        }
        EnvironmentMode::Empty { .. } => {
            let pos = glam::Vec3::new(5.5, 4.0, 6.5);
            let target = glam::Vec3::new(0.0, 0.5, 0.0);
            let to_target = (target - pos).normalize();
            scene.camera.position = pos;
            scene.camera.yaw_rad = to_target.x.atan2(-to_target.z);
            scene.camera.pitch_rad = to_target.y.clamp(-1.0, 1.0).asin();
            scene.runtime = RuntimeScene::default();
            let cube = scene.runtime.create_entity(
                "Test Cube",
                None,
                TransformData {
                    position: [0.0, 0.5, 0.0],
                    ..Default::default()
                },
            );
            scene.runtime.set_mesh(cube, Some(PrimitiveKind::Cube));
            chrome.selected_entity = None;
            if !matches!(
                chrome.selected,
                HierarchyNode::Environment | HierarchyNode::Camera
            ) {
                chrome.selected = HierarchyNode::Environment;
            }
        }
    }
}

fn chrome_select_none(chrome: &mut EngineChromeState) {
    chrome.selected_entity = None;
}

/// Layer 3: Runtime & viewport overlay state (Play/Pause/Stop + cursor lock + view menu).
/// Layer 2 (World/Scene data) lives exclusively in `crate::scene::world::SceneState`.
#[derive(Debug, Clone, Default)]
pub struct RuntimeOverlayState {
    pub play_state: PlayState,
    pub mouse_locked: bool,
    pub perspective_menu_open: bool,
}

#[derive(Debug, Clone, Default)]
pub struct EditorState {
    pub editor_mode: bool,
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

pub fn draw_editor_ui(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    metrics: &EditorMetrics,
) -> EditorActions {
    let ctx = ui.ctx().clone();
    let mut actions = EditorActions::default();

    if !editor.editor_mode {
        if scene.show_hud {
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
                                ui.label(
                                    egui::RichText::new("Playing — ESC releases mouse")
                                        .size(11.5)
                                        .color(theme::TEXT_PRIMARY),
                                );
                                if widgets::action_button(ui, "Stop", false, 48.0).clicked() {
                                    editor.runtime.play_state = PlayState::Editing;
                                    actions.stop_play = true;
                                }
                            });
                        });
                });
        }
        return actions;
    }

    top_bar::draw_top_bar(ui, editor, scene, metrics, &mut actions);
    bottom_panel::draw_bottom_panel(ui, editor, scene, metrics);
    left_panel::draw_left_panel(ui, editor, scene);
    inspector::draw_inspector_panel(ui, editor, scene, metrics);
    viewport::draw_runtime_viewport_overlay(&ctx, &mut editor.runtime, scene, &mut actions);
    actions
}

#[cfg(test)]
mod tests {
    use super::widgets::{format_hhmm, parse_hhmm};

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
}
