//! Godot-style "Create New Node" modal dialog with Favorites, Recent, Search, categorized Matches, and Description.

use crate::scene::asset::{
    BodyType, Collider3DData, PrimitiveKind, RigidBody3DData, TransformData,
};
use crate::scene::runtime::{EntityHandle, PointLightState, SceneFeature};
use crate::scene::world::SceneState;
use std::path::Path;

use super::EditorState;
use super::theme::{
    ACCENT, BG_CARD, BG_INPUT, BG_PANEL, HAIRLINE, RADIUS_BUTTON, RADIUS_PANEL, SPACE_SM, SPACE_XS,
    TEXT_MUTED, TEXT_ON_ACCENT, TEXT_PRIMARY, TEXT_SECONDARY,
};
use super::widgets::action_button;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeCategory {
    Core,
    Visual,
    Physics,
    Environment,
}

impl NodeCategory {
    pub const ALL: [NodeCategory; 4] = [
        NodeCategory::Core,
        NodeCategory::Visual,
        NodeCategory::Physics,
        NodeCategory::Environment,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Core => "Core",
            Self::Visual => "Visual",
            Self::Physics => "Physics",
            Self::Environment => "Environment",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NodeTemplate {
    pub id: &'static str,
    pub label: &'static str,
    pub category: NodeCategory,
    pub summary: &'static str,
    pub details: &'static str,
    pub singleton_feature: Option<SceneFeature>,
}

pub const NODE_CATALOG: &[NodeTemplate] = &[
    NodeTemplate {
        id: "Node3D",
        label: "Node3D",
        category: NodeCategory::Core,
        summary: "Base 3D transform node.",
        details: "Empty container for grouping and parent-child hierarchies. Attach any component via Inspector.",
        singleton_feature: None,
    },
    NodeTemplate {
        id: "Camera3D",
        label: "Camera3D",
        category: NodeCategory::Core,
        summary: "Scene camera node with FOV, Near, and script rig.",
        details: "Controls viewport framing, Play-mode view, Depth of Field, and CameraScript behaviors.",
        singleton_feature: None,
    },
    NodeTemplate {
        id: "PlayerStart",
        label: "PlayerStart",
        category: NodeCategory::Core,
        summary: "Singleton Play-mode spawn marker.",
        details: "When entering Play mode, the player starts at this transform in Walking mode.",
        singleton_feature: Some(SceneFeature::PlayerStart),
    },
    NodeTemplate {
        id: "Mesh3D",
        label: "Mesh3D",
        category: NodeCategory::Visual,
        summary: "3D primitive mesh with PBR material and auto collider.",
        details: "Supports Cube/Sphere/Plane shapes, Albedo, Roughness, Metallic, and auto Collider3D.",
        singleton_feature: None,
    },
    NodeTemplate {
        id: "PointLight3D",
        label: "PointLight3D",
        category: NodeCategory::Visual,
        summary: "Dynamic omnidirectional 3D point light.",
        details: "Configurable color, intensity, and radius evaluated in HDR terrain, mesh, and water shaders.",
        singleton_feature: None,
    },
    NodeTemplate {
        id: "PhysicsBox3D",
        label: "PhysicsBox3D",
        category: NodeCategory::Physics,
        summary: "Ready-to-drop dynamic physics box.",
        details: "Attaches Mesh3D (Cube), Collider3D (Auto), and RigidBody3D (Dynamic, gravity=1.0).",
        singleton_feature: None,
    },
    NodeTemplate {
        id: "Collider3D",
        label: "Collider3D",
        category: NodeCategory::Physics,
        summary: "Invisible spatial collider or trigger volume.",
        details: "No visual mesh. Use for invisible walls, floor blockers, or trigger zones.",
        singleton_feature: None,
    },
    NodeTemplate {
        id: "RigidBody3D",
        label: "RigidBody3D",
        category: NodeCategory::Physics,
        summary: "Dynamic physics body root node.",
        details: "Drives gravity, drag, and optional buoyancy. Attach child Mesh3D or Collider3D nodes.",
        singleton_feature: None,
    },
    NodeTemplate {
        id: "Sun & Sky",
        label: "Sun & Sky",
        category: NodeCategory::Environment,
        summary: "Procedural atmosphere and solar lighting (singleton).",
        details: "Controls time of day, exposure, season, and weather transitions.",
        singleton_feature: Some(SceneFeature::SunAndSky),
    },
    NodeTemplate {
        id: "Volumetric Clouds",
        label: "Volumetric Clouds",
        category: NodeCategory::Environment,
        summary: "Ray-marched procedural cloud layer (singleton).",
        details: "Controls cloud preset, coverage offset, and wind drift speed.",
        singleton_feature: Some(SceneFeature::Clouds),
    },
    NodeTemplate {
        id: "Volumetric Fog",
        label: "Volumetric Fog",
        category: NodeCategory::Environment,
        summary: "Froxel atmospheric fog volume (singleton).",
        details: "Controls fog density scale and vertical height bias.",
        singleton_feature: Some(SceneFeature::VolumetricFog),
    },
    NodeTemplate {
        id: "FFT Water",
        label: "FFT Water",
        category: NodeCategory::Environment,
        summary: "3-cascade GPU FFT ocean/lake surface (singleton).",
        details: "Controls global water level synced bidirectionally with Transform.Y.",
        singleton_feature: Some(SceneFeature::Water),
    },
    NodeTemplate {
        id: "Terrain & Erosion",
        label: "Terrain & Erosion",
        category: NodeCategory::Environment,
        summary: "Clipmap procedural island terrain (singleton).",
        details: "Controls visibility, wireframe mode, and heightmap collisions.",
        singleton_feature: Some(SceneFeature::Terrain),
    },
    NodeTemplate {
        id: "Foliage",
        label: "Foliage",
        category: NodeCategory::Environment,
        summary: "GPU-scattered trees, shrubs, and grass (singleton).",
        details: "Toggles procedural vegetation rendering across the terrain.",
        singleton_feature: Some(SceneFeature::Foliage),
    },
];

pub fn find_template(id: &str) -> Option<&'static NodeTemplate> {
    NODE_CATALOG.iter().find(|t| t.id == id)
}

pub fn can_spawn_template(tpl: &NodeTemplate, scene: &SceneState) -> bool {
    match tpl.singleton_feature {
        Some(feat) => !scene.runtime.has_feature(feat),
        None => true,
    }
}

pub fn spawn_node_template(
    editor: &mut EditorState,
    scene: &mut SceneState,
    template_id: &str,
) -> Option<EntityHandle> {
    let tpl = find_template(template_id)?;
    if !can_spawn_template(tpl, scene) {
        editor.push_log(format!(
            "Cannot add `{}`: singleton already exists.",
            tpl.label
        ));
        return None;
    }

    let parent = if editor.chrome.add_node_attach_child {
        editor
            .chrome
            .selected_entity
            .filter(|&h| scene.runtime.is_alive(h))
    } else {
        None
    };

    let is_empty = !scene.runtime.has_any_procedural_feature();
    let tr = if parent.is_some() {
        TransformData {
            position: [1.5, 0.0, 0.0],
            ..Default::default()
        }
    } else if is_empty && scene.runtime.children_of(None).is_empty() {
        TransformData {
            position: [0.0, 0.5, 0.0],
            ..Default::default()
        }
    } else {
        let fwd = scene.camera.forward().normalize_or(glam::Vec3::NEG_Z);
        let mut p = scene.camera.position + fwd * 6.0;
        if scene.runtime.has_feature(SceneFeature::Terrain) && !scene.terrain_heights.is_empty() {
            let ground_y = scene.terrain_heights.sample_height_m(p.x, p.z);
            if ground_y.is_finite() {
                p.y = p.y.max(ground_y + 0.5);
            }
        }
        TransformData {
            position: [p.x, p.y, p.z],
            ..Default::default()
        }
    };

    let h = match tpl.id {
        "Node3D" => scene.runtime.create_entity("Node3D", parent, tr),
        "Camera3D" => {
            let h = scene.runtime.create_entity("Camera3D", parent, tr);
            scene.runtime.set_feature(h, Some(SceneFeature::Camera));
            h
        }
        "PlayerStart" => {
            let (h, created) = scene.runtime.ensure_single_player_start("PlayerStart", tr);
            if !created {
                return None;
            }
            h
        }
        "Mesh3D" => {
            let h = scene.runtime.create_entity("Mesh3D", parent, tr);
            scene.runtime.set_mesh(h, Some(PrimitiveKind::Cube));
            h
        }
        "PointLight3D" => {
            let h = scene.runtime.create_entity("PointLight3D", parent, tr);
            scene.runtime.set_point_light(
                h,
                Some(PointLightState {
                    color: [1.0, 0.94, 0.82],
                    intensity: 18.0,
                    radius: 24.0,
                    ground_offset_y: None,
                }),
            );
            scene.point_lights_enabled = true;
            h
        }
        "PhysicsBox3D" => {
            let h = scene.runtime.create_entity("PhysicsBox3D", parent, tr);
            scene.runtime.set_mesh(h, Some(PrimitiveKind::Cube));
            scene.runtime.set_rigid_body(
                h,
                Some(RigidBody3DData {
                    body_type: BodyType::Dynamic,
                    ..Default::default()
                }),
            );
            h
        }
        "Collider3D" => {
            let h = scene.runtime.create_entity("Collider3D", parent, tr);
            scene
                .runtime
                .set_collider(h, Some(Collider3DData::default()));
            h
        }
        "RigidBody3D" => {
            let h = scene.runtime.create_entity("RigidBody3D", parent, tr);
            scene.runtime.set_rigid_body(
                h,
                Some(RigidBody3DData {
                    body_type: BodyType::Dynamic,
                    ..Default::default()
                }),
            );
            h
        }
        _ => {
            let feat = tpl.singleton_feature?;
            let h = scene.runtime.create_entity(tpl.label, parent, tr);
            scene.runtime.set_feature(h, Some(feat));
            h
        }
    };

    editor.chrome.add_node_recent.retain(|&id| id != tpl.id);
    editor.chrome.add_node_recent.insert(0, tpl.id);
    if editor.chrome.add_node_recent.len() > 6 {
        editor.chrome.add_node_recent.truncate(6);
    }
    editor.chrome.selected_entity = Some(h);
    editor.chrome.add_node_menu_open = false;
    editor.push_log(format!("Added {} node.", tpl.label));
    Some(h)
}

pub fn draw_create_node_modal(
    ctx: &egui::Context,
    editor: &mut EditorState,
    scene: &mut SceneState,
) {
    if !editor.chrome.add_node_menu_open {
        return;
    }

    let mut close = false;
    let mut create_id: Option<&'static str> = None;
    let mut create_prefab: Option<String> = None;

    let esc = ctx.input(|i| i.key_pressed(egui::Key::Escape));
    let enter = ctx.input(|i| i.key_pressed(egui::Key::Enter));
    if esc {
        editor.chrome.add_node_menu_open = false;
        return;
    }

    egui::Window::new("Create New Node")
        .collapsible(false)
        .resizable(false)
        .fixed_size([640.0, 500.0])
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .frame(
            egui::Frame::NONE
                .fill(BG_PANEL)
                .stroke(egui::Stroke::new(1.0, HAIRLINE))
                .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
                .inner_margin(egui::Margin::same(SPACE_SM as i8)),
        )
        .show(ctx, |ui| {
            let query = editor.chrome.add_node_search.to_ascii_lowercase();
            let selected_tpl =
                find_template(editor.chrome.add_node_selected).unwrap_or(&NODE_CATALOG[0]);
            let can_create_selected = can_spawn_template(selected_tpl, scene);

            ui.horizontal_top(|ui| {
                // Left column: Favorites & Recent
                ui.allocate_ui_with_layout(
                    egui::vec2(165.0, 396.0),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        ui.label(
                            egui::RichText::new("Favorites:")
                                .size(11.0)
                                .color(TEXT_SECONDARY),
                        );
                        egui::Frame::NONE
                            .fill(BG_CARD)
                            .corner_radius(egui::CornerRadius::same(RADIUS_BUTTON))
                            .inner_margin(egui::Margin::same(SPACE_XS as i8))
                            .show(ui, |ui| {
                                ui.set_min_size(egui::vec2(155.0, 145.0));
                                egui::ScrollArea::vertical()
                                    .id_salt("cnn_fav_scroll")
                                    .max_height(145.0)
                                    .show(ui, |ui| {
                                        for &id in &editor.chrome.add_node_favorites.clone() {
                                            let Some(tpl) = find_template(id) else {
                                                continue;
                                            };
                                            let sel = editor.chrome.add_node_selected == tpl.id;
                                            let ok = can_spawn_template(tpl, scene);
                                            let col = if sel {
                                                TEXT_ON_ACCENT
                                            } else if ok {
                                                TEXT_SECONDARY
                                            } else {
                                                TEXT_MUTED
                                            };
                                            let resp = ui.selectable_label(
                                                sel,
                                                egui::RichText::new(tpl.label)
                                                    .size(11.0)
                                                    .color(col),
                                            );
                                            if resp.clicked() {
                                                editor.chrome.add_node_selected = tpl.id;
                                            }
                                            if resp.double_clicked() && ok {
                                                create_id = Some(tpl.id);
                                            }
                                        }
                                    });
                            });

                        ui.add_space(SPACE_SM);
                        ui.label(
                            egui::RichText::new("Recent:")
                                .size(11.0)
                                .color(TEXT_SECONDARY),
                        );
                        egui::Frame::NONE
                            .fill(BG_CARD)
                            .corner_radius(egui::CornerRadius::same(RADIUS_BUTTON))
                            .inner_margin(egui::Margin::same(SPACE_XS as i8))
                            .show(ui, |ui| {
                                ui.set_min_size(egui::vec2(155.0, 145.0));
                                egui::ScrollArea::vertical()
                                    .id_salt("cnn_recent_scroll")
                                    .max_height(145.0)
                                    .show(ui, |ui| {
                                        if editor.chrome.add_node_recent.is_empty() {
                                            ui.label(
                                                egui::RichText::new("None yet")
                                                    .size(10.5)
                                                    .color(TEXT_MUTED),
                                            );
                                        }
                                        for &id in &editor.chrome.add_node_recent.clone() {
                                            let Some(tpl) = find_template(id) else {
                                                continue;
                                            };
                                            let sel = editor.chrome.add_node_selected == tpl.id;
                                            let ok = can_spawn_template(tpl, scene);
                                            let col = if sel {
                                                TEXT_ON_ACCENT
                                            } else if ok {
                                                TEXT_SECONDARY
                                            } else {
                                                TEXT_MUTED
                                            };
                                            let resp = ui.selectable_label(
                                                sel,
                                                egui::RichText::new(tpl.label)
                                                    .size(11.0)
                                                    .color(col),
                                            );
                                            if resp.clicked() {
                                                editor.chrome.add_node_selected = tpl.id;
                                            }
                                            if resp.double_clicked() && ok {
                                                create_id = Some(tpl.id);
                                            }
                                        }
                                    });
                            });
                    },
                );

                ui.add_space(SPACE_XS);

                // Right column: Search, Matches tree, Description
                ui.allocate_ui_with_layout(
                    egui::vec2(442.0, 396.0),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        ui.label(
                            egui::RichText::new("Search:")
                                .size(11.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.horizontal(|ui| {
                            let sw = (ui.available_width() - 34.0).max(120.0);
                            let resp = ui.add_sized(
                                [sw, 24.0],
                                egui::TextEdit::singleline(&mut editor.chrome.add_node_search)
                                    .hint_text("Filter node types..."),
                            );
                            if editor.chrome.add_node_just_opened {
                                resp.request_focus();
                                editor.chrome.add_node_just_opened = false;
                            }
                            let is_fav =
                                editor.chrome.add_node_favorites.contains(&selected_tpl.id);
                            let star = if is_fav { "★" } else { "☆" };
                            if ui
                                .add_sized([26.0, 24.0], egui::Button::new(star))
                                .on_hover_text("Toggle favorite")
                                .clicked()
                            {
                                if is_fav {
                                    editor
                                        .chrome
                                        .add_node_favorites
                                        .retain(|&id| id != selected_tpl.id);
                                } else {
                                    editor.chrome.add_node_favorites.push(selected_tpl.id);
                                }
                            }
                        });

                        ui.add_space(SPACE_XS);
                        ui.label(
                            egui::RichText::new("Matches:")
                                .size(11.0)
                                .color(TEXT_SECONDARY),
                        );
                        egui::Frame::NONE
                            .fill(BG_INPUT)
                            .corner_radius(egui::CornerRadius::same(RADIUS_BUTTON))
                            .inner_margin(egui::Margin::same(SPACE_XS as i8))
                            .show(ui, |ui| {
                                egui::ScrollArea::vertical()
                                    .id_salt("cnn_matches_scroll")
                                    .max_height(215.0)
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        for cat in NodeCategory::ALL {
                                            let items: Vec<&NodeTemplate> = NODE_CATALOG
                                                .iter()
                                                .filter(|t| t.category == cat)
                                                .filter(|t| {
                                                    query.is_empty()
                                                        || t.label
                                                            .to_ascii_lowercase()
                                                            .contains(&query)
                                                        || t.summary
                                                            .to_ascii_lowercase()
                                                            .contains(&query)
                                                })
                                                .collect();
                                            if items.is_empty() {
                                                continue;
                                            }
                                            egui::CollapsingHeader::new(
                                                egui::RichText::new(cat.label())
                                                    .strong()
                                                    .size(11.0)
                                                    .color(TEXT_PRIMARY),
                                            )
                                            .default_open(true)
                                            .show(
                                                ui,
                                                |ui| {
                                                    for tpl in items {
                                                        let sel = editor.chrome.add_node_selected
                                                            == tpl.id;
                                                        let ok = can_spawn_template(tpl, scene);
                                                        let text = if ok {
                                                            tpl.label.to_string()
                                                        } else {
                                                            format!("{} (exists)", tpl.label)
                                                        };
                                                        let col = if sel {
                                                            TEXT_ON_ACCENT
                                                        } else if ok {
                                                            TEXT_PRIMARY
                                                        } else {
                                                            TEXT_MUTED
                                                        };
                                                        let resp = ui.selectable_label(
                                                            sel,
                                                            egui::RichText::new(text)
                                                                .size(11.5)
                                                                .color(col),
                                                        );
                                                        if resp.clicked() {
                                                            editor.chrome.add_node_selected =
                                                                tpl.id;
                                                        }
                                                        if resp.double_clicked() && ok {
                                                            create_id = Some(tpl.id);
                                                        }
                                                    }
                                                },
                                            );
                                        }
                                    });
                            });

                        ui.add_space(SPACE_XS);
                        ui.label(
                            egui::RichText::new("Description:")
                                .size(11.0)
                                .color(TEXT_SECONDARY),
                        );
                        egui::Frame::NONE
                            .fill(BG_CARD)
                            .corner_radius(egui::CornerRadius::same(RADIUS_BUTTON))
                            .inner_margin(egui::Margin::same(SPACE_SM as i8))
                            .show(ui, |ui| {
                                ui.set_width(422.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(selected_tpl.label)
                                            .strong()
                                            .size(11.5)
                                            .color(ACCENT),
                                    );
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "<{}>",
                                            selected_tpl.category.label()
                                        ))
                                        .monospace()
                                        .size(10.5)
                                        .color(TEXT_MUTED),
                                    );
                                });
                                ui.label(
                                    egui::RichText::new(selected_tpl.summary)
                                        .strong()
                                        .size(11.0)
                                        .color(TEXT_PRIMARY),
                                );
                                ui.label(
                                    egui::RichText::new(selected_tpl.details)
                                        .size(10.5)
                                        .color(TEXT_SECONDARY),
                                );
                            });
                    },
                );
            });

            ui.add_space(SPACE_XS);
            ui.separator();
            let prefabs = editor.chrome.prefab_candidates();
            if !prefabs.is_empty() {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Prefab:")
                            .size(11.0)
                            .color(TEXT_SECONDARY),
                    );
                    egui::ScrollArea::horizontal()
                        .id_salt("cnn_prefab_row")
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                for path in &prefabs {
                                    let label = Path::new(path)
                                        .file_name()
                                        .map(|n| n.to_string_lossy().replace(".scene.ron", ""))
                                        .unwrap_or_else(|| path.clone());
                                    if ui
                                        .button(egui::RichText::new(label).size(11.0))
                                        .on_hover_text(format!("Instance {path} as a sub-scene"))
                                        .clicked()
                                    {
                                        create_prefab = Some(path.clone());
                                    }
                                }
                            });
                        });
                });
                ui.separator();
            }
            ui.horizontal(|ui| {
                if let Some(sel) = editor
                    .chrome
                    .selected_entity
                    .filter(|&h| scene.runtime.is_alive(h))
                {
                    let parent_name = scene
                        .runtime
                        .names
                        .get(sel.index as usize)
                        .cloned()
                        .unwrap_or_else(|| "Selected".into());
                    ui.checkbox(
                        &mut editor.chrome.add_node_attach_child,
                        format!("Attach as child of {parent_name}"),
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if action_button(ui, "Cancel", false, 84.0).clicked() {
                        close = true;
                    }
                    if ui
                        .add_enabled(
                            can_create_selected,
                            egui::Button::new("Create").min_size(egui::vec2(84.0, 24.0)),
                        )
                        .clicked()
                    {
                        create_id = Some(selected_tpl.id);
                    }
                });
            });

            if enter && can_create_selected {
                create_id = Some(selected_tpl.id);
            }
        });

    if let Some(path) = create_prefab {
        editor.chrome.instantiate_prefab(scene, &path);
        editor.chrome.add_node_menu_open = false;
    } else if let Some(id) = create_id {
        spawn_node_template(editor, scene, id);
    } else if close {
        editor.chrome.add_node_menu_open = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_node_modal_spawns_templates_and_enforces_singletons() {
        let mut editor = EditorState::default();
        let mut scene = SceneState::new(7);

        let mesh_h = spawn_node_template(&mut editor, &mut scene, "Mesh3D").unwrap();
        assert_eq!(
            scene.runtime.meshes[mesh_h.index as usize],
            Some(PrimitiveKind::Cube)
        );
        assert!(scene.runtime.colliders[mesh_h.index as usize].is_some());

        let box_h = spawn_node_template(&mut editor, &mut scene, "PhysicsBox3D").unwrap();
        assert_eq!(
            scene.runtime.rigid_bodies[box_h.index as usize]
                .unwrap()
                .body_type,
            BodyType::Dynamic
        );

        editor.chrome.selected_entity = Some(box_h);
        editor.chrome.add_node_attach_child = true;
        let col_h = spawn_node_template(&mut editor, &mut scene, "Collider3D").unwrap();
        assert_eq!(scene.runtime.parents[col_h.index as usize], Some(box_h));
        assert_eq!(editor.chrome.add_node_recent[0], "Collider3D");

        // Singleton Terrain & Erosion can only be added once.
        assert!(spawn_node_template(&mut editor, &mut scene, "Terrain & Erosion").is_some());
        assert!(spawn_node_template(&mut editor, &mut scene, "Terrain & Erosion").is_none());
    }
}
