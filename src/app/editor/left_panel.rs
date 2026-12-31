//! Left dock column: two separate floating boxes for `Scene` and `FileSystem`.

use std::path::Path;

use crate::scene::asset::{PrimitiveKind, TransformData};
use crate::scene::runtime::{EntityHandle, PointLightState, SceneFeature};
use crate::scene::world::SceneState;

use super::theme::{
    ACCENT, BG_CANVAS, BG_CARD, BG_PANEL, RADIUS_PANEL, SPACE_SM, SPACE_XS, TEXT_MUTED,
    TEXT_ON_ACCENT, TEXT_PRIMARY, TEXT_SECONDARY,
};
use super::widgets::{action_button, draw_fs_icon, draw_node_icon, filter_input};
use super::{EditorState, FsEntry, HierarchyNode, focus_camera_on_entity};

pub fn scan_dir(path: &Path, depth: usize, max_depth: usize) -> Option<FsEntry> {
    if !path.exists() {
        return None;
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| path.to_string_lossy().to_string());
    let is_dir = path.is_dir();
    let mut children = Vec::new();
    if is_dir
        && depth < max_depth
        && let Ok(entries) = std::fs::read_dir(path)
    {
        for entry in entries.flatten() {
            if let Some(child) = scan_dir(&entry.path(), depth + 1, max_depth) {
                children.push(child);
            }
        }
        children.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.cmp(&b.name)));
    }
    Some(FsEntry {
        name,
        path: path.to_string_lossy().to_string(),
        is_dir,
        children,
    })
}

fn draw_fs_tree(
    ui: &mut egui::Ui,
    entries: &[FsEntry],
    filter: &str,
    selected_path: &mut String,
    open_scene_path: &mut Option<String>,
) {
    for entry in entries {
        let norm_path = entry.path.replace('\\', "/");
        let res_path = format!("res://{norm_path}");
        if entry.is_dir {
            let matches_self =
                filter.is_empty() || entry.name.to_ascii_lowercase().contains(filter);
            let has_matching_child = !filter.is_empty()
                && entry
                    .children
                    .iter()
                    .any(|c| c.name.to_ascii_lowercase().contains(filter));
            if !matches_self && !has_matching_child {
                continue;
            }
            let open_by_default =
                !filter.is_empty() || norm_path == "assets" || norm_path == "assets/scenes";
            let header = egui::CollapsingHeader::new(
                egui::RichText::new(&entry.name)
                    .size(11.5)
                    .color(TEXT_PRIMARY),
            )
            .id_salt(&entry.path)
            .default_open(open_by_default)
            .show(ui, |ui| {
                draw_fs_tree(ui, &entry.children, filter, selected_path, open_scene_path);
            });
            if header.header_response.clicked() {
                *selected_path = res_path;
            }
        } else if filter.is_empty() || entry.name.to_ascii_lowercase().contains(filter) {
            let is_sel = *selected_path == res_path;
            let is_scene = entry.name.ends_with(".scene.ron");
            let resp = ui.horizontal(|ui| {
                let (ir, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                draw_fs_icon(
                    ui.painter(),
                    ir.center(),
                    false,
                    if is_sel {
                        ACCENT
                    } else if is_scene {
                        TEXT_PRIMARY
                    } else {
                        TEXT_MUTED
                    },
                );
                let lbl = ui.selectable_label(
                    is_sel,
                    egui::RichText::new(&entry.name)
                        .size(11.0)
                        .color(if is_sel {
                            TEXT_ON_ACCENT
                        } else if is_scene {
                            TEXT_PRIMARY
                        } else {
                            TEXT_SECONDARY
                        }),
                );
                if is_scene {
                    lbl.on_hover_text("Double-click to open scene")
                } else {
                    lbl
                }
            });
            if resp.inner.clicked() {
                *selected_path = res_path;
            }
            if is_scene && resp.inner.double_clicked() {
                *open_scene_path = Some(entry.path.clone());
            }
        }
    }
}

pub fn draw_left_panel(ui: &mut egui::Ui, editor: &mut EditorState, scene: &mut SceneState) {
    let is_empty = !scene.runtime.has_any_procedural_feature();
    let panel_resp = egui::Panel::left("verugeng_left_panel")
        .resizable(true)
        .default_size(244.0)
        .size_range(210.0..=360.0)
        .frame(
            egui::Frame::NONE
                .fill(BG_CANVAS)
                .inner_margin(egui::Margin::same(SPACE_XS as i8)),
        )
        .show(ui, |ui| {
            let total_h = ui.available_height();
            let splitter_h = 8.0;
            let split_id = egui::Id::new("left_panel_scene_fs_split");
            let mut ratio = ui
                .ctx()
                .data(|d| d.get_temp::<f32>(split_id))
                .unwrap_or(0.50)
                .clamp(0.22, 0.78);
            let avail_for_boxes = (total_h - splitter_h).max(240.0);
            let scene_h = (avail_for_boxes * ratio).clamp(130.0, avail_for_boxes - 110.0);
            let fs_h = (avail_for_boxes - scene_h).max(110.0);

            // Box 1: Scene hierarchy (own card + own scroll)
            egui::Frame::NONE
                .fill(BG_PANEL)
                .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
                .inner_margin(egui::Margin::same(SPACE_SM as i8))
                .show(ui, |ui| {
                    ui.set_min_height(scene_h - SPACE_SM * 2.0);
                    ui.set_max_height(scene_h - SPACE_SM * 2.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Scene")
                                .strong()
                                .size(12.0)
                                .color(TEXT_PRIMARY),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if action_button(ui, "+", editor.chrome.add_node_menu_open, 24.0)
                                .clicked()
                            {
                                editor.chrome.add_node_menu_open =
                                    !editor.chrome.add_node_menu_open;
                            }
                        });
                    });
                    if editor.chrome.add_node_menu_open {
                        egui::Frame::NONE
                            .fill(BG_CARD)
                            .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
                            .inner_margin(egui::Margin::same(SPACE_XS as i8))
                            .show(ui, |ui| {
                                let w = ui.available_width();
                                let spawn_pos = if is_empty && scene.runtime.children_of(None).is_empty()
                                {
                                    [0.0, 0.5, 0.0]
                                } else {
                                    let p = scene.camera.position + scene.camera.forward() * 4.0;
                                    if scene
                                        .runtime
                                        .has_feature(SceneFeature::Terrain)
                                        && !scene.terrain_heights.is_empty()
                                    {
                                        [
                                            p.x,
                                            scene.terrain_heights.sample_height_m(p.x, p.z),
                                            p.z,
                                        ]
                                    } else {
                                        p.to_array()
                                    }
                                };
                                let tr = TransformData {
                                    position: spawn_pos,
                                    ..Default::default()
                                };
                                if action_button(ui, "Empty", false, w).clicked() {
                                    let h = scene.runtime.create_entity("Empty", None, tr);
                                    editor.chrome.selected_entity = Some(h);
                                    editor.push_log("Added Empty node.");
                                    editor.chrome.add_node_menu_open = false;
                                }
                                if action_button(ui, "Cube", false, w).clicked() {
                                    let h = scene.runtime.create_entity("Cube", None, tr);
                                    scene.runtime.set_mesh(h, Some(PrimitiveKind::Cube));
                                    editor.chrome.selected_entity = Some(h);
                                    editor.push_log("Added Cube node.");
                                    editor.chrome.add_node_menu_open = false;
                                }
                                if action_button(ui, "Sphere", false, w).clicked() {
                                    let h = scene.runtime.create_entity("Sphere", None, tr);
                                    scene.runtime.set_mesh(h, Some(PrimitiveKind::Sphere));
                                    editor.chrome.selected_entity = Some(h);
                                    editor.push_log("Added Sphere node.");
                                    editor.chrome.add_node_menu_open = false;
                                }
                                if action_button(ui, "Plane", false, w).clicked() {
                                    let h = scene.runtime.create_entity(
                                        "Plane",
                                        None,
                                        TransformData {
                                            position: [
                                                spawn_pos[0],
                                                spawn_pos[1] - 0.5,
                                                spawn_pos[2],
                                            ],
                                            ..Default::default()
                                        },
                                    );
                                    scene.runtime.set_mesh(h, Some(PrimitiveKind::Plane));
                                    editor.chrome.selected_entity = Some(h);
                                    editor.push_log("Added Plane node.");
                                    editor.chrome.add_node_menu_open = false;
                                }
                                if action_button(ui, "Point Light", false, w).clicked() {
                                    let h = scene.runtime.create_entity("Point Light", None, tr);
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
                                    editor.chrome.selected_entity = Some(h);
                                    editor.push_log("Added Point Light node.");
                                    editor.chrome.add_node_menu_open = false;
                                }
                                if action_button(ui, "PlayerStart", false, w).clicked() {
                                    let (h, created) =
                                        scene.runtime.ensure_single_player_start("PlayerStart", tr);
                                    editor.chrome.selected_entity = Some(h);
                                    if created {
                                        editor.push_log("Added PlayerStart node.");
                                    } else {
                                        editor.push_log(
                                            "Warning: Only one PlayerStart is allowed per scene.",
                                        );
                                    }
                                    editor.chrome.add_node_menu_open = false;
                                }
                                ui.separator();
                                for (label, feat) in [
                                    ("Camera", SceneFeature::Camera),
                                    ("Sun & Sky", SceneFeature::SunAndSky),
                                    ("Volumetric Clouds", SceneFeature::Clouds),
                                    ("Volumetric Fog", SceneFeature::VolumetricFog),
                                    ("FFT Water", SceneFeature::Water),
                                    ("Terrain & Erosion", SceneFeature::Terrain),
                                    ("Foliage", SceneFeature::Foliage),
                                ] {
                                    if action_button(ui, label, false, w).clicked() {
                                        let h = scene.runtime.create_entity(label, None, tr);
                                        scene.runtime.set_feature(h, Some(feat));
                                        editor.chrome.selected_entity = Some(h);
                                        editor.push_log(format!("Added {label} node."));
                                        editor.chrome.add_node_menu_open = false;
                                    }
                                }
                            });
                    }
                    filter_input(ui, &mut editor.chrome.search_query, "Filter Nodes...");
                    ui.add_space(SPACE_XS);
                    let q = editor.chrome.search_query.to_ascii_lowercase();
                    egui::ScrollArea::vertical()
                        .id_salt("scene_tree_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let roots = scene.runtime.children_of(None);
                            if roots.is_empty() {
                                ui.label(
                                    egui::RichText::new("Empty scene — click + to add nodes.")
                                        .size(11.0)
                                        .color(TEXT_MUTED),
                                );
                            } else {
                                for root in roots {
                                    draw_runtime_node_tree(ui, editor, scene, root, &q, 0);
                                }
                            }
                        });
                });

            // Box 2: FileSystem browser (own card + own scroll)
            let (sr, sresp) = ui.allocate_exact_size(
                egui::vec2(ui.available_width(), splitter_h),
                egui::Sense::drag(),
            );
            if sresp.hovered() || sresp.dragged() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
            }
            if sresp.dragged() {
                ratio = ((scene_h + sresp.drag_delta().y) / avail_for_boxes).clamp(0.22, 0.78);
                ui.ctx().data_mut(|d| d.insert_temp(split_id, ratio));
            }
            let bar_col = if sresp.dragged() {
                ACCENT
            } else if sresp.hovered() {
                TEXT_SECONDARY
            } else {
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 28)
            };
            let pill = egui::Rect::from_center_size(sr.center(), egui::vec2(38.0, 2.5));
            ui.painter().rect_filled(pill, egui::CornerRadius::same(2), bar_col);
            egui::Frame::NONE
                .fill(BG_PANEL)
                .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
                .inner_margin(egui::Margin::same(SPACE_SM as i8))
                .show(ui, |ui| {
                    ui.set_min_height((fs_h - SPACE_SM * 2.0).max(80.0));
                    ui.set_max_height((fs_h - SPACE_SM * 2.0).max(80.0));
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("FileSystem")
                                .strong()
                                .size(12.0)
                                .color(TEXT_PRIMARY),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if action_button(ui, "Refresh", false, 60.0).clicked() {
                                editor.chrome.refresh_fs_cache();
                            }
                        });
                    });
                    filter_input(ui, &mut editor.chrome.fs_filter, "Filter Files...");
                    ui.add_space(SPACE_XS);
                    let fqf = editor.chrome.fs_filter.to_ascii_lowercase();
                    egui::ScrollArea::vertical()
                        .id_salt("fs_tree_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let mut open_scene_path: Option<String> = None;
                            egui::CollapsingHeader::new(
                                egui::RichText::new("res://")
                                    .strong()
                                    .size(11.5)
                                    .color(ACCENT),
                            )
                            .default_open(true)
                            .show(ui, |ui| {
                                draw_fs_tree(
                                    ui,
                                    &editor.chrome.fs_cache,
                                    &fqf,
                                    &mut editor.chrome.selected_fs_path,
                                    &mut open_scene_path,
                                );
                            });
                            if let Some(path) = open_scene_path {
                                editor.chrome.load_scene_from_path(&path, scene);
                            }
                            ui.add_space(SPACE_SM);
                        });
                });
        });
    ui.ctx().data_mut(|d| {
        d.insert_temp(
            egui::Id::new("left_panel_live_w"),
            panel_resp.response.rect.width(),
        );
    });
}

fn node_matches_filter(
    scene: &SceneState,
    handle: EntityHandle,
    filter: &str,
    depth: usize,
) -> bool {
    if filter.is_empty() {
        return true;
    }
    if depth > 64 {
        return false;
    }
    let idx = handle.index as usize;
    if !scene.runtime.is_alive(handle) || idx >= scene.runtime.names.len() {
        return false;
    }
    if scene.runtime.names[idx].to_ascii_lowercase().contains(filter) {
        return true;
    }
    scene
        .runtime
        .children_of(Some(handle))
        .into_iter()
        .any(|c| node_matches_filter(scene, c, filter, depth + 1))
}

fn draw_runtime_node_tree(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    handle: EntityHandle,
    filter: &str,
    depth: usize,
) {
    if !scene.runtime.is_alive(handle) {
        return;
    }
    if !node_matches_filter(scene, handle, filter, 0) {
        return;
    }
    let idx = handle.index as usize;
    let name = scene.runtime.names[idx].clone();
    let icon_kind = if scene.runtime.lights[idx].is_some() {
        HierarchyNode::PointLights
    } else if scene.runtime.meshes[idx].is_some() {
        HierarchyNode::TestCube
    } else if let Some(feat) = scene.runtime.features[idx] {
        match feat {
            SceneFeature::SunAndSky => HierarchyNode::SunAndSky,
            SceneFeature::Clouds => HierarchyNode::Clouds,
            SceneFeature::VolumetricFog => HierarchyNode::VolumetricFog,
            SceneFeature::Water => HierarchyNode::FftWater,
            SceneFeature::Terrain => HierarchyNode::Terrain,
            SceneFeature::Foliage => HierarchyNode::Forest,
            SceneFeature::Camera => HierarchyNode::Camera,
            SceneFeature::PlayerStart => HierarchyNode::Camera,
        }
    } else {
        HierarchyNode::Environment
    };
    let is_sel = editor.chrome.selected_entity == Some(handle);
    let children = scene.runtime.children_of(Some(handle));
    let has_children = !children.is_empty();
    let expand_id = egui::Id::new(("scene_tree_expand", handle.index, handle.generation));
    let mut expanded = ui
        .ctx()
        .data(|d| d.get_temp::<bool>(expand_id))
        .unwrap_or(true);
    let node_vis = scene.runtime.visible.get(idx).copied().unwrap_or(true);
    let mut menu_focus = false;
    let mut menu_duplicate = false;
    let mut menu_delete = false;
    let mut menu_add_child = false;
    let mut toggle_vis = false;

    let row = ui.horizontal(|ui| {
        if depth > 0 {
            for _ in 0..depth {
                let (gr, _) = ui.allocate_exact_size(egui::vec2(12.0, 16.0), egui::Sense::hover());
                ui.painter().line_segment(
                    [
                        egui::pos2(gr.center().x, gr.top()),
                        egui::pos2(gr.center().x, gr.bottom()),
                    ],
                    egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 22)),
                );
            }
        }
        ui.spacing_mut().item_spacing.x = 3.0;
        let (ar, aresp) = ui.allocate_exact_size(egui::vec2(12.0, 14.0), egui::Sense::click());
        if has_children {
            let arrow = if expanded { "▾" } else { "▸" };
            ui.painter().text(
                ar.center(),
                egui::Align2::CENTER_CENTER,
                arrow,
                egui::FontId::proportional(10.0),
                TEXT_MUTED,
            );
            if aresp.clicked() {
                expanded = !expanded;
                ui.ctx().data_mut(|d| d.insert_temp(expand_id, expanded));
            }
        }
        let (ir, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
        let icon_col = if is_sel {
            ACCENT
        } else if node_vis {
            TEXT_MUTED
        } else {
            egui::Color32::from_rgba_unmultiplied(120, 125, 135, 110)
        };
        draw_node_icon(ui.painter(), ir.center(), icon_kind, icon_col);
        let text_col = if is_sel {
            TEXT_ON_ACCENT
        } else if node_vis {
            TEXT_SECONDARY
        } else {
            egui::Color32::from_rgba_unmultiplied(140, 145, 155, 120)
        };
        let mut clicked = false;
        let mut double_clicked = false;
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let (er, eresp) = ui.allocate_exact_size(egui::vec2(18.0, 14.0), egui::Sense::click());
            let eye_col = if node_vis {
                if eresp.hovered() {
                    TEXT_PRIMARY
                } else {
                    TEXT_MUTED
                }
            } else {
                egui::Color32::from_rgba_unmultiplied(130, 135, 145, 115)
            };
            let ec = er.center();
            let ep = ui.painter();
            ep.circle_stroke(ec, 3.8, egui::Stroke::new(1.1, eye_col));
            if node_vis {
                ep.circle_filled(ec, 1.5, eye_col);
            } else {
                ep.line_segment(
                    [egui::pos2(ec.x - 4.8, ec.y + 4.0), egui::pos2(ec.x + 4.8, ec.y - 4.0)],
                    egui::Stroke::new(1.2, eye_col),
                );
            }
            if eresp.on_hover_text(if node_vis { "Hide" } else { "Show" }).clicked() {
                toggle_vis = true;
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let resp = ui
                    .selectable_label(is_sel, egui::RichText::new(&name).color(text_col))
                    .on_hover_text("Double-click to focus");
                resp.context_menu(|ui| {
                    if ui.button("Focus (F)").clicked() {
                        menu_focus = true;
                        ui.close();
                    }
                    if ui.button("Add Child Cube").clicked() {
                        menu_add_child = true;
                        ui.close();
                    }
                    if ui.button("Duplicate (Ctrl+D)").clicked() {
                        menu_duplicate = true;
                        ui.close();
                    }
                    if ui.button("Delete (Del)").clicked() {
                        menu_delete = true;
                        ui.close();
                    }
                });
                clicked = resp.clicked();
                double_clicked = resp.double_clicked();
            });
        });
        (clicked, double_clicked)
    });
    let (clicked, double_clicked) = row.inner;
    if toggle_vis {
        let next = !node_vis;
        scene.runtime.set_visible(handle, next);
        match scene.runtime.features[idx] {
            Some(SceneFeature::Terrain) => scene.show_terrain = next,
            Some(SceneFeature::Foliage) => scene.show_foliage = next,
            _ => {}
        }
    }
    if clicked {
        editor.chrome.selected_entity = Some(handle);
    }
    if double_clicked {
        focus_camera_on_entity(scene, handle);
    }
    if menu_focus {
        focus_camera_on_entity(scene, handle);
    }
    if menu_add_child {
        let child = scene.runtime.create_entity(
            "Child Cube",
            Some(handle),
            crate::scene::asset::TransformData {
                position: [1.5, 0.0, 0.0],
                ..Default::default()
            },
        );
        scene
            .runtime
            .set_mesh(child, Some(crate::scene::asset::PrimitiveKind::Cube));
        editor.chrome.selected_entity = Some(child);
        editor.push_log("Added child node.");
    }
    if menu_duplicate
        && let Some(copy) = scene.runtime.duplicate_entity(handle)
    {
        editor.chrome.selected_entity = Some(copy);
        editor.push_log("Duplicated node.");
    }
    if menu_delete {
        let was_selected = editor.chrome.selected_entity == Some(handle);
        scene.runtime.delete_entity(handle);
        if was_selected {
            editor.chrome.selected_entity = None;
        }
        editor.push_log("Deleted node.");
        return;
    }

    if expanded {
        for child in children {
            draw_runtime_node_tree(ui, editor, scene, child, filter, depth + 1);
        }
    }
}
