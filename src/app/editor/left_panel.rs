//! Left dock column: two separate floating boxes for `Scene` and `FileSystem`.

use std::path::Path;

use crate::scene::asset::{EnvironmentMode, PrimitiveKind, TransformData};
use crate::scene::runtime::{EntityHandle, PointLightState};
use crate::scene::world::SceneState;

use super::theme::{
    ACCENT, BG_CANVAS, BG_CARD, BG_PANEL, RADIUS_PANEL, SPACE_SM, SPACE_XS, TEXT_MUTED,
    TEXT_ON_ACCENT, TEXT_PRIMARY, TEXT_SECONDARY,
};
use super::widgets::{action_button, draw_fs_icon, draw_node_icon, filter_input};
use super::{EditorState, FsEntry, HierarchyNode};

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

fn draw_fs_tree(ui: &mut egui::Ui, entries: &[FsEntry], filter: &str, selected_path: &mut String) {
    for entry in entries {
        let res_path = format!("res://{}", entry.path.replace('\\', "/"));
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
            let header = egui::CollapsingHeader::new(
                egui::RichText::new(&entry.name)
                    .size(11.5)
                    .color(TEXT_PRIMARY),
            )
            .id_salt(&entry.path)
            .default_open(!filter.is_empty())
            .show(ui, |ui| {
                draw_fs_tree(ui, &entry.children, filter, selected_path);
            });
            if header.header_response.clicked() {
                *selected_path = res_path;
            }
        } else if filter.is_empty() || entry.name.to_ascii_lowercase().contains(filter) {
            let is_sel = *selected_path == res_path;
            let resp = ui.horizontal(|ui| {
                let (ir, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                draw_fs_icon(
                    ui.painter(),
                    ir.center(),
                    false,
                    if is_sel { ACCENT } else { TEXT_MUTED },
                );
                ui.selectable_label(
                    is_sel,
                    egui::RichText::new(&entry.name)
                        .size(11.0)
                        .color(if is_sel {
                            TEXT_ON_ACCENT
                        } else {
                            TEXT_SECONDARY
                        }),
                )
            });
            if resp.inner.clicked() {
                *selected_path = res_path;
            }
        }
    }
}

pub fn draw_left_panel(ui: &mut egui::Ui, editor: &mut EditorState, scene: &mut SceneState) {
    let is_empty = matches!(scene.environment_mode, EnvironmentMode::Empty { .. });
    egui::Panel::left("verugeng_left_panel")
        .exact_size(240.0)
        .frame(
            egui::Frame::NONE
                .fill(BG_CANVAS)
                .inner_margin(egui::Margin::same(SPACE_XS as i8)),
        )
        .show(ui, |ui| {
            let total_h = ui.available_height();
            let gap = SPACE_XS;
            let scene_h = ((total_h - gap) * 0.54).max(160.0);
            let fs_h = (total_h - gap - scene_h).max(120.0);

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
                                let spawn_pos = if is_empty {
                                    [0.0, 0.5, 0.0]
                                } else {
                                    (scene.camera.position + scene.camera.forward() * 4.0)
                                        .to_array()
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
                            });
                    }
                    filter_input(ui, &mut editor.chrome.search_query, "Filter Nodes...");
                    ui.add_space(SPACE_XS);
                    let q = editor.chrome.search_query.to_ascii_lowercase();
                    egui::ScrollArea::vertical()
                        .id_salt("scene_tree_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if is_empty {
                                let nodes = [HierarchyNode::Environment, HierarchyNode::Camera];
                                for node in nodes {
                                    let lbl = node.label();
                                    if !q.is_empty() && !lbl.to_ascii_lowercase().contains(&q) {
                                        continue;
                                    }
                                    draw_node_row(ui, editor, node, lbl);
                                }
                            } else {
                                egui::CollapsingHeader::new("World")
                                    .default_open(true)
                                    .show(ui, |ui| {
                                        let groups: [(&str, &[HierarchyNode]); 2] = [
                                            (
                                                "Environment",
                                                &[
                                                    HierarchyNode::SunAndSky,
                                                    HierarchyNode::Clouds,
                                                    HierarchyNode::VolumetricFog,
                                                    HierarchyNode::FftWater,
                                                    HierarchyNode::Terrain,
                                                    HierarchyNode::Forest,
                                                ],
                                            ),
                                            ("Cameras", &[HierarchyNode::Camera]),
                                        ];
                                        for (gname, nodes) in groups {
                                            egui::CollapsingHeader::new(
                                                egui::RichText::new(gname)
                                                    .size(11.5)
                                                    .color(TEXT_MUTED),
                                            )
                                            .default_open(true)
                                            .show(
                                                ui,
                                                |ui| {
                                                    for &node in nodes {
                                                        let lbl = node.label();
                                                        if !q.is_empty()
                                                            && !lbl
                                                                .to_ascii_lowercase()
                                                                .contains(&q)
                                                        {
                                                            continue;
                                                        }
                                                        draw_node_row(ui, editor, node, lbl);
                                                    }
                                                },
                                            );
                                        }
                                    });
                            }
                            let roots = scene.runtime.children_of(None);
                            if !roots.is_empty() {
                                ui.add_space(SPACE_XS);
                                egui::CollapsingHeader::new(
                                    egui::RichText::new("Nodes").size(11.5).color(TEXT_MUTED),
                                )
                                .default_open(true)
                                .show(ui, |ui| {
                                    for root in roots {
                                        draw_runtime_node_tree(ui, editor, scene, root, &q, 0);
                                    }
                                });
                            }
                        });
                });

            ui.add_space(gap);

            // Box 2: FileSystem browser (own card + own scroll)
            egui::Frame::NONE
                .fill(BG_PANEL)
                .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
                .inner_margin(egui::Margin::same(SPACE_SM as i8))
                .show(ui, |ui| {
                    ui.set_min_height((fs_h - SPACE_SM * 2.0).max(80.0));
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
                                );
                            });
                        });
                });
        });
}

fn draw_runtime_node_tree(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &SceneState,
    handle: EntityHandle,
    filter: &str,
    depth: usize,
) {
    let idx = handle.index as usize;
    let name = &scene.runtime.names[idx];
    let matches = filter.is_empty() || name.to_ascii_lowercase().contains(filter);
    let children = scene.runtime.children_of(Some(handle));
    let is_sel = editor.chrome.selected_entity == Some(handle);
    let icon_kind = if scene.runtime.lights[idx].is_some() {
        HierarchyNode::PointLights
    } else if scene.runtime.meshes[idx].is_some() {
        HierarchyNode::TestCube
    } else {
        HierarchyNode::Environment
    };
    if matches {
        let clicked = ui
            .horizontal(|ui| {
                if depth > 0 {
                    ui.add_space(depth as f32 * 14.0);
                }
                ui.spacing_mut().item_spacing.x = 4.0;
                let (ir, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
                draw_node_icon(
                    ui.painter(),
                    ir.center(),
                    icon_kind,
                    if is_sel { ACCENT } else { TEXT_MUTED },
                );
                ui.selectable_label(
                    is_sel,
                    egui::RichText::new(name).color(if is_sel {
                        TEXT_ON_ACCENT
                    } else {
                        TEXT_SECONDARY
                    }),
                )
                .clicked()
            })
            .inner;
        if clicked {
            editor.chrome.selected_entity = Some(handle);
        }
    }
    for child in children {
        draw_runtime_node_tree(ui, editor, scene, child, filter, depth + 1);
    }
}

fn draw_node_row(ui: &mut egui::Ui, editor: &mut EditorState, node: HierarchyNode, lbl: &str) {
    let active = editor.chrome.selected_entity.is_none() && editor.chrome.selected == node;
    let clicked = ui
        .horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let (ir, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
            draw_node_icon(
                ui.painter(),
                ir.center(),
                node,
                if active { ACCENT } else { TEXT_MUTED },
            );
            ui.selectable_label(
                active,
                egui::RichText::new(lbl).color(if active {
                    TEXT_ON_ACCENT
                } else {
                    TEXT_SECONDARY
                }),
            )
            .clicked()
        })
        .inner;
    if clicked {
        editor.chrome.selected = node;
        editor.chrome.selected_entity = None;
    }
}
