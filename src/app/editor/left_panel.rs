//! Left dock column: two separate floating boxes for `Scene` and `FileSystem`.

use std::path::Path;

use crate::scene::runtime::{EntityHandle, SceneFeature};
use crate::scene::world::SceneState;

use super::theme::{
    ACCENT, BG_CANVAS, BG_PANEL, RADIUS_PANEL, SPACE_SM, SPACE_XS, TEXT_MUTED, TEXT_ON_ACCENT,
    TEXT_PRIMARY, TEXT_SECONDARY,
};
use super::widgets::{
    action_button, draw_fs_file_icon, draw_node_icon, filter_input, pin_button,
};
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

/// One-line description of a browser entry: kind plus size on disk (0 B when unreadable).
pub fn asset_hint(path: &str, is_scene: bool) -> String {
    let kind = if is_scene {
        "Scene"
    } else if path.ends_with(".ron") {
        "RON data"
    } else if path.ends_with(".png") {
        "Image"
    } else if path.ends_with(".gltf") || path.ends_with(".glb") {
        "glTF model"
    } else if path.ends_with(".wgsl")
        || path.ends_with(".vert")
        || path.ends_with(".frag")
        || path.ends_with(".comp")
        || path.ends_with(".glsl")
    {
        "Shader"
    } else if path.ends_with(".rs") {
        "Rust source"
    } else {
        "File"
    };
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    format!("{kind} · {} KB", size.div_ceil(1024))
}

fn draw_fs_tree(
    ui: &mut egui::Ui,
    entries: &[FsEntry],
    filter: &str,
    selected_path: &mut String,
    open_scene_path: &mut Option<String>,
    instantiate_prefab: &mut Option<String>,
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
                draw_fs_tree(
                    ui,
                    &entry.children,
                    filter,
                    selected_path,
                    open_scene_path,
                    instantiate_prefab,
                );
            });
            if header.header_response.clicked() {
                *selected_path = res_path;
            }
        } else if filter.is_empty() || entry.name.to_ascii_lowercase().contains(filter) {
            let is_sel = *selected_path == res_path;
            let is_scene = entry.name.ends_with(".scene.ron");
            let resp = ui.horizontal(|ui| {
                let (ir, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                draw_fs_file_icon(
                    ui.painter(),
                    ir.center(),
                    &entry.name,
                    false,
                    if is_sel {
                        ACCENT
                    } else if is_scene {
                        TEXT_PRIMARY
                    } else {
                        TEXT_MUTED
                    },
                );
                let label_job = {
                    let mut job = egui::text::LayoutJob::default();
                    let stem_col = if is_sel {
                        TEXT_ON_ACCENT
                    } else if is_scene {
                        TEXT_PRIMARY
                    } else {
                        TEXT_SECONDARY
                    };
                    let ext_col = if is_sel {
                        TEXT_ON_ACCENT
                    } else {
                        egui::Color32::from_rgba_unmultiplied(130, 136, 148, 175)
                    };
                    let font = egui::FontId::proportional(11.0);
                    let split = entry
                        .name
                        .strip_suffix(".scene.ron")
                        .map(|s| (s, ".scene.ron"))
                        .or_else(|| {
                            entry.name.rsplit_once('.').and_then(|(s, _)| {
                                if s.is_empty() {
                                    None
                                } else {
                                    Some((s, &entry.name[s.len()..]))
                                }
                            })
                        });
                    if let Some((stem, ext)) = split {
                        job.append(
                            stem,
                            0.0,
                            egui::TextFormat::simple(font.clone(), stem_col),
                        );
                        job.append(ext, 0.0, egui::TextFormat::simple(font, ext_col));
                    } else {
                        job.append(&entry.name, 0.0, egui::TextFormat::simple(font, stem_col));
                    }
                    job
                };
                ui.selectable_label(is_sel, label_job)
            });
            if resp.inner.clicked() {
                *selected_path = res_path;
            }
            if is_scene && resp.inner.double_clicked() {
                *open_scene_path = Some(entry.path.clone());
            }
            if resp.inner.hovered() || resp.inner.has_focus() {
                let hint = asset_hint(&entry.path, is_scene);
                resp.inner.clone().on_hover_ui_at_pointer(|ui| {
                    ui.label(egui::RichText::new(hint).size(11.0));
                });
            }
            if is_scene {
                resp.inner.context_menu(|ui| {
                    if ui.button("Open Scene").clicked() {
                        *open_scene_path = Some(entry.path.clone());
                        ui.close();
                    }
                    if ui
                        .button("Instance as Prefab")
                        .on_hover_text("Link this scene into the open document as a sub-scene")
                        .clicked()
                    {
                        *instantiate_prefab = Some(entry.path.clone());
                        ui.close();
                    }
                });
            }
        }
    }
}

fn draw_left_panel_contents(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    total_h: f32,
) {
    let splitter_h = 8.0;
    let mut ratio = editor.chrome.dock.left_split_ratio.clamp(0.22, 0.78);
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
            let live_count = scene.runtime.alive.iter().filter(|&&a| a).count();
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Scene")
                        .strong()
                        .size(12.0)
                        .color(TEXT_PRIMARY),
                );
                ui.label(
                    egui::RichText::new(format!("({live_count})"))
                        .monospace()
                        .size(10.5)
                        .color(TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let tip = if editor.chrome.left_pinned {
                        "Unpin left panel (auto-hide)"
                    } else {
                        "Pin left panel open"
                    };
                    if pin_button(ui, editor.chrome.left_pinned, tip) {
                        editor.chrome.left_pinned = !editor.chrome.left_pinned;
                        editor.chrome.left_hover_open = !editor.chrome.left_pinned;
                    }
                    if action_button(ui, "+", editor.chrome.add_node_menu_open, 24.0).clicked() {
                        editor.chrome.add_node_menu_open = true;
                        editor.chrome.add_node_just_opened = true;
                        editor.chrome.add_node_search.clear();
                    }
                });
            });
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
                        let mut env_nodes = Vec::new();
                        let mut world_nodes = Vec::new();
                        let mut light_nodes = Vec::new();
                        for root in roots {
                            let idx = root.index as usize;
                            if scene.runtime.lights.get(idx).is_some_and(|l| l.is_some()) {
                                light_nodes.push(root);
                            } else if matches!(
                                scene.runtime.features.get(idx).copied().flatten(),
                                Some(
                                    SceneFeature::SunAndSky
                                        | SceneFeature::Clouds
                                        | SceneFeature::VolumetricFog
                                        | SceneFeature::Water
                                )
                            ) {
                                env_nodes.push(root);
                            } else {
                                world_nodes.push(root);
                            }
                        }
                        for (group_name, nodes) in [
                            ("Environment", env_nodes),
                            ("World", world_nodes),
                            ("Lights", light_nodes),
                        ] {
                            let matching_count = nodes
                                .iter()
                                .filter(|&&h| node_matches_filter(scene, h, &q, 0))
                                .count();
                            if nodes.is_empty() || (!q.is_empty() && matching_count == 0) {
                                continue;
                            }
                            let g_id = egui::Id::new(("scene_group_expand", group_name));
                            let mut expanded = ui
                                .ctx()
                                .data(|d| d.get_temp::<bool>(g_id))
                                .unwrap_or(true);
                            let hresp = ui
                                .horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    let (cr, _) = ui.allocate_exact_size(
                                        egui::vec2(10.0, 14.0),
                                        egui::Sense::hover(),
                                    );
                                    let c = cr.center();
                                    let cs = egui::Stroke::new(1.2, TEXT_MUTED);
                                    if expanded {
                                        ui.painter().line_segment(
                                            [egui::pos2(c.x - 3.0, c.y - 1.5), egui::pos2(c.x, c.y + 2.0)],
                                            cs,
                                        );
                                        ui.painter().line_segment(
                                            [egui::pos2(c.x, c.y + 2.0), egui::pos2(c.x + 3.0, c.y - 1.5)],
                                            cs,
                                        );
                                    } else {
                                        ui.painter().line_segment(
                                            [egui::pos2(c.x - 1.5, c.y - 3.0), egui::pos2(c.x + 2.0, c.y)],
                                            cs,
                                        );
                                        ui.painter().line_segment(
                                            [egui::pos2(c.x + 2.0, c.y), egui::pos2(c.x - 1.5, c.y + 3.0)],
                                            cs,
                                        );
                                    }
                                    ui.label(
                                        egui::RichText::new(group_name)
                                            .strong()
                                            .size(10.5)
                                            .color(TEXT_MUTED),
                                    );
                                    ui.label(
                                        egui::RichText::new(format!("({})", nodes.len()))
                                            .monospace()
                                            .size(10.0)
                                            .color(TEXT_MUTED),
                                    );
                                })
                                .response
                                .interact(egui::Sense::click());
                            if hresp.clicked() {
                                expanded = !expanded;
                                ui.ctx().data_mut(|d| d.insert_temp(g_id, expanded));
                            }
                            if expanded || !q.is_empty() {
                                for root in nodes {
                                    draw_runtime_node_tree(ui, editor, scene, root, &q, 1);
                                }
                            }
                        }
                    }
                    let rem = ui.available_size();
                    if rem.y > 4.0 {
                        let (_, bg_resp) = ui.allocate_exact_size(
                            egui::vec2(rem.x.max(1.0), rem.y),
                            egui::Sense::click(),
                        );
                        if bg_resp.clicked() {
                            editor.chrome.selected_entity = None;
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
        editor.chrome.dock.left_split_ratio = ratio;
    }
    let bar_col = if sresp.dragged() {
        ACCENT
    } else if sresp.hovered() {
        TEXT_SECONDARY
    } else {
        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 28)
    };
    let pill = egui::Rect::from_center_size(sr.center(), egui::vec2(38.0, 2.5));
    ui.painter()
        .rect_filled(pill, egui::CornerRadius::same(2), bar_col);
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
                    let mut instantiate_prefab: Option<String> = None;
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
                            &mut instantiate_prefab,
                        );
                    });
                    if let Some(path) = open_scene_path {
                        editor.chrome.load_scene_from_path(&path, scene);
                    }
                    if let Some(path) = instantiate_prefab {
                        editor.chrome.instantiate_prefab(scene, &path);
                    }
                    ui.add_space(SPACE_SM);
                });
        });
}

pub fn draw_left_panel(ui: &mut egui::Ui, editor: &mut EditorState, scene: &mut SceneState) {
    let ctx = ui.ctx().clone();
    let screen = ctx.content_rect();
    let ranges = editor.chrome.dock.clamped_ranges(
        screen.width(),
        screen.height(),
        editor.chrome.left_pinned,
        editor.chrome.right_pinned,
    );
    if editor.chrome.left_pinned {
        let default_w = editor
            .chrome
            .dock
            .left_width
            .clamp(ranges.left_min, ranges.left_max);
        let panel_resp = egui::Panel::left("verugeng_left_panel")
            .resizable(true)
            .default_size(default_w)
            .size_range(ranges.left_min..=ranges.left_max)
            .frame(
                egui::Frame::NONE
                    .fill(BG_CANVAS)
                    .inner_margin(egui::Margin::same(SPACE_XS as i8)),
            )
            .show(ui, |ui| {
                let total_h = ui.available_height();
                draw_left_panel_contents(ui, editor, scene, total_h);
            });
        let live_w = panel_resp.response.rect.width();
        if live_w > 0.0 {
            editor.chrome.dock.left_width = live_w;
        }
        ctx.data_mut(|d| {
            d.insert_temp(egui::Id::new("left_panel_live_w"), live_w);
        });
        return;
    }

    ctx.data_mut(|d| {
        d.insert_temp(egui::Id::new("left_panel_live_w"), 0.0_f32);
    });
    let top_y = screen.top() + editor.chrome.dock.top_bar_height;
    let status_h = editor.chrome.dock.status_bar_height;
    let overlay_w = editor
        .chrome
        .dock
        .left_width
        .clamp(ranges.left_min, ranges.left_max);
    let (hover_pos, any_down) = ctx.input(|i| (i.pointer.hover_pos(), i.pointer.any_down()));
    if !editor.chrome.left_hover_open {
        if let Some(p) = hover_pos
            && p.x <= screen.left() + 14.0
            && p.y > top_y
            && p.y < screen.bottom() - status_h
        {
            editor.chrome.left_hover_open = true;
        }
    } else if !any_down
        && !editor.chrome.add_node_menu_open
        && hover_pos.is_none_or(|p| p.x > screen.left() + overlay_w + 16.0)
    {
        editor.chrome.left_hover_open = false;
    }

    if editor.chrome.left_hover_open {
        let h = (screen.height() - editor.chrome.dock.top_bar_height - status_h).max(160.0);
        egui::Area::new(egui::Id::new("left_panel_autohide_overlay"))
            .order(egui::Order::Foreground)
            .fixed_pos(egui::pos2(screen.left(), top_y))
            .show(&ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_CANVAS)
                    .inner_margin(egui::Margin::same(SPACE_XS as i8))
                    .show(ui, |ui| {
                        let inner_w = (overlay_w - SPACE_XS * 2.0).max(160.0);
                        ui.set_width(inner_w);
                        ui.set_min_height(h - SPACE_XS * 2.0);
                        ui.set_max_height(h - SPACE_XS * 2.0);
                        draw_left_panel_contents(ui, editor, scene, h - SPACE_XS * 2.0);
                    });
            });
    } else {
        egui::Area::new(egui::Id::new("left_panel_autohide_handle"))
            .order(egui::Order::Foreground)
            .interactable(false)
            .fixed_pos(egui::pos2(screen.left() + 2.0, screen.center().y - 22.0))
            .show(&ctx, |ui| {
                let (r, _) = ui.allocate_exact_size(egui::vec2(4.0, 44.0), egui::Sense::hover());
                ui.painter().rect_filled(
                    r,
                    egui::CornerRadius::same(2),
                    egui::Color32::from_rgba_unmultiplied(255, 255, 255, 48),
                );
            });
    }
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
    if scene.runtime.names[idx]
        .to_ascii_lowercase()
        .contains(filter)
    {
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
    let node_locked = scene.runtime.is_locked(handle);
    // Prefab-owned nodes: the synthetic `__root__` of a one-level instance is the instance link
    // itself; everything else with a chain comes from the prefab file.
    let pid_chain = scene.runtime.ids[idx].chain.clone();
    let prefab_root = scene.runtime.ids[idx].local_id == "__root__" && pid_chain.len() == 1;
    let in_prefab = !pid_chain.is_empty();
    let mut menu_focus = false;
    let mut menu_duplicate = false;
    let mut menu_delete = false;
    let mut menu_remove_prefab = false;
    let mut menu_add_child = false;
    let mut toggle_vis = false;
    let mut toggle_lock = false;

    let row = ui.horizontal(|ui| {
        if depth > 0 {
            for _ in 0..depth {
                let (gr, _) = ui.allocate_exact_size(egui::vec2(12.0, 16.0), egui::Sense::hover());
                ui.painter().line_segment(
                    [
                        egui::pos2(gr.center().x, gr.top()),
                        egui::pos2(gr.center().x, gr.bottom()),
                    ],
                    egui::Stroke::new(
                        1.0,
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 22),
                    ),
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
            // Lock icon (far right)
            let (lr, lresp) = ui.allocate_exact_size(egui::vec2(16.0, 14.0), egui::Sense::click());
            let lock_col = if node_locked {
                egui::Color32::from_rgb(0xE8, 0xA8, 0x4A)
            } else if lresp.hovered() {
                TEXT_PRIMARY
            } else {
                egui::Color32::from_rgba_unmultiplied(195, 200, 210, 190)
            };
            let lc = lr.center();
            let lp = ui.painter();
            let body =
                egui::Rect::from_center_size(egui::pos2(lc.x, lc.y + 1.8), egui::vec2(7.0, 5.2));
            lp.rect_stroke(
                body,
                1.0,
                egui::Stroke::new(1.1, lock_col),
                egui::StrokeKind::Inside,
            );
            let shackle_shift = if node_locked { 0.0 } else { 1.4 };
            lp.circle_stroke(
                egui::pos2(lc.x + shackle_shift, lc.y - 2.0),
                2.2,
                egui::Stroke::new(1.1, lock_col),
            );
            if lresp
                .on_hover_text(if node_locked { "Unlock" } else { "Lock" })
                .clicked()
            {
                toggle_lock = true;
            }

            let (er, eresp) = ui.allocate_exact_size(egui::vec2(16.0, 14.0), egui::Sense::click());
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
                    [
                        egui::pos2(ec.x - 4.8, ec.y + 4.0),
                        egui::pos2(ec.x + 4.8, ec.y - 4.0),
                    ],
                    egui::Stroke::new(1.2, eye_col),
                );
            }
            if eresp
                .on_hover_text(if node_vis { "Hide" } else { "Show" })
                .clicked()
            {
                toggle_vis = true;
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let shown = if prefab_root {
                    format!("{name}  ⟨prefab {}⟩", pid_chain[0])
                } else {
                    name.clone()
                };
                let resp = ui
                    .selectable_label(is_sel, egui::RichText::new(shown).color(text_col))
                    .on_hover_text(if prefab_root {
                        "Prefab instance root: right-click to remove the instance"
                    } else {
                        "Double-click to focus"
                    });
                if has_children {
                    ui.label(
                        egui::RichText::new(format!("({})", children.len()))
                            .monospace()
                            .size(10.0)
                            .color(if is_sel {
                                TEXT_ON_ACCENT
                            } else {
                                TEXT_MUTED
                            }),
                    );
                }
                resp.context_menu(|ui| {
                    if ui.button("Focus (F)").clicked() {
                        menu_focus = true;
                        ui.close();
                    }
                    if prefab_root {
                        if ui.button("Duplicate Instance (Ctrl+D)").clicked() {
                            menu_duplicate = true;
                            ui.close();
                        }
                        if ui
                            .button("Remove Prefab Instance")
                            .on_hover_text(
                                "Deletes the sub-scene link and its connections; the prefab file stays untouched",
                            )
                            .clicked()
                        {
                            menu_remove_prefab = true;
                            ui.close();
                        }
                    } else if in_prefab {
                        ui.add_enabled(false, egui::Button::new("Delete (Del)"))
                            .on_disabled_hover_text(
                                "This node lives in the prefab file: edit the prefab or remove the instance",
                            );
                    } else {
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
                    }
                });
                clicked = resp.clicked();
                double_clicked = resp.double_clicked();
            });
        });
        (clicked, double_clicked)
    });
    let (clicked, double_clicked) = row.inner;
    if toggle_lock {
        scene.runtime.set_locked(handle, !node_locked);
    }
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
    if menu_duplicate && let Some(msg) = editor.chrome.duplicate_node(scene, handle) {
        editor.push_log(msg);
    }
    if menu_remove_prefab {
        if editor.chrome.remove_prefab_instance(scene, &pid_chain[0]) {
            editor.chrome.selected_entity = None;
            editor.push_log(format!("Removed prefab instance {}.", pid_chain[0]));
        }
        return;
    }
    if menu_delete && let Some(msg) = editor.chrome.delete_node(scene, handle) {
        if editor.chrome.selected_entity == Some(handle) {
            editor.chrome.selected_entity = None;
        }
        editor.push_log(msg);
        return;
    }

    if expanded {
        for child in children {
            draw_runtime_node_tree(ui, editor, scene, child, filter, depth + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::asset_hint;

    #[test]
    fn asset_hint_reports_kind_and_size_on_disk() {
        let hint = asset_hint("assets/scenes/terrain.scene.ron", true);
        assert!(hint.starts_with("Scene · "), "{hint}");
        assert!(hint.ends_with(" KB"), "{hint}");
        assert_eq!(asset_hint("missing/file.png", false), "Image · 0 KB");
        assert_eq!(asset_hint("missing/shader.comp", false), "Shader · 0 KB");
        assert_eq!(asset_hint("missing/model.glb", false), "glTF model · 0 KB");
        assert_eq!(asset_hint("missing/data.ron", false), "RON data · 0 KB");
    }
}
