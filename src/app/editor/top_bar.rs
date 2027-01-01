//! Top bar: Ruphykan logo, flat Scene/Editor/Help menus, viewport-aligned scene tabs,
//! and vector Play/Pause/Stop transport controls.

use crate::scene::asset::EmptyBackground;
use crate::scene::world::SceneState;

use super::theme::{
    ACCENT, BG_CANVAS, BG_HOVER, BG_INPUT, BG_PANEL, HAIRLINE, HEIGHT_BAR_BTN, RADIUS_BUTTON,
    SPACE_SM, SPACE_XS, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};
use super::widgets::{TransportIcon, transport_group};
use super::{
    DEFAULT_TERRAIN_SCENE_PATH, DrawerTab, EditorActions, EditorMetrics, EditorState, PlayState,
};

/// Draws the geometric Ruphykan mascot emblem matching `assets/icons/ruphykan.svg`.
fn draw_ruphykan_logo(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(18.0, 18.0), egui::Sense::hover());
    let p = ui.painter();
    let map = |x: f32, y: f32| {
        egui::pos2(
            rect.left() + (x / 100.0) * rect.width(),
            rect.top() + (y / 100.0) * rect.height(),
        )
    };
    let white = TEXT_PRIMARY;
    let dark = BG_CANVAS;
    // Ears
    p.add(egui::Shape::convex_polygon(
        vec![map(8.0, 14.0), map(35.0, 31.0), map(26.0, 43.0)],
        white,
        egui::Stroke::NONE,
    ));
    p.add(egui::Shape::convex_polygon(
        vec![map(92.0, 14.0), map(65.0, 31.0), map(74.0, 43.0)],
        white,
        egui::Stroke::NONE,
    ));
    // Face
    p.add(egui::Shape::convex_polygon(
        vec![
            map(39.0, 30.0),
            map(61.0, 30.0),
            map(74.0, 47.0),
            map(71.0, 59.0),
            map(50.0, 86.0),
            map(29.0, 59.0),
            map(26.0, 47.0),
        ],
        white,
        egui::Stroke::NONE,
    ));
    // Eyes
    p.add(egui::Shape::convex_polygon(
        vec![
            map(29.0, 48.0),
            map(45.0, 56.0),
            map(44.0, 68.0),
            map(38.0, 61.0),
            map(32.0, 58.0),
        ],
        dark,
        egui::Stroke::NONE,
    ));
    p.add(egui::Shape::convex_polygon(
        vec![
            map(71.0, 48.0),
            map(55.0, 56.0),
            map(56.0, 68.0),
            map(62.0, 61.0),
            map(68.0, 58.0),
        ],
        dark,
        egui::Stroke::NONE,
    ));
    // Nose/muzzle cutout
    p.add(egui::Shape::convex_polygon(
        vec![
            map(44.0, 65.0),
            map(50.0, 72.0),
            map(56.0, 65.0),
            map(53.0, 75.0),
            map(50.0, 79.0),
            map(47.0, 75.0),
        ],
        dark,
        egui::Stroke::NONE,
    ));
}

pub fn draw_top_bar(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    metrics: &EditorMetrics,
    actions: &mut EditorActions,
) {
    let mut scene_menu_rect: Option<egui::Rect> = None;

    egui::Panel::top("verugeng_top_bar")
        .exact_size(36.0)
        .frame(
            egui::Frame::NONE
                .fill(BG_CANVAS)
                .inner_margin(egui::Margin::symmetric(SPACE_SM as i8, SPACE_XS as i8)),
        )
        .show(ui, |ui| {
            let bar_left = ui.min_rect().left();
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = SPACE_XS;
                draw_ruphykan_logo(ui);
                ui.add_space(SPACE_XS);

                // Flat borderless menu items: transparent idle, #222222 on hover or open.
                ui.scope(|ui| {
                    let v = ui.visuals_mut();
                    v.widgets.inactive.weak_bg_fill = egui::Color32::TRANSPARENT;
                    v.widgets.inactive.bg_fill = egui::Color32::TRANSPARENT;
                    v.widgets.inactive.bg_stroke = egui::Stroke::NONE;
                    v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, TEXT_MUTED);

                    v.widgets.hovered.weak_bg_fill = BG_INPUT;
                    v.widgets.hovered.bg_fill = BG_INPUT;
                    v.widgets.hovered.bg_stroke = egui::Stroke::NONE;
                    v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, TEXT_PRIMARY);

                    v.widgets.active.weak_bg_fill = BG_INPUT;
                    v.widgets.active.bg_fill = BG_INPUT;
                    v.widgets.active.bg_stroke = egui::Stroke::NONE;
                    v.widgets.active.fg_stroke = egui::Stroke::new(1.0, TEXT_PRIMARY);

                    v.widgets.open.weak_bg_fill = BG_INPUT;
                    v.widgets.open.bg_fill = BG_INPUT;
                    v.widgets.open.bg_stroke = egui::Stroke::NONE;
                    v.widgets.open.fg_stroke = egui::Stroke::new(1.0, TEXT_PRIMARY);

                    let scene_resp =
                        ui.menu_button(egui::RichText::new("Scene").size(12.0), |ui| {
                            draw_scene_menu_items(ui, editor, scene, actions);
                        });
                    scene_menu_rect = Some(scene_resp.response.rect);

                    ui.menu_button(egui::RichText::new("Editor").size(12.0), |ui| {
                        if ui.button("Save Scene (Ctrl+S)").clicked() {
                            editor.chrome.save_active_scene(scene, None);
                            ui.close();
                        }
                        if ui.button("Save Scene As... (Ctrl+Shift+S)").clicked() {
                            let name = editor
                                .chrome
                                .active_tab()
                                .map(|t| t.name.clone())
                                .unwrap_or_else(|| "untitled".to_string());
                            editor.chrome.save_as_path =
                                Some(format!("assets/scenes/{name}_copy.scene.ron"));
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Undo (Ctrl+Z)").clicked() {
                            if editor.chrome.undo(scene) {
                                editor.push_log("Undo");
                            }
                            ui.close();
                        }
                        if ui.button("Redo (Ctrl+Shift+Z)").clicked() {
                            if editor.chrome.redo(scene) {
                                editor.push_log("Redo");
                            }
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Toggle Drawer").clicked() {
                            editor.chrome.drawer_open = !editor.chrome.drawer_open;
                            ui.close();
                        }
                        if ui.button("Take Screenshot").clicked() {
                            actions.take_screenshot = true;
                            ui.close();
                        }
                        if ui.button("Toggle Wireframe").clicked() {
                            scene.wireframe_mode = !scene.wireframe_mode;
                            ui.close();
                        }
                    });
                    ui.menu_button(egui::RichText::new("Help").size(12.0), |ui| {
                        if ui.button("Controls").clicked() {
                            editor.chrome.drawer_open = true;
                            editor.chrome.drawer_tab = DrawerTab::Output;
                            editor.push_log(
                                "Play: WASD move, RMB look, P pause, ESC unlock, F12 shot",
                            );
                            editor.push_log(
                                "Editor: RMB orbit, Ctrl+S save, Ctrl+Z undo, Ctrl+D duplicate, Del delete, F focus, F5 reload shaders",
                            );
                            ui.close();
                        }
                        if ui.button("Copy System Info").clicked() {
                            editor.chrome.drawer_open = true;
                            editor.chrome.drawer_tab = DrawerTab::Output;
                            editor.push_log(format!(
                                "GPU {:.2} ms | VRAM {:.1}/{} MiB | {:.0} FPS",
                                metrics.gpu_timings.total_gpu_ms,
                                metrics.vram_used_mib,
                                metrics.vram_budget_mib,
                                metrics.fps
                            ));
                            ui.close();
                        }
                    });
                });

                // Align scene tabs' left edge with the live left panel / viewport edge.
                let left_w = ui
                    .ctx()
                    .data(|d| d.get_temp::<f32>(egui::Id::new("left_panel_live_w")))
                    .unwrap_or(244.0);
                let viewport_left_x = bar_left + left_w + SPACE_XS;
                let cur_x = ui.cursor().left();
                if viewport_left_x > cur_x {
                    ui.add_space(viewport_left_x - cur_x);
                } else {
                    ui.add_space(24.0);
                }

                // Multi-scene tabs: `terrain ×`, `untitled ×`, `+`
                let mut switch_to = None;
                let mut close_idx = None;
                let active_idx = editor.chrome.active_tab;
                let can_close = editor.chrome.tabs.len() > 1;
                for (i, tab) in editor.chrome.tabs.iter().enumerate() {
                    let active = i == active_idx;
                    let base = if tab.dirty {
                        format!("{} *", tab.name)
                    } else {
                        tab.name.clone()
                    };
                    let text = if can_close {
                        format!("{base}  x")
                    } else {
                        base
                    };
                    let galley = ui.painter().layout_no_wrap(
                        text.clone(),
                        egui::FontId::proportional(12.0),
                        if active { TEXT_PRIMARY } else { TEXT_MUTED },
                    );
                    let w = galley.size().x + SPACE_SM * 2.0;
                    let (rect, resp) =
                        ui.allocate_exact_size(egui::vec2(w, HEIGHT_BAR_BTN), egui::Sense::click());
                    let p = ui.painter();
                    if active {
                        let tab_cr = egui::CornerRadius {
                            nw: 6,
                            ne: 6,
                            sw: 0,
                            se: 0,
                        };
                        p.rect_filled(rect, tab_cr, BG_INPUT);
                        p.line_segment(
                            [
                                egui::pos2(rect.left() + 4.0, rect.top() + 1.0),
                                egui::pos2(rect.right() - 4.0, rect.top() + 1.0),
                            ],
                            egui::Stroke::new(2.0, ACCENT),
                        );
                    } else if resp.hovered() {
                        p.rect_filled(rect, egui::CornerRadius::same(RADIUS_BUTTON), BG_HOVER);
                    }
                    p.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        &text,
                        egui::FontId::proportional(12.0),
                        if active || resp.hovered() {
                            TEXT_PRIMARY
                        } else {
                            TEXT_SECONDARY
                        },
                    );
                    if resp.clicked() {
                        if can_close
                            && let Some(pos) = resp.interact_pointer_pos()
                            && pos.x >= rect.right() - 18.0
                        {
                            close_idx = Some(i);
                        } else {
                            switch_to = Some(i);
                        }
                    }
                }
                if let Some(i) = close_idx {
                    editor.chrome.request_close_tab(i, scene);
                } else if let Some(i) = switch_to {
                    editor.chrome.switch_tab(i, scene);
                }

                // `+` button opens a new empty scene tab (dark background).
                let (plus_r, plus_resp) =
                    ui.allocate_exact_size(egui::vec2(24.0, HEIGHT_BAR_BTN), egui::Sense::click());
                if plus_resp.hovered() {
                    ui.painter().rect_filled(
                        plus_r,
                        egui::CornerRadius::same(RADIUS_BUTTON),
                        BG_INPUT,
                    );
                }
                ui.painter().text(
                    plus_r.center(),
                    egui::Align2::CENTER_CENTER,
                    "+",
                    egui::FontId::proportional(14.0),
                    if plus_resp.hovered() {
                        TEXT_PRIMARY
                    } else {
                        TEXT_MUTED
                    },
                );
                if plus_resp.on_hover_text("New empty scene").clicked() {
                    editor.chrome.add_empty_tab(EmptyBackground::Dark, scene);
                }

                // Remaining horizontal space acts as a custom window drag bar.
                let controls_reserve = 210.0_f32;
                let drag_w = (ui.available_width() - controls_reserve).max(40.0);
                let (_drag_r, drag_resp) =
                    ui.allocate_exact_size(egui::vec2(drag_w, HEIGHT_BAR_BTN), egui::Sense::click_and_drag());
                if drag_resp.drag_started_by(egui::PointerButton::Primary) {
                    actions.start_window_drag = true;
                }
                if drag_resp.double_clicked() {
                    actions.toggle_maximize_window = true;
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;

                    // Window controls: × (close), □ (maximize), — (minimize)
                    let btn_size = egui::vec2(28.0, 24.0);
                    let (close_r, close_resp) =
                        ui.allocate_exact_size(btn_size, egui::Sense::click());
                    if close_resp.hovered() {
                        ui.painter().rect_filled(
                            close_r,
                            egui::CornerRadius::same(RADIUS_BUTTON),
                            egui::Color32::from_rgba_unmultiplied(210, 62, 62, 220),
                        );
                    }
                    let cc = close_r.center();
                    let close_col = if close_resp.hovered() {
                        egui::Color32::WHITE
                    } else {
                        TEXT_SECONDARY
                    };
                    let cs = egui::Stroke::new(1.3, close_col);
                    ui.painter().line_segment(
                        [egui::pos2(cc.x - 4.0, cc.y - 4.0), egui::pos2(cc.x + 4.0, cc.y + 4.0)],
                        cs,
                    );
                    ui.painter().line_segment(
                        [egui::pos2(cc.x - 4.0, cc.y + 4.0), egui::pos2(cc.x + 4.0, cc.y - 4.0)],
                        cs,
                    );
                    if close_resp.on_hover_text("Close").clicked() {
                        actions.quit_requested = true;
                    }

                    let (max_r, max_resp) = ui.allocate_exact_size(btn_size, egui::Sense::click());
                    if max_resp.hovered() {
                        ui.painter().rect_filled(
                            max_r,
                            egui::CornerRadius::same(RADIUS_BUTTON),
                            BG_HOVER,
                        );
                    }
                    let max_col = if max_resp.hovered() {
                        TEXT_PRIMARY
                    } else {
                        TEXT_SECONDARY
                    };
                    ui.painter().rect_stroke(
                        egui::Rect::from_center_size(max_r.center(), egui::vec2(8.5, 8.5)),
                        1.0,
                        egui::Stroke::new(1.2, max_col),
                        egui::StrokeKind::Inside,
                    );
                    if max_resp.on_hover_text("Maximize / Restore").clicked() {
                        actions.toggle_maximize_window = true;
                    }

                    let (min_r, min_resp) = ui.allocate_exact_size(btn_size, egui::Sense::click());
                    if min_resp.hovered() {
                        ui.painter().rect_filled(
                            min_r,
                            egui::CornerRadius::same(RADIUS_BUTTON),
                            BG_HOVER,
                        );
                    }
                    let min_col = if min_resp.hovered() {
                        TEXT_PRIMARY
                    } else {
                        TEXT_SECONDARY
                    };
                    let mc = min_r.center();
                    ui.painter().line_segment(
                        [egui::pos2(mc.x - 4.5, mc.y + 2.5), egui::pos2(mc.x + 4.5, mc.y + 2.5)],
                        egui::Stroke::new(1.3, min_col),
                    );
                    if min_resp.on_hover_text("Minimize").clicked() {
                        actions.minimize_window = true;
                    }

                    ui.add_space(SPACE_SM);
                    let (sep_r, _) =
                        ui.allocate_exact_size(egui::vec2(1.0, HEIGHT_BAR_BTN - 8.0), egui::Sense::hover());
                    ui.painter().line_segment(
                        [sep_r.center_top(), sep_r.center_bottom()],
                        egui::Stroke::new(1.0, HAIRLINE),
                    );
                    ui.add_space(SPACE_SM);

                    let active_play = editor.runtime.play_state == PlayState::Playing;
                    let active_pause = editor.runtime.play_state == PlayState::Paused;
                    if let Some(action) = transport_group(ui, active_play, active_pause) {
                        match action {
                            TransportIcon::Play => {
                                editor.runtime.play_state = PlayState::Playing;
                                actions.enter_play = true;
                            }
                            TransportIcon::Pause => {
                                editor.push_log(
                                    "Pause is available while in Play mode (press Play first).",
                                );
                            }
                            TransportIcon::Stop => {
                                editor.runtime.play_state = PlayState::Editing;
                                scene.time_speed_index = 0;
                                actions.stop_play = true;
                                editor.push_log("Simulation reset.");
                            }
                        }
                    }
                });
            });
        });

    if editor.chrome.force_open_scene_menu
        && let Some(rect) = scene_menu_rect
    {
        let ctx = ui.ctx().clone();
        egui::Area::new(egui::Id::new("forced_scene_menu_popup"))
            .order(egui::Order::Foreground)
            .fixed_pos(egui::pos2(rect.left(), rect.bottom() + 2.0))
            .show(&ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .stroke(egui::Stroke::new(1.0, HAIRLINE))
                    .corner_radius(egui::CornerRadius::same(RADIUS_BUTTON))
                    .inner_margin(egui::Margin::same(SPACE_XS as i8))
                    .show(ui, |ui| {
                        ui.set_min_width(156.0);
                        ui.with_layout(egui::Layout::top_down_justified(egui::Align::LEFT), |ui| {
                            let v = ui.visuals_mut();
                            v.widgets.inactive.weak_bg_fill = egui::Color32::TRANSPARENT;
                            v.widgets.inactive.bg_fill = egui::Color32::TRANSPARENT;
                            v.widgets.inactive.bg_stroke = egui::Stroke::NONE;
                            v.widgets.hovered.weak_bg_fill = BG_HOVER;
                            v.widgets.hovered.bg_fill = BG_HOVER;
                            v.widgets.hovered.bg_stroke = egui::Stroke::NONE;
                            draw_scene_menu_items(ui, editor, scene, actions);
                        });
                    });
            });
    }
}

fn draw_scene_menu_items(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    actions: &mut EditorActions,
) {
    if ui.button("New (Dark)").clicked() {
        editor.chrome.add_empty_tab(EmptyBackground::Dark, scene);
        ui.close();
    }
    if ui.button("New (White)").clicked() {
        editor.chrome.add_empty_tab(EmptyBackground::White, scene);
        ui.close();
    }
    if ui.button("Open").clicked() {
        let selected_path = editor
            .chrome
            .selected_fs_path
            .strip_prefix("res://")
            .unwrap_or("")
            .to_string();
        let target = if selected_path.ends_with(".scene.ron")
            && std::path::Path::new(&selected_path).exists()
        {
            selected_path
        } else {
            DEFAULT_TERRAIN_SCENE_PATH.to_string()
        };
        editor.chrome.load_scene_from_path(&target, scene);
        ui.close();
    }
    if ui.button("Save").clicked() {
        editor.chrome.save_active_scene(scene, None);
        ui.close();
    }
    if ui.button("Save As...").clicked() {
        let name = editor
            .chrome
            .tabs
            .get(editor.chrome.active_tab)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| "untitled".to_string());
        editor.chrome.save_as_path = Some(format!("assets/scenes/{name}_copy.scene.ron"));
        ui.close();
    }
    ui.separator();
    if ui.button("Reload Shaders").clicked() {
        actions.reload_shaders = true;
        ui.close();
    }
    ui.separator();
    if ui.button("Quit").clicked() {
        actions.quit_requested = true;
        ui.close();
    }
}
