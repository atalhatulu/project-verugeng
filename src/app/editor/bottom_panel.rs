//! Full-width slim status bar and center-docked resizable Output Log / Perf drawer.

use crate::scene::world::SceneState;

use super::theme::{
    ACCENT, BG_CANVAS, BG_HOVER, BG_INPUT, BG_PANEL, HAIRLINE, HEIGHT_CTRL, RADIUS_BUTTON,
    RADIUS_PANEL, SPACE_SM, SPACE_XS, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};
use super::widgets::{draw_status_indicator, pin_button, tab_button};
use super::{DrawerTab, EditorMetrics, EditorState, LogLevel};

const COLOR_WARN: egui::Color32 = egui::Color32::from_rgb(0xE8, 0xB8, 0x4B);
const COLOR_ERR: egui::Color32 = egui::Color32::from_rgb(0xE0, 0x62, 0x5A);

/// Full-width slim status bar anchored to the very bottom of the editor window.
pub fn draw_status_bar(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &SceneState,
    metrics: &EditorMetrics,
) {
    let status_h = editor.chrome.dock.status_bar_height;
    let (_, warn_count, err_count) = editor.chrome.log_counts();
    let is_dirty = editor.chrome.active_tab().is_some_and(|t| t.dirty);
    let selected_info = editor.chrome.selected_entity.and_then(|h| {
        if !scene.runtime.is_alive(h) {
            return None;
        }
        let idx = h.index as usize;
        let name = scene.runtime.names.get(idx)?.as_str();
        let pos = scene
            .runtime
            .local_transforms
            .get(idx)
            .map(|t| t.position)
            .unwrap_or([0.0; 3]);
        Some((name.to_string(), pos))
    });

    egui::Panel::bottom("verugeng_status_bar")
        .exact_size(status_h)
        .frame(
            egui::Frame::NONE
                .fill(BG_PANEL)
                .stroke(egui::Stroke::new(1.0, HAIRLINE))
                .inner_margin(egui::Margin::symmetric(SPACE_SM as i8, 0)),
        )
        .show(ui, |ui| {
            let bar_w = ui.available_width();
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = SPACE_SM;
                let toggle_lbl = if editor.chrome.drawer_open {
                    "▾ Output Log"
                } else {
                    "▸ Output Log"
                };
                if ui
                    .add(
                        egui::Button::new(
                            egui::RichText::new(toggle_lbl)
                                .size(10.5)
                                .color(TEXT_SECONDARY),
                        )
                        .fill(if editor.chrome.drawer_open {
                            BG_HOVER
                        } else {
                            egui::Color32::TRANSPARENT
                        })
                        .stroke(egui::Stroke::NONE)
                        .corner_radius(egui::CornerRadius::same(RADIUS_BUTTON)),
                    )
                    .clicked()
                {
                    editor.chrome.drawer_open = !editor.chrome.drawer_open;
                    editor.chrome.drawer_pinned = editor.chrome.drawer_open;
                }

                ui.label(
                    egui::RichText::new(editor.chrome.last_status_message())
                        .size(10.5)
                        .color(TEXT_MUTED),
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = SPACE_SM;
                    ui.label(
                        egui::RichText::new("Vulkan")
                            .size(10.5)
                            .color(TEXT_MUTED),
                    );
                    draw_status_indicator(ui, metrics.frame_ms);
                    ui.label(
                        egui::RichText::new(format_status(bar_w, metrics))
                            .monospace()
                            .size(10.5)
                            .color(TEXT_SECONDARY),
                    );
                    ui.label(
                        egui::RichText::new(format!("△ {warn_count}  ⊗ {err_count}"))
                            .monospace()
                            .size(10.5)
                            .color(if err_count > 0 {
                                COLOR_ERR
                            } else if warn_count > 0 {
                                COLOR_WARN
                            } else {
                                TEXT_MUTED
                            }),
                    );
                    if bar_w >= 960.0
                        && let Some((name, pos)) = selected_info
                    {
                        ui.label(
                            egui::RichText::new(format!(
                                "Selected: {name}  XYZ: {:.2}, {:.2}, {:.2}",
                                pos[0], pos[1], pos[2]
                            ))
                            .size(10.5)
                            .color(TEXT_MUTED),
                        );
                    }
                    if is_dirty {
                        ui.label(
                            egui::RichText::new("• Unsaved Changes")
                                .size(10.5)
                                .color(ACCENT),
                        );
                    }
                });
            });
        });
}

/// Vertically resizable Output Log / Performance drawer docked inside the center column.
pub fn draw_bottom_drawer(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    metrics: &EditorMetrics,
) {
    if !editor.chrome.drawer_open {
        return;
    }

    let ctx = ui.ctx().clone();
    let screen = ctx.content_rect();
    let ranges = editor.chrome.dock.clamped_ranges(
        screen.width(),
        screen.height(),
        editor.chrome.left_pinned,
        editor.chrome.right_pinned,
    );
    let default_h = editor
        .chrome
        .dock
        .bottom_height
        .clamp(ranges.bottom_min, ranges.bottom_max);

    let panel_resp = egui::Panel::bottom("verugeng_bottom_drawer")
        .resizable(true)
        .default_size(default_h)
        .size_range(ranges.bottom_min..=ranges.bottom_max)
        .frame(
            egui::Frame::NONE
                .fill(BG_CANVAS)
                .inner_margin(egui::Margin::symmetric(SPACE_XS as i8, SPACE_XS as i8)),
        )
        .show(ui, |ui| {
            let inner_h = ui.available_height();
            egui::Frame::NONE
                .fill(BG_PANEL)
                .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
                .inner_margin(egui::Margin::symmetric(SPACE_SM as i8, SPACE_XS as i8))
                .show(ui, |ui| {
                    ui.set_min_height((inner_h - SPACE_XS * 2.0).max(60.0));
                    ui.allocate_ui_with_layout(
                        egui::vec2(ui.available_width(), HEIGHT_CTRL),
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            ui.spacing_mut().item_spacing.x = SPACE_XS;
                            for (tab, lbl) in [
                                (DrawerTab::Output, "Output Log"),
                                (DrawerTab::Performance, "Perf"),
                            ] {
                                if tab_button(ui, editor.chrome.drawer_tab == tab, lbl, HEIGHT_CTRL)
                                    .clicked()
                                {
                                    editor.chrome.drawer_tab = tab;
                                }
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let tip = if editor.chrome.drawer_pinned {
                                        "Collapse drawer"
                                    } else {
                                        "Pin drawer open"
                                    };
                                    if pin_button(ui, editor.chrome.drawer_pinned, tip) {
                                        editor.chrome.drawer_pinned = !editor.chrome.drawer_pinned;
                                        if !editor.chrome.drawer_pinned {
                                            editor.chrome.drawer_open = false;
                                        }
                                    }
                                },
                            );
                        },
                    );

                    ui.add_space(SPACE_XS);
                    match editor.chrome.drawer_tab {
                        DrawerTab::Output => draw_output_log_tab(ui, editor),
                        DrawerTab::Performance => draw_perf_tab(ui, scene, metrics),
                    }
                });
        });

    let live_h = panel_resp.response.rect.height();
    if live_h > 0.0 {
        editor.chrome.dock.bottom_height = live_h;
    }
}

fn level_pill(
    ui: &mut egui::Ui,
    active: &mut bool,
    label: &str,
    count: usize,
    accent: egui::Color32,
) {
    let text = format!("{label}  {count}");
    let fill = if *active { BG_HOVER } else { BG_INPUT };
    let color = if *active { accent } else { TEXT_MUTED };
    let stroke = if *active {
        egui::Stroke::new(1.0, accent.gamma_multiply(0.55))
    } else {
        egui::Stroke::new(1.0, HAIRLINE)
    };
    if ui
        .add(
            egui::Button::new(egui::RichText::new(text).size(10.5).color(color))
                .fill(fill)
                .stroke(stroke)
                .corner_radius(egui::CornerRadius::same(RADIUS_BUTTON))
                .min_size(egui::vec2(0.0, 20.0)),
        )
        .clicked()
    {
        *active = !*active;
    }
}

fn draw_output_log_tab(ui: &mut egui::Ui, editor: &mut EditorState) {
    let (info_count, warn_count, err_count) = editor.chrome.log_counts();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = SPACE_XS;
        level_pill(
            ui,
            &mut editor.chrome.log_show_info,
            "Messages",
            info_count,
            TEXT_PRIMARY,
        );
        level_pill(
            ui,
            &mut editor.chrome.log_show_warn,
            "Warnings",
            warn_count,
            COLOR_WARN,
        );
        level_pill(
            ui,
            &mut editor.chrome.log_show_error,
            "Errors",
            err_count,
            COLOR_ERR,
        );
        if ui
            .add(
                egui::Button::new(egui::RichText::new("Clear").size(10.5).color(TEXT_MUTED))
                    .fill(BG_INPUT)
                    .stroke(egui::Stroke::new(1.0, HAIRLINE))
                    .corner_radius(egui::CornerRadius::same(RADIUS_BUTTON))
                    .min_size(egui::vec2(0.0, 20.0)),
            )
            .clicked()
        {
            editor.chrome.logs.clear();
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_sized(
                [180.0, 20.0],
                egui::TextEdit::singleline(&mut editor.chrome.log_filter)
                    .hint_text("Filter text...")
                    .font(egui::TextStyle::Body),
            );
            ui.label(egui::RichText::new("Find:").size(10.5).color(TEXT_MUTED));
        });
    });

    ui.add_space(SPACE_XS);
    ui.separator();
    let filter = editor.chrome.log_filter.to_ascii_lowercase();
    let show_info = editor.chrome.log_show_info;
    let show_warn = editor.chrome.log_show_warn;
    let show_error = editor.chrome.log_show_error;

    egui::ScrollArea::vertical()
        .id_salt("output_log_scroll")
        .stick_to_bottom(true)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let mut any_shown = false;
            for entry in &editor.chrome.logs {
                let visible = match entry.level {
                    LogLevel::Info => show_info,
                    LogLevel::Warn => show_warn,
                    LogLevel::Error => show_error,
                };
                if !visible {
                    continue;
                }
                if !filter.is_empty()
                    && !entry.message.to_ascii_lowercase().contains(&filter)
                    && !entry.category.to_ascii_lowercase().contains(&filter)
                {
                    continue;
                }
                any_shown = true;
                let msg_color = match entry.level {
                    LogLevel::Info => TEXT_SECONDARY,
                    LogLevel::Warn => COLOR_WARN,
                    LogLevel::Error => COLOR_ERR,
                };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = SPACE_SM;
                    ui.label(
                        egui::RichText::new(&entry.timestamp)
                            .monospace()
                            .size(10.5)
                            .color(TEXT_MUTED),
                    );
                    ui.label(
                        egui::RichText::new(entry.category)
                            .monospace()
                            .size(10.5)
                            .color(TEXT_MUTED),
                    );
                    ui.label(
                        egui::RichText::new(&entry.message)
                            .monospace()
                            .size(11.0)
                            .color(msg_color),
                    );
                });
            }
            if !any_shown {
                ui.label(
                    egui::RichText::new("No log entries match the current filter.")
                        .size(10.5)
                        .color(TEXT_MUTED),
                );
            }
        });
}

fn draw_perf_tab(ui: &mut egui::Ui, scene: &SceneState, metrics: &EditorMetrics) {
    let t = metrics.gpu_timings;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = SPACE_SM;
        ui.label(format!("Mode {}", scene.camera.state_label()));
        ui.label(format!("Sun {:.1}°", scene.sun.elevation_rad.to_degrees()));
        ui.separator();
        ui.label(format!("Sky {:.2} ms", t.sky_ms));
        ui.label(format!("Shadow {:.2} ms", t.shadow_ms));
        ui.label(format!("Terrain {:.2} ms", t.terrain_ms));
        ui.label(format!("AOF {:.2} ms", t.aof_ms));
        ui.label(format!("Clouds {:.2} ms", t.clouds_ms));
        ui.label(format!("Water {:.2} ms", t.water_ms));
        ui.label(format!("Foliage {:.2} ms", t.foliage_ms));
        ui.label(format!("Post {:.2} ms", t.post_ms));
        ui.label(format!("Total GPU {:.2} ms", t.total_gpu_ms));
    });
    if !metrics.cpu_spans.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = SPACE_SM;
            ui.label(egui::RichText::new("CPU").size(11.0).color(TEXT_MUTED));
            for (name, calls, ms) in &metrics.cpu_spans {
                let text = if *calls > 1 {
                    format!("{name} {ms:.2} ms ({calls}x)")
                } else {
                    format!("{name} {ms:.2} ms")
                };
                ui.label(
                    egui::RichText::new(text)
                        .monospace()
                        .size(11.0)
                        .color(TEXT_SECONDARY),
                );
            }
        });
    }
}

fn format_status(bar_w: f32, metrics: &EditorMetrics) -> String {
    let vram = if metrics.vram_budget_mib > 0 {
        format!(
            "VRAM {:.1}/{:.0} MiB",
            metrics.vram_used_mib, metrics.vram_budget_mib
        )
    } else {
        format!("VRAM {:.1} MiB", metrics.vram_used_mib)
    };
    if bar_w >= 860.0 {
        format!(
            "{:3.0} FPS  |  {:.2} ms  |  GPU {:.2} ms  |  {vram}",
            metrics.fps, metrics.frame_ms, metrics.gpu_timings.total_gpu_ms
        )
    } else {
        format!(
            "{:3.0} FPS  |  {:.2} ms  |  {vram}",
            metrics.fps, metrics.frame_ms
        )
    }
}
