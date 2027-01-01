//! Bottom auto-hiding drawer and slim telemetry status bar.

use crate::scene::world::SceneState;

use super::theme::{
    BG_CANVAS, BG_PANEL, HEIGHT_CTRL, RADIUS_PANEL, SPACE_SM, SPACE_XS, TEXT_MUTED, TEXT_SECONDARY,
};
use super::widgets::{draw_status_indicator, pin_button, tab_button};
use super::{DrawerTab, EditorMetrics, EditorState};

pub fn draw_bottom_panel(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    metrics: &EditorMetrics,
) {
    let ctx = ui.ctx().clone();
    let screen = ctx.content_rect();
    let (hover_pos, any_down) = ctx.input(|i| (i.pointer.hover_pos(), i.pointer.any_down()));

    if editor.chrome.drawer_pinned {
        editor.chrome.drawer_open = true;
    } else if !editor.chrome.drawer_open {
        if let Some(p) = hover_pos
            && p.y >= screen.bottom() - 24.0
        {
            editor.chrome.drawer_open = true;
        }
    } else if !any_down && hover_pos.is_none_or(|p| p.y < screen.bottom() - 148.0) {
        editor.chrome.drawer_open = false;
    }

    let drawer_h = if editor.chrome.drawer_open {
        136.0
    } else {
        26.0
    };
    egui::Panel::bottom("verugeng_bottom_drawer")
        .exact_size(drawer_h)
        .frame(
            egui::Frame::NONE
                .fill(BG_CANVAS)
                .inner_margin(egui::Margin::symmetric(SPACE_XS as i8, 2)),
        )
        .show(ui, |ui| {
            let bar_w = ui.available_width();
            egui::Frame::NONE
                .fill(BG_PANEL)
                .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
                .inner_margin(egui::Margin::symmetric(
                    SPACE_SM as i8,
                    if editor.chrome.drawer_open {
                        SPACE_XS as i8
                    } else {
                        2
                    },
                ))
                .show(ui, |ui| {
                    if !editor.chrome.drawer_open {
                        ui.horizontal_centered(|ui| {
                            let pill_w = 44.0_f32;
                            let pill_x = ui.max_rect().center().x;
                            let pill_y = ui.max_rect().center().y;
                            let pill = egui::Rect::from_center_size(
                                egui::pos2(pill_x, pill_y),
                                egui::vec2(pill_w, 3.0),
                            );
                            ui.painter().rect_filled(
                                pill,
                                egui::CornerRadius::same(2),
                                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 42),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    draw_status_indicator(ui, metrics.frame_ms);
                                    let status_text = format_status(bar_w, metrics);
                                    ui.label(
                                        egui::RichText::new(status_text)
                                            .monospace()
                                            .size(10.5)
                                            .color(TEXT_SECONDARY),
                                    );
                                },
                            );
                        });
                        return;
                    }

                    ui.set_min_height((drawer_h - 12.0).max(80.0));
                    ui.allocate_ui_with_layout(
                        egui::vec2(ui.available_width(), HEIGHT_CTRL),
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            ui.spacing_mut().item_spacing.x = SPACE_XS;
                            for (tab, lbl) in [
                                (DrawerTab::Output, "Output"),
                                (DrawerTab::Performance, "Perf"),
                            ] {
                                if tab_button(ui, editor.chrome.drawer_tab == tab, lbl, HEIGHT_CTRL)
                                    .clicked()
                                {
                                    editor.chrome.drawer_tab = tab;
                                    editor.chrome.drawer_open = true;
                                }
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let tip = if editor.chrome.drawer_pinned {
                                        "Unpin drawer (auto-hide)"
                                    } else {
                                        "Pin drawer open"
                                    };
                                    if pin_button(ui, editor.chrome.drawer_pinned, tip) {
                                        editor.chrome.drawer_pinned = !editor.chrome.drawer_pinned;
                                    }
                                    ui.add_space(SPACE_XS);
                                    draw_status_indicator(ui, metrics.frame_ms);
                                    let status_text = format_status(bar_w, metrics);
                                    ui.label(
                                        egui::RichText::new(status_text)
                                            .monospace()
                                            .size(11.0)
                                            .color(TEXT_SECONDARY),
                                    );
                                },
                            );
                        },
                    );

                    ui.add_space(SPACE_XS);
                    ui.separator();
                    ui.add_space(SPACE_XS);
                    match editor.chrome.drawer_tab {
                        DrawerTab::Output => {
                            egui::ScrollArea::vertical()
                                .max_height(72.0)
                                .show(ui, |ui| {
                                    for line in editor.chrome.logs.iter().rev().take(12) {
                                        ui.label(
                                            egui::RichText::new(line)
                                                .monospace()
                                                .size(11.0)
                                                .color(TEXT_MUTED),
                                        );
                                    }
                                });
                        }
                        DrawerTab::Performance => {
                            let t = metrics.gpu_timings;
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = SPACE_SM;
                                ui.label(format!("Mode {}", scene.camera.state_label()));
                                ui.label(format!(
                                    "Sun {:.1}°",
                                    scene.sun.elevation_rad.to_degrees()
                                ));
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
                                    ui.label(
                                        egui::RichText::new("CPU").size(11.0).color(TEXT_MUTED),
                                    );
                                    for (name, calls, ms) in &metrics.cpu_spans {
                                        let text = if *calls > 1 {
                                            format!("{name} {ms:.2} ms ({calls}x)")
                                        } else {
                                            format!("{name} {ms:.2} ms")
                                        };
                                        ui.label(text);
                                    }
                                });
                            }
                            let ratio = (metrics.vram_used_mib
                                / metrics.vram_budget_mib.max(1) as f64)
                                .clamp(0.0, 1.0) as f32;
                            ui.add(egui::ProgressBar::new(ratio).text(format!(
                                "VRAM {:.1} / {} MiB",
                                metrics.vram_used_mib, metrics.vram_budget_mib
                            )));
                        }
                    }
                });
        });
}

fn format_status(bar_w: f32, metrics: &EditorMetrics) -> String {
    if bar_w >= 860.0 {
        format!(
            "{:>3.0} FPS  |  {:>5.2} ms  |  GPU {:>5.2} ms  |  VRAM {:>5.1}/{} MiB",
            metrics.fps,
            metrics.frame_ms,
            metrics.gpu_timings.total_gpu_ms,
            metrics.vram_used_mib,
            metrics.vram_budget_mib
        )
    } else if bar_w >= 620.0 {
        format!(
            "{:>3.0} FPS | {:>4.1} ms | GPU {:>4.1} ms",
            metrics.fps, metrics.frame_ms, metrics.gpu_timings.total_gpu_ms
        )
    } else {
        format!("{:>3.0} FPS | {:>4.1} ms", metrics.fps, metrics.frame_ms)
    }
}
