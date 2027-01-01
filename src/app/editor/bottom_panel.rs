//! Bottom collapsible drawer and status/telemetry bar (floating panel).

use crate::scene::world::SceneState;

use super::theme::{
    BG_CANVAS, BG_PANEL, HEIGHT_CTRL, RADIUS_PANEL, SPACE_SM, SPACE_XS, TEXT_MUTED, TEXT_SECONDARY,
};
use super::widgets::{action_button, draw_status_indicator, tab_button};
use super::{DrawerTab, EditorMetrics, EditorState};

pub fn draw_bottom_panel(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    metrics: &EditorMetrics,
) {
    let drawer_h = if editor.chrome.drawer_open {
        136.0
    } else {
        44.0
    };
    egui::Panel::bottom("verugeng_bottom_drawer")
        .exact_size(drawer_h)
        .frame(
            egui::Frame::NONE
                .fill(BG_CANVAS)
                .inner_margin(egui::Margin::same(SPACE_XS as i8)),
        )
        .show(ui, |ui| {
            let bar_w = ui.available_width();
            egui::Frame::NONE
                .fill(BG_PANEL)
                .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
                .inner_margin(egui::Margin::symmetric(SPACE_SM as i8, SPACE_XS as i8))
                .show(ui, |ui| {
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = SPACE_XS;
                        let pin_lbl = if editor.chrome.drawer_pinned {
                            "Pinned"
                        } else if editor.chrome.drawer_open {
                            "Close"
                        } else {
                            "Drawer"
                        };
                        if action_button(
                            ui,
                            pin_lbl,
                            editor.chrome.drawer_pinned || editor.chrome.drawer_open,
                            58.0,
                        )
                        .clicked()
                        {
                            if editor.chrome.drawer_open || editor.chrome.drawer_pinned {
                                editor.chrome.drawer_pinned = false;
                                editor.chrome.drawer_open = false;
                            } else {
                                editor.chrome.drawer_open = true;
                            }
                        }
                        ui.add_space(SPACE_XS);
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
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            draw_status_indicator(ui, metrics.frame_ms);
                            let status_text = if bar_w >= 860.0 {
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
                                    metrics.fps,
                                    metrics.frame_ms,
                                    metrics.gpu_timings.total_gpu_ms
                                )
                            } else {
                                format!("{:>3.0} FPS | {:>4.1} ms", metrics.fps, metrics.frame_ms)
                            };
                            ui.label(
                                egui::RichText::new(status_text)
                                    .monospace()
                                    .size(11.0)
                                    .color(TEXT_SECONDARY),
                            );
                        });
                    });

                    if editor.chrome.drawer_open {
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
                                let ratio = (metrics.vram_used_mib
                                    / metrics.vram_budget_mib.max(1) as f64)
                                    .clamp(0.0, 1.0) as f32;
                                ui.add(egui::ProgressBar::new(ratio).text(format!(
                                    "VRAM {:.1} / {} MiB",
                                    metrics.vram_used_mib, metrics.vram_budget_mib
                                )));
                            }
                        }
                    }
                });
        });
}
