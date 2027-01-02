//! Right dock panel: Inspector editing only the selected `RuntimeScene` node.

use crate::scene::asset::{PrimitiveKind, TransformData};
use crate::scene::camera::MovementMode;
use crate::scene::runtime::{EntityHandle, PointLightState, SceneFeature};
use crate::scene::world::SceneState;

use super::theme::{
    ACCENT, AXIS_X, AXIS_Y, AXIS_Z, BG_CANVAS, BG_HOVER, BG_INPUT, BG_PANEL, HAIRLINE,
    RADIUS_BUTTON, RADIUS_PANEL, SPACE_SM, SPACE_XS, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
    card_frame,
};
use super::widgets::{
    action_button, filter_input, pin_button, section_block, segmented_row, slider_row_float,
    slider_row_hhmm,
};

fn section_matches(filter: &str, keywords: &str) -> bool {
    filter.is_empty() || keywords.contains(filter)
}
use super::{EditorMetrics, EditorState};

fn format_override_value(v: &crate::scene::asset::OverrideValue) -> String {
    use crate::scene::asset::OverrideValue;
    match v {
        OverrideValue::Bool(b) => b.to_string(),
        OverrideValue::Float(f) => format!("{f:.2}"),
        OverrideValue::Vec3(p) => format!("({:.2}, {:.2}, {:.2})", p[0], p[1], p[2]),
    }
}

fn draw_inspector_contents(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    inner_h: f32,
) {
    egui::Frame::NONE
        .fill(BG_PANEL)
        .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
        .inner_margin(egui::Margin::same(SPACE_SM as i8))
        .show(ui, |ui| {
            ui.set_min_height((inner_h - SPACE_SM * 2.0).max(100.0));
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Inspector")
                        .strong()
                        .size(12.0)
                        .color(TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let tip = if editor.chrome.right_pinned {
                        "Unpin Inspector (auto-hide)"
                    } else {
                        "Pin Inspector open"
                    };
                    if pin_button(ui, editor.chrome.right_pinned, tip) {
                        editor.chrome.right_pinned = !editor.chrome.right_pinned;
                        editor.chrome.right_hover_open = !editor.chrome.right_pinned;
                    }
                });
            });
            ui.add_space(SPACE_XS);
            let selected_live = editor
                .chrome
                .selected_entity
                .filter(|&h| scene.runtime.is_alive(h));
            if let Some(h) = selected_live {
                draw_entity_inspector(ui, editor, scene, h);
            } else {
                editor.chrome.selected_entity = None;
                ui.add_space(SPACE_SM);
                ui.label(
                    egui::RichText::new("No node selected.")
                        .size(11.5)
                        .color(TEXT_SECONDARY),
                );
                ui.label(
                    egui::RichText::new("Click a node in the Scene tree or viewport.")
                        .size(10.5)
                        .color(TEXT_MUTED),
                );
            }
        });
}

pub fn draw_inspector_panel(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    _metrics: &EditorMetrics,
) {
    let ctx = ui.ctx().clone();
    let screen = ctx.content_rect();
    let ranges = editor.chrome.dock.clamped_ranges(
        screen.width(),
        screen.height(),
        editor.chrome.left_pinned,
        editor.chrome.right_pinned,
    );
    if editor.chrome.right_pinned {
        let default_w = editor
            .chrome
            .dock
            .right_width
            .clamp(ranges.right_min, ranges.right_max);
        let panel_resp = egui::Panel::right("verugeng_inspector")
            .resizable(true)
            .default_size(default_w)
            .size_range(ranges.right_min..=ranges.right_max)
            .frame(
                egui::Frame::NONE
                    .fill(BG_CANVAS)
                    .inner_margin(egui::Margin::same(SPACE_XS as i8)),
            )
            .show(ui, |ui| {
                let inner_h = ui.available_height();
                draw_inspector_contents(ui, editor, scene, inner_h);
            });
        let live_w = panel_resp.response.rect.width();
        if live_w > 0.0 {
            editor.chrome.dock.right_width = live_w;
        }
        return;
    }

    let top_y = screen.top() + editor.chrome.dock.top_bar_height;
    let status_h = editor.chrome.dock.status_bar_height;
    let overlay_w = editor
        .chrome
        .dock
        .right_width
        .clamp(ranges.right_min, ranges.right_max);
    let (hover_pos, any_down) = ctx.input(|i| (i.pointer.hover_pos(), i.pointer.any_down()));
    if !editor.chrome.right_hover_open {
        if let Some(p) = hover_pos
            && p.x >= screen.right() - 14.0
            && p.y > top_y
            && p.y < screen.bottom() - status_h
        {
            editor.chrome.right_hover_open = true;
        }
    } else if !any_down
        && !ctx.egui_wants_keyboard_input()
        && hover_pos.is_none_or(|p| p.x < screen.right() - overlay_w - 16.0)
    {
        editor.chrome.right_hover_open = false;
    }

    if editor.chrome.right_hover_open {
        let h = (screen.height() - editor.chrome.dock.top_bar_height - status_h).max(160.0);
        egui::Area::new(egui::Id::new("inspector_autohide_overlay"))
            .order(egui::Order::Foreground)
            .fixed_pos(egui::pos2(screen.right() - overlay_w, top_y))
            .show(&ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_CANVAS)
                    .inner_margin(egui::Margin::same(SPACE_XS as i8))
                    .show(ui, |ui| {
                        let inner_w = (overlay_w - SPACE_XS * 2.0).max(180.0);
                        ui.set_width(inner_w);
                        ui.set_min_height(h - SPACE_XS * 2.0);
                        ui.set_max_height(h - SPACE_XS * 2.0);
                        draw_inspector_contents(ui, editor, scene, h - SPACE_XS * 2.0);
                    });
            });
    } else {
        egui::Area::new(egui::Id::new("inspector_autohide_handle"))
            .order(egui::Order::Foreground)
            .interactable(false)
            .fixed_pos(egui::pos2(screen.right() - 6.0, screen.center().y - 22.0))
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

#[allow(clippy::too_many_arguments)]
fn draw_godot_vec3_group(
    ui: &mut egui::Ui,
    label: &str,
    v: &mut [f32; 3],
    default: [f32; 3],
    speed: f32,
    decimals: usize,
    suffix: &str,
    show_rot_track: bool,
    scale_link: Option<&mut bool>,
) -> bool {
    let mut changed = false;
    let is_modified = (0..3).any(|i| (v[i] - default[i]).abs() > 1e-3);

    // Label row + optional reset arrow on the right
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).size(11.0).color(TEXT_SECONDARY));
        if is_modified {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (rr, rresp) =
                    ui.allocate_exact_size(egui::vec2(16.0, 16.0), egui::Sense::click());
                if rresp.hovered() {
                    ui.painter()
                        .rect_filled(rr, egui::CornerRadius::same(3), BG_HOVER);
                }
                let col = if rresp.hovered() {
                    TEXT_PRIMARY
                } else {
                    TEXT_MUTED
                };
                let c = rr.center();
                let st = egui::Stroke::new(1.2, col);
                ui.painter().circle_stroke(c, 4.2, st);
                // Small top-right arrow head
                ui.painter().line_segment(
                    [
                        egui::pos2(c.x + 1.5, c.y - 4.2),
                        egui::pos2(c.x + 4.5, c.y - 4.2),
                    ],
                    st,
                );
                ui.painter().line_segment(
                    [
                        egui::pos2(c.x + 4.5, c.y - 4.2),
                        egui::pos2(c.x + 4.5, c.y - 1.2),
                    ],
                    st,
                );
                if rresp.on_hover_text(format!("Reset {label}")).clicked() {
                    *v = default;
                    changed = true;
                }
            });
        }
    });

    // Single full-width rounded dark box containing x | y | z (+ optional link toggle)
    let link_reserve = if scale_link.is_some() { 22.0 } else { 0.0 };
    let old_v = *v;
    let mut changed_axis: Option<usize> = None;

    egui::Frame::NONE
        .fill(BG_INPUT)
        .stroke(egui::Stroke::new(1.0, HAIRLINE))
        .corner_radius(egui::CornerRadius::same(RADIUS_BUTTON))
        .inner_margin(egui::Margin::symmetric(6, 4))
        .show(ui, |ui| {
            let total_w = (ui.available_width() - link_reserve).max(120.0);
            let col_w = (total_w - 8.0) / 3.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for (axis_idx, letter, color) in [
                    (0usize, "x", AXIS_X),
                    (1usize, "y", AXIS_Y),
                    (2usize, "z", AXIS_Z),
                ] {
                    let (resp_rect, _) = ui.allocate_exact_size(
                        egui::vec2(col_w, if show_rot_track { 22.0 } else { 18.0 }),
                        egui::Sense::hover(),
                    );
                    let mut child = ui.new_child(
                        egui::UiBuilder::new()
                            .max_rect(resp_rect)
                            .layout(egui::Layout::left_to_right(egui::Align::Min)),
                    );
                    child.set_clip_rect(resp_rect);
                    let vmut = child.visuals_mut();
                    vmut.widgets.inactive.weak_bg_fill = egui::Color32::TRANSPARENT;
                    vmut.widgets.inactive.bg_fill = egui::Color32::TRANSPARENT;
                    vmut.widgets.inactive.bg_stroke = egui::Stroke::NONE;
                    vmut.widgets.hovered.weak_bg_fill =
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 18);
                    vmut.widgets.hovered.bg_fill =
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 18);
                    vmut.widgets.hovered.bg_stroke = egui::Stroke::NONE;
                    vmut.widgets.active.weak_bg_fill =
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 26);
                    vmut.widgets.active.bg_fill =
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 26);
                    vmut.widgets.active.bg_stroke = egui::Stroke::NONE;

                    child.spacing_mut().item_spacing.x = 2.0;
                    child.add_sized(
                        [10.0, 18.0],
                        egui::Label::new(
                            egui::RichText::new(letter).size(10.5).strong().color(color),
                        ),
                    );
                    let val_w = (col_w - 13.0).max(28.0);
                    let dv = egui::DragValue::new(&mut v[axis_idx])
                        .speed(speed)
                        .fixed_decimals(decimals)
                        .max_decimals(decimals)
                        .suffix(suffix);
                    if child.add_sized([val_w, 18.0], dv).changed() {
                        changed = true;
                        changed_axis = Some(axis_idx);
                    }
                    if show_rot_track {
                        let y = resp_rect.bottom() - 1.0;
                        ui.painter().line_segment(
                            [
                                egui::pos2(resp_rect.left() + 1.0, y),
                                egui::pos2(resp_rect.right() - 2.0, y),
                            ],
                            egui::Stroke::new(
                                1.0,
                                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 48),
                            ),
                        );
                        let mid = (resp_rect.left() + resp_rect.right()) * 0.5;
                        ui.painter().rect_filled(
                            egui::Rect::from_center_size(egui::pos2(mid, y), egui::vec2(3.0, 3.0)),
                            0.5,
                            TEXT_SECONDARY,
                        );
                    }
                }
                if let Some(linked) = scale_link {
                    let (lr, lresp) =
                        ui.allocate_exact_size(egui::vec2(18.0, 18.0), egui::Sense::click());
                    let lcol = if *linked {
                        super::theme::ACCENT
                    } else if lresp.hovered() {
                        TEXT_PRIMARY
                    } else {
                        TEXT_MUTED
                    };
                    let lc = lr.center();
                    let lst = egui::Stroke::new(1.2, lcol);
                    ui.painter()
                        .circle_stroke(egui::pos2(lc.x - 2.6, lc.y + 1.8), 2.6, lst);
                    ui.painter()
                        .circle_stroke(egui::pos2(lc.x + 2.6, lc.y - 1.8), 2.6, lst);
                    if lresp
                        .on_hover_text(if *linked {
                            "Uniform scale ON"
                        } else {
                            "Uniform scale OFF"
                        })
                        .clicked()
                    {
                        *linked = !*linked;
                    }
                }
            });
        });

    if let (Some(axis), true) = (changed_axis, changed)
        && ui
            .ctx()
            .data(|d| d.get_temp::<bool>(egui::Id::new("inspector_scale_linked")))
            .unwrap_or(false)
        && label == "Scale"
    {
        {
            let old = old_v[axis];
            let new = v[axis];
            if old.abs() > 1e-4 {
                let ratio = new / old;
                for (j, slot) in v.iter_mut().enumerate() {
                    if j != axis {
                        *slot = old_v[j] * ratio;
                    }
                }
            } else {
                for (j, slot) in v.iter_mut().enumerate() {
                    if j != axis {
                        *slot = new;
                    }
                }
            }
        }
    }
    ui.add_space(2.0);
    changed
}

pub fn apply_inspector_transform(
    scene: &mut SceneState,
    handle: EntityHandle,
    mut tr: TransformData,
) {
    if !scene.runtime.is_alive(handle) {
        return;
    }
    for v in &mut tr.position {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    for v in &mut tr.rotation_deg {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    tr.rotation_deg[0] = tr.rotation_deg[0].clamp(-88.8, 88.8);
    for v in &mut tr.scale {
        if !v.is_finite() {
            *v = 1.0;
        } else if v.abs() < 0.01 {
            *v = 0.01 * if *v < 0.0 { -1.0 } else { 1.0 };
        }
    }
    scene.runtime.set_local_transform(handle, tr);
    scene.sync_floating_body_from_runtime(handle);

    match scene
        .runtime
        .features
        .get(handle.index as usize)
        .copied()
        .flatten()
    {
        Some(SceneFeature::Camera) => {
            let pos = scene
                .runtime
                .world_position(handle)
                .unwrap_or_else(|| glam::Vec3::from(tr.position));
            let pitch = tr.rotation_deg[0].clamp(-88.8, 88.8).to_radians();
            let yaw = tr.rotation_deg[1].to_radians();
            if pos.is_finite() && pitch.is_finite() && yaw.is_finite() {
                scene.camera.position = pos;
                scene.camera.pitch_rad = pitch;
                scene.camera.yaw_rad = yaw;
                if let Some(node) = scene.camera_rig.active_node_mut() {
                    node.position = pos;
                    node.pitch_rad = pitch;
                    node.yaw_rad = yaw;
                }
            }
        }
        Some(SceneFeature::Water) => {
            let wl = tr.position[1].clamp(-20.0, 260.0);
            scene.terrain.water_level_m = wl;
            scene.fft_water_grid.water_level_m = wl;
        }
        _ => {}
    }
}

pub fn apply_inspector_point_light(
    scene: &mut SceneState,
    handle: EntityHandle,
    mut light: PointLightState,
) {
    if !scene.runtime.is_alive(handle) {
        return;
    }
    for c in &mut light.color {
        *c = if c.is_finite() {
            c.clamp(0.0, 1.0)
        } else {
            1.0
        };
    }
    light.intensity = if light.intensity.is_finite() {
        light.intensity.clamp(0.0, 80.0)
    } else {
        0.0
    };
    light.radius = if light.radius.is_finite() {
        light.radius.clamp(1.0, 100.0)
    } else {
        1.0
    };
    scene.runtime.set_point_light(handle, Some(light));
}

fn draw_sun_card(ui: &mut egui::Ui, scene: &mut SceneState, id: &str) {
    card_frame().show(ui, |ui| {
        section_block(ui, id, "Sun & Sky", |ui| {
            let mut hours = scene.time_of_day_hours as f32;
            if slider_row_hhmm(ui, "Time", &mut hours) {
                scene.set_time_of_day(hours as f64);
            }
            slider_row_float(
                ui,
                "Exposure EV",
                &mut scene.tuning.exposure_offset,
                -2.0..=2.0,
                2,
            );
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Season").size(11.0).color(TEXT_PRIMARY));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if action_button(ui, scene.season.label(), false, 92.0).clicked() {
                        scene.set_season(scene.season.next());
                    }
                });
            });
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Weather")
                        .size(11.0)
                        .color(TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if action_button(ui, scene.weather.label(), false, 92.0).clicked() {
                        scene.set_weather_immediate(scene.weather.next());
                    }
                });
            });
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Time Speed")
                        .size(11.0)
                        .color(TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let lbl = format!("{:.0}x", scene.time_speed_multiplier());
                    if action_button(ui, &lbl, false, 92.0).clicked() {
                        scene.cycle_time_speed();
                    }
                });
            });
            slider_row_float(ui, "Rain", &mut scene.rain_intensity, 0.0..=1.0, 2);
            slider_row_float(ui, "Snow", &mut scene.snow_intensity, 0.0..=1.0, 2);
            ui.label(
                egui::RichText::new(format!(
                    "Sun Elev {:.1}°",
                    scene.sun.elevation_rad.to_degrees()
                ))
                .monospace()
                .size(10.0)
                .color(TEXT_MUTED),
            );
        });
    });
}

fn draw_cloud_card(ui: &mut egui::Ui, scene: &mut SceneState, id: &str) {
    card_frame().show(ui, |ui| {
        section_block(ui, id, "Volumetric Clouds", |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Preset").size(11.0).color(TEXT_PRIMARY));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if action_button(ui, scene.cloud_preset.label(), false, 92.0).clicked() {
                        scene.cloud_preset = scene.cloud_preset.next();
                    }
                });
            });
            slider_row_float(
                ui,
                "Coverage",
                &mut scene.tuning.cloud_coverage_offset,
                -0.4..=0.5,
                2,
            );
            slider_row_float(
                ui,
                "Wind Speed",
                &mut scene.tuning.cloud_speed_scale,
                0.0..=4.0,
                2,
            );
            if action_button(ui, "Reset", false, 58.0).clicked() {
                scene.tuning.cloud_coverage_offset = 0.0;
                scene.tuning.cloud_speed_scale = 1.0;
            }
        });
    });
}

fn draw_fog_card(ui: &mut egui::Ui, scene: &mut SceneState, id: &str) {
    card_frame().show(ui, |ui| {
        section_block(ui, id, "Volumetric Fog", |ui| {
            slider_row_float(
                ui,
                "Density",
                &mut scene.tuning.fog_density_scale,
                0.0..=3.0,
                2,
            );
            slider_row_float(
                ui,
                "Height (m)",
                &mut scene.tuning.fog_height_bias,
                -60.0..=80.0,
                1,
            );
            slider_row_float(
                ui,
                "Blur Scale",
                &mut scene.tuning.fog_blur_scale,
                0.0..=2.0,
                2,
            );
            if action_button(ui, "Reset", false, 58.0).clicked() {
                scene.tuning.fog_density_scale = 1.0;
                scene.tuning.fog_height_bias = 0.0;
                scene.tuning.fog_blur_scale = 1.0;
            }
        });
    });
}

fn draw_water_card(ui: &mut egui::Ui, scene: &mut SceneState, id: &str) {
    card_frame().show(ui, |ui| {
        section_block(ui, id, "FFT Water", |ui| {
            if slider_row_float(
                ui,
                "Water Level (m)",
                &mut scene.terrain.water_level_m,
                -20.0..=260.0,
                1,
            ) {
                let wl = scene.terrain.water_level_m.clamp(-20.0, 260.0);
                scene.terrain.water_level_m = wl;
                scene.fft_water_grid.water_level_m = wl;
                let mut changed = false;
                for i in 0..scene.runtime.ids.len() {
                    if scene.runtime.alive[i]
                        && scene.runtime.features[i] == Some(SceneFeature::Water)
                    {
                        scene.runtime.local_transforms[i].position[1] = wl;
                        changed = true;
                    }
                }
                if changed {
                    let _ = scene.runtime.compute_world_transforms();
                }
            }
            ui.add_space(SPACE_XS);
            if let Some(inf) = segmented_row(
                ui,
                &[(true, "Infinite"), (false, "Bounded")],
                scene.water_settings.infinite_ocean,
            ) {
                scene.water_settings.infinite_ocean = inf;
            }
            if !scene.water_settings.infinite_ocean {
                slider_row_float(
                    ui,
                    "Size (m)",
                    &mut scene.water_settings.extent_m,
                    16.0..=2000.0,
                    0,
                );
            }
            ui.add_space(SPACE_XS);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Deep").size(11.0).color(TEXT_SECONDARY));
                ui.color_edit_button_rgb(&mut scene.water_settings.deep_color);
                ui.add_space(SPACE_SM);
                ui.label(
                    egui::RichText::new("Shallow")
                        .size(11.0)
                        .color(TEXT_SECONDARY),
                );
                ui.color_edit_button_rgb(&mut scene.water_settings.shallow_color);
            });
            slider_row_float(
                ui,
                "Clarity",
                &mut scene.water_settings.clarity,
                0.15..=4.0,
                2,
            );
            slider_row_float(
                ui,
                "Wave Amp",
                &mut scene.water_settings.wave_amplitude,
                0.0..=2.5,
                2,
            );
            slider_row_float(
                ui,
                "Foam",
                &mut scene.water_settings.foam_intensity,
                0.0..=3.0,
                2,
            );
            slider_row_float(
                ui,
                "Reflection",
                &mut scene.water_settings.reflection_strength,
                0.0..=2.0,
                2,
            );
            slider_row_float(
                ui,
                "Density",
                &mut scene.water_settings.density_kg_m3,
                500.0..=2000.0,
                0,
            );
            ui.checkbox(&mut scene.water_sim_enabled, "Interactive Ripples & Splash");
        });
    });
}

#[allow(dead_code)]
fn draw_scene_environment(ui: &mut egui::Ui, editor: &mut EditorState, scene: &mut SceneState) {
    egui::ScrollArea::vertical()
        .id_salt("scene_env_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            egui::Frame::NONE
                .inner_margin(egui::Margin {
                    right: 8,
                    ..Default::default()
                })
                .show(ui, |ui| {
                    draw_sun_card(ui, scene, "scene_env_sun");
                    draw_cloud_card(ui, scene, "scene_env_clouds");
                    draw_fog_card(ui, scene, "scene_env_fog");
                    if matches!(
                        scene.environment_mode,
                        crate::scene::asset::EnvironmentMode::Procedural
                    ) {
                        draw_water_card(ui, scene, "scene_env_water");
                    }
                    card_frame().show(ui, |ui| {
                        section_block(ui, "scene_env_visibility", "Scene & View", |ui| {
                            ui.checkbox(&mut scene.show_terrain, "Show Terrain");
                            ui.checkbox(&mut scene.show_foliage, "Show Foliage");
                            ui.checkbox(&mut scene.wireframe_mode, "Wireframe");
                            ui.checkbox(&mut scene.point_lights_enabled, "Point Lights");
                            ui.checkbox(&mut scene.dof_enabled, "Depth of Field");
                            ui.checkbox(&mut scene.show_crosshair, "Crosshair");
                        });
                    });
                    if scene.water_lab_mode || scene.water_sim_enabled {
                        super::workbench::draw_workbench_inspector(ui, editor, scene);
                    }
                    if scene.cloth_sim.is_some() {
                        super::workbench::draw_cloth_lab_panel(ui, scene);
                    }
                    super::workbench::draw_camera_script_panel(ui, scene);
                });
        });
}

fn draw_entity_inspector(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    handle: EntityHandle,
) {
    let idx = handle.index as usize;
    let mut name = scene.runtime.names[idx].clone();
    let pid_str = scene.runtime.ids[idx].local_id.clone();
    if ui
        .add(egui::TextEdit::singleline(&mut name).desired_width(ui.available_width()))
        .changed()
    {
        scene.runtime.set_name(handle, name);
    }
    ui.label(
        egui::RichText::new(format!("id: {pid_str}"))
            .monospace()
            .size(10.0)
            .color(TEXT_MUTED),
    );
    let chain = &scene.runtime.ids[idx].chain;
    if !chain.is_empty() {
        ui.label(
            egui::RichText::new(format!("Prefab instance: {}", chain.join("/")))
                .size(10.0)
                .color(ACCENT),
        )
        .on_hover_text(
            "This node comes from a prefab file. Edits to exposed fields are saved as \
             overrides on the instance; fields the prefab does not expose are not saved.",
        );
        let exposed = scene.runtime.exposed_fields_for(handle);
        if !exposed.is_empty() {
            ui.add_space(SPACE_XS);
            ui.label(
                egui::RichText::new("Prefab overrides")
                    .size(11.0)
                    .color(TEXT_SECONDARY),
            );
            for (field, default) in exposed {
                let current = scene
                    .runtime
                    .override_value_at(handle, &field)
                    .unwrap_or_else(|| default.clone());
                let changed = current != default;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(egui::RichText::new(&field).size(10.5).color(if changed {
                        ACCENT
                    } else {
                        TEXT_MUTED
                    }));
                    ui.label(
                        egui::RichText::new(format_override_value(&current))
                            .size(10.5)
                            .color(if changed { TEXT_PRIMARY } else { TEXT_MUTED }),
                    );
                    if changed
                        && action_button(ui, "Reset", false, 46.0)
                            .on_hover_text(format!(
                                "Back to the prefab value {}",
                                format_override_value(&default)
                            ))
                            .clicked()
                    {
                        scene.runtime.set_override_value(handle, &field, &default);
                    }
                });
            }
        }
    }
    ui.add_space(SPACE_XS);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if action_button(ui, "+ Child", false, 64.0).clicked() {
            let child = scene.runtime.create_entity(
                "Child Cube",
                Some(handle),
                TransformData {
                    position: [1.5, 0.0, 0.0],
                    ..Default::default()
                },
            );
            scene.runtime.set_mesh(child, Some(PrimitiveKind::Cube));
            editor.chrome.selected_entity = Some(child);
            editor.push_log("Added child node.");
        }
        if action_button(ui, "Duplicate", false, 72.0).clicked()
            && let Some(msg) = editor.chrome.duplicate_node(scene, handle)
        {
            editor.push_log(msg);
        }
        if action_button(ui, "Delete", false, 60.0).clicked()
            && let Some(msg) = editor.chrome.delete_node(scene, handle)
        {
            editor.chrome.selected_entity = None;
            editor.push_log(msg);
        }
        if action_button(ui, "Focus", false, 54.0).clicked() {
            super::focus_camera_on_entity(scene, handle);
        }
    });
    if !scene.runtime.is_alive(handle) {
        return;
    }

    ui.add_space(SPACE_XS);
    filter_input(ui, &mut editor.chrome.inspector_filter, "Search properties...");
    let prop_filter = editor.chrome.inspector_filter.trim().to_ascii_lowercase();
    ui.add_space(SPACE_XS);
    egui::ScrollArea::vertical()
        .id_salt("entity_inspector_scroll")
        .show(ui, |ui| {
            egui::Frame::NONE
                .inner_margin(egui::Margin {
                    right: 8,
                    ..Default::default()
                })
                .show(ui, |ui| {
                    let is_global_procedural = matches!(
                        scene.runtime.features[idx],
                        Some(
                            SceneFeature::SunAndSky
                                | SceneFeature::Clouds
                                | SceneFeature::VolumetricFog
                                | SceneFeature::Terrain
                                | SceneFeature::Foliage
                        )
                    );
                    if is_global_procedural {
                        ui.label(
                            egui::RichText::new(
                                "Global procedural system — edit parameters below.",
                            )
                            .size(10.5)
                            .color(TEXT_MUTED),
                        );
                        ui.add_space(SPACE_XS);
                    } else if section_matches(&prop_filter, "transform position rotation scale xyz") {
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_transform", "Transform", |ui| {
                                ui.horizontal(|ui| {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        egui::RichText::new("Reset")
                                                            .size(10.0)
                                                            .color(TEXT_MUTED),
                                                    )
                                                    .fill(BG_INPUT)
                                                    .stroke(egui::Stroke::new(1.0, HAIRLINE))
                                                    .corner_radius(egui::CornerRadius::same(
                                                        RADIUS_BUTTON,
                                                    )),
                                                )
                                                .on_hover_text("Reset Transform to defaults")
                                                .clicked()
                                            {
                                                scene
                                                    .runtime
                                                    .set_local_transform(
                                                        handle,
                                                        TransformData::default(),
                                                    );
                                                editor.push_log(format!(
                                                    "Reset Transform on {}",
                                                    scene.runtime.names[idx]
                                                ));
                                            }
                                        },
                                    );
                                });
                                if let Some(mut tr) = scene.runtime.local_transform(handle) {
                                    let mut changed = false;
                                    changed |= draw_godot_vec3_group(
                                        ui,
                                        "Position",
                                        &mut tr.position,
                                        [0.0; 3],
                                        0.05,
                                        2,
                                        " m",
                                        false,
                                        None,
                                    );
                                    changed |= draw_godot_vec3_group(
                                        ui,
                                        "Rotation",
                                        &mut tr.rotation_deg,
                                        [0.0; 3],
                                        0.5,
                                        1,
                                        "°",
                                        true,
                                        None,
                                    );
                                    let link_id = egui::Id::new("inspector_scale_linked");
                                    let mut scale_linked = ui
                                        .ctx()
                                        .data(|d| d.get_temp::<bool>(link_id))
                                        .unwrap_or(false);
                                    changed |= draw_godot_vec3_group(
                                        ui,
                                        "Scale",
                                        &mut tr.scale,
                                        [1.0; 3],
                                        0.02,
                                        2,
                                        "",
                                        false,
                                        Some(&mut scale_linked),
                                    );
                                    ui.ctx().data_mut(|d| d.insert_temp(link_id, scale_linked));
                                    if changed {
                                        apply_inspector_transform(scene, handle, tr);
                                    }
                                    let can_drop = scene.runtime.has_feature(SceneFeature::Terrain)
                                        && !scene.terrain_heights.is_empty();
                                    if can_drop {
                                        ui.add_space(SPACE_XS);
                                        if action_button(ui, "Drop to Ground", false, 104.0)
                                            .clicked()
                                            && let Some(pos) = scene.runtime.world_position(handle)
                                        {
                                            let ground =
                                                scene.terrain_heights.sample_height_m(pos.x, pos.z);
                                            scene.runtime.translate_world_delta(
                                                handle,
                                                glam::Vec3::new(0.0, ground - pos.y, 0.0),
                                            );
                                            if let Some(updated) =
                                                scene.runtime.local_transform(handle)
                                            {
                                                apply_inspector_transform(scene, handle, updated);
                                            }
                                        }
                                    }
                                }
                            });
                        });
                    }

                    let has_mesh = scene.runtime.meshes[idx].is_some();
                    let has_col = scene.runtime.colliders.get(idx).and_then(|c| *c).is_some();
                    let has_rb = scene
                        .runtime
                        .rigid_bodies
                        .get(idx)
                        .and_then(|r| *r)
                        .is_some();
                    let has_light = scene.runtime.lights[idx].is_some();
                    if !has_mesh || !has_col || !has_rb || !has_light {
                        ui.add_space(SPACE_XS);
                        ui.menu_button("+ Add Component", |ui| {
                            if !has_mesh && ui.button("Mesh3D").clicked() {
                                scene.runtime.set_mesh(handle, Some(PrimitiveKind::Cube));
                                editor.push_log("Added Mesh3D component.");
                                ui.close();
                            }
                            if !has_col && ui.button("Collider3D").clicked() {
                                scene.runtime.set_collider(
                                    handle,
                                    Some(crate::scene::asset::Collider3DData::default()),
                                );
                                editor.push_log("Added Collider3D component.");
                                ui.close();
                            }
                            if !has_rb && ui.button("RigidBody3D").clicked() {
                                scene.runtime.set_rigid_body(
                                    handle,
                                    Some(crate::scene::asset::RigidBody3DData::default()),
                                );
                                editor.push_log("Added RigidBody3D component.");
                                ui.close();
                            }
                            if !has_light && ui.button("PointLight").clicked() {
                                scene.runtime.set_point_light(
                                    handle,
                                    Some(PointLightState {
                                        color: [1.0, 0.94, 0.82],
                                        intensity: 18.0,
                                        radius: 24.0,
                                        ground_offset_y: None,
                                    }),
                                );
                                scene.point_lights_enabled = true;
                                editor.push_log("Added PointLight component.");
                                ui.close();
                            }
                        });
                    }

                    if let Some(mut kind) = scene.runtime.meshes[idx] {
                        let mut mat = scene
                            .runtime
                            .mesh_materials
                            .get(idx)
                            .copied()
                            .unwrap_or_default();
                        let mut remove_mesh = false;
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_mesh", "Mesh3D", |ui| {
                                if let Some(next) = segmented_row(
                                    ui,
                                    &[
                                        (PrimitiveKind::Cube, "Cube"),
                                        (PrimitiveKind::Sphere, "Sphere"),
                                        (PrimitiveKind::Plane, "Plane"),
                                    ],
                                    kind,
                                ) {
                                    kind = next;
                                    scene.runtime.set_mesh(handle, Some(kind));
                                }
                                ui.add_space(SPACE_XS);
                                let mut mat_changed = false;
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new("Albedo")
                                            .size(11.0)
                                            .color(TEXT_SECONDARY),
                                    );
                                    mat_changed |=
                                        ui.color_edit_button_rgb(&mut mat.albedo).changed();
                                });
                                mat_changed |= slider_row_float(
                                    ui,
                                    "Roughness",
                                    &mut mat.roughness,
                                    0.05..=1.0,
                                    2,
                                );
                                mat_changed |= slider_row_float(
                                    ui,
                                    "Metallic",
                                    &mut mat.metallic,
                                    0.0..=1.0,
                                    2,
                                );
                                if mat_changed {
                                    scene.runtime.set_mesh_material(handle, mat);
                                }
                                ui.horizontal(|ui| {
                                    if ui.small_button("Remove").clicked() {
                                        remove_mesh = true;
                                    }
                                });
                            });
                        });
                        if remove_mesh {
                            scene.runtime.set_mesh(handle, None);
                        }
                    }

                    if let Some(mut col) = scene.runtime.colliders.get(idx).copied().flatten() {
                        let mut remove_col = false;
                        let mut col_changed = false;
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_collider", "Collider3D", |ui| {
                                ui.horizontal(|ui| {
                                    col_changed |=
                                        ui.checkbox(&mut col.enabled, "Enabled").changed();
                                    col_changed |=
                                        ui.checkbox(&mut col.is_trigger, "Trigger").changed();
                                    if ui.small_button("Remove").clicked() {
                                        remove_col = true;
                                    }
                                });
                                let cur_tag = match col.shape {
                                    crate::scene::asset::ColliderShape::Auto => 0u8,
                                    crate::scene::asset::ColliderShape::Box { .. } => 1u8,
                                    crate::scene::asset::ColliderShape::Sphere { .. } => 2u8,
                                };
                                if let Some(next_tag) = segmented_row(
                                    ui,
                                    &[(0u8, "Auto"), (1u8, "Box"), (2u8, "Sphere")],
                                    cur_tag,
                                ) {
                                    col.shape = match next_tag {
                                        1 => crate::scene::asset::ColliderShape::Box {
                                            half_extents: [0.5, 0.5, 0.5],
                                        },
                                        2 => crate::scene::asset::ColliderShape::Sphere {
                                            radius: 0.5,
                                        },
                                        _ => crate::scene::asset::ColliderShape::Auto,
                                    };
                                    col_changed = true;
                                }
                            });
                        });
                        if remove_col {
                            scene.runtime.set_collider(handle, None);
                        } else if col_changed {
                            scene.runtime.set_collider(handle, Some(col));
                        }
                    }

                    if let Some(mut rb) = scene.runtime.rigid_bodies.get(idx).copied().flatten() {
                        let mut remove_rb = false;
                        let mut rb_changed = false;
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_rigidbody", "RigidBody3D", |ui| {
                                if let Some(next_bt) = segmented_row(
                                    ui,
                                    &[
                                        (crate::scene::asset::BodyType::Static, "Static"),
                                        (crate::scene::asset::BodyType::Dynamic, "Dynamic"),
                                        (crate::scene::asset::BodyType::Kinematic, "Kinematic"),
                                    ],
                                    rb.body_type,
                                ) {
                                    rb.body_type = next_bt;
                                    rb_changed = true;
                                }
                                rb_changed |= slider_row_float(
                                    ui,
                                    "Gravity",
                                    &mut rb.gravity_scale,
                                    -2.0..=3.0,
                                    2,
                                );
                                rb_changed |= slider_row_float(
                                    ui,
                                    "Density",
                                    &mut rb.density_kg_m3,
                                    50.0..=5000.0,
                                    0,
                                );
                                rb_changed |=
                                    slider_row_float(ui, "Drag", &mut rb.linear_drag, 0.0..=5.0, 2);
                                ui.horizontal(|ui| {
                                    rb_changed |=
                                        ui.checkbox(&mut rb.use_buoyancy, "Buoyancy").changed();
                                    if ui.small_button("Remove").clicked() {
                                        remove_rb = true;
                                    }
                                });
                            });
                        });
                        if remove_rb {
                            scene.runtime.set_rigid_body(handle, None);
                        } else if rb_changed {
                            scene.runtime.set_rigid_body(handle, Some(rb));
                        }
                    }

                    if let Some(mut light) = scene.runtime.lights[idx] {
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_light", "Point Light", |ui| {
                                let mut changed = false;
                                changed |= ui.color_edit_button_rgb(&mut light.color).changed();
                                changed |= slider_row_float(
                                    ui,
                                    "Intensity",
                                    &mut light.intensity,
                                    0.0..=80.0,
                                    1,
                                );
                                changed |= slider_row_float(
                                    ui,
                                    "Radius",
                                    &mut light.radius,
                                    1.0..=100.0,
                                    1,
                                );
                                if changed {
                                    apply_inspector_point_light(scene, handle, light);
                                }
                            });
                        });
                    }

                    if let Some(feat) = scene.runtime.features[idx] {
                        match feat {
                            SceneFeature::SunAndSky => draw_sun_card(ui, scene, "ent_sky"),
                            SceneFeature::Clouds => draw_cloud_card(ui, scene, "ent_clouds"),
                            SceneFeature::VolumetricFog => draw_fog_card(ui, scene, "ent_fog"),
                            SceneFeature::Water => {
                                draw_water_card(ui, scene, "ent_water");
                                if scene.water_lab_mode || scene.water_sim_enabled {
                                    super::workbench::draw_workbench_inspector(ui, editor, scene);
                                }
                            }
                            SceneFeature::Terrain => {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "ent_terrain", "Terrain & Erosion", |ui| {
                                        ui.checkbox(&mut scene.show_terrain, "Visible");
                                        slider_row_float(
                                            ui,
                                            "Wetness",
                                            &mut scene.ground_wetness,
                                            0.0..=1.0,
                                            2,
                                        );
                                        ui.label(
                                    egui::RichText::new(format!(
                                        "Cell {:.1}m | Max H {:.0}m | Seed {} | {}x{} | er {} it",
                                        scene.terrain.base_cell_size_m,
                                        scene.terrain.max_elevation_m,
                                        scene.terrain.seed,
                                        scene.terrain.clipmap_rings,
                                        scene.terrain.ring_grid_size,
                                        scene.terrain.static_erosion_iterations
                                    ))
                                    .monospace()
                                    .size(9.5)
                                    .color(TEXT_MUTED),
                                );
                                    });
                                });
                            }
                            SceneFeature::Foliage => {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "ent_foliage", "Foliage", |ui| {
                                        ui.checkbox(&mut scene.show_foliage, "Visible");
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                egui::RichText::new("Season")
                                                    .size(11.0)
                                                    .color(TEXT_PRIMARY),
                                            );
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if action_button(
                                                        ui,
                                                        scene.season.label(),
                                                        false,
                                                        92.0,
                                                    )
                                                    .clicked()
                                                    {
                                                        scene.set_season(scene.season.next());
                                                    }
                                                },
                                            );
                                        });
                                        slider_row_float(
                                            ui,
                                            "Wind Speed",
                                            &mut scene.tuning.cloud_speed_scale,
                                            0.0..=4.0,
                                            2,
                                        );
                                    });
                                });
                            }
                            SceneFeature::Camera => {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "ent_camera", "Camera", |ui| {
                                        if let Some(m) = segmented_row(
                                            ui,
                                            &[
                                                (MovementMode::Flying, "Fly"),
                                                (MovementMode::Walking, "Walk"),
                                            ],
                                            scene.camera.mode,
                                        ) {
                                            scene.camera.mode = m;
                                        }
                                        let mut fov_deg =
                                            scene.camera.fov_y_rad.to_degrees().clamp(25.0, 110.0);
                                        if slider_row_float(
                                            ui,
                                            "FOV (deg)",
                                            &mut fov_deg,
                                            25.0..=110.0,
                                            1,
                                        ) {
                                            scene.camera.fov_y_rad =
                                                fov_deg.clamp(25.0, 110.0).to_radians();
                                            if let Some(node) = scene.camera_rig.active_node_mut() {
                                                node.fov_y_deg = fov_deg.clamp(25.0, 110.0);
                                            }
                                        }
                                        slider_row_float(
                                            ui,
                                            "Near (m)",
                                            &mut scene.camera.near_m,
                                            0.05..=5.0,
                                            2,
                                        );
                                        slider_row_float(
                                            ui,
                                            "Move Speed (m/s)",
                                            &mut scene.camera.move_speed_mps,
                                            2.0..=240.0,
                                            1,
                                        );
                                        slider_row_float(
                                            ui,
                                            "Exposure EV",
                                            &mut scene.tuning.exposure_offset,
                                            -2.0..=2.0,
                                            2,
                                        );
                                        ui.checkbox(&mut scene.dof_enabled, "Depth of Field");
                                        ui.checkbox(
                                            &mut scene.show_camera_gizmos,
                                            "Show Camera Gizmos",
                                        );
                                        let mut vis =
                                            scene.runtime.visible.get(idx).copied().unwrap_or(true);
                                        if ui.checkbox(&mut vis, "Node Visible").changed() {
                                            scene.runtime.set_visible(handle, vis);
                                        }
                                    });
                                });
                                super::workbench::draw_camera_script_panel(ui, scene);
                            }
                            SceneFeature::PlayerStart => {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "ent_player_start", "PlayerStart", |ui| {
                                        ui.label(
                                    egui::RichText::new(
                                        "Play spawns the player at this position and Y rotation.",
                                    )
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                                );
                                    });
                                });
                            }
                        }
                    }
                });
        });
}
