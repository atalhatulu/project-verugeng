//! Modular Water & Physics Workbench inspector section and zero-overhead toggleable debug overlays.

use egui::{Color32, CornerRadius, Pos2, Rect, Stroke, StrokeKind};
use glam::Vec3;

use crate::app::editor::theme::{ACCENT, SPACE_XS, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, bg_overlay};
use crate::app::editor::{EditorMetrics, EditorState};
use crate::scene::buoyancy::SpawnBrushKind;
use crate::scene::world::SceneState;

#[derive(Debug, Clone, Default)]
pub struct WorkbenchUiState {
    pub show_buoyancy_points: bool,
    pub show_collision_bounds: bool,
    pub show_swe_coverage: bool,
    pub show_frame_bars: bool,
    pub active_brush: Option<SpawnBrushKind>,
    pub request_evidence_pack: bool,
}

impl WorkbenchUiState {
    pub fn any_overlay_enabled(&self) -> bool {
        self.show_buoyancy_points
            || self.show_collision_bounds
            || self.show_swe_coverage
            || self.show_frame_bars
    }
}

pub fn draw_workbench_inspector(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
) {
    ui.add_space(SPACE_XS * 2.0);
    egui::CollapsingHeader::new(
        egui::RichText::new("Water & Physics Workbench")
            .strong()
            .size(11.5)
            .color(ACCENT),
    )
    .default_open(scene.water_lab_mode)
    .show(ui, |ui| {
        // 1. Scene switcher + seed lock
        ui.label(
            egui::RichText::new("Scene Presets")
                .size(10.5)
                .color(TEXT_MUTED),
        );
        ui.horizontal(|ui| {
            if ui.small_button("terrain").clicked() {
                let prev_seed = scene.terrain.seed;
                editor
                    .chrome
                    .load_scene_from_path("assets/scenes/terrain.scene.ron", scene);
                if scene.workbench.seed_locked {
                    scene.terrain.seed = prev_seed;
                }
            }
            if ui.small_button("water_lab").clicked() {
                let prev_seed = scene.terrain.seed;
                editor
                    .chrome
                    .load_scene_from_path("assets/scenes/water_lab.scene.ron", scene);
                if scene.workbench.seed_locked {
                    scene.terrain.seed = prev_seed;
                }
            }
            ui.checkbox(&mut scene.workbench.seed_locked, "Lock Seed");
        });

        ui.separator();

        // 2. Live water & selected FloatingBody parameters
        ui.label(
            egui::RichText::new("Water Simulation")
                .size(10.5)
                .color(TEXT_MUTED),
        );
        ui.checkbox(&mut scene.water_sim_enabled, "Enable water_sim");
        ui.add(
            egui::Slider::new(&mut scene.workbench.swe_impulse_gain, 0.0..=3.0)
                .text("SWE Gain"),
        );
        ui.add(
            egui::Slider::new(&mut scene.fft_water_grid.readback_latency_sec, 0.0..=0.035)
                .text("Latency (s)"),
        );
        ui.add(
            egui::Slider::new(&mut scene.workbench.sleep_linear_thresh, 0.005..=0.2)
                .text("Sleep v"),
        );

        if let Some(sel) = editor.chrome.selected_entity
            && let Some((_, name, body)) = scene
                .floating_bodies
                .iter_mut()
                .find(|(h, _, _)| *h == sel)
        {
            ui.separator();
            ui.label(
                egui::RichText::new(format!("Body: {name}"))
                    .size(10.5)
                    .color(TEXT_PRIMARY),
            );
            let mut density = body.density_kg_m3;
            if ui
                .add(egui::Slider::new(&mut density, 100.0..=4000.0).text("ρ kg/m³"))
                .changed()
            {
                body.set_density_kg_m3(density);
            }
            ui.add(egui::Slider::new(&mut body.drag_coeff, 0.05..=3.0).text("Drag C_D"));
            ui.add(egui::Slider::new(&mut body.linear_damping, 0.0..=2.0).text("Lin Damp"));
            ui.add(egui::Slider::new(&mut body.angular_damping, 0.0..=2.0).text("Ang Damp"));
            ui.label(
                egui::RichText::new(format!(
                    "m={:.1}kg | y={:.2}m | |v|={:.2} | sleep={}",
                    body.mass_kg,
                    body.position.y,
                    body.linear_velocity.length(),
                    body.sleeping
                ))
                .size(10.0)
                .color(TEXT_SECONDARY),
            );
        }

        ui.separator();

        // 3. Debug overlays (all off by default -> 0 runtime cost)
        draw_water_debug_selector(ui, scene);
        ui.label(
            egui::RichText::new("Debug Overlays")
                .size(10.5)
                .color(TEXT_MUTED),
        );
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut editor.workbench.show_buoyancy_points, "Buoyancy");
            ui.checkbox(&mut editor.workbench.show_collision_bounds, "Bounds");
            ui.checkbox(&mut editor.workbench.show_swe_coverage, "SWE");
            ui.checkbox(&mut editor.workbench.show_frame_bars, "Timing");
        });

        ui.separator();

        // 4. Spawn / throw brush + reset + evidence capture
        ui.label(
            egui::RichText::new("Spawn Brush (LMB on water)")
                .size(10.5)
                .color(TEXT_MUTED),
        );
        ui.horizontal_wrapped(|ui| {
            let cur = editor.workbench.active_brush;
            if ui.selectable_label(cur.is_none(), "Off").clicked() {
                editor.workbench.active_brush = None;
            }
            for (kind, lbl) in [
                (SpawnBrushKind::WoodLog, "Log"),
                (SpawnBrushKind::HollowCrate, "Crate"),
                (SpawnBrushKind::GraniteRock, "Rock"),
                (SpawnBrushKind::WaterSplash, "Splash"),
            ] {
                if ui.selectable_label(cur == Some(kind), lbl).clicked() {
                    editor.workbench.active_brush = Some(kind);
                }
            }
        });
        ui.horizontal(|ui| {
            if ui.small_button("Reset Bodies").clicked() {
                scene.reset_water_lab_bodies();
            }
            if ui.small_button("Capture Evidence").clicked() {
                editor.workbench.request_evidence_pack = true;
            }
        });
    });
}

pub fn draw_water_debug_selector(ui: &mut egui::Ui, scene: &mut SceneState) {
    ui.label(
        egui::RichText::new("Water Debug View")
            .size(10.5)
            .color(TEXT_MUTED),
    );
    ui.horizontal_wrapped(|ui| {
        for (mode, label) in [
            (0u32, "Off"),
            (1u32, "SWE"),
            (2u32, "Height"),
            (3u32, "Foam"),
            (4u32, "Both"),
        ] {
            if ui
                .selectable_label(scene.water_debug_mode == mode, label)
                .clicked()
            {
                scene.water_debug_mode = mode;
            }
        }
    });
}

fn project(
    world_pos: Vec3,
    cam_pos: Vec3,
    fwd: Vec3,
    right: Vec3,
    up: Vec3,
    focal: f32,
    center: Pos2,
) -> Option<Pos2> {
    let rel = world_pos - cam_pos;
    let z = rel.dot(fwd);
    if z <= 0.1 {
        return None;
    }
    let x = rel.dot(right) / z * focal;
    let y = rel.dot(up) / z * focal;
    Some(Pos2::new(center.x + x, center.y - y))
}

pub fn draw_buoyancy_points_overlay(
    ctx: &egui::Context,
    scene: &SceneState,
    clip_rect: Rect,
) {
    let screen = ctx.content_rect();
    let center = screen.center();
    let cam_pos = scene.camera.position;
    let fwd = scene.camera.forward();
    let right = scene.camera.right();
    let up = right.cross(fwd).normalize_or(Vec3::Y);
    let focal = (screen.height() * 0.5) / (scene.camera.fov_y_rad * 0.5).tan().max(0.01);
    let p = ctx
        .layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("buoyancy_points_overlay"),
        ))
        .with_clip_rect(clip_rect);
    let water_y = scene.terrain.water_level_m;
    let outline = Color32::from_rgba_unmultiplied(12, 16, 22, 220);

    for (_, _, body) in &scene.floating_bodies {
        for (wp, sub) in body.world_sample_points() {
            let Some(sp) = project(wp, cam_pos, fwd, right, up, focal, center) else {
                continue;
            };
            let (col, line_col) = if sub {
                (
                    Color32::from_rgb(70, 185, 255),
                    Color32::from_rgba_unmultiplied(70, 185, 255, 160),
                )
            } else {
                (
                    Color32::from_rgb(255, 165, 55),
                    Color32::from_rgba_unmultiplied(255, 165, 55, 160),
                )
            };
            let wl = Vec3::new(wp.x, water_y, wp.z);
            if let Some(swl) = project(wl, cam_pos, fwd, right, up, focal, center) {
                p.line_segment([sp, swl], Stroke::new(1.2, line_col));
                p.line_segment(
                    [Pos2::new(swl.x - 3.5, swl.y), Pos2::new(swl.x + 3.5, swl.y)],
                    Stroke::new(1.2, line_col),
                );
            }
            p.circle_filled(sp, 4.0, col);
            p.circle_stroke(sp, 4.0, Stroke::new(1.2, outline));
        }
    }
}

pub fn draw_workbench_overlays(
    ctx: &egui::Context,
    ui_state: &WorkbenchUiState,
    scene: &SceneState,
    metrics: &EditorMetrics,
    clip_rect: Rect,
) {
    let show_points = ui_state.show_buoyancy_points || scene.water_debug_mode > 0;
    if !ui_state.any_overlay_enabled() && !show_points {
        return;
    }
    let screen = ctx.content_rect();
    let center = screen.center();
    let cam_pos = scene.camera.position;
    let fwd = scene.camera.forward();
    let right = scene.camera.right();
    let up = right.cross(fwd).normalize_or(Vec3::Y);
    let focal = (screen.height() * 0.5) / (scene.camera.fov_y_rad * 0.5).tan().max(0.01);

    if show_points {
        draw_buoyancy_points_overlay(ctx, scene, clip_rect);
    }

    if ui_state.show_collision_bounds || ui_state.show_swe_coverage {
        let p = ctx
            .layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("workbench_debug_overlay"),
            ))
            .with_clip_rect(clip_rect);
        if ui_state.show_collision_bounds {
            let edges: [(usize, usize); 12] = [
                (0, 1), (1, 3), (3, 2), (2, 0),
                (4, 5), (5, 7), (7, 6), (6, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ];
            let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(120, 240, 160, 190));
            for (_, _, wm) in scene.runtime.iter_meshes() {
                let mut pts = [None; 8];
                for (i, slot) in pts.iter_mut().enumerate() {
                    let lx = if (i & 1) != 0 { 0.5 } else { -0.5 };
                    let ly = if (i & 2) != 0 { 0.5 } else { -0.5 };
                    let lz = if (i & 4) != 0 { 0.5 } else { -0.5 };
                    let wp = wm.transform_point3(Vec3::new(lx, ly, lz));
                    *slot = project(wp, cam_pos, fwd, right, up, focal, center);
                }
                for (a, b) in edges {
                    if let (Some(pa), Some(pb)) = (pts[a], pts[b]) {
                        p.line_segment([pa, pb], stroke);
                    }
                }
            }
        }
        if ui_state.show_swe_coverage {
            let half = 64.0_f32;
            let y = scene.terrain.water_level_m + 0.12;
            let [ox, oz] = scene.swe_origin_xz;
            let corners = [
                Vec3::new(ox - half, y, oz - half),
                Vec3::new(ox + half, y, oz - half),
                Vec3::new(ox + half, y, oz + half),
                Vec3::new(ox - half, y, oz + half),
            ];
            let proj: Vec<Option<Pos2>> = corners
                .iter()
                .map(|&c| project(c, cam_pos, fwd, right, up, focal, center))
                .collect();
            let stroke = Stroke::new(1.4, Color32::from_rgba_unmultiplied(255, 195, 70, 210));
            for i in 0..4 {
                if let (Some(a), Some(b)) = (proj[i], proj[(i + 1) % 4]) {
                    p.line_segment([a, b], stroke);
                }
            }
        }
    }

    if ui_state.show_frame_bars {
        egui::Area::new(egui::Id::new("workbench_frame_bars"))
            .order(egui::Order::Foreground)
            .fixed_pos(Pos2::new(screen.left() + 248.0, screen.bottom() - 102.0))
            .interactable(false)
            .fade_in(false)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(bg_overlay())
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        let w_ms = metrics.gpu_timings.water_ms;
                        let t_ms = metrics.gpu_timings.total_gpu_ms;
                        ui.label(
                            egui::RichText::new(format!("water {w_ms:.2} ms | total {t_ms:.2} ms"))
                                .size(10.5)
                                .color(TEXT_PRIMARY),
                        );
                        let (r, _) =
                            ui.allocate_exact_size(egui::vec2(180.0, 10.0), egui::Sense::hover());
                        ui.painter().rect_filled(r, 2.0, Color32::from_gray(38));
                        let frac = (t_ms / 33.33).clamp(0.0, 1.0);
                        let fill = Rect::from_min_max(
                            r.min,
                            Pos2::new(r.left() + r.width() * frac, r.bottom()),
                        );
                        let col = if t_ms <= 20.0 {
                            Color32::from_rgb(80, 200, 120)
                        } else {
                            Color32::from_rgb(235, 145, 60)
                        };
                        ui.painter().rect_filled(fill, 2.0, col);
                        let mark_x = r.left() + r.width() * (20.0 / 33.33);
                        ui.painter().line_segment(
                            [Pos2::new(mark_x, r.top()), Pos2::new(mark_x, r.bottom())],
                            Stroke::new(1.0, Color32::WHITE),
                        );
                        ui.painter().rect_stroke(
                            r,
                            2.0,
                            Stroke::new(0.5, Color32::from_gray(80)),
                            StrokeKind::Inside,
                        );
                    });
            });
    }
}

pub fn draw_cloth_lab_panel(ui: &mut egui::Ui, scene: &mut SceneState) {
    let Some(cloth) = scene.cloth_sim.as_mut() else {
        return;
    };
    egui::CollapsingHeader::new(
        egui::RichText::new("Cloth Lab")
            .size(11.5)
            .color(TEXT_PRIMARY),
    )
    .default_open(true)
    .show(ui, |ui| {
        ui.add(egui::Slider::new(&mut cloth.wind_base.z, -10.0..=15.0).text("Wind Z"));
        ui.add(egui::Slider::new(&mut cloth.wind_gust_amp, 0.0..=8.0).text("Wind Gust"));
        ui.add(egui::Slider::new(&mut cloth.wind_turbulence, 0.0..=3.0).text("Turbulence"));
        ui.add(egui::Slider::new(&mut cloth.tear_ratio, 1.1..=3.0).text("Tear Ratio"));
        ui.add(egui::Slider::new(&mut cloth.damping, 0.0..=0.2).text("Damping"));
        ui.horizontal_wrapped(|ui| {
            for (mode, lbl) in [
                (crate::scene::cloth::ClothPinMode::TwoCorners, "Two Corners"),
                (crate::scene::cloth::ClothPinMode::TopEdge, "Top Edge"),
                (crate::scene::cloth::ClothPinMode::Drape, "Drape"),
            ] {
                if ui.selectable_label(cloth.pin_mode == mode, lbl).clicked() {
                    cloth.set_pin_mode(mode);
                }
            }
        });
        if ui.small_button("Reset Cloth").clicked() {
            cloth.reset();
        }
        let (sag, wind_z, max_v, _) = cloth.stats();
        ui.label(
            egui::RichText::new(format!(
                "sag {sag:.2}m | wind_z {wind_z:.2}m | hits {} | torn {} | max_v {max_v:.1}",
                cloth.last_obstacle_hits, cloth.torn_count
            ))
            .size(10.5)
            .color(TEXT_MUTED),
        );
    });
}
