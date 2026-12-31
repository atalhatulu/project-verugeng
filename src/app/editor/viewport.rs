//! Runtime viewport overlays: standalone `Perspective` pill and interactive 3D axis gizmo.

use crate::scene::asset::EnvironmentMode;
use crate::scene::world::SceneState;

use super::theme::{
    ACCENT, AXIS_X, AXIS_Y, AXIS_Z, BG_CANVAS, BG_HOVER, BG_PANEL, HAIRLINE, HEIGHT_BAR_BTN,
    RADIUS_BUTTON, RADIUS_CONTROL, SPACE_SM, SPACE_XS, TEXT_MUTED, TEXT_ON_ACCENT, TEXT_PRIMARY,
    TEXT_SECONDARY, bg_gizmo_disc, bg_overlay,
};
use super::{EditorActions, RuntimeOverlayState};

fn project_world(
    pt: glam::Vec3,
    cam_pos: glam::Vec3,
    fwd: glam::Vec3,
    right: glam::Vec3,
    up: glam::Vec3,
    focal: f32,
    center: egui::Pos2,
) -> Option<egui::Pos2> {
    let rel = pt - cam_pos;
    let z = rel.dot(fwd);
    if z <= 0.1 {
        return None;
    }
    let x = rel.dot(right);
    let y = rel.dot(up);
    Some(egui::pos2(
        center.x + (x / z) * focal,
        center.y - (y / z) * focal,
    ))
}

fn draw_empty_scene_canvas(ctx: &egui::Context, scene: &SceneState) {
    let is_empty = !scene.runtime.has_any_procedural_feature();
    if !is_empty && scene.runtime.find_player_start().is_none() {
        return;
    }
    let white_bg = match scene.environment_mode {
        EnvironmentMode::Empty { background } => background.is_white(),
        EnvironmentMode::Procedural => false,
    };
    let screen = ctx.content_rect();
    let vp_rect = egui::Rect::from_min_max(
        egui::pos2(screen.left() + 240.0, screen.top() + 36.0),
        egui::pos2(screen.right() - 290.0, screen.bottom() - 44.0),
    );
    if vp_rect.width() < 20.0 || vp_rect.height() < 20.0 {
        return;
    }

    egui::Area::new(egui::Id::new("empty_scene_3d_canvas"))
        .order(egui::Order::Background)
        .fixed_pos(vp_rect.min)
        .interactable(false)
        .fade_in(false)
        .show(ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(vp_rect.size(), egui::Sense::hover());
            let p = ui.painter().with_clip_rect(rect);
            let center = rect.center();
            let cam_pos = scene.camera.position;
            let fwd = scene.camera.forward();
            let right = scene.camera.right();
            let up = right.cross(fwd).normalize_or_zero();
            let fov_y = scene.camera.fov_y_rad;
            let focal = (vp_rect.height() * 0.5) / (fov_y * 0.5).tan().max(0.01);

            let grid_col = if white_bg {
                egui::Color32::from_rgba_unmultiplied(40, 44, 52, 85)
            } else {
                egui::Color32::from_rgba_unmultiplied(180, 188, 200, 52)
            };
            let grid_major = if white_bg {
                egui::Color32::from_rgba_unmultiplied(28, 32, 38, 130)
            } else {
                egui::Color32::from_rgba_unmultiplied(210, 218, 228, 86)
            };

            if is_empty {
                // 1. Ground grid (-8..=8)
                for i in -8..=8 {
                    let f = i as f32;
                    let col = if i % 4 == 0 { grid_major } else { grid_col };
                    let w = if i % 4 == 0 { 1.2 } else { 0.8 };
                    if let (Some(a), Some(b)) = (
                        project_world(
                            glam::Vec3::new(f, 0.0, -8.0),
                            cam_pos,
                            fwd,
                            right,
                            up,
                            focal,
                            center,
                        ),
                        project_world(
                            glam::Vec3::new(f, 0.0, 8.0),
                            cam_pos,
                            fwd,
                            right,
                            up,
                            focal,
                            center,
                        ),
                    ) {
                        p.line_segment([a, b], egui::Stroke::new(w, col));
                    }
                    if let (Some(a), Some(b)) = (
                        project_world(
                            glam::Vec3::new(-8.0, 0.0, f),
                            cam_pos,
                            fwd,
                            right,
                            up,
                            focal,
                            center,
                        ),
                        project_world(
                            glam::Vec3::new(8.0, 0.0, f),
                            cam_pos,
                            fwd,
                            right,
                            up,
                            focal,
                            center,
                        ),
                    ) {
                        p.line_segment([a, b], egui::Stroke::new(w, col));
                    }
                }

                // 2. World axis lines (X red, Y green, Z blue)
                for (end, col) in [
                    (glam::Vec3::new(6.0, 0.0, 0.0), AXIS_X),
                    (glam::Vec3::new(0.0, 4.0, 0.0), AXIS_Y),
                    (glam::Vec3::new(0.0, 0.0, 6.0), AXIS_Z),
                ] {
                    if let (Some(a), Some(b)) = (
                        project_world(glam::Vec3::ZERO, cam_pos, fwd, right, up, focal, center),
                        project_world(end, cam_pos, fwd, right, up, focal, center),
                    ) {
                        p.line_segment([a, b], egui::Stroke::new(2.0, col));
                    }
                }
            }

            let edge_col = if white_bg {
                egui::Color32::from_rgb(0x18, 0x1A, 0x20)
            } else {
                egui::Color32::from_rgb(0xE6, 0xE6, 0xE6)
            };
            if is_empty {
                for (_h, pos, light) in scene.runtime.iter_point_lights() {
                    if let Some(sp) = project_world(pos, cam_pos, fwd, right, up, focal, center) {
                        let col = egui::Color32::from_rgb(
                            (light.color[0].clamp(0.0, 1.0) * 255.0) as u8,
                            (light.color[1].clamp(0.0, 1.0) * 255.0) as u8,
                            (light.color[2].clamp(0.0, 1.0) * 255.0) as u8,
                        );
                        p.circle_filled(sp, 5.5, col);
                        p.circle_stroke(sp, 7.5, egui::Stroke::new(1.2, edge_col));
                    }
                }
            }
            if let Some((_ps_h, ps_pos, ps_yaw)) = scene.runtime.find_player_start() {
                let (sy, cy) = ps_yaw.sin_cos();
                let dir = glam::Vec3::new(sy, 0.0, -cy);
                let top = ps_pos + glam::Vec3::new(0.0, 1.4, 0.0);
                let tip = ps_pos + glam::Vec3::new(0.0, 0.85, 0.0) + dir * 1.1;
                let ps_col = egui::Color32::from_rgb(0x5F, 0xD1, 0x6A);
                if let (Some(a), Some(b)) = (
                    project_world(ps_pos, cam_pos, fwd, right, up, focal, center),
                    project_world(top, cam_pos, fwd, right, up, focal, center),
                ) {
                    p.line_segment([a, b], egui::Stroke::new(2.2, ps_col));
                    p.circle_filled(a, 4.0, ps_col);
                }
                if let (Some(a), Some(b)) = (
                    project_world(
                        ps_pos + glam::Vec3::new(0.0, 0.85, 0.0),
                        cam_pos,
                        fwd,
                        right,
                        up,
                        focal,
                        center,
                    ),
                    project_world(tip, cam_pos, fwd, right, up, focal, center),
                ) {
                    p.line_segment([a, b], egui::Stroke::new(2.4, ps_col));
                    p.circle_filled(b, 3.5, ps_col);
                }
            }
        });
}

fn draw_translation_gizmo(
    ctx: &egui::Context,
    runtime: &mut RuntimeOverlayState,
    scene: &mut SceneState,
    selected: Option<crate::scene::runtime::EntityHandle>,
) {
    let Some(handle) = selected.filter(|&h| scene.runtime.is_alive(h)) else {
        runtime.gizmo_dragging_axis = None;
        return;
    };
    let Some(origin) = scene.runtime.world_position(handle) else {
        runtime.gizmo_dragging_axis = None;
        return;
    };
    let screen = ctx.content_rect();
    let vp_rect = egui::Rect::from_min_max(
        egui::pos2(screen.left() + 240.0, screen.top() + 36.0),
        egui::pos2(screen.right() - 290.0, screen.bottom() - 44.0),
    );
    if vp_rect.width() < 20.0 || vp_rect.height() < 20.0 {
        return;
    }
    let center = vp_rect.center();
    let cam_pos = scene.camera.position;
    let fwd = scene.camera.forward();
    let right = scene.camera.right();
    let up = right.cross(fwd).normalize_or_zero();
    let focal = (vp_rect.height() * 0.5) / (scene.camera.fov_y_rad * 0.5).tan().max(0.01);
    let Some(p0) = project_world(origin, cam_pos, fwd, right, up, focal, center) else {
        return;
    };
    let cam_dist = (origin - cam_pos).length().max(1.0);
    let axis_len = (cam_dist * 0.16).clamp(0.6, 12.0);
    let axes = [
        (0usize, glam::Vec3::X, AXIS_X),
        (1usize, glam::Vec3::Y, AXIS_Y),
        (2usize, glam::Vec3::Z, AXIS_Z),
    ];

    egui::Area::new(egui::Id::new("viewport_translation_gizmo"))
        .order(egui::Order::Foreground)
        .fixed_pos(vp_rect.min)
        .fade_in(false)
        .interactable(true)
        .show(ctx, |ui| {
            let p = ui.painter().with_clip_rect(vp_rect);
            let mut active_any = false;
            for (axis_idx, dir, col) in axes {
                let tip_world = origin + dir * axis_len;
                let Some(p1) = project_world(tip_world, cam_pos, fwd, right, up, focal, center)
                else {
                    continue;
                };
                let is_dragging = runtime.gizmo_dragging_axis == Some(axis_idx);
                let stroke_col = if is_dragging { ACCENT } else { col };
                let screen_vec = p1 - p0;
                let screen_len = screen_vec.length().max(1.0);
                let sdir = screen_vec / screen_len;
                let perp = egui::vec2(-sdir.y, sdir.x);
                let head_base = p1 - sdir * 10.0;
                p.line_segment([p0, p1], egui::Stroke::new(2.8, stroke_col));
                p.add(egui::Shape::convex_polygon(
                    vec![
                        p1 + sdir * 3.0,
                        head_base + perp * 5.0,
                        head_base - perp * 5.0,
                    ],
                    stroke_col,
                    egui::Stroke::NONE,
                ));

                let handle_rect = egui::Rect::from_center_size(p1, egui::vec2(22.0, 22.0));
                let resp = ui.interact(
                    handle_rect,
                    egui::Id::new(("gizmo_axis_handle", axis_idx)),
                    egui::Sense::drag(),
                );
                if resp.drag_started() {
                    runtime.gizmo_dragging_axis = Some(axis_idx);
                }
                if resp.dragged() && runtime.gizmo_dragging_axis == Some(axis_idx) {
                    active_any = true;
                    let drag_px = resp.drag_delta().dot(sdir);
                    let world_dist = drag_px * (axis_len / screen_len);
                    scene
                        .runtime
                        .translate_world_delta(handle, dir * world_dist);
                }
                if resp.drag_stopped() && runtime.gizmo_dragging_axis == Some(axis_idx) {
                    runtime.gizmo_dragging_axis = None;
                }
            }
            if !active_any && !ctx.input(|i| i.pointer.primary_down()) {
                runtime.gizmo_dragging_axis = None;
            }
            p.circle_filled(p0, 3.5, TEXT_PRIMARY);
        });
}

pub fn draw_runtime_viewport_overlay(
    ctx: &egui::Context,
    runtime: &mut RuntimeOverlayState,
    scene: &mut SceneState,
    selected: Option<crate::scene::runtime::EntityHandle>,
    actions: &mut EditorActions,
) {
    draw_empty_scene_canvas(ctx, scene);
    draw_translation_gizmo(ctx, runtime, scene, selected);
    let left_offset = 240.0 + SPACE_SM;
    let right_offset = 290.0 + SPACE_SM;
    let top_offset = 36.0 + SPACE_SM;

    // 1. Godot-style clean standalone `Perspective` pill (top-left inside viewport)
    egui::Area::new(egui::Id::new("viewport_toolbar_strip"))
        .fixed_pos(egui::pos2(left_offset, top_offset))
        .fade_in(false)
        .show(ctx, |ui| {
            let (rect, resp) =
                ui.allocate_exact_size(egui::vec2(98.0, HEIGHT_BAR_BTN), egui::Sense::click());
            let bg = if runtime.perspective_menu_open {
                ACCENT
            } else if resp.hovered() {
                BG_HOVER
            } else {
                bg_overlay()
            };
            let fg = if runtime.perspective_menu_open {
                TEXT_ON_ACCENT
            } else if resp.hovered() {
                TEXT_PRIMARY
            } else {
                TEXT_SECONDARY
            };
            let p = ui.painter();
            p.rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), bg);
            let dx = rect.left() + 12.0;
            let cy = rect.center().y;
            for oy in [-4.5_f32, 0.0, 4.5] {
                p.circle_filled(egui::pos2(dx, cy + oy), 1.4, fg);
            }
            p.text(
                egui::pos2(dx + 9.0, cy),
                egui::Align2::LEFT_CENTER,
                "Perspective",
                egui::FontId::proportional(11.5),
                fg,
            );
            if resp.clicked() {
                runtime.perspective_menu_open = !runtime.perspective_menu_open;
            }

            if runtime.perspective_menu_open {
                ui.add_space(SPACE_XS);
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .stroke(egui::Stroke::new(1.0, HAIRLINE))
                    .corner_radius(egui::CornerRadius::same(RADIUS_BUTTON))
                    .inner_margin(egui::Margin::same(SPACE_SM as i8))
                    .show(ui, |ui| {
                        ui.set_min_width(180.0);
                        ui.label(egui::RichText::new("View").size(10.5).color(TEXT_MUTED));
                        for (lbl, yaw, pitch) in [
                            ("Top View", 0.0_f32, -1.45_f32),
                            ("Front View", 0.0, -0.15),
                            ("Right View", std::f32::consts::FRAC_PI_2, -0.15),
                            ("Back View", std::f32::consts::PI, -0.15),
                        ] {
                            if ui.button(lbl).clicked() {
                                scene.camera.yaw_rad = yaw;
                                scene.camera.pitch_rad = pitch;
                                runtime.perspective_menu_open = false;
                            }
                        }
                        if ui.button("Focus Origin").clicked() {
                            scene.camera.position = glam::Vec3::new(0.0, 290.0, 420.0);
                            scene.camera.yaw_rad = 0.0;
                            scene.camera.pitch_rad = -12.0_f32.to_radians();
                            runtime.perspective_menu_open = false;
                        }
                        ui.separator();
                        ui.label(egui::RichText::new("Display").size(10.5).color(TEXT_MUTED));
                        if ui
                            .radio(!scene.wireframe_mode, "Display Normal (Lit)")
                            .clicked()
                        {
                            scene.wireframe_mode = false;
                        }
                        if ui
                            .radio(scene.wireframe_mode, "Display Wireframe")
                            .clicked()
                        {
                            scene.wireframe_mode = true;
                        }
                        ui.separator();
                        ui.checkbox(&mut scene.show_terrain, "View Terrain");
                        ui.checkbox(&mut scene.show_foliage, "View Foliage");
                        ui.checkbox(&mut scene.point_lights_enabled, "View Point Lights");
                        ui.checkbox(&mut scene.dof_enabled, "Depth of Field");
                        ui.checkbox(&mut scene.show_crosshair, "Crosshair");
                        ui.separator();
                        if ui.button("Reload Shaders").clicked() {
                            actions.reload_shaders = true;
                            runtime.perspective_menu_open = false;
                        }
                        if ui.button("Take Screenshot").clicked() {
                            actions.take_screenshot = true;
                            runtime.perspective_menu_open = false;
                        }
                    });
            }
        });

    // 2. Live Interactive Godot-style 3D X/Y/Z Axis Gizmo (top-right inside viewport)
    egui::Area::new(egui::Id::new("viewport_top_right_gizmo"))
        .anchor(egui::Align2::RIGHT_TOP, [-right_offset, top_offset])
        .fade_in(false)
        .show(ctx, |ui| {
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(78.0, 78.0), egui::Sense::click());
            let center = rect.center();
            let p = ui.painter();

            p.circle_filled(center, 36.0, bg_gizmo_disc());

            let fwd = scene.camera.forward();
            let right = scene.camera.right();
            let up = right.cross(fwd).normalize_or_zero();
            let radius = 25.0;

            let mut axes: [(glam::Vec3, egui::Color32, &str, bool, f32, f32); 6] = [
                (
                    glam::Vec3::X,
                    AXIS_X,
                    "X",
                    true,
                    -std::f32::consts::FRAC_PI_2,
                    0.0,
                ),
                (
                    -glam::Vec3::X,
                    AXIS_X,
                    "-X",
                    false,
                    std::f32::consts::FRAC_PI_2,
                    0.0,
                ),
                (glam::Vec3::Y, AXIS_Y, "Y", true, 0.0, -1.45),
                (-glam::Vec3::Y, AXIS_Y, "-Y", false, 0.0, 1.45),
                (glam::Vec3::Z, AXIS_Z, "Z", true, std::f32::consts::PI, 0.0),
                (-glam::Vec3::Z, AXIS_Z, "-Z", false, 0.0, 0.0),
            ];
            axes.sort_by(|a, b| {
                let da = -a.0.dot(fwd);
                let db = -b.0.dot(fwd);
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            });

            let click_pos = if resp.clicked() {
                resp.interact_pointer_pos()
            } else {
                None
            };

            for (dir, col, lbl, positive, snap_yaw, snap_pitch) in axes {
                let sx = dir.dot(right) * radius;
                let sy = -dir.dot(up) * radius;
                let tip = center + egui::vec2(sx, sy);
                if positive {
                    p.line_segment([center, tip], egui::Stroke::new(2.2, col));
                    p.circle_filled(tip, 8.5, col);
                    p.text(
                        tip,
                        egui::Align2::CENTER_CENTER,
                        lbl,
                        egui::FontId::proportional(9.5),
                        BG_CANVAS,
                    );
                } else {
                    let dim = egui::Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 150);
                    p.circle_filled(tip, 5.5, dim);
                    p.circle_stroke(tip, 5.5, egui::Stroke::new(1.0, col));
                }

                if let Some(cp) = click_pos
                    && cp.distance(tip) <= 10.0
                {
                    scene.camera.yaw_rad = snap_yaw;
                    scene.camera.pitch_rad = snap_pitch;
                }
            }
        });
}
