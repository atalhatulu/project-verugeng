//! Runtime viewport overlays: standalone `Perspective` pill and interactive 3D axis gizmo.

use crate::scene::asset::EnvironmentMode;
use crate::scene::world::SceneState;

use super::theme::{
    ACCENT, AXIS_X, AXIS_Y, AXIS_Z, BG_HOVER, BG_PANEL, HAIRLINE, HEIGHT_BAR_BTN, RADIUS_BUTTON,
    RADIUS_CONTROL, SPACE_SM, SPACE_XS, TEXT_MUTED, TEXT_ON_ACCENT, TEXT_PRIMARY, TEXT_SECONDARY,
    bg_overlay,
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

fn point_to_segment_dist(p: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq <= 1e-6 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

fn brighten_color(c: egui::Color32, amount: f32) -> egui::Color32 {
    let t = amount.clamp(0.0, 1.0);
    let mix = |ch: u8| -> u8 {
        ((ch as f32) + (255.0 - ch as f32) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    egui::Color32::from_rgba_unmultiplied(mix(c.r()), mix(c.g()), mix(c.b()), c.a())
}

fn axis_orthonormal_basis(axis: glam::Vec3) -> (glam::Vec3, glam::Vec3) {
    let ref_vec = if axis.y.abs() < 0.9 {
        glam::Vec3::Y
    } else {
        glam::Vec3::X
    };
    let u = axis.cross(ref_vec).normalize_or_zero();
    let v = axis.cross(u).normalize_or_zero();
    (u, v)
}

fn draw_translation_gizmo(
    ctx: &egui::Context,
    runtime: &mut RuntimeOverlayState,
    scene: &mut SceneState,
    selected: Option<crate::scene::runtime::EntityHandle>,
) {
    runtime.gizmo_hovered = false;
    let Some(handle) =
        selected.filter(|&h| scene.runtime.is_alive(h) && !scene.runtime.is_locked(h))
    else {
        runtime.gizmo_dragging_axis = None;
        return;
    };
    let Some(origin) = scene.runtime.world_position(handle) else {
        runtime.gizmo_dragging_axis = None;
        return;
    };
    let mode = runtime.gizmo_mode;
    let snap = runtime.gizmo_snap;
    let screen = ctx.content_rect();
    let vp_rect = egui::Rect::from_min_max(
        egui::pos2(screen.left() + 240.0, screen.top() + 36.0),
        egui::pos2(screen.right() - 290.0, screen.bottom() - 44.0),
    );
    if vp_rect.width() < 20.0 || vp_rect.height() < 20.0 {
        return;
    }
    // Vulkan renders the 3D scene to the full window rect; vp_rect is only the clip mask.
    let center = screen.center();
    let cam_pos = scene.camera.position;
    let fwd = scene.camera.forward();
    let right = scene.camera.right();
    let up = right.cross(fwd).normalize_or_zero();
    let focal = (screen.height() * 0.5) / (scene.camera.fov_y_rad * 0.5).tan().max(0.01);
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

    let (pointer_pos, primary_pressed, primary_down, pointer_delta) = ctx.input(|i| {
        (
            i.pointer.hover_pos().or_else(|| i.pointer.interact_pos()),
            i.pointer.primary_pressed(),
            i.pointer.primary_down(),
            i.pointer.delta(),
        )
    });

    let show_move = matches!(mode, super::GizmoMode::All | super::GizmoMode::Translate);
    let show_rotate = matches!(mode, super::GizmoMode::All | super::GizmoMode::Rotate);
    let show_scale = matches!(mode, super::GizmoMode::All | super::GizmoMode::Scale);

    let p1s: [Option<egui::Pos2>; 3] = std::array::from_fn(|i| {
        project_world(
            origin + axes[i].1 * axis_len,
            cam_pos,
            fwd,
            right,
            up,
            focal,
            center,
        )
    });
    let scale_factor = if matches!(mode, super::GizmoMode::All) {
        0.56
    } else {
        1.0
    };
    let p_scales: [Option<egui::Pos2>; 3] = std::array::from_fn(|i| {
        project_world(
            origin + axes[i].1 * (axis_len * scale_factor),
            cam_pos,
            fwd,
            right,
            up,
            focal,
            center,
        )
    });
    let ring_radius = if matches!(mode, super::GizmoMode::All) {
        axis_len * 0.72
    } else {
        axis_len * 0.85
    };
    const RING_SEGS: usize = 32;
    let rings: [Vec<Option<egui::Pos2>>; 3] = std::array::from_fn(|i| {
        if !show_rotate {
            return Vec::new();
        }
        let (u, v) = axis_orthonormal_basis(axes[i].1);
        (0..=RING_SEGS)
            .map(|s| {
                let a = (s as f32 / RING_SEGS as f32) * std::f32::consts::TAU;
                let world_pt = origin + (u * a.cos() + v * a.sin()) * ring_radius;
                project_world(world_pt, cam_pos, fwd, right, up, focal, center)
            })
            .collect()
    });

    // Hit-testing across all visible handles
    let mut hovered: Option<(super::GizmoMode, usize)> = None;
    if let Some(mp) = pointer_pos
        && vp_rect.contains(mp)
        && runtime.gizmo_dragging_axis.is_none()
    {
        let mut best_score = f32::MAX;
        let mut consider = |op: super::GizmoMode, axis_idx: usize, score: f32| {
            if score < best_score {
                best_score = score;
                hovered = Some((op, axis_idx));
            }
        };

        for (axis_idx, _dir, _col) in axes {
            if show_move && let Some(p1) = p1s[axis_idx] {
                let tip_d = mp.distance(p1);
                if tip_d <= 16.0 {
                    consider(super::GizmoMode::Translate, axis_idx, tip_d * 0.7);
                } else if mp.distance(p0) > 10.0 {
                    let shaft_d = point_to_segment_dist(mp, p0, p1);
                    if shaft_d <= 9.0 {
                        consider(super::GizmoMode::Translate, axis_idx, shaft_d);
                    }
                }
            }
            if show_scale && let Some(ps) = p_scales[axis_idx] {
                let cube_d = mp.distance(ps);
                if cube_d <= 12.0 {
                    consider(super::GizmoMode::Scale, axis_idx, cube_d * 0.75);
                } else if !show_move && mp.distance(p0) > 10.0 {
                    let shaft_d = point_to_segment_dist(mp, p0, ps);
                    if shaft_d <= 9.0 {
                        consider(super::GizmoMode::Scale, axis_idx, shaft_d);
                    }
                }
            }
            if show_rotate {
                let ring = &rings[axis_idx];
                let mut min_ring_d = f32::MAX;
                for seg in ring.windows(2) {
                    if let (Some(a), Some(b)) = (seg[0], seg[1]) {
                        min_ring_d = min_ring_d.min(point_to_segment_dist(mp, a, b));
                    }
                }
                if min_ring_d <= 9.0 {
                    consider(super::GizmoMode::Rotate, axis_idx, min_ring_d);
                }
            }
        }
    }

    // Drag state machine
    if let Some(drag_axis) = runtime.gizmo_dragging_axis {
        if !primary_down {
            runtime.gizmo_dragging_axis = None;
            runtime.gizmo_drag_start = None;
            runtime.gizmo_drag_world_origin = None;
        } else {
            runtime.gizmo_hovered = true;
            ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
            let dir = axes[drag_axis].1;
            let op = runtime.gizmo_active_op;
            if let Some(p1) = p1s[drag_axis]
                && let Some(mut start) = runtime.gizmo_drag_start
            {
                let screen_vec = p1 - p0;
                let screen_len = screen_vec.length().max(1.0);
                let sdir = screen_vec / screen_len;
                let perp = egui::vec2(-sdir.y, sdir.x);
                match op {
                    super::GizmoMode::All | super::GizmoMode::Translate => {
                        let drag_px = pointer_delta.dot(sdir);
                        runtime.gizmo_drag_accum += drag_px;
                        let world_dist = runtime.gizmo_drag_accum * (axis_len / screen_len);
                        let start_origin = runtime.gizmo_drag_world_origin.unwrap_or(origin);
                        let cur = scene.runtime.world_position(handle).unwrap_or(origin);
                        let mut target = start_origin + dir * world_dist;
                        if snap {
                            let step = runtime.snap_translate.max(0.01);
                            let along = target.dot(dir);
                            let snapped = (along / step).round() * step;
                            target += dir * (snapped - along);
                        }
                        scene.runtime.translate_world_delta(handle, target - cur);
                        scene.sync_floating_body_from_runtime(handle);
                    }
                    super::GizmoMode::Scale => {
                        let drag_px = pointer_delta.dot(sdir);
                        runtime.gizmo_drag_accum += drag_px;
                        let factor = (1.0 + runtime.gizmo_drag_accum * 0.01).max(0.05);
                        let mut value = (start.scale[drag_axis] * factor).max(0.05);
                        if snap {
                            let step = runtime.snap_scale.max(0.01);
                            value = ((value / step).round() * step).max(step);
                        }
                        start.scale[drag_axis] = value;
                        scene.runtime.set_local_transform(handle, start);
                        scene.sync_floating_body_from_runtime(handle);
                    }
                    super::GizmoMode::Rotate => {
                        let tangent = if let Some(mp) = pointer_pos {
                            let r = mp - p0;
                            if r.length() > 4.0 {
                                let t = egui::vec2(-r.y, r.x).normalized();
                                if dir.dot(fwd) > 0.0 { -t } else { t }
                            } else {
                                perp
                            }
                        } else {
                            perp
                        };
                        runtime.gizmo_drag_accum += pointer_delta.dot(tangent);
                        let mut angle =
                            start.rotation_deg[drag_axis] + runtime.gizmo_drag_accum * 0.5;
                        if snap {
                            let step = runtime.snap_rotate_deg.max(1.0);
                            angle = (angle / step).round() * step;
                        }
                        start.rotation_deg[drag_axis] = angle;
                        scene.runtime.set_local_transform(handle, start);
                        scene.sync_floating_body_from_runtime(handle);
                    }
                }
            }
        }
    } else if let Some((hit_op, hit_axis)) = hovered {
        runtime.gizmo_hovered = true;
        ctx.set_cursor_icon(egui::CursorIcon::Grab);
        if primary_pressed {
            runtime.gizmo_dragging_axis = Some(hit_axis);
            runtime.gizmo_active_op = hit_op;
            runtime.gizmo_drag_start = scene.runtime.local_transform(handle);
            runtime.gizmo_drag_world_origin = scene.runtime.world_position(handle);
            runtime.gizmo_drag_accum = 0.0;
        }
    }

    // Only capture pointer events while actually hovering or dragging a gizmo handle.
    if (runtime.gizmo_hovered || runtime.gizmo_dragging_axis.is_some())
        && let Some(mp) = pointer_pos
    {
        egui::Area::new(egui::Id::new("viewport_gizmo_capture"))
            .order(egui::Order::Foreground)
            .fixed_pos(mp - egui::vec2(28.0, 28.0))
            .interactable(true)
            .fade_in(false)
            .show(ctx, |ui| {
                let _ =
                    ui.allocate_exact_size(egui::vec2(56.0, 56.0), egui::Sense::click_and_drag());
            });
    }

    // Render all visible gizmo handles with subtle hover enlargement
    let p = ctx
        .layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("viewport_translation_gizmo_paint"),
        ))
        .with_clip_rect(vp_rect);

    if show_rotate {
        for (axis_idx, _dir, col) in axes {
            let is_active = runtime.gizmo_dragging_axis == Some(axis_idx)
                && runtime.gizmo_active_op == super::GizmoMode::Rotate;
            let is_hot = is_active || hovered == Some((super::GizmoMode::Rotate, axis_idx));
            let base_alpha = if matches!(mode, super::GizmoMode::All) {
                190
            } else {
                235
            };
            let ring_col = if is_active {
                ACCENT
            } else if is_hot {
                brighten_color(
                    egui::Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 255),
                    0.35,
                )
            } else {
                egui::Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), base_alpha)
            };
            let stroke_w = if is_hot { 3.2 } else { 1.8 };
            let ring = &rings[axis_idx];
            let mut closest_pt: Option<(f32, egui::Pos2)> = None;
            for seg in ring.windows(2) {
                if let (Some(a), Some(b)) = (seg[0], seg[1]) {
                    p.line_segment([a, b], egui::Stroke::new(stroke_w, ring_col));
                    if is_hot && let Some(mp) = pointer_pos {
                        let d = mp.distance(a);
                        if closest_pt.is_none_or(|(best, _)| d < best) {
                            closest_pt = Some((d, a));
                        }
                    }
                }
            }
            if is_hot && let Some((_, pt)) = closest_pt {
                p.circle_filled(pt, 4.5, ring_col);
            }
        }
    }

    for (axis_idx, _dir, col) in axes {
        if show_move && let Some(p1) = p1s[axis_idx] {
            let is_active = runtime.gizmo_dragging_axis == Some(axis_idx)
                && matches!(
                    runtime.gizmo_active_op,
                    super::GizmoMode::All | super::GizmoMode::Translate
                );
            let is_hot = is_active || hovered == Some((super::GizmoMode::Translate, axis_idx));
            let stroke_col = if is_active {
                ACCENT
            } else if is_hot {
                brighten_color(col, 0.35)
            } else {
                col
            };
            let screen_vec = p1 - p0;
            let screen_len = screen_vec.length().max(1.0);
            let sdir = screen_vec / screen_len;
            let perp = egui::vec2(-sdir.y, sdir.x);
            let shaft_w = if is_hot { 3.6 } else { 2.6 };
            let head_len = if is_hot { 14.0 } else { 10.0 };
            let tip_ext = if is_hot { 5.5 } else { 3.0 };
            let half_w = if is_hot { 7.2 } else { 5.0 };
            p.line_segment([p0, p1], egui::Stroke::new(shaft_w, stroke_col));
            let head_base = p1 - sdir * head_len;
            p.add(egui::Shape::convex_polygon(
                vec![
                    p1 + sdir * tip_ext,
                    head_base + perp * half_w,
                    head_base - perp * half_w,
                ],
                stroke_col,
                egui::Stroke::NONE,
            ));
        }

        if show_scale && let Some(ps) = p_scales[axis_idx] {
            let is_active = runtime.gizmo_dragging_axis == Some(axis_idx)
                && runtime.gizmo_active_op == super::GizmoMode::Scale;
            let is_hot = is_active || hovered == Some((super::GizmoMode::Scale, axis_idx));
            let stroke_col = if is_active {
                ACCENT
            } else if is_hot {
                brighten_color(col, 0.35)
            } else {
                col
            };
            if !show_move {
                let shaft_w = if is_hot { 3.6 } else { 2.6 };
                p.line_segment([p0, ps], egui::Stroke::new(shaft_w, stroke_col));
            }
            let size = if is_hot { 11.0 } else { 7.5 };
            let border = if is_hot { 2.2 } else { 1.4 };
            let rect = egui::Rect::from_center_size(ps, egui::vec2(size, size));
            p.rect_filled(rect, egui::CornerRadius::same(1), stroke_col);
            p.rect_stroke(
                rect,
                egui::CornerRadius::same(1),
                egui::Stroke::new(border, brighten_color(stroke_col, 0.2)),
                egui::StrokeKind::Middle,
            );
        }
    }

    p.circle_filled(p0, 3.5, TEXT_PRIMARY);
}

fn draw_scene_camera_gizmos(ctx: &egui::Context, scene: &SceneState, vp_rect: egui::Rect) {
    if !scene.show_camera_gizmos || scene.camera_rig.nodes.is_empty() {
        return;
    }
    let screen = ctx.content_rect();
    if vp_rect.width() < 20.0 || vp_rect.height() < 20.0 {
        return;
    }
    let center = screen.center();
    let cam_pos = scene.camera.position;
    let fwd = scene.camera.forward();
    let right = scene.camera.right();
    let up = right.cross(fwd).normalize_or_zero();
    let focal = (screen.height() * 0.5) / (scene.camera.fov_y_rad * 0.5).tan().max(0.01);
    let p = ctx
        .layer_painter(egui::LayerId::new(
            egui::Order::Middle,
            egui::Id::new("scene_camera_debug_gizmos"),
        ))
        .with_clip_rect(vp_rect);

    for node in &scene.camera_rig.nodes {
        if (node.position - cam_pos).length() < 0.35 {
            continue;
        }
        let cp = node.pitch_rad.cos();
        let cfwd = glam::Vec3::new(
            cp * node.yaw_rad.sin(),
            node.pitch_rad.sin(),
            -cp * node.yaw_rad.cos(),
        )
        .normalize_or(glam::Vec3::NEG_Z);
        let cright = cfwd.cross(glam::Vec3::Y).normalize_or(glam::Vec3::X);
        let cup = cright.cross(cfwd).normalize_or(glam::Vec3::Y);

        let (stroke_col, label_col) = if node.active {
            (
                egui::Color32::from_rgba_unmultiplied(235, 120, 255, 235),
                egui::Color32::from_rgb(240, 165, 255),
            )
        } else {
            (
                egui::Color32::from_rgba_unmultiplied(210, 115, 230, 170),
                egui::Color32::from_rgb(215, 160, 225),
            )
        };
        let stroke = egui::Stroke::new(if node.active { 1.5 } else { 1.1 }, stroke_col);
        let proj = |w: glam::Vec3| project_world(w, cam_pos, fwd, right, up, focal, center);

        // Godot-style magenta wireframe frustum pyramid extending forward
        let o = node.position;
        let fdist = 1.6_f32;
        let half_h = fdist * (node.fov_y_deg.to_radians() * 0.5).tan() * 0.45;
        let half_w = half_h * 1.55;
        let f_center = o + cfwd * fdist;
        let fr = [
            f_center + cright * (-half_w) + cup * (-half_h),
            f_center + cright * half_w + cup * (-half_h),
            f_center + cright * half_w + cup * half_h,
            f_center + cright * (-half_w) + cup * half_h,
        ];
        let apex = proj(o);
        let fp: Vec<Option<egui::Pos2>> = fr.iter().map(|&w| proj(w)).collect();
        if let (Some(a), Some(b), Some(c), Some(d)) = (fp[0], fp[1], fp[2], fp[3]) {
            p.line_segment([a, b], stroke);
            p.line_segment([b, c], stroke);
            p.line_segment([c, d], stroke);
            p.line_segment([d, a], stroke);
            if let Some(ap) = apex {
                p.line_segment([ap, a], stroke);
                p.line_segment([ap, b], stroke);
                p.line_segment([ap, c], stroke);
                p.line_segment([ap, d], stroke);
            }
            // Wireframe upward-pointing triangle on the top edge
            let up_tip = proj(f_center + cup * (half_h + 0.30));
            if let Some(ut) = up_tip {
                p.line_segment([d, ut], stroke);
                p.line_segment([c, ut], stroke);
            }
        }

        // Godot-style cream-yellow 2D film camera icon at origin
        if let Some(ic) = apex {
            let icon_fill = egui::Color32::from_rgb(244, 237, 210);
            let icon_outline = egui::Stroke::new(1.3, egui::Color32::from_rgb(28, 28, 32));
            let body_r = egui::Rect::from_center_size(ic, egui::vec2(14.0, 9.5));
            p.rect(
                body_r,
                egui::CornerRadius::same(2),
                icon_fill,
                icon_outline,
                egui::StrokeKind::Outside,
            );
            p.circle(
                egui::pos2(ic.x - 4.0, ic.y - 7.0),
                3.6,
                icon_fill,
                icon_outline,
            );
            p.circle(
                egui::pos2(ic.x + 3.5, ic.y - 7.0),
                3.6,
                icon_fill,
                icon_outline,
            );
            let lens = vec![
                egui::pos2(ic.x + 7.5, ic.y - 2.0),
                egui::pos2(ic.x + 12.0, ic.y - 4.2),
                egui::pos2(ic.x + 12.0, ic.y + 4.2),
                egui::pos2(ic.x + 7.5, ic.y + 2.0),
            ];
            p.add(egui::Shape::convex_polygon(lens, icon_fill, icon_outline));
        }

        if let Some(lbl_p) = proj(o + cup * 0.45) {
            let text = if node.active {
                format!("[Main] {}", node.name)
            } else {
                node.name.clone()
            };
            p.text(
                lbl_p,
                egui::Align2::CENTER_BOTTOM,
                text,
                egui::FontId::proportional(10.5),
                label_col,
            );
        }
    }
}

pub fn draw_runtime_viewport_overlay(
    ctx: &egui::Context,
    vp_rect: egui::Rect,
    runtime: &mut RuntimeOverlayState,
    scene: &mut SceneState,
    selected: Option<crate::scene::runtime::EntityHandle>,
    actions: &mut EditorActions,
) {
    draw_empty_scene_canvas(ctx, scene);
    draw_scene_camera_gizmos(ctx, scene, vp_rect);
    draw_translation_gizmo(ctx, runtime, scene, selected);
    let left_offset = vp_rect.left() + SPACE_SM;
    let right_offset = (ctx.content_rect().right() - vp_rect.right()).max(0.0) + SPACE_SM;
    let top_offset = vp_rect.top() + SPACE_SM;

    // 0. Two-part segmented [ || Frozen | > Live ] switch at top-center of viewport
    let vp_center_x = vp_rect.center().x;
    let seg_w = 74.0;
    let pill_w = seg_w * 2.0 + 4.0;
    egui::Area::new(egui::Id::new("viewport_live_sim_pill"))
        .order(egui::Order::Foreground)
        .fixed_pos(egui::pos2(vp_center_x - pill_w * 0.5, top_offset))
        .fade_in(false)
        .show(ctx, |ui| {
            let active = runtime.live_sim || runtime.play_state == super::PlayState::Playing;
            let (outer, _) =
                ui.allocate_exact_size(egui::vec2(pill_w, HEIGHT_BAR_BTN), egui::Sense::hover());
            let p = ui.painter();
            p.rect(
                outer,
                egui::CornerRadius::same(12),
                egui::Color32::from_rgba_unmultiplied(18, 20, 24, 185),
                egui::Stroke::new(
                    1.0,
                    egui::Color32::from_rgba_unmultiplied(255, 255, 255, 36),
                ),
                egui::StrokeKind::Inside,
            );
            let left_r = egui::Rect::from_min_size(
                egui::pos2(outer.left() + 2.0, outer.top() + 2.0),
                egui::vec2(seg_w, outer.height() - 4.0),
            );
            let right_r = egui::Rect::from_min_size(
                egui::pos2(left_r.right(), outer.top() + 2.0),
                egui::vec2(seg_w, outer.height() - 4.0),
            );
            let left_resp = ui
                .interact(left_r, egui::Id::new("vp_mode_frozen"), egui::Sense::click())
                .on_hover_text("Editor paused — simulation & day-night cycle frozen");
            let right_resp = ui
                .interact(right_r, egui::Id::new("vp_mode_live"), egui::Sense::click())
                .on_hover_text("Simulate live in editor — physics, wind & time run continuously");

            if !active {
                p.rect_filled(
                    left_r,
                    egui::CornerRadius::same(10),
                    egui::Color32::from_rgba_unmultiplied(50, 52, 58, 220),
                );
            } else {
                p.rect_filled(
                    right_r,
                    egui::CornerRadius::same(10),
                    egui::Color32::from_rgba_unmultiplied(44, 54, 42, 225),
                );
            }

            let lc = egui::pos2(left_r.left() + 14.0, left_r.center().y);
            let l_col = if !active { ACCENT } else { TEXT_SECONDARY };
            p.line_segment(
                [egui::pos2(lc.x - 2.5, lc.y - 4.0), egui::pos2(lc.x - 2.5, lc.y + 4.0)],
                egui::Stroke::new(1.8, l_col),
            );
            p.line_segment(
                [egui::pos2(lc.x + 2.5, lc.y - 4.0), egui::pos2(lc.x + 2.5, lc.y + 4.0)],
                egui::Stroke::new(1.8, l_col),
            );
            p.text(
                egui::pos2(left_r.left() + 24.0, left_r.center().y),
                egui::Align2::LEFT_CENTER,
                "Frozen",
                egui::FontId::proportional(11.0),
                l_col,
            );

            let rc = egui::pos2(right_r.left() + 16.0, right_r.center().y);
            let r_col = if active { ACCENT } else { TEXT_SECONDARY };
            p.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(rc.x - 3.0, rc.y - 4.5),
                    egui::pos2(rc.x - 3.0, rc.y + 4.5),
                    egui::pos2(rc.x + 4.5, rc.y),
                ],
                r_col,
                egui::Stroke::NONE,
            ));
            p.text(
                egui::pos2(right_r.left() + 26.0, right_r.center().y),
                egui::Align2::LEFT_CENTER,
                "Live",
                egui::FontId::proportional(11.0),
                r_col,
            );

            if left_resp.clicked() {
                runtime.live_sim = false;
            }
            if right_resp.clicked() {
                runtime.live_sim = true;
            }
        });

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

    // 1b. Transform tool selector (Move / Rotate / Scale + Snap) next to the Perspective pill.
    egui::Area::new(egui::Id::new("viewport_gizmo_tools"))
        .fixed_pos(egui::pos2(left_offset + 104.0, top_offset))
        .fade_in(false)
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(bg_overlay())
                .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
                .inner_margin(egui::Margin::symmetric(4, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        for mode in [
                            super::GizmoMode::All,
                            super::GizmoMode::Translate,
                            super::GizmoMode::Rotate,
                            super::GizmoMode::Scale,
                        ] {
                            let selected = runtime.gizmo_mode == mode;
                            let fg = if selected {
                                TEXT_ON_ACCENT
                            } else {
                                TEXT_SECONDARY
                            };
                            if ui
                                .selectable_label(
                                    selected,
                                    egui::RichText::new(mode.label()).size(11.0).color(fg),
                                )
                                .on_hover_text(match mode {
                                    super::GizmoMode::Translate => "Move tool (1)",
                                    super::GizmoMode::Rotate => "Rotate tool (2)",
                                    super::GizmoMode::All => "All tools (0)",
                                    super::GizmoMode::Scale => "Scale tool (3)",
                                })
                                .clicked()
                            {
                                runtime.gizmo_mode = mode;
                            }
                        }
                    });
                });
        });

    // 1b. Reference-style top-right viewport strip: [Grid | Angle | Scale] [Eye] [Cam] [Layers] [Gear]
    let strip_bg = egui::Color32::from_rgba_unmultiplied(28, 30, 34, 225);
    let draw_caret = |p: &egui::Painter, c: egui::Pos2, col: egui::Color32| {
        p.add(egui::Shape::convex_polygon(
            vec![
                egui::pos2(c.x - 2.6, c.y - 1.2),
                egui::pos2(c.x + 2.6, c.y - 1.2),
                egui::pos2(c.x, c.y + 2.0),
            ],
            col,
            egui::Stroke::NONE,
        ));
    };
    egui::Area::new(egui::Id::new("viewport_top_right_toolbar"))
        .order(egui::Order::Foreground)
        .anchor(egui::Align2::RIGHT_TOP, [-right_offset, top_offset])
        .fade_in(false)
        .show(ctx, |ui| {
            ui.with_layout(egui::Layout::top_down(egui::Align::Max), |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    // Grouped Snap pill
                    egui::Frame::NONE
                        .fill(strip_bg)
                        .stroke(egui::Stroke::new(1.0, HAIRLINE))
                        .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
                        .inner_margin(egui::Margin::symmetric(6, 2))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                let snap_active = runtime.gizmo_snap;
                                let s_col = if snap_active { ACCENT } else { TEXT_PRIMARY };
                                let t_label = format!("{}", runtime.snap_translate);
                                let r_label = format!("{}°", runtime.snap_rotate_deg);
                                let sc_label = format!("{}", runtime.snap_scale);

                                // 0: Grid / Move snap
                                let (gr, gresp) = ui.allocate_exact_size(
                                    egui::vec2(52.0, 22.0),
                                    egui::Sense::click(),
                                );
                                let gp = ui.painter();
                                let ic = egui::pos2(gr.left() + 7.0, gr.center().y);
                                for (dx, dy) in [(-2.5, -2.5), (1.0, -2.5), (-2.5, 1.0), (1.0, 1.0)] {
                                    gp.rect_filled(
                                        egui::Rect::from_min_size(
                                            egui::pos2(ic.x + dx, ic.y + dy),
                                            egui::vec2(2.6, 2.6),
                                        ),
                                        0.4,
                                        s_col,
                                    );
                                }
                                gp.text(
                                    egui::pos2(gr.left() + 16.0, gr.center().y),
                                    egui::Align2::LEFT_CENTER,
                                    t_label,
                                    egui::FontId::monospace(10.5),
                                    s_col,
                                );
                                draw_caret(gp, egui::pos2(gr.right() - 5.0, gr.center().y), TEXT_MUTED);
                                if gresp.on_hover_text("Move snap step (m)").clicked() {
                                    runtime.viewport_popup =
                                        if runtime.viewport_popup == Some(0) {
                                            None
                                        } else {
                                            Some(0)
                                        };
                                }

                                // 1: Angle / Rotate snap
                                let (ar, aresp) = ui.allocate_exact_size(
                                    egui::vec2(54.0, 22.0),
                                    egui::Sense::click(),
                                );
                                let ap = ui.painter();
                                let ac = egui::pos2(ar.left() + 7.0, ar.center().y);
                                let stroke = egui::Stroke::new(1.2, s_col);
                                ap.line_segment(
                                    [egui::pos2(ac.x - 4.0, ac.y + 3.5), egui::pos2(ac.x + 4.0, ac.y + 3.5)],
                                    stroke,
                                );
                                ap.line_segment(
                                    [egui::pos2(ac.x - 4.0, ac.y + 3.5), egui::pos2(ac.x + 2.5, ac.y - 3.5)],
                                    stroke,
                                );
                                ap.text(
                                    egui::pos2(ar.left() + 16.0, ar.center().y),
                                    egui::Align2::LEFT_CENTER,
                                    r_label,
                                    egui::FontId::monospace(10.5),
                                    s_col,
                                );
                                draw_caret(ap, egui::pos2(ar.right() - 5.0, ar.center().y), TEXT_MUTED);
                                if aresp.on_hover_text("Rotate snap angle (deg)").clicked() {
                                    runtime.viewport_popup =
                                        if runtime.viewport_popup == Some(1) {
                                            None
                                        } else {
                                            Some(1)
                                        };
                                }

                                // 2: Scale snap
                                let (sr, sresp) = ui.allocate_exact_size(
                                    egui::vec2(52.0, 22.0),
                                    egui::Sense::click(),
                                );
                                let sp = ui.painter();
                                let sc = egui::pos2(sr.left() + 7.0, sr.center().y);
                                let stroke = egui::Stroke::new(1.2, s_col);
                                sp.line_segment(
                                    [egui::pos2(sc.x - 3.5, sc.y + 3.5), egui::pos2(sc.x + 3.5, sc.y - 3.5)],
                                    stroke,
                                );
                                sp.circle_filled(egui::pos2(sc.x - 3.5, sc.y + 3.5), 1.3, s_col);
                                sp.circle_filled(egui::pos2(sc.x + 3.5, sc.y - 3.5), 1.3, s_col);
                                sp.text(
                                    egui::pos2(sr.left() + 16.0, sr.center().y),
                                    egui::Align2::LEFT_CENTER,
                                    sc_label,
                                    egui::FontId::monospace(10.5),
                                    s_col,
                                );
                                draw_caret(sp, egui::pos2(sr.right() - 5.0, sr.center().y), TEXT_MUTED);
                                if sresp.on_hover_text("Scale snap step").clicked() {
                                    runtime.viewport_popup =
                                        if runtime.viewport_popup == Some(2) {
                                            None
                                        } else {
                                            Some(2)
                                        };
                                }
                            });
                        });

                    // 4 square icon buttons: Eye, Camera, Layers, Gear
                    for (id, tip) in [
                        (3u8, "Visibility / Show"),
                        (4u8, "Camera speed & FOV"),
                        (5u8, "Shading / Debug views"),
                        (6u8, "Viewport settings & F5 reload"),
                    ] {
                        let active = runtime.viewport_popup == Some(id);
                        let (br, bresp) = ui.allocate_exact_size(
                            egui::vec2(26.0, 26.0),
                            egui::Sense::click(),
                        );
                        let p = ui.painter();
                        p.rect(
                            br,
                            egui::CornerRadius::same(RADIUS_CONTROL),
                            if active || bresp.hovered() { BG_HOVER } else { strip_bg },
                            egui::Stroke::new(1.0, if active { ACCENT } else { HAIRLINE }),
                            egui::StrokeKind::Inside,
                        );
                        let c = br.center();
                        let fg = if active { ACCENT } else { TEXT_PRIMARY };
                        match id {
                            3 => {
                                // Eye icon
                                p.circle_stroke(c, 3.0, egui::Stroke::new(1.2, fg));
                                p.circle_filled(c, 1.3, fg);
                                p.line_segment(
                                    [egui::pos2(c.x - 6.0, c.y), egui::pos2(c.x, c.y - 4.0)],
                                    egui::Stroke::new(1.1, fg),
                                );
                                p.line_segment(
                                    [egui::pos2(c.x, c.y - 4.0), egui::pos2(c.x + 6.0, c.y)],
                                    egui::Stroke::new(1.1, fg),
                                );
                                p.line_segment(
                                    [egui::pos2(c.x - 6.0, c.y), egui::pos2(c.x, c.y + 4.0)],
                                    egui::Stroke::new(1.1, fg),
                                );
                                p.line_segment(
                                    [egui::pos2(c.x, c.y + 4.0), egui::pos2(c.x + 6.0, c.y)],
                                    egui::Stroke::new(1.1, fg),
                                );
                            }
                            4 => {
                                // Camera icon
                                p.rect_filled(
                                    egui::Rect::from_center_size(
                                        egui::pos2(c.x - 1.5, c.y),
                                        egui::vec2(8.5, 6.2),
                                    ),
                                    1.2,
                                    fg,
                                );
                                p.add(egui::Shape::convex_polygon(
                                    vec![
                                        egui::pos2(c.x + 3.0, c.y - 1.2),
                                        egui::pos2(c.x + 6.2, c.y - 3.2),
                                        egui::pos2(c.x + 6.2, c.y + 3.2),
                                        egui::pos2(c.x + 3.0, c.y + 1.2),
                                    ],
                                    fg,
                                    egui::Stroke::NONE,
                                ));
                            }
                            5 => {
                                // Stacked layers icon
                                for dy in [-3.2_f32, 0.0, 3.2] {
                                    p.add(egui::Shape::closed_line(
                                        vec![
                                            egui::pos2(c.x, c.y + dy - 2.0),
                                            egui::pos2(c.x + 5.5, c.y + dy),
                                            egui::pos2(c.x, c.y + dy + 2.0),
                                            egui::pos2(c.x - 5.5, c.y + dy),
                                        ],
                                        egui::Stroke::new(1.15, fg),
                                    ));
                                }
                            }
                            _ => {
                                // Gear icon
                                p.circle_stroke(c, 3.6, egui::Stroke::new(1.3, fg));
                                p.circle_filled(c, 1.4, fg);
                                for i in 0..8 {
                                    let a = (i as f32) * std::f32::consts::FRAC_PI_4;
                                    p.line_segment(
                                        [
                                            egui::pos2(c.x + a.cos() * 4.2, c.y + a.sin() * 4.2),
                                            egui::pos2(c.x + a.cos() * 6.0, c.y + a.sin() * 6.0),
                                        ],
                                        egui::Stroke::new(1.4, fg),
                                    );
                                }
                            }
                        }
                        if bresp.on_hover_text(tip).clicked() {
                            runtime.viewport_popup = if active { None } else { Some(id) };
                        }
                    }
                });

                // Popup menu directly beneath the toolbar
                if let Some(pid) = runtime.viewport_popup {
                    ui.add_space(4.0);
                    egui::Frame::NONE
                        .fill(strip_bg)
                        .stroke(egui::Stroke::new(1.0, HAIRLINE))
                        .corner_radius(egui::CornerRadius::same(RADIUS_CONTROL))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_min_width(170.0);
                            match pid {
                                0 => {
                                    ui.label(egui::RichText::new("Move Snap").size(10.5).color(TEXT_MUTED));
                                    if ui.selectable_label(!runtime.gizmo_snap, "OFF").clicked() {
                                        runtime.gizmo_snap = false;
                                        runtime.viewport_popup = None;
                                    }
                                    for v in [0.25_f32, 0.5, 1.0, 2.0] {
                                        let sel = runtime.gizmo_snap && (runtime.snap_translate - v).abs() < 0.001;
                                        if ui.selectable_label(sel, format!("{v} m")).clicked() {
                                            runtime.gizmo_snap = true;
                                            runtime.snap_translate = v;
                                            runtime.viewport_popup = None;
                                        }
                                    }
                                }
                                1 => {
                                    ui.label(egui::RichText::new("Rotate Snap").size(10.5).color(TEXT_MUTED));
                                    if ui.selectable_label(!runtime.gizmo_snap, "OFF").clicked() {
                                        runtime.gizmo_snap = false;
                                        runtime.viewport_popup = None;
                                    }
                                    for v in [5.0_f32, 15.0, 45.0, 90.0] {
                                        let sel = runtime.gizmo_snap && (runtime.snap_rotate_deg - v).abs() < 0.01;
                                        if ui.selectable_label(sel, format!("{v}°")).clicked() {
                                            runtime.gizmo_snap = true;
                                            runtime.snap_rotate_deg = v;
                                            runtime.viewport_popup = None;
                                        }
                                    }
                                }
                                2 => {
                                    ui.label(egui::RichText::new("Scale Snap").size(10.5).color(TEXT_MUTED));
                                    if ui.selectable_label(!runtime.gizmo_snap, "OFF").clicked() {
                                        runtime.gizmo_snap = false;
                                        runtime.viewport_popup = None;
                                    }
                                    for v in [0.05_f32, 0.1, 0.25, 0.5] {
                                        let sel = runtime.gizmo_snap && (runtime.snap_scale - v).abs() < 0.001;
                                        if ui.selectable_label(sel, format!("{v}")).clicked() {
                                            runtime.gizmo_snap = true;
                                            runtime.snap_scale = v;
                                            runtime.viewport_popup = None;
                                        }
                                    }
                                }
                                3 => {
                                    ui.label(egui::RichText::new("Visibility").size(10.5).color(TEXT_MUTED));
                                    ui.checkbox(&mut scene.show_terrain, "Terrain");
                                    ui.checkbox(&mut scene.show_foliage, "Foliage");
                                    ui.checkbox(&mut scene.point_lights_enabled, "Point Lights");
                                    ui.checkbox(&mut scene.show_crosshair, "Crosshair");
                                    ui.checkbox(&mut scene.show_hud, "HUD");
                                }
                                4 => {
                                    ui.label(egui::RichText::new("Camera").size(10.5).color(TEXT_MUTED));
                                    let is_fly = scene.camera.mode == crate::scene::camera::MovementMode::Flying;
                                    if ui.selectable_label(is_fly, "Flight Mode").clicked() {
                                        scene.camera.mode = crate::scene::camera::MovementMode::Flying;
                                    }
                                    if ui.selectable_label(!is_fly, "Walk Mode").clicked() {
                                        scene.camera.mode = crate::scene::camera::MovementMode::Walking;
                                    }
                                    ui.add(egui::Slider::new(&mut scene.camera.move_speed_mps, 1.0..=200.0).text("Speed"));
                                    let mut fov_deg = scene.camera.fov_y_rad.to_degrees();
                                    if ui.add(egui::Slider::new(&mut fov_deg, 30.0..=110.0).text("FOV")).changed() {
                                        scene.camera.fov_y_rad = fov_deg.to_radians();
                                    }
                                }
                                5 => {
                                    ui.label(egui::RichText::new("Shading / View").size(10.5).color(TEXT_MUTED));
                                    use crate::scene::world::DebugViewMode;
                                    for (dv, label) in [
                                        (DebugViewMode::Off, "Lit (Default)"),
                                        (DebugViewMode::Albedo, "Albedo"),
                                        (DebugViewMode::Normal, "Normal"),
                                        (DebugViewMode::Roughness, "Roughness"),
                                        (DebugViewMode::Ao, "Ambient Occlusion"),
                                        (DebugViewMode::Wear, "Wear / Erosion"),
                                    ] {
                                        if ui.selectable_label(scene.debug_view == dv, label).clicked() {
                                            scene.debug_view = dv;
                                        }
                                    }
                                    ui.separator();
                                    ui.checkbox(&mut scene.wireframe_mode, "Wireframe (F2)");
                                    ui.checkbox(&mut scene.dof_enabled, "Depth of Field (C)");
                                }
                                _ => {
                                    ui.label(egui::RichText::new("Viewport").size(10.5).color(TEXT_MUTED));
                                    if ui.button("Hot-Reload Shaders (F5)").clicked() {
                                        actions.reload_shaders = true;
                                        runtime.viewport_popup = None;
                                    }
                                    ui.checkbox(&mut runtime.live_sim, "Live Simulation");
                                    ui.checkbox(&mut scene.orbit_auto_enabled, "Auto Sun Orbit");
                                }
                            }
                        });
                }
            });
        });

    // 2. Live Interactive Draggable 3D X/Y/Z Orientation Gizmo (below top-right strip)
    egui::Area::new(egui::Id::new("viewport_top_right_gizmo"))
        .anchor(egui::Align2::RIGHT_TOP, [-right_offset, top_offset + 34.0])
        .fade_in(false)
        .show(ctx, |ui| {
            let (rect, resp) =
                ui.allocate_exact_size(egui::vec2(82.0, 82.0), egui::Sense::click_and_drag());
            let center = rect.center();
            let p = ui.painter();
            let is_hot_disc = resp.hovered() || resp.dragged();

            // Subtle translucent disc normally, pronounced dark disc + rim on hover/drag.
            let disc_bg = if is_hot_disc {
                egui::Color32::from_rgba_unmultiplied(16, 18, 24, 175)
            } else {
                egui::Color32::from_rgba_unmultiplied(16, 18, 24, 38)
            };
            let disc_rim = if is_hot_disc {
                egui::Stroke::new(
                    1.2,
                    egui::Color32::from_rgba_unmultiplied(255, 255, 255, 82),
                )
            } else {
                egui::Stroke::new(
                    1.0,
                    egui::Color32::from_rgba_unmultiplied(255, 255, 255, 18),
                )
            };
            p.circle(center, 37.0, disc_bg, disc_rim);

            if resp.dragged_by(egui::PointerButton::Primary) {
                let d = resp.drag_delta();
                scene.camera.rotate(d.x * 0.010, -d.y * 0.010);
                ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
            }

            let fwd = scene.camera.forward();
            let right = scene.camera.right();
            let up = right.cross(fwd).normalize_or_zero();
            let radius = 26.0;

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
            let hover_pos = resp.hover_pos();
            let hovered_lbl: Option<&str> = hover_pos.and_then(|hp| {
                axes.iter()
                    .filter_map(|(dir, _, lbl, _, _, _)| {
                        let tip =
                            center + egui::vec2(dir.dot(right) * radius, -dir.dot(up) * radius);
                        let d = hp.distance(tip);
                        (d <= 11.0).then_some((d, *lbl))
                    })
                    .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(_, lbl)| lbl)
            });
            if hovered_lbl.is_some() && !resp.dragged() {
                ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
            }

            p.circle_filled(
                center,
                2.8,
                egui::Color32::from_rgba_unmultiplied(235, 238, 245, 210),
            );
            for (dir, col, lbl, positive, snap_yaw, snap_pitch) in axes {
                let sx = dir.dot(right) * radius;
                let sy = -dir.dot(up) * radius;
                let tip = center + egui::vec2(sx, sy);
                let is_hot = hovered_lbl == Some(lbl);
                if positive {
                    let draw_col = if is_hot {
                        brighten_color(col, 0.35)
                    } else {
                        col
                    };
                    let line_w = if is_hot { 2.8 } else { 2.0 };
                    let dot_r = if is_hot { 9.8 } else { 8.0 };
                    p.line_segment([center, tip], egui::Stroke::new(line_w, draw_col));
                    p.circle(
                        tip,
                        dot_r,
                        draw_col,
                        egui::Stroke::new(
                            1.0,
                            egui::Color32::from_rgba_unmultiplied(10, 12, 16, 180),
                        ),
                    );
                    p.text(
                        tip,
                        egui::Align2::CENTER_CENTER,
                        lbl,
                        egui::FontId::proportional(9.5),
                        egui::Color32::WHITE,
                    );
                } else {
                    let dot_r = if is_hot { 6.6 } else { 4.8 };
                    let stroke_col = if is_hot {
                        brighten_color(col, 0.35)
                    } else {
                        col
                    };
                    let fill = egui::Color32::from_rgba_unmultiplied(
                        stroke_col.r(),
                        stroke_col.g(),
                        stroke_col.b(),
                        if is_hot { 150 } else { 48 },
                    );
                    p.circle(
                        tip,
                        dot_r,
                        fill,
                        egui::Stroke::new(if is_hot { 1.6 } else { 1.1 }, stroke_col),
                    );
                }

                if let Some(cp) = click_pos
                    && cp.distance(tip) <= 10.5
                {
                    scene.camera.yaw_rad = snap_yaw;
                    scene.camera.pitch_rad = snap_pitch;
                }
            }
        });
}
