//! Shared editor widgets: borderless buttons, underlined tabs, contiguous segmented groups,
//! vector transport icons, and properly spaced collapsible section headers.

use super::HierarchyNode;
use super::theme::{
    ACCENT, BG_HOVER, BG_INPUT, BG_PRESSED, BG_WIDGET, HAIRLINE, HEIGHT_BAR_BTN, HEIGHT_CTRL,
    RADIUS_BUTTON, RADIUS_CONTROL, SPACE_SM, SPACE_XS, STATUS_ERR, STATUS_OK, STATUS_WARN,
    TEXT_MUTED, TEXT_ON_ACCENT, TEXT_PRIMARY, TEXT_SECONDARY,
};

/// Softer borderless filter text input (`#222222`).
pub fn filter_input(ui: &mut egui::Ui, value: &mut String, hint: &str) {
    let mut visuals = ui.visuals().clone();
    visuals.extreme_bg_color = BG_INPUT;
    ui.scope(|ui| {
        *ui.visuals_mut() = visuals;
        ui.add(
            egui::TextEdit::singleline(value)
                .hint_text(hint)
                .frame(
                    egui::Frame::NONE
                        .fill(BG_INPUT)
                        .corner_radius(RADIUS_BUTTON)
                        .inner_margin(egui::Margin::symmetric(SPACE_SM as i8, SPACE_XS as i8)),
                )
                .desired_width(f32::INFINITY),
        );
    });
}

/// Distinct vector status icon (OK circle, WARN triangle, ERR square).
pub fn draw_status_indicator(ui: &mut egui::Ui, frame_ms: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
    let c = rect.center();
    let p = ui.painter();
    if frame_ms <= 16.6 {
        p.circle_filled(c, 3.5, STATUS_OK);
    } else if frame_ms <= 33.3 {
        p.add(egui::Shape::convex_polygon(
            vec![
                egui::pos2(c.x, c.y - 4.0),
                egui::pos2(c.x + 4.2, c.y + 3.5),
                egui::pos2(c.x - 4.2, c.y + 3.5),
            ],
            STATUS_WARN,
            egui::Stroke::NONE,
        ));
    } else {
        p.rect_filled(
            egui::Rect::from_center_size(c, egui::vec2(7.0, 7.0)),
            1.0,
            STATUS_ERR,
        );
    }
}

/// Small vector icon drawn with `egui::Painter` for scene hierarchy nodes.
pub fn draw_node_icon(
    p: &egui::Painter,
    center: egui::Pos2,
    node: HierarchyNode,
    color: egui::Color32,
) {
    let stroke = egui::Stroke::new(1.2, color);
    match node {
        HierarchyNode::SunAndSky => {
            p.circle_filled(center, 2.8, color);
            for i in 0..8 {
                let a = i as f32 * std::f32::consts::FRAC_PI_4;
                let dir = egui::vec2(a.cos(), a.sin());
                p.line_segment([center + dir * 4.2, center + dir * 5.6], stroke);
            }
        }
        HierarchyNode::Clouds => {
            p.circle_filled(center + egui::vec2(-2.2, 0.8), 2.3, color);
            p.circle_filled(center + egui::vec2(0.5, -0.8), 2.8, color);
            p.circle_filled(center + egui::vec2(2.9, 0.9), 2.0, color);
        }
        HierarchyNode::VolumetricFog => {
            for oy in [-2.8_f32, 0.0, 2.8] {
                p.line_segment(
                    [center + egui::vec2(-4.5, oy), center + egui::vec2(4.5, oy)],
                    stroke,
                );
            }
        }
        HierarchyNode::FftWater => {
            let pts = [
                center + egui::vec2(-4.8, 0.8),
                center + egui::vec2(-2.2, -1.6),
                center + egui::vec2(0.4, 1.2),
                center + egui::vec2(2.8, -1.4),
                center + egui::vec2(4.8, 0.8),
            ];
            for w in pts.windows(2) {
                p.line_segment([w[0], w[1]], stroke);
            }
        }
        HierarchyNode::Terrain => {
            p.add(egui::Shape::convex_polygon(
                vec![
                    center + egui::vec2(-5.0, 3.8),
                    center + egui::vec2(-1.0, -3.5),
                    center + egui::vec2(2.5, 1.2),
                    center + egui::vec2(5.0, 3.8),
                ],
                color,
                egui::Stroke::NONE,
            ));
        }
        HierarchyNode::Forest => {
            p.add(egui::Shape::convex_polygon(
                vec![
                    center + egui::vec2(0.0, -4.5),
                    center + egui::vec2(4.0, 1.8),
                    center + egui::vec2(-4.0, 1.8),
                ],
                color,
                egui::Stroke::NONE,
            ));
            p.rect_filled(
                egui::Rect::from_center_size(center + egui::vec2(0.0, 3.4), egui::vec2(1.8, 2.6)),
                0.0,
                color,
            );
        }
        HierarchyNode::PointLights => {
            // Lightbulb icon (distinct from the visibility eye icon).
            let bulb_c = center + egui::vec2(0.0, -1.2);
            p.circle_stroke(bulb_c, 2.9, stroke);
            p.line_segment(
                [center + egui::vec2(-1.6, 2.4), center + egui::vec2(1.6, 2.4)],
                stroke,
            );
            p.line_segment(
                [center + egui::vec2(-1.1, 4.0), center + egui::vec2(1.1, 4.0)],
                stroke,
            );
            for (dx, dy) in [(0.0_f32, -5.4), (-4.5, -2.5), (4.5, -2.5)] {
                let d = egui::vec2(dx, dy).normalized();
                p.line_segment([bulb_c + d * 3.8, bulb_c + d * 5.0], egui::Stroke::new(1.0, color));
            }
        }
        HierarchyNode::Camera => {
            p.rect_stroke(
                egui::Rect::from_center_size(center + egui::vec2(-1.0, 0.0), egui::vec2(6.5, 4.8)),
                1.0,
                stroke,
                egui::StrokeKind::Inside,
            );
            p.add(egui::Shape::convex_polygon(
                vec![
                    center + egui::vec2(2.5, -1.0),
                    center + egui::vec2(5.2, -2.5),
                    center + egui::vec2(5.2, 2.5),
                    center + egui::vec2(2.5, 1.0),
                ],
                color,
                egui::Stroke::NONE,
            ));
        }
        HierarchyNode::Environment => {
            p.circle_stroke(center, 4.2, stroke);
            p.line_segment(
                [
                    center + egui::vec2(-4.0, 0.0),
                    center + egui::vec2(4.0, 0.0),
                ],
                stroke,
            );
            p.line_segment(
                [
                    center + egui::vec2(0.0, -4.0),
                    center + egui::vec2(0.0, 4.0),
                ],
                stroke,
            );
        }
        HierarchyNode::TestCube => {
            p.rect_stroke(
                egui::Rect::from_center_size(center, egui::vec2(7.0, 7.0)),
                1.0,
                stroke,
                egui::StrokeKind::Inside,
            );
            p.circle_filled(center, 1.5, color);
        }
    }
}

/// Small vector icon for FileSystem folders and files, differentiated by extension.
pub fn draw_fs_file_icon(
    p: &egui::Painter,
    center: egui::Pos2,
    name: &str,
    is_dir: bool,
    base_color: egui::Color32,
) {
    if is_dir {
        draw_fs_icon(p, center, true, base_color);
        return;
    }
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".scene.ron") || lower.ends_with(".ron") {
        let col = egui::Color32::from_rgb(0xE8, 0xB8, 0x4B);
        p.add(egui::Shape::closed_line(
            vec![
                center + egui::vec2(0.0, -4.4),
                center + egui::vec2(4.2, -1.6),
                center + egui::vec2(4.2, 2.4),
                center + egui::vec2(0.0, 4.4),
                center + egui::vec2(-4.2, 2.4),
                center + egui::vec2(-4.2, -1.6),
            ],
            egui::Stroke::new(1.15, col),
        ));
        p.circle_filled(center, 1.1, col);
    } else if lower.ends_with(".glsl")
        || lower.ends_with(".comp")
        || lower.ends_with(".vert")
        || lower.ends_with(".frag")
        || lower.ends_with(".variants")
    {
        let col = egui::Color32::from_rgb(0x6C, 0xB4, 0xEE);
        let s = egui::Stroke::new(1.15, col);
        p.line_segment([center + egui::vec2(-1.4, -3.0), center + egui::vec2(-4.2, 0.0)], s);
        p.line_segment([center + egui::vec2(-4.2, 0.0), center + egui::vec2(-1.4, 3.0)], s);
        p.line_segment([center + egui::vec2(1.4, -3.0), center + egui::vec2(4.2, 0.0)], s);
        p.line_segment([center + egui::vec2(4.2, 0.0), center + egui::vec2(1.4, 3.0)], s);
    } else if lower.ends_with(".png")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".tga")
    {
        let col = egui::Color32::from_rgb(0x7C, 0xC4, 0x7F);
        p.rect_stroke(
            egui::Rect::from_center_size(center, egui::vec2(8.4, 7.2)),
            0.8,
            egui::Stroke::new(1.1, col),
            egui::StrokeKind::Inside,
        );
        p.add(egui::Shape::convex_polygon(
            vec![
                center + egui::vec2(-3.0, 2.5),
                center + egui::vec2(-0.6, -0.5),
                center + egui::vec2(2.8, 2.5),
            ],
            col,
            egui::Stroke::NONE,
        ));
    } else if lower.ends_with(".gltf") || lower.ends_with(".glb") {
        let col = egui::Color32::from_rgb(0xB4, 0x8E, 0xAD);
        p.add(egui::Shape::closed_line(
            vec![
                center + egui::vec2(0.0, -4.2),
                center + egui::vec2(4.2, 3.2),
                center + egui::vec2(-4.2, 3.2),
            ],
            egui::Stroke::new(1.15, col),
        ));
    } else if lower.ends_with(".ttf") || lower.ends_with(".otf") {
        let s = egui::Stroke::new(1.15, base_color);
        p.line_segment([center + egui::vec2(-3.2, 3.8), center + egui::vec2(0.0, -3.8)], s);
        p.line_segment([center + egui::vec2(0.0, -3.8), center + egui::vec2(3.2, 3.8)], s);
        p.line_segment([center + egui::vec2(-1.8, 1.0), center + egui::vec2(1.8, 1.0)], s);
    } else {
        draw_fs_icon(p, center, false, base_color);
    }
}

/// Small vector icon for FileSystem folders and files.
pub fn draw_fs_icon(p: &egui::Painter, center: egui::Pos2, is_dir: bool, color: egui::Color32) {
    if is_dir {
        p.rect_filled(
            egui::Rect::from_min_size(center + egui::vec2(-4.8, -3.5), egui::vec2(4.2, 2.0)),
            0.5,
            color,
        );
        p.rect_filled(
            egui::Rect::from_min_size(center + egui::vec2(-4.8, -2.0), egui::vec2(9.6, 5.8)),
            1.0,
            color,
        );
    } else {
        p.rect_stroke(
            egui::Rect::from_center_size(center, egui::vec2(6.8, 8.2)),
            0.8,
            egui::Stroke::new(1.1, color),
            egui::StrokeKind::Inside,
        );
    }
}

pub fn format_hhmm(hours: f64) -> String {
    let wrapped = if hours.is_finite() {
        hours.clamp(0.0, 23.9999)
    } else {
        0.0
    };
    let total_mins = (wrapped * 60.0).round() as i32;
    let clamped = total_mins.clamp(0, 1439);
    format!("{:02}:{:02}", clamped / 60, clamped % 60)
}

#[allow(dead_code)]
pub fn parse_hhmm(input: &str) -> Option<f64> {
    let trimmed = input.trim();
    if let Some((hh_s, mm_s)) = trimmed.split_once(':') {
        if hh_s.len() > 2 || mm_s.len() != 2 {
            return None;
        }
        let hh: u32 = hh_s.parse().ok()?;
        let mm: u32 = mm_s.parse().ok()?;
        if hh >= 24 || mm >= 60 {
            return None;
        }
        return Some(hh as f64 + mm as f64 / 60.0);
    }
    let val: f64 = trimmed.parse().ok()?;
    if !val.is_finite() || !(0.0..24.0).contains(&val) {
        return None;
    }
    Some(val)
}

/// Borderless standard button (`#262626`, hover lighter, pressed darker, active `#5FD16A`).
pub fn action_button(ui: &mut egui::Ui, label: &str, active: bool, width: f32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, HEIGHT_CTRL), egui::Sense::click());
    let bg = if active {
        ACCENT
    } else if resp.is_pointer_button_down_on() {
        BG_PRESSED
    } else if resp.hovered() {
        BG_HOVER
    } else {
        BG_WIDGET
    };
    let fg = if active { TEXT_ON_ACCENT } else { TEXT_PRIMARY };
    let p = ui.painter();
    p.rect_filled(rect, egui::CornerRadius::same(RADIUS_BUTTON), bg);
    p.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(11.0),
        fg,
    );
    resp
}

/// Boxless underlined tab button.
pub fn tab_button(ui: &mut egui::Ui, active: bool, label: &str, height: f32) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(
        label.to_owned(),
        egui::FontId::proportional(12.0),
        if active { TEXT_PRIMARY } else { TEXT_MUTED },
    );
    let width = galley.size().x + SPACE_SM * 2.0;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::click());
    let color = if active {
        TEXT_PRIMARY
    } else if resp.hovered() {
        TEXT_SECONDARY
    } else {
        TEXT_MUTED
    };
    let p = ui.painter();
    p.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(12.0),
        color,
    );
    if active {
        p.line_segment(
            [
                egui::pos2(rect.left() + SPACE_XS, rect.bottom() - 1.0),
                egui::pos2(rect.right() - SPACE_XS, rect.bottom() - 1.0),
            ],
            egui::Stroke::new(2.0, ACCENT),
        );
    }
    resp
}

/// Contiguous segmented control row (zero inner gaps, rounded outer ends).
pub fn segmented_row<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    items: &[(T, &str)],
    current: T,
) -> Option<T> {
    let count = items.len();
    if count == 0 {
        return None;
    }
    let total_w = ui.available_width();
    let item_w = (total_w / count as f32).floor().max(36.0);
    let mut clicked = None;

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        for (i, &(val, label)) in items.iter().enumerate() {
            let active = val == current;
            let (rect, resp) =
                ui.allocate_exact_size(egui::vec2(item_w, HEIGHT_CTRL), egui::Sense::click());
            let bg = if active {
                ACCENT
            } else if resp.is_pointer_button_down_on() {
                BG_PRESSED
            } else if resp.hovered() {
                BG_HOVER
            } else {
                BG_WIDGET
            };
            let fg = if active {
                TEXT_ON_ACCENT
            } else if resp.hovered() {
                TEXT_PRIMARY
            } else {
                TEXT_SECONDARY
            };
            let r_l = if i == 0 { RADIUS_BUTTON } else { 0 };
            let r_r = if i + 1 == count { RADIUS_BUTTON } else { 0 };
            let cr = egui::CornerRadius {
                nw: r_l,
                sw: r_l,
                ne: r_r,
                se: r_r,
            };
            let p = ui.painter();
            p.rect_filled(rect, cr, bg);
            if i > 0 && !active {
                p.line_segment(
                    [
                        egui::pos2(rect.left(), rect.top() + SPACE_XS),
                        egui::pos2(rect.left(), rect.bottom() - SPACE_XS),
                    ],
                    egui::Stroke::new(1.0, HAIRLINE),
                );
            }
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(10.5),
                fg,
            );
            if resp.clicked() {
                clicked = Some(val);
            }
        }
    });
    clicked
}

#[derive(Clone, Copy)]
pub enum TransportIcon {
    Play,
    Pause,
    Stop,
}

/// Single contiguous Play / Pause / Stop pill with vector icons drawn by `egui::Painter`.
pub fn transport_group(
    ui: &mut egui::Ui,
    active_play: bool,
    active_pause: bool,
) -> Option<TransportIcon> {
    // Ordered Play, Pause, Stop left-to-right even inside a right_to_left bar.
    // Stop stays neutral when idle; only active Play or Pause uses the green accent.
    let items = [
        (TransportIcon::Play, active_play, "Play"),
        (TransportIcon::Pause, active_pause, "Pause"),
        (TransportIcon::Stop, false, "Stop"),
    ];
    let btn_w = 30.0;
    let (group_rect, _) = ui.allocate_exact_size(
        egui::vec2(btn_w * 3.0, HEIGHT_BAR_BTN),
        egui::Sense::hover(),
    );
    let mut clicked = None;

    for (i, (icon, active, tip)) in items.iter().enumerate() {
        let rect = egui::Rect::from_min_size(
            egui::pos2(group_rect.left() + i as f32 * btn_w, group_rect.top()),
            egui::vec2(btn_w, HEIGHT_BAR_BTN),
        );
        let resp = ui.interact(rect, ui.id().with(("transport", i)), egui::Sense::click());
        let bg = if *active {
            ACCENT
        } else if resp.is_pointer_button_down_on() {
            BG_PRESSED
        } else if resp.hovered() {
            BG_HOVER
        } else {
            BG_WIDGET
        };
        let fg = if *active {
            TEXT_ON_ACCENT
        } else if resp.hovered() {
            TEXT_PRIMARY
        } else {
            TEXT_SECONDARY
        };
        let r_l = if i == 0 { RADIUS_CONTROL } else { 0 };
        let r_r = if i == 2 { RADIUS_CONTROL } else { 0 };
        let cr = egui::CornerRadius {
            nw: r_l,
            sw: r_l,
            ne: r_r,
            se: r_r,
        };
        let p = ui.painter();
        p.rect_filled(rect, cr, bg);
        if i > 0 && !*active {
            p.line_segment(
                [
                    egui::pos2(rect.left(), rect.top() + 5.0),
                    egui::pos2(rect.left(), rect.bottom() - 5.0),
                ],
                egui::Stroke::new(1.0, HAIRLINE),
            );
        }
        let c = rect.center();
        match icon {
            TransportIcon::Play => {
                p.add(egui::Shape::convex_polygon(
                    vec![
                        egui::pos2(c.x - 4.0, c.y - 5.0),
                        egui::pos2(c.x + 5.0, c.y),
                        egui::pos2(c.x - 4.0, c.y + 5.0),
                    ],
                    fg,
                    egui::Stroke::NONE,
                ));
            }
            TransportIcon::Pause => {
                p.rect_filled(
                    egui::Rect::from_center_size(egui::pos2(c.x - 3.0, c.y), egui::vec2(2.6, 9.5)),
                    0.5,
                    fg,
                );
                p.rect_filled(
                    egui::Rect::from_center_size(egui::pos2(c.x + 3.0, c.y), egui::vec2(2.6, 9.5)),
                    0.5,
                    fg,
                );
            }
            TransportIcon::Stop => {
                p.rect_filled(
                    egui::Rect::from_center_size(c, egui::vec2(9.0, 9.0)),
                    1.0,
                    fg,
                );
            }
        }
        if resp.on_hover_text(*tip).clicked() {
            clicked = Some(*icon);
        }
    }
    clicked
}

/// Collapsible section header with vector chevron and explicit 8px gap before title text.
pub fn section_block(ui: &mut egui::Ui, id: &str, title: &str, body: impl FnOnce(&mut egui::Ui)) {
    let state_id = ui.make_persistent_id(id);
    let mut open = ui
        .ctx()
        .data(|d| d.get_temp::<bool>(state_id))
        .unwrap_or(true);

    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, HEIGHT_CTRL), egui::Sense::click());
    if resp.hovered() {
        ui.painter()
            .rect_filled(rect, egui::CornerRadius::same(RADIUS_BUTTON), BG_HOVER);
    }
    let p = ui.painter();
    let cx = rect.left() + 8.0;
    let cy = rect.center().y;
    let chevron = if open {
        vec![
            egui::pos2(cx - 4.0, cy - 2.0),
            egui::pos2(cx + 4.0, cy - 2.0),
            egui::pos2(cx, cy + 3.0),
        ]
    } else {
        vec![
            egui::pos2(cx - 2.0, cy - 4.0),
            egui::pos2(cx + 3.0, cy),
            egui::pos2(cx - 2.0, cy + 4.0),
        ]
    };
    p.add(egui::Shape::convex_polygon(
        chevron,
        TEXT_SECONDARY,
        egui::Stroke::NONE,
    ));
    p.text(
        egui::pos2(cx + 12.0, cy),
        egui::Align2::LEFT_CENTER,
        title,
        egui::FontId::proportional(12.0),
        TEXT_PRIMARY,
    );

    if resp.clicked() {
        open = !open;
        ui.ctx().data_mut(|d| d.insert_temp(state_id, open));
    }
    if open {
        ui.add_space(SPACE_XS);
        body(ui);
    }
}

/// Vector push-pin toggle icon used in panel headers to pin / auto-hide panels.
pub fn pin_button(ui: &mut egui::Ui, pinned: bool, tip: &str) -> bool {
    let (r, resp) = ui.allocate_exact_size(egui::vec2(20.0, 20.0), egui::Sense::click());
    let (bg, border, icon_col) = if pinned {
        (
            egui::Color32::from_rgba_unmultiplied(ACCENT.r(), ACCENT.g(), ACCENT.b(), 42),
            egui::Stroke::new(1.0, ACCENT),
            ACCENT,
        )
    } else if resp.hovered() {
        (BG_HOVER, egui::Stroke::new(1.0, HAIRLINE), TEXT_SECONDARY)
    } else {
        (BG_WIDGET, egui::Stroke::new(1.0, HAIRLINE), TEXT_MUTED)
    };
    let p = ui.painter();
    p.rect(
        r,
        egui::CornerRadius::same(RADIUS_BUTTON),
        bg,
        border,
        egui::StrokeKind::Inside,
    );
    let c = r.center();
    let st = egui::Stroke::new(1.2, icon_col);
    // Same upright push-pin silhouette in both active/passive states.
    p.line_segment(
        [
            egui::pos2(c.x - 3.5, c.y - 4.0),
            egui::pos2(c.x + 3.5, c.y - 4.0),
        ],
        st,
    );
    p.line_segment(
        [
            egui::pos2(c.x - 2.2, c.y - 4.0),
            egui::pos2(c.x - 2.2, c.y + 0.5),
        ],
        st,
    );
    p.line_segment(
        [
            egui::pos2(c.x + 2.2, c.y - 4.0),
            egui::pos2(c.x + 2.2, c.y + 0.5),
        ],
        st,
    );
    p.line_segment(
        [
            egui::pos2(c.x - 4.0, c.y + 0.5),
            egui::pos2(c.x + 4.0, c.y + 0.5),
        ],
        st,
    );
    p.line_segment([egui::pos2(c.x, c.y + 0.5), egui::pos2(c.x, c.y + 5.0)], st);
    resp.on_hover_text(tip).clicked()
}

pub fn slider_row_hhmm(ui: &mut egui::Ui, label: &str, hours: &mut f32) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.add_sized(
            [92.0, 18.0],
            egui::Label::new(egui::RichText::new(label).size(11.0).color(TEXT_PRIMARY)).truncate(),
        );
        let slider_w = (ui.available_width() - 48.0).max(56.0);
        ui.spacing_mut().slider_width = slider_w;
        changed = ui
            .add(
                egui::Slider::new(hours, 0.0..=23.9833)
                    .show_value(false)
                    .clamping(egui::SliderClamping::Always),
            )
            .changed();
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(format_hhmm(*hours as f64))
                    .monospace()
                    .size(10.5)
                    .color(TEXT_SECONDARY),
            );
        });
    });
    changed
}

pub fn slider_row_float(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    decimals: usize,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.add_sized(
            [92.0, 18.0],
            egui::Label::new(egui::RichText::new(label).size(11.0).color(TEXT_PRIMARY)).truncate(),
        );
        let slider_w = (ui.available_width() - 48.0).max(56.0);
        ui.spacing_mut().slider_width = slider_w;
        changed = ui
            .add(
                egui::Slider::new(value, range)
                    .show_value(false)
                    .clamping(egui::SliderClamping::Always),
            )
            .changed();
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(format!("{value:.decimals$}"))
                    .monospace()
                    .size(10.5)
                    .color(TEXT_SECONDARY),
            );
        });
    });
    changed
}
