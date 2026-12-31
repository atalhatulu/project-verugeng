//! Single source of truth for editor colors, radii, and spacing (4/8/12 scale).

pub const INTER_FONT_PATH: &str = "assets/fonts/Inter-Regular.ttf";

// Spacing scale (4 / 8 / 12)
pub const SPACE_XS: f32 = 4.0;
pub const SPACE_SM: f32 = 8.0;
pub const SPACE_MD: f32 = 12.0;

// Radii
pub const RADIUS_PANEL: u8 = 6;
pub const RADIUS_CONTROL: u8 = 6;
pub const RADIUS_BUTTON: u8 = 4;

// Control heights
pub const HEIGHT_CTRL: f32 = 24.0;
pub const HEIGHT_BAR_BTN: f32 = 26.0;

// Palette (requested dark theme + restrained green accent)
pub const BG_CANVAS: egui::Color32 = egui::Color32::from_rgb(0x0F, 0x0F, 0x0F);
pub const BG_PANEL: egui::Color32 = egui::Color32::from_rgb(0x1A, 0x1A, 0x1A);
pub const BG_CARD: egui::Color32 = egui::Color32::from_rgb(0x21, 0x21, 0x21);
pub const BG_INPUT: egui::Color32 = egui::Color32::from_rgb(0x22, 0x22, 0x22);
pub const BG_WIDGET: egui::Color32 = egui::Color32::from_rgb(0x26, 0x26, 0x26);
pub const BG_HOVER: egui::Color32 = egui::Color32::from_rgb(0x32, 0x32, 0x32);
pub const BG_PRESSED: egui::Color32 = egui::Color32::from_rgb(0x1D, 0x1D, 0x1D);
pub const HAIRLINE: egui::Color32 = egui::Color32::from_rgb(0x2C, 0x2C, 0x2C);

pub const TEXT_PRIMARY: egui::Color32 = egui::Color32::from_rgb(0xE6, 0xE6, 0xE6);
pub const TEXT_SECONDARY: egui::Color32 = egui::Color32::from_rgb(0xB4, 0xB4, 0xB4);
pub const TEXT_MUTED: egui::Color32 = egui::Color32::from_rgb(0x9A, 0x9A, 0x9A);
pub const TEXT_ON_ACCENT: egui::Color32 = egui::Color32::from_rgb(0x0F, 0x0F, 0x0F);

pub const ACCENT: egui::Color32 = egui::Color32::from_rgb(0xF2, 0xA9, 0x3B);

// Status indicator colors (distinct from amber ACCENT)
pub const STATUS_OK: egui::Color32 = egui::Color32::from_rgb(0x5F, 0xD1, 0x6A);
pub const STATUS_WARN: egui::Color32 = egui::Color32::from_rgb(0xFF, 0x6E, 0x40);
pub const STATUS_ERR: egui::Color32 = egui::Color32::from_rgb(0xE5, 0x48, 0x48);

// Axis gizmo colors
pub const AXIS_X: egui::Color32 = egui::Color32::from_rgb(0xF2, 0x4E, 0x62);
pub const AXIS_Y: egui::Color32 = egui::Color32::from_rgb(0x8C, 0xD8, 0x3B);
pub const AXIS_Z: egui::Color32 = egui::Color32::from_rgb(0x3B, 0x9B, 0xF2);

pub fn bg_overlay() -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(0x1A, 0x1A, 0x1A, 226)
}

pub fn bg_gizmo_disc() -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(0x14, 0x14, 0x14, 175)
}

#[allow(dead_code)]
pub fn frame_status_color(frame_ms: f32) -> egui::Color32 {
    if frame_ms <= 16.6 {
        STATUS_OK
    } else if frame_ms <= 33.3 {
        STATUS_WARN
    } else {
        STATUS_ERR
    }
}

pub fn panel_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(BG_PANEL)
        .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
        .inner_margin(egui::Margin::same(SPACE_SM as i8))
        .outer_margin(egui::Margin::same(SPACE_XS as i8))
}

pub fn card_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(BG_CARD)
        .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
        .inner_margin(egui::Margin::same(SPACE_SM as i8))
}

pub fn apply_editor_theme(ctx: &egui::Context) {
    if let Ok(bytes) = std::fs::read(INTER_FONT_PATH)
        && bytes.len() > 50_000
    {
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "Inter".to_owned(),
            std::sync::Arc::new(egui::FontData::from_owned(bytes)),
        );
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .insert(0, "Inter".to_owned());
        ctx.set_fonts(fonts);
    }

    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    style
        .text_styles
        .insert(egui::TextStyle::Body, egui::FontId::proportional(12.5));
    style
        .text_styles
        .insert(egui::TextStyle::Button, egui::FontId::proportional(12.0));
    style
        .text_styles
        .insert(egui::TextStyle::Small, egui::FontId::proportional(10.5));
    style
        .text_styles
        .insert(egui::TextStyle::Heading, egui::FontId::proportional(13.5));
    style
        .text_styles
        .insert(egui::TextStyle::Monospace, egui::FontId::monospace(11.5));
    style.spacing.item_spacing = egui::vec2(SPACE_SM, SPACE_XS);
    style.spacing.button_padding = egui::vec2(SPACE_SM, SPACE_XS);
    style.spacing.interact_size = egui::vec2(40.0, HEIGHT_CTRL);
    style.spacing.slider_width = 126.0;
    style.spacing.slider_rail_height = 4.0;
    style.spacing.indent = SPACE_MD;

    let mut visuals = egui::Visuals::dark();
    visuals.slider_trailing_fill = true;
    visuals.handle_shape = egui::style::HandleShape::Rect { aspect_ratio: 0.45 };
    visuals.window_fill = BG_PANEL;
    visuals.panel_fill = BG_CANVAS;
    visuals.extreme_bg_color = BG_CANVAS;
    visuals.faint_bg_color = BG_CARD;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.selection.bg_fill = ACCENT;
    visuals.selection.stroke = egui::Stroke::new(1.0, TEXT_ON_ACCENT);

    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, HAIRLINE);
    visuals.widgets.noninteractive.corner_radius = egui::CornerRadius::same(RADIUS_PANEL);

    visuals.widgets.inactive.bg_fill = BG_WIDGET;
    visuals.widgets.inactive.bg_stroke = egui::Stroke::NONE;
    visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(RADIUS_BUTTON);

    visuals.widgets.hovered.bg_fill = BG_HOVER;
    visuals.widgets.hovered.bg_stroke = egui::Stroke::NONE;
    visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(RADIUS_BUTTON);

    visuals.widgets.active.bg_fill = BG_PRESSED;
    visuals.widgets.active.bg_stroke = egui::Stroke::NONE;
    visuals.widgets.active.corner_radius = egui::CornerRadius::same(RADIUS_BUTTON);

    style.visuals = visuals;
    ctx.set_style_of(egui::Theme::Dark, style);
}
