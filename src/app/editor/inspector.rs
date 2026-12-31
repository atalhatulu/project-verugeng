//! Right dock panel: Inspector editing only the selected node's World/Scene data.

use crate::scene::asset::{EmptyBackground, EnvironmentMode, PrimitiveKind, TransformData};
use crate::scene::camera::MovementMode;
use crate::scene::runtime::EntityHandle;
use crate::scene::world::{CloudCoverPreset, DebugViewMode, SceneState, Season, WeatherPreset};

use super::theme::{
    ACCENT, BG_CANVAS, BG_PANEL, RADIUS_PANEL, SPACE_SM, SPACE_XS, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, card_frame,
};
use super::widgets::{
    action_button, draw_node_icon, filter_input, format_hhmm, section_block, segmented_row,
    slider_row_float, slider_row_hhmm,
};
use super::{EditorMetrics, EditorState, HierarchyNode};

pub fn draw_inspector_panel(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    metrics: &EditorMetrics,
) {
    egui::Panel::right("verugeng_inspector")
        .exact_size(290.0)
        .frame(
            egui::Frame::NONE
                .fill(BG_CANVAS)
                .inner_margin(egui::Margin::same(SPACE_XS as i8)),
        )
        .show(ui, |ui| {
            let inner_h = ui.available_height();
            egui::Frame::NONE
                .fill(BG_PANEL)
                .corner_radius(egui::CornerRadius::same(RADIUS_PANEL))
                .inner_margin(egui::Margin::same(SPACE_SM as i8))
                .show(ui, |ui| {
                    ui.set_min_height((inner_h - SPACE_SM * 2.0).max(100.0));
                    ui.label(
                        egui::RichText::new("Inspector")
                            .strong()
                            .size(12.0)
                            .color(TEXT_PRIMARY),
                    );
                    ui.add_space(SPACE_XS);
                    let selected_live = editor
                        .chrome
                        .selected_entity
                        .filter(|&h| scene.runtime.is_alive(h));
                    if selected_live.is_none() {
                        editor.chrome.selected_entity = None;
                    }
                    if let Some(h) = selected_live {
                        draw_entity_inspector(ui, editor, scene, h);
                        return;
                    }
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let (ir, _) =
                            ui.allocate_exact_size(egui::vec2(16.0, 16.0), egui::Sense::hover());
                        draw_node_icon(ui.painter(), ir.center(), editor.chrome.selected, ACCENT);
                        ui.label(
                            egui::RichText::new(editor.chrome.selected.label())
                                .strong()
                                .size(13.0)
                                .color(TEXT_PRIMARY),
                        );
                    });
                    ui.add_space(SPACE_XS);
                    filter_input(
                        ui,
                        &mut editor.chrome.inspector_filter,
                        "Filter Properties...",
                    );
                    ui.add_space(SPACE_XS);
                    let pf = editor.chrome.inspector_filter.to_ascii_lowercase();

                    egui::ScrollArea::vertical()
                        .id_salt("inspector_scroll")
                        .show(ui, |ui| {
                            let show_card = |name: &str, nodes: &[HierarchyNode]| {
                                if pf.is_empty() {
                                    nodes.contains(&editor.chrome.selected)
                                } else {
                                    name.to_ascii_lowercase().contains(&pf)
                                }
                            };

                            if show_card("Transform", &[HierarchyNode::Camera]) {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "sec_transform", "Transform", |ui| {
                                        let p = scene.camera.position;
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Position  {:.1}, {:.1}, {:.1}",
                                                p.x, p.y, p.z
                                            ))
                                            .monospace()
                                            .size(11.0)
                                            .color(TEXT_MUTED),
                                        );
                                        ui.add_space(SPACE_XS);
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
                                        ui.checkbox(&mut scene.dof_enabled, "Depth of Field");
                                        ui.checkbox(&mut scene.show_crosshair, "Crosshair");
                                    });
                                });
                            }

                            if show_card("Sun & Sky", &[HierarchyNode::SunAndSky]) {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "sec_sky", "Lighting & Atmosphere", |ui| {
                                        let mut hours = scene.time_of_day_hours as f32;
                                        if slider_row_hhmm(ui, "Time", &mut hours) {
                                            scene.set_time_of_day(hours as f64);
                                        }
                                        ui.add_space(SPACE_XS);
                                        let time_presets = [
                                            (7.55_f64, "07:33"),
                                            (12.0, "12:00"),
                                            (18.75, "18:45"),
                                            (23.5, "23:30"),
                                        ];
                                        let cur_hhmm = format_hhmm(scene.time_of_day_hours);
                                        let cur_t = time_presets
                                            .iter()
                                            .find(|(_, lbl)| *lbl == cur_hhmm)
                                            .map(|(h, _)| *h)
                                            .unwrap_or(-1.0);
                                        if let Some(h) = segmented_row(ui, &time_presets, cur_t) {
                                            scene.set_time_of_day(h);
                                        }
                                        ui.add_space(SPACE_SM);
                                        slider_row_float(
                                            ui,
                                            "Exposure EV",
                                            &mut scene.tuning.exposure_offset,
                                            -2.0..=2.0,
                                            2,
                                        );
                                        ui.add_space(SPACE_XS);
                                        if let Some(s) = segmented_row(
                                            ui,
                                            &[
                                                (Season::Spring, "Spring"),
                                                (Season::Summer, "Summer"),
                                                (Season::Autumn, "Autumn"),
                                                (Season::Winter, "Winter"),
                                            ],
                                            scene.season,
                                        ) {
                                            scene.set_season(s);
                                        }
                                        ui.add_space(SPACE_XS);
                                        if let Some(w) = segmented_row(
                                            ui,
                                            &[
                                                (WeatherPreset::Clear, "Clear"),
                                                (WeatherPreset::Rain, "Rain"),
                                                (WeatherPreset::Snow, "Snow"),
                                                (WeatherPreset::Storm, "Storm"),
                                            ],
                                            scene.weather,
                                        ) {
                                            scene.set_weather_immediate(w);
                                        }
                                    });
                                });
                            }

                            if show_card("Point Lights", &[HierarchyNode::PointLights]) {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "sec_lights", "Point Lights", |ui| {
                                        ui.checkbox(&mut scene.point_lights_enabled, "Enabled");
                                        ui.horizontal(|ui| {
                                            let count = scene.runtime.iter_point_lights().count();
                                            ui.label(format!("{count} light(s)"));
                                            if action_button(ui, "Add", false, 52.0).clicked() {
                                                let h = scene.spawn_camera_light();
                                                editor.chrome.selected_entity = Some(h);
                                            }
                                        });
                                        ui.separator();
                                        for (idx, (_h, pos, _l)) in
                                            scene.runtime.iter_point_lights().enumerate()
                                        {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Light {}  ({:.1}, {:.1}, {:.1})",
                                                    idx + 1,
                                                    pos.x,
                                                    pos.y,
                                                    pos.z
                                                ))
                                                .monospace()
                                                .size(10.5)
                                                .color(TEXT_SECONDARY),
                                            );
                                        }
                                    });
                                });
                            }

                            if show_card("Volumetric Clouds", &[HierarchyNode::Clouds]) {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "sec_clouds", "Volumetric Clouds", |ui| {
                                        if let Some(p) = segmented_row(
                                            ui,
                                            &[
                                                (CloudCoverPreset::Clear, "Clear"),
                                                (CloudCoverPreset::Partly, "Partly"),
                                                (CloudCoverPreset::Cloudy, "Cloudy"),
                                                (CloudCoverPreset::Overcast, "Overcast"),
                                            ],
                                            scene.cloud_preset,
                                        ) {
                                            scene.cloud_preset = p;
                                        }
                                        ui.add_space(SPACE_XS);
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
                                    });
                                });
                            }

                            if show_card("Volumetric Fog", &[HierarchyNode::VolumetricFog]) {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "sec_fog", "Volumetric Fog", |ui| {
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
                                            "Scatter Blur",
                                            &mut scene.tuning.fog_blur_scale,
                                            0.0..=2.0,
                                            2,
                                        );
                                    });
                                });
                            }

                            if show_card("FFT Water", &[HierarchyNode::FftWater]) {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "sec_water", "FFT Water", |ui| {
                                        slider_row_float(
                                            ui,
                                            "Wave Choppiness",
                                            &mut scene.tuning.water_ripple_scale,
                                            0.2..=2.5,
                                            2,
                                        );
                                        slider_row_float(
                                            ui,
                                            "Reflection",
                                            &mut scene.tuning.water_refl_scale,
                                            0.2..=1.8,
                                            2,
                                        );
                                        ui.checkbox(&mut scene.wind_storm_mode, "Storm Mode");
                                    });
                                });
                            }

                            if show_card("Terrain & Erosion", &[HierarchyNode::Terrain]) {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "sec_terrain", "Terrain & Erosion", |ui| {
                                        ui.checkbox(&mut scene.show_terrain, "Show Terrain");
                                        ui.checkbox(&mut scene.wireframe_mode, "Wireframe");
                                        ui.horizontal_wrapped(|ui| {
                                            for dv in [
                                                DebugViewMode::Off,
                                                DebugViewMode::Albedo,
                                                DebugViewMode::Normal,
                                                DebugViewMode::Roughness,
                                                DebugViewMode::Ao,
                                                DebugViewMode::Wear,
                                            ] {
                                                if action_button(
                                                    ui,
                                                    dv.label(),
                                                    scene.debug_view == dv,
                                                    68.0,
                                                )
                                                .clicked()
                                                {
                                                    scene.debug_view = dv;
                                                }
                                            }
                                        });
                                    });
                                });
                            }

                            if show_card("Foliage", &[HierarchyNode::Forest]) {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "sec_foliage", "Foliage", |ui| {
                                        ui.checkbox(&mut scene.show_foliage, "Show Foliage");
                                        ui.label(
                                    egui::RichText::new(format!(
                                        "Spruce LOD0 {}  |  LOD1 {}  |  Oak {}  |  Birch {}",
                                        metrics.asset_tris[0],
                                        metrics.asset_tris[1],
                                        metrics.asset_tris[5],
                                        metrics.asset_tris[6]
                                    ))
                                    .size(10.5)
                                    .color(TEXT_MUTED),
                                );
                                    });
                                });
                            }

                            if show_card("Environment", &[HierarchyNode::Environment])
                                && let EnvironmentMode::Empty { background } =
                                    scene.environment_mode
                            {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "sec_empty_env", "Empty Environment", |ui| {
                                        if let Some(bg) = segmented_row(
                                            ui,
                                            &[
                                                (EmptyBackground::Dark, "Dark"),
                                                (EmptyBackground::White, "White"),
                                            ],
                                            background,
                                        ) {
                                            scene.environment_mode =
                                                EnvironmentMode::Empty { background: bg };
                                            if let Some(tab) =
                                                editor.chrome.tabs.get_mut(editor.chrome.active_tab)
                                            {
                                                tab.mode = scene.environment_mode;
                                            }
                                        }
                                        ui.add_space(SPACE_XS);
                                        ui.checkbox(&mut scene.wireframe_mode, "Wireframe");
                                    });
                                });
                            }

                            if show_card("Test Cube", &[HierarchyNode::TestCube]) {
                                card_frame().show(ui, |ui| {
                                    section_block(ui, "sec_test_cube", "Test Cube", |ui| {
                                        ui.label(
                                            egui::RichText::new("Position  0.0, 0.5, 0.0")
                                                .monospace()
                                                .size(11.0)
                                                .color(TEXT_MUTED),
                                        );
                                        ui.label(
                                            egui::RichText::new("Size      1.0, 1.0, 1.0")
                                                .monospace()
                                                .size(11.0)
                                                .color(TEXT_MUTED),
                                        );
                                        ui.checkbox(&mut scene.wireframe_mode, "Wireframe");
                                    });
                                });
                            }
                        });
                });
        });
}

fn draw_vec3_row(ui: &mut egui::Ui, label: &str, v: &mut [f32; 3], speed: f32) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(egui::RichText::new(label).size(11.0).color(TEXT_SECONDARY));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            for (axis_idx, _axis_lbl) in [(2usize, "Z"), (1usize, "Y"), (0usize, "X")] {
                let resp = ui.add(
                    egui::DragValue::new(&mut v[axis_idx])
                        .speed(speed)
                        .fixed_decimals(2)
                        .max_decimals(2),
                );
                changed |= resp.changed();
            }
        });
    });
    changed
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
            && let Some(copy) = scene.runtime.duplicate_entity(handle)
        {
            editor.chrome.selected_entity = Some(copy);
            editor.push_log("Duplicated node.");
        }
        if action_button(ui, "Delete", false, 60.0).clicked() {
            scene.runtime.delete_entity(handle);
            editor.chrome.selected_entity = None;
            editor.push_log("Deleted node.");
        }
    });
    if !scene.runtime.is_alive(handle) {
        return;
    }

    ui.add_space(SPACE_XS);
    egui::ScrollArea::vertical()
        .id_salt("entity_inspector_scroll")
        .show(ui, |ui| {
            card_frame().show(ui, |ui| {
                section_block(ui, "ent_transform", "Transform", |ui| {
                    if let Some(mut tr) = scene.runtime.local_transform(handle) {
                        let mut changed = false;
                        changed |= draw_vec3_row(ui, "Position", &mut tr.position, 0.05);
                        changed |= draw_vec3_row(ui, "Rotation", &mut tr.rotation_deg, 0.5);
                        changed |= draw_vec3_row(ui, "Scale", &mut tr.scale, 0.02);
                        if changed {
                            scene.runtime.set_local_transform(handle, tr);
                        }
                    }
                });
            });

            if let Some(mut kind) = scene.runtime.meshes[idx] {
                card_frame().show(ui, |ui| {
                    section_block(ui, "ent_mesh", "Mesh", |ui| {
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
                        ui.checkbox(&mut scene.wireframe_mode, "Wireframe");
                    });
                });
            }

            if let Some(mut light) = scene.runtime.lights[idx] {
                card_frame().show(ui, |ui| {
                    section_block(ui, "ent_light", "Point Light", |ui| {
                        let mut changed = false;
                        changed |= ui.color_edit_button_rgb(&mut light.color).changed();
                        changed |=
                            slider_row_float(ui, "Intensity", &mut light.intensity, 0.0..=80.0, 1);
                        changed |=
                            slider_row_float(ui, "Radius", &mut light.radius, 1.0..=100.0, 1);
                        if changed {
                            scene.runtime.set_point_light(handle, Some(light));
                        }
                    });
                });
            }

            if let Some(feat) = scene.runtime.features[idx] {
                use crate::scene::runtime::SceneFeature;
                match feat {
                    SceneFeature::SunAndSky => {
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_sky", "Sun & Sky", |ui| {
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
                            });
                        });
                    }
                    SceneFeature::Clouds => {
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_clouds", "Volumetric Clouds", |ui| {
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
                            });
                        });
                    }
                    SceneFeature::VolumetricFog => {
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_fog", "Volumetric Fog", |ui| {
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
                            });
                        });
                    }
                    SceneFeature::Water => {
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_water", "FFT Water", |ui| {
                                slider_row_float(
                                    ui,
                                    "Water Level (m)",
                                    &mut scene.terrain.water_level_m,
                                    120.0..=260.0,
                                    1,
                                );
                            });
                        });
                    }
                    SceneFeature::Terrain => {
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_terrain", "Terrain & Erosion", |ui| {
                                ui.checkbox(&mut scene.show_terrain, "Visible");
                                ui.checkbox(&mut scene.wireframe_mode, "Wireframe");
                            });
                        });
                    }
                    SceneFeature::Foliage => {
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_foliage", "Foliage", |ui| {
                                ui.checkbox(&mut scene.show_foliage, "Visible");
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
                                ui.checkbox(&mut scene.dof_enabled, "Depth of Field");
                            });
                        });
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
}
