//! Right dock panel: Inspector editing only the selected `RuntimeScene` node.

use crate::scene::asset::{PrimitiveKind, TransformData};
use crate::scene::camera::MovementMode;
use crate::scene::runtime::{EntityHandle, PointLightState, SceneFeature};
use crate::scene::world::SceneState;

use super::theme::{
    AXIS_X, AXIS_Y, AXIS_Z, BG_CANVAS, BG_PANEL, RADIUS_PANEL, SPACE_SM, SPACE_XS, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY, card_frame,
};
use super::widgets::{
    action_button, section_block, segmented_row, slider_row_float, slider_row_hhmm,
};
use super::{EditorMetrics, EditorState};

pub fn draw_inspector_panel(
    ui: &mut egui::Ui,
    editor: &mut EditorState,
    scene: &mut SceneState,
    _metrics: &EditorMetrics,
) {
    egui::Panel::right("verugeng_inspector")
        .resizable(true)
        .default_size(304.0)
        .size_range(260.0..=420.0)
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
                    if let Some(h) = selected_live {
                        draw_entity_inspector(ui, editor, scene, h);
                    } else {
                        editor.chrome.selected_entity = None;
                        ui.label(
                            egui::RichText::new("No node selected — Scene Environment")
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(SPACE_XS);
                        draw_scene_environment(ui, editor, scene);
                    }
                });
        });
}

fn draw_vec3_row(ui: &mut egui::Ui, label: &str, v: &mut [f32; 3], speed: f32) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(egui::RichText::new(label).size(11.0).color(TEXT_SECONDARY));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            for (axis_idx, letter, color) in [
                (2usize, "Z", AXIS_Z),
                (1usize, "Y", AXIS_Y),
                (0usize, "X", AXIS_X),
            ] {
                let resp = ui.add(
                    egui::DragValue::new(&mut v[axis_idx])
                        .speed(speed)
                        .fixed_decimals(2)
                        .max_decimals(2),
                );
                changed |= resp.changed();
                ui.label(
                    egui::RichText::new(letter)
                        .size(9.5)
                        .strong()
                        .color(color),
                );
            }
        });
    });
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

    match scene.runtime.features.get(handle.index as usize).copied().flatten() {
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
        *c = if c.is_finite() { c.clamp(0.0, 1.0) } else { 1.0 };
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
                ui.label(
                    egui::RichText::new("Season")
                        .size(11.0)
                        .color(TEXT_PRIMARY),
                );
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
        });
    });
}

fn draw_cloud_card(ui: &mut egui::Ui, scene: &mut SceneState, id: &str) {
    card_frame().show(ui, |ui| {
        section_block(ui, id, "Volumetric Clouds", |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Preset")
                        .size(11.0)
                        .color(TEXT_PRIMARY),
                );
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
        });
    });
}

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
        if action_button(ui, "Focus", false, 54.0).clicked() {
            super::focus_camera_on_entity(scene, handle);
        }
    });
    if !scene.runtime.is_alive(handle) {
        return;
    }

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
                    egui::RichText::new("Global procedural system — edit parameters below.")
                        .size(10.5)
                        .color(TEXT_MUTED),
                );
                ui.add_space(SPACE_XS);
            } else {
            card_frame().show(ui, |ui| {
                section_block(ui, "ent_transform", "Transform", |ui| {
                    if let Some(mut tr) = scene.runtime.local_transform(handle) {
                        let mut changed = false;
                        changed |= draw_vec3_row(ui, "Position", &mut tr.position, 0.05);
                        changed |= draw_vec3_row(ui, "Rotation", &mut tr.rotation_deg, 0.5);
                        changed |= draw_vec3_row(ui, "Scale", &mut tr.scale, 0.02);
                        if changed {
                            apply_inspector_transform(scene, handle, tr);
                        }
                        let mut reset = false;
                        let mut drop_to_ground = false;
                        let can_drop = scene
                            .runtime
                            .has_feature(SceneFeature::Terrain)
                            && !scene.terrain_heights.is_empty();
                        ui.add_space(SPACE_XS);
                        ui.horizontal(|ui| {
                            if action_button(ui, "Reset", false, 58.0).clicked() {
                                reset = true;
                            }
                            if can_drop
                                && action_button(ui, "Drop to Ground", false, 104.0).clicked()
                            {
                                drop_to_ground = true;
                            }
                        });
                        if reset {
                            apply_inspector_transform(scene, handle, TransformData::default());
                            editor.push_log("Reset transform.");
                        }
                        if drop_to_ground
                            && let Some(pos) = scene.runtime.world_position(handle)
                        {
                            let ground = scene.terrain_heights.sample_height_m(pos.x, pos.z);
                            scene.runtime.translate_world_delta(
                                handle,
                                glam::Vec3::new(0.0, ground - pos.y, 0.0),
                            );
                            if let Some(updated) = scene.runtime.local_transform(handle) {
                                apply_inspector_transform(scene, handle, updated);
                            }
                        }
                        if let Some(world_pos) = scene.runtime.world_position(handle) {
                            ui.label(
                                egui::RichText::new(format!(
                                    "World  {:.2}, {:.2}, {:.2}",
                                    world_pos.x, world_pos.y, world_pos.z
                                ))
                                .monospace()
                                .size(10.0)
                                .color(TEXT_MUTED),
                            );
                        }
                    }
                });
            });
            }

            let has_mesh = scene.runtime.meshes[idx].is_some();
            let has_col = scene.runtime.colliders.get(idx).and_then(|c| *c).is_some();
            let has_rb = scene.runtime.rigid_bodies.get(idx).and_then(|r| *r).is_some();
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
                        scene
                            .runtime
                            .set_collider(handle, Some(crate::scene::asset::Collider3DData::default()));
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
                            ui.label(egui::RichText::new("Albedo").size(11.0).color(TEXT_SECONDARY));
                            mat_changed |= ui.color_edit_button_rgb(&mut mat.albedo).changed();
                        });
                        mat_changed |=
                            slider_row_float(ui, "Roughness", &mut mat.roughness, 0.05..=1.0, 2);
                        mat_changed |=
                            slider_row_float(ui, "Metallic", &mut mat.metallic, 0.0..=1.0, 2);
                        if mat_changed {
                            scene.runtime.set_mesh_material(handle, mat);
                        }
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut scene.wireframe_mode, "Wireframe");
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
                            col_changed |= ui.checkbox(&mut col.enabled, "Enabled").changed();
                            col_changed |= ui.checkbox(&mut col.is_trigger, "Trigger").changed();
                            if ui.small_button("Remove").clicked() {
                                remove_col = true;
                            }
                        });
                        let cur_tag = match col.shape {
                            crate::scene::asset::ColliderShape::Auto => 0u8,
                            crate::scene::asset::ColliderShape::Box { .. } => 1u8,
                            crate::scene::asset::ColliderShape::Sphere { .. } => 2u8,
                        };
                        if let Some(next_tag) =
                            segmented_row(ui, &[(0u8, "Auto"), (1u8, "Box"), (2u8, "Sphere")], cur_tag)
                        {
                            col.shape = match next_tag {
                                1 => crate::scene::asset::ColliderShape::Box {
                                    half_extents: [0.5, 0.5, 0.5],
                                },
                                2 => crate::scene::asset::ColliderShape::Sphere { radius: 0.5 },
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
                            rb_changed |= ui.checkbox(&mut rb.use_buoyancy, "Buoyancy").changed();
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
                        ui.checkbox(&mut scene.point_lights_enabled, "Lights Enabled");
                        let mut changed = false;
                        changed |= ui.color_edit_button_rgb(&mut light.color).changed();
                        changed |=
                            slider_row_float(ui, "Intensity", &mut light.intensity, 0.0..=80.0, 1);
                        changed |=
                            slider_row_float(ui, "Radius", &mut light.radius, 1.0..=100.0, 1);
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
                    SceneFeature::Water => draw_water_card(ui, scene, "ent_water"),
                    SceneFeature::Terrain => {
                        card_frame().show(ui, |ui| {
                            section_block(ui, "ent_terrain", "Terrain & Erosion", |ui| {
                                ui.checkbox(&mut scene.show_terrain, "Visible");
                                ui.checkbox(&mut scene.wireframe_mode, "Wireframe");
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Seed {}  |  {} rings x {}  |  erosion {} it",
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
                                let mut fov_deg = scene.camera.fov_y_rad.to_degrees().clamp(25.0, 110.0);
                                if slider_row_float(ui, "FOV (deg)", &mut fov_deg, 25.0..=110.0, 1) {
                                    scene.camera.fov_y_rad = fov_deg.clamp(25.0, 110.0).to_radians();
                                    if let Some(node) = scene.camera_rig.active_node_mut() {
                                        node.fov_y_deg = fov_deg.clamp(25.0, 110.0);
                                    }
                                }
                                slider_row_float(ui, "Near (m)", &mut scene.camera.near_m, 0.05..=5.0, 2);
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
                                ui.checkbox(&mut scene.show_camera_gizmos, "Show Camera Gizmos");
                                let mut vis = scene.runtime.visible.get(idx).copied().unwrap_or(true);
                                if ui.checkbox(&mut vis, "Node Visible").changed() {
                                    scene.runtime.set_visible(handle, vis);
                                }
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
            super::workbench::draw_workbench_inspector(ui, editor, scene);
            super::workbench::draw_cloth_lab_panel(ui, scene);
            super::workbench::draw_camera_script_panel(ui, scene);
                });
        });
}
