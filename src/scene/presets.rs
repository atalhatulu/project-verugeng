//! Isolated physics lab scene presets (`water_lab`, `sea_5x5`, `cloth_lab`, `waterfall_lab`).

use crate::scene::asset::{EmptyBackground, EnvironmentMode, PrimitiveKind, TransformData};
use crate::scene::buoyancy::FloatingBody;
use crate::scene::camera::MovementMode;
use crate::scene::runtime::{RuntimeScene, SceneFeature};
use crate::scene::terrain::TerrainHeightField;
use crate::scene::world::SceneState;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenePreset {
    EmptyScene,
    WaterLab,
    Sea5x5,
    ClothLab,
    WaterfallLab,
    FogLab,
    FogFluidLab,
}

impl ScenePreset {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "empty_scene" => Some(Self::EmptyScene),
            "water_lab" => Some(Self::WaterLab),
            "sea_5x5" => Some(Self::Sea5x5),
            "cloth_lab" => Some(Self::ClothLab),
            "waterfall_lab" => Some(Self::WaterfallLab),
            "fog_lab" => Some(Self::FogLab),
            "fog_fluid_lab" => Some(Self::FogFluidLab),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::EmptyScene => "empty_scene",
            Self::WaterLab => "water_lab",
            Self::Sea5x5 => "sea_5x5",
            Self::ClothLab => "cloth_lab",
            Self::WaterfallLab => "waterfall_lab",
            Self::FogLab => "fog_lab",
            Self::FogFluidLab => "fog_fluid_lab",
        }
    }

    /// Parses `--scene=<name>` or `--scene <name>` from CLI arguments.
    pub fn parse_cli_args(args: &[String]) -> Option<Self> {
        for i in 0..args.len() {
            if let Some(name) = args[i].strip_prefix("--scene=")
                && let Some(p) = Self::from_name(name)
            {
                return Some(p);
            }
            if args[i] == "--scene"
                && let Some(name) = args.get(i + 1)
                && let Some(p) = Self::from_name(name)
            {
                return Some(p);
            }
        }
        None
    }
}

fn frame_camera(scene: &mut SceneState, cam_pos: glam::Vec3, target: glam::Vec3) {
    let dir = (target - cam_pos).normalize_or(glam::Vec3::NEG_Z);
    scene.camera.position = cam_pos;
    scene.camera.yaw_rad = dir.x.atan2(-dir.z);
    scene.camera.pitch_rad = dir.y.clamp(-1.0, 1.0).asin();
    scene.camera.mode = MovementMode::Flying;
}

pub(crate) fn clear_lab_state(scene: &mut SceneState) {
    scene.floating_bodies.clear();
    scene.pending_water_impulses.clear();
    scene.splash_pool = crate::scene::buoyancy::SplashPool::new();
    scene.waterfall_emitter = None;
    scene.cloth_sim = None;
    scene.cloth_projectile_handles.clear();
    scene.fog_sim = None;
    scene.water_debug_mode = 0;
    scene.wireframe_mode = false;
}

/// Resets scene into a dark empty studio with zero island terrain, foliage, clouds, or water.
fn reset_empty_studio(scene: &mut SceneState) {
    clear_lab_state(scene);
    scene.environment_mode = EnvironmentMode::Empty {
        background: EmptyBackground::Dark,
    };
    scene.runtime = RuntimeScene::default();
    scene.show_terrain = false;
    scene.show_foliage = false;
    scene.water_sim_enabled = false;
    scene.water_lab_mode = false;
    scene.water_lab_spawned = true;
}

/// Resets scene into an isolated water basin (SunAndSky + Water only; no terrain/foliage/clouds).
fn reset_water_basin(
    scene: &mut SceneState,
    center: [f32; 2],
    water_level: f32,
    bed_y: f32,
    spawn_floor: bool,
) {
    clear_lab_state(scene);
    scene.environment_mode = EnvironmentMode::Procedural;
    scene.runtime = RuntimeScene::default();
    let sky = scene.runtime.create_entity("Sun & Sky", None, TransformData::default());
    scene.runtime.set_feature(sky, Some(SceneFeature::SunAndSky));
    let water = scene.runtime.create_entity(
        "FFT Water",
        None,
        TransformData {
            position: [0.0, water_level, 0.0],
            rotation_deg: [0.0; 3],
            scale: [1.0; 3],
        },
    );
    scene.runtime.set_feature(water, Some(SceneFeature::Water));

    if spawn_floor {
        let floor = scene.runtime.create_entity(
            "basin_floor",
            None,
            TransformData {
                position: [center[0], bed_y, center[1]],
                rotation_deg: [0.0; 3],
                scale: [40.0, 1.0, 40.0],
            },
        );
        scene.runtime.set_mesh(floor, Some(PrimitiveKind::Plane));
    }

    scene.show_terrain = false;
    scene.show_foliage = false;
    scene.set_time_of_day(9.5);
    scene.set_weather_immediate(crate::scene::world::WeatherPreset::Clear);
    scene.tuning.fog_density_scale = 0.0;
    if scene.elapsed_sec < 1.0 {
        scene.elapsed_sec = 1.0;
    }
    scene.terrain.water_level_m = water_level;
    scene.fft_water_grid.water_level_m = water_level;
    scene.terrain_heights = TerrainHeightField::from_samples(2, 8192.0, vec![bed_y; 4]);
    scene.swe_origin_xz = center;
    scene.water_sim_enabled = true;
    scene.water_lab_mode = true;
    scene.water_lab_spawned = true;
}

pub fn setup_preset(scene: &mut SceneState, preset: ScenePreset) {
    scene.preset_spawned = true;
    // Z = 3000 places water basins cleanly outside the island heightmap so shore_damp = 1.0.
    let basin_center = [0.0_f32, 3000.0_f32];
    let wl = 0.0_f32;

    match preset {
        ScenePreset::EmptyScene => {
            reset_empty_studio(scene);
            let floor = scene.runtime.create_entity(
                "studio_floor",
                None,
                TransformData {
                    position: [0.0, 0.0, 0.0],
                    rotation_deg: [0.0; 3],
                    scale: [14.0, 1.0, 14.0],
                },
            );
            scene.runtime.set_mesh(floor, Some(PrimitiveKind::Plane));
            let marker = scene.runtime.create_entity(
                "center_marker",
                None,
                TransformData {
                    position: [0.0, 0.5, 0.0],
                    rotation_deg: [0.0; 3],
                    scale: [1.0, 1.0, 1.0],
                },
            );
            scene.runtime.set_mesh(marker, Some(PrimitiveKind::Cube));

            scene.camera_rig.clear();
            let script_mode = std::env::var("VERUGENG_CAMERA_SCRIPT").ok();
            let (script, script_label) = match script_mode.as_deref() {
                Some("waypoints" | "path") => (
                    crate::scene::camera_script::CameraScript::Path {
                        points: vec![
                            glam::Vec3::new(-6.0, 2.5, 6.0),
                            glam::Vec3::new(6.0, 3.0, 6.0),
                            glam::Vec3::new(6.0, 2.2, -6.0),
                            glam::Vec3::new(-6.0, 2.8, -6.0),
                        ],
                        speed_m_s: 3.0,
                        loop_mode: true,
                        progress: 0.0,
                    },
                    "Waypoints",
                ),
                _ => (
                    crate::scene::camera_script::CameraScript::Orbit {
                        target: glam::Vec3::new(0.0, 0.8, 0.0),
                        radius: 7.0,
                        height: 2.8,
                        speed_rad_s: 0.6,
                        angle_rad: 0.0,
                    },
                    "Orbit",
                ),
            };
            let cam_id = scene.camera_rig.add_camera(
                "Main Script Cam",
                glam::Vec3::new(0.0, 2.8, 7.0),
                0.0,
                -0.25,
                60.0,
                script,
            );
            scene.camera_rig.set_active(Some(cam_id));
            scene.camera_rig.script_playing = true;
            if scene.in_play_mode {
                frame_camera(
                    scene,
                    glam::Vec3::new(0.0, 2.8, 7.0),
                    glam::Vec3::new(0.0, 0.8, 0.0),
                );
            } else {
                // Editor overview camera so the floating Main Script Cam gizmo is clearly visible.
                frame_camera(
                    scene,
                    glam::Vec3::new(6.5, 5.2, 9.5),
                    glam::Vec3::new(0.0, 1.2, 1.5),
                );
            }
            log::info!("empty_scene initialized with scripted {script_label} camera (id={cam_id})");
        }
        ScenePreset::WaterLab => {
            reset_water_basin(scene, basin_center, wl, -12.0, true);
            for (name, body) in [
                (
                    "wood_log",
                    FloatingBody::wood_log(
                        glam::Vec3::new(basin_center[0] - 4.0, wl + 2.4, basin_center[1]),
                        4.0,
                        0.35,
                    ),
                ),
                (
                    "hollow_crate",
                    FloatingBody::hollow_crate(
                        glam::Vec3::new(basin_center[0], wl + 1.8, basin_center[1] - 1.5),
                        glam::Vec3::splat(0.6),
                    ),
                ),
                (
                    "granite_rock",
                    FloatingBody::granite_rock(
                        glam::Vec3::new(basin_center[0] + 4.0, wl + 2.0, basin_center[1]),
                        glam::Vec3::splat(0.45),
                    ),
                ),
            ] {
                let t = TransformData {
                    position: body.position.to_array(),
                    rotation_deg: [0.0; 3],
                    scale: (body.half_extents * 2.0).to_array(),
                };
                let h = scene.runtime.create_entity(name, None, t);
                scene.runtime.set_mesh(h, Some(PrimitiveKind::Cube));
                scene.floating_bodies.push((h, name.to_string(), body));
            }
            frame_camera(
                scene,
                glam::Vec3::new(basin_center[0], wl + 5.5, basin_center[1] + 16.0),
                glam::Vec3::new(basin_center[0], wl + 0.5, basin_center[1]),
            );
            log::info!(
                "water_lab (isolated basin) initialized at ({:.1}, {:.1})",
                basin_center[0],
                basin_center[1]
            );
        }
        ScenePreset::Sea5x5 => {
            reset_water_basin(scene, basin_center, wl, -20.0, false);
            for gz in 0..5 {
                for gx in 0..5 {
                    let wx = basin_center[0] + (gx as f32 - 2.0) * 4.0;
                    let wz = basin_center[1] + (gz as f32 - 2.0) * 4.0;
                    let pos = glam::Vec3::new(wx, wl + 1.5, wz);
                    let is_log = (gx + gz) % 2 == 0;
                    let (name, body) = if is_log {
                        (
                            format!("sea_log_{gx}_{gz}"),
                            FloatingBody::wood_log(pos, 3.2, 0.30),
                        )
                    } else {
                        (
                            format!("sea_crate_{gx}_{gz}"),
                            FloatingBody::hollow_crate(pos, glam::Vec3::splat(0.55)),
                        )
                    };
                    let t = TransformData {
                        position: body.position.to_array(),
                        rotation_deg: [0.0; 3],
                        scale: (body.half_extents * 2.0).to_array(),
                    };
                    let h = scene.runtime.create_entity(&name, None, t);
                    scene.runtime.set_mesh(h, Some(PrimitiveKind::Cube));
                    scene.floating_bodies.push((h, name, body));
                }
            }
            frame_camera(
                scene,
                glam::Vec3::new(basin_center[0], wl + 12.0, basin_center[1] + 24.0),
                glam::Vec3::new(basin_center[0], wl + 0.5, basin_center[1]),
            );
            log::info!(
                "sea_5x5 (isolated basin) initialized at ({:.1}, {:.1}) with 25 bodies",
                basin_center[0],
                basin_center[1]
            );
        }
        ScenePreset::ClothLab => {
            reset_empty_studio(scene);
            let base = glam::Vec3::ZERO;
            let obs_center = base + glam::Vec3::new(0.0, 2.55, 0.45);
            let obs_half = glam::Vec3::splat(0.45);

            let floor = scene.runtime.create_entity(
                "studio_floor",
                None,
                TransformData {
                    position: [0.0, 0.0, 0.0],
                    rotation_deg: [0.0; 3],
                    scale: [14.0, 1.0, 14.0],
                },
            );
            scene.runtime.set_mesh(floor, Some(PrimitiveKind::Plane));

            for (name, pos, scale) in [
                ("cloth_post_left", base + glam::Vec3::new(-2.2, 2.0, 0.0), [0.25, 4.0, 0.25]),
                ("cloth_post_right", base + glam::Vec3::new(2.2, 2.0, 0.0), [0.25, 4.0, 0.25]),
                ("cloth_obstacle", obs_center, (obs_half * 2.0).to_array()),
            ] {
                let h = scene.runtime.create_entity(
                    name,
                    None,
                    TransformData {
                        position: pos.to_array(),
                        rotation_deg: [0.0; 3],
                        scale,
                    },
                );
                scene.runtime.set_mesh(h, Some(PrimitiveKind::Cube));
            }
            let res = match std::env::var("VERUGENG_CLOTH_RES").ok().as_deref() {
                Some("24") => 24,
                Some("48") => 48,
                _ => crate::scene::cloth::DEFAULT_CLOTH_W,
            };
            let mut cloth = crate::scene::cloth::ClothSim::new(
                res,
                res,
                base + glam::Vec3::new(0.0, 3.85, 0.0),
                4.2,
                2.4,
            );
            cloth.obstacles.push(crate::scene::cloth::ClothBoxObstacle {
                min: obs_center - obs_half,
                max: obs_center + obs_half,
                padding: 0.06,
            });
            match std::env::var("VERUGENG_CLOTH_DEMO").ok().as_deref() {
                Some("drape") => {
                    cloth.wind_base = glam::Vec3::ZERO;
                    cloth.wind_gust_amp = 0.0;
                    cloth.set_pin_mode(crate::scene::cloth::ClothPinMode::Drape);
                }
                Some("tear") => {
                    cloth.tear_ratio = 1.45;
                    let cut_r = if res >= 44 {
                        0.15
                    } else if res >= 32 {
                        0.18
                    } else {
                        0.22
                    };
                    for s in 0..=8 {
                        let x = -1.2 + (s as f32 / 8.0) * 2.4;
                        let _ = cloth.cut_near_ray(
                            obs_center + glam::Vec3::new(x, 0.55, 3.0),
                            glam::Vec3::NEG_Z,
                            cut_r,
                        );
                    }
                }
                _ => {}
            }
            scene.cloth_sim = Some(cloth);
            frame_camera(
                scene,
                base + glam::Vec3::new(3.8, 3.0, 5.6),
                base + glam::Vec3::new(0.0, 2.4, 0.3),
            );
            log::info!("cloth_lab (empty studio) initialized with {res}x{res} XPBD cloth");
        }
        ScenePreset::WaterfallLab => {
            reset_water_basin(scene, basin_center, wl, -10.0, true);
            let plunge_xz = [basin_center[0], basin_center[1] - 2.6];

            for (name, pos, rot, scale) in [
                (
                    "waterfall_ledge",
                    [basin_center[0], wl + 5.0, basin_center[1] - 6.0],
                    [0.0; 3],
                    [8.0, 1.5, 4.0],
                ),
                (
                    "waterfall_cliff",
                    [basin_center[0], wl + 1.5, basin_center[1] - 7.5],
                    [0.0; 3],
                    [9.5, 8.5, 3.0],
                ),
                (
                    "waterfall_stream",
                    [basin_center[0], wl + 2.5, basin_center[1] - 3.2],
                    [13.0, 0.0, 0.0],
                    [4.2, 5.4, 0.25],
                ),
            ] {
                let h = scene.runtime.create_entity(
                    name,
                    None,
                    TransformData {
                        position: pos,
                        rotation_deg: rot,
                        scale,
                    },
                );
                scene.runtime.set_mesh(h, Some(PrimitiveKind::Cube));
            }

            for (name, body) in [
                (
                    "waterfall_log",
                    FloatingBody::wood_log(
                        glam::Vec3::new(basin_center[0] - 1.4, wl + 1.8, basin_center[1] - 0.5),
                        3.5,
                        0.32,
                    ),
                ),
                (
                    "waterfall_rock",
                    FloatingBody::granite_rock(
                        glam::Vec3::new(basin_center[0] + 1.8, wl + 2.4, basin_center[1] - 1.2),
                        glam::Vec3::splat(0.5),
                    ),
                ),
            ] {
                let t = TransformData {
                    position: body.position.to_array(),
                    rotation_deg: [0.0; 3],
                    scale: (body.half_extents * 2.0).to_array(),
                };
                let h = scene.runtime.create_entity(name, None, t);
                scene.runtime.set_mesh(h, Some(PrimitiveKind::Cube));
                scene.floating_bodies.push((h, name.to_string(), body));
            }
            scene.waterfall_emitter = Some(crate::scene::world::WaterfallEmitter {
                plunge_xz,
                width_m: 4.5,
                flow_speed: 3.4,
                plunge_radius_m: 10.0,
                tick_counter: 0,
            });
            frame_camera(
                scene,
                glam::Vec3::new(basin_center[0] + 8.0, wl + 7.5, basin_center[1] + 14.0),
                glam::Vec3::new(basin_center[0], wl + 2.0, basin_center[1] - 2.0),
            );
            log::info!(
                "waterfall_lab (isolated basin) initialized at ({:.1}, {:.1}) plunge=({:.1}, {:.1})",
                basin_center[0],
                basin_center[1],
                plunge_xz[0],
                plunge_xz[1]
            );
        }
        ScenePreset::FogLab => {
            reset_empty_studio(scene);
            let floor = scene.runtime.create_entity(
                "studio_floor",
                None,
                TransformData {
                    position: [0.0, 0.0, 0.0],
                    rotation_deg: [0.0; 3],
                    scale: [16.0, 1.0, 16.0],
                },
            );
            scene.runtime.set_mesh(floor, Some(PrimitiveKind::Plane));

            let obs1_center = glam::Vec3::new(0.5, 1.4, 0.0);
            let obs1_half = glam::Vec3::new(1.0, 1.4, 1.2);
            let h1 = scene.runtime.create_entity(
                "fog_obstacle",
                None,
                TransformData {
                    position: obs1_center.to_array(),
                    rotation_deg: [0.0; 3],
                    scale: (obs1_half * 2.0).to_array(),
                },
            );
            scene.runtime.set_mesh(h1, Some(PrimitiveKind::Cube));

            let obs2_center = glam::Vec3::new(-2.5, 1.0, 2.2);
            let obs2_half = glam::Vec3::new(0.5, 1.0, 0.5);
            let h2 = scene.runtime.create_entity(
                "fog_pillar",
                None,
                TransformData {
                    position: obs2_center.to_array(),
                    rotation_deg: [0.0; 3],
                    scale: (obs2_half * 2.0).to_array(),
                },
            );
            scene.runtime.set_mesh(h2, Some(PrimitiveKind::Cube));

            let mut fog = crate::scene::fog::FogSim::new(
                glam::Vec3::new(-8.0, 0.0, -8.0),
                glam::Vec3::new(16.0, 8.0, 16.0),
            );
            fog.obstacles.push(crate::scene::fog::FogBoxObstacle {
                min: obs1_center - obs1_half,
                max: obs1_center + obs1_half,
                edge_softness: 0.75,
            });
            fog.obstacles.push(crate::scene::fog::FogBoxObstacle {
                min: obs2_center - obs2_half,
                max: obs2_center + obs2_half,
                edge_softness: 0.55,
            });
            scene.fog_sim = Some(fog);
            frame_camera(
                scene,
                glam::Vec3::new(4.5, 3.6, 8.8),
                glam::Vec3::new(-0.5, 1.5, 0.0),
            );
            log::info!("fog_lab (empty studio) initialized with 32x16x32 semi-Lagrangian fog");
        }
        ScenePreset::FogFluidLab => {
            reset_empty_studio(scene);
            scene.environment_mode = EnvironmentMode::Procedural;
            scene.show_terrain = false;
            scene.show_foliage = false;
            scene.water_sim_enabled = false;
            scene.water_lab_mode = false;
            scene.tuning.fog_density_scale = 1.35;
            scene.set_time_of_day(17.4);
            scene.set_weather_immediate(crate::scene::world::WeatherPreset::Clear);
            if scene.elapsed_sec < 1.0 {
                scene.elapsed_sec = 1.0;
            }

            let sky = scene
                .runtime
                .create_entity("Sun & Sky", None, TransformData::default());
            scene
                .runtime
                .set_feature(sky, Some(SceneFeature::SunAndSky));
            let fog = scene
                .runtime
                .create_entity("Volumetric Fog", None, TransformData::default());
            scene
                .runtime
                .set_feature(fog, Some(SceneFeature::VolumetricFog));

            let floor = scene.runtime.create_entity(
                "lab_floor",
                None,
                TransformData {
                    position: [0.0, 0.0, 0.0],
                    rotation_deg: [0.0; 3],
                    scale: [48.0, 1.0, 48.0],
                },
            );
            scene.runtime.set_mesh(floor, Some(PrimitiveKind::Plane));

            for (name, pos, scale) in [
                ("lab_block_a", [-4.0_f32, 1.2, 0.0], [2.0_f32, 2.4, 2.0]),
                ("lab_block_b", [3.0_f32, 1.6, 2.0], [1.6, 3.2, 1.6]),
                ("lab_pillar", [-2.5_f32, 1.5, -4.0], [1.2, 3.0, 1.2]),
            ] {
                let block = scene.runtime.create_entity(
                    name,
                    None,
                    TransformData {
                        position: pos,
                        rotation_deg: [0.0; 3],
                        scale,
                    },
                );
                scene.runtime.set_mesh(block, Some(PrimitiveKind::Cube));
            }

            frame_camera(
                scene,
                glam::Vec3::new(10.0, 3.6, 14.0),
                glam::Vec3::new(0.0, 2.0, 0.0),
            );
            log::info!(
                "fog_fluid_lab initialized: 64x32x64 m fluid volume, 128x32x128 grid, ground y=0"
            );
        }
    }
    if !matches!(preset, ScenePreset::EmptyScene) {
        scene.camera_rig.clear();
        scene.camera_rig.ensure_default_camera(
            scene.camera.position,
            scene.camera.yaw_rad,
            scene.camera.pitch_rad,
            scene.camera.fov_y_rad.to_degrees(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_scene_presets_from_cli_forms() {
        let eq = vec!["verugeng".into(), "--scene=sea_5x5".into()];
        assert_eq!(ScenePreset::parse_cli_args(&eq), Some(ScenePreset::Sea5x5));

        let sep = vec!["verugeng".into(), "--scene".into(), "cloth_lab".into()];
        assert_eq!(ScenePreset::parse_cli_args(&sep), Some(ScenePreset::ClothLab));

        let wf = vec!["verugeng".into(), "--scene=waterfall_lab".into()];
        assert_eq!(ScenePreset::parse_cli_args(&wf), Some(ScenePreset::WaterfallLab));

        let wl = vec!["verugeng".into(), "--scene=water_lab".into()];
        assert_eq!(ScenePreset::parse_cli_args(&wl), Some(ScenePreset::WaterLab));

        let es = vec!["verugeng".into(), "--scene=empty_scene".into()];
        assert_eq!(ScenePreset::parse_cli_args(&es), Some(ScenePreset::EmptyScene));

        let ff = vec!["verugeng".into(), "--scene=fog_fluid_lab".into()];
        assert_eq!(
            ScenePreset::parse_cli_args(&ff),
            Some(ScenePreset::FogFluidLab)
        );

        let bad = vec!["verugeng".into(), "--scene=unknown".into()];
        assert_eq!(ScenePreset::parse_cli_args(&bad), None);
    }

    #[test]
    fn setup_preset_populates_each_lab_skeleton_cleanly() {
        let mut wl = SceneState::new(7);
        setup_preset(&mut wl, ScenePreset::WaterLab);
        assert_eq!(wl.floating_bodies.len(), 3);
        assert!(!wl.runtime.has_feature(SceneFeature::Terrain));
        assert!(!wl.runtime.has_feature(SceneFeature::Foliage));

        let mut sea = SceneState::new(7);
        setup_preset(&mut sea, ScenePreset::Sea5x5);
        assert_eq!(sea.floating_bodies.len(), 25);
        assert!(sea.preset_spawned);
        assert!(!sea.runtime.has_feature(SceneFeature::Terrain));

        let mut cloth = SceneState::new(7);
        setup_preset(&mut cloth, ScenePreset::ClothLab);
        assert!(!cloth.water_sim_enabled);
        assert!(cloth.cloth_sim.is_some());
        assert!(matches!(cloth.environment_mode, EnvironmentMode::Empty { .. }));
        assert!(!cloth.runtime.has_feature(SceneFeature::Terrain));

        let mut wf = SceneState::new(7);
        setup_preset(&mut wf, ScenePreset::WaterfallLab);
        assert!(wf.water_sim_enabled);
        assert!(wf.waterfall_emitter.is_some());
        assert_eq!(wf.floating_bodies.len(), 2);
        assert!(!wf.runtime.has_feature(SceneFeature::Terrain));
    }

    #[test]
    fn waterfall_emitter_pushes_log_and_keeps_splash_bounded() {
        let mut wf = SceneState::new(7);
        setup_preset(&mut wf, ScenePreset::WaterfallLab);
        let plunge_z = wf.waterfall_emitter.unwrap().plunge_xz[1];
        let start_z = wf.floating_bodies[0].2.position.z;
        for _ in 0..120 {
            wf.step_fixed(1.0 / 60.0);
        }
        assert!(wf.total_water_impulses > 0);
        assert!(
            wf.splash_pool.active_splash_count() < crate::scene::buoyancy::MAX_SPLASH_PARTICLES,
            "splash pool saturated: {}",
            wf.splash_pool.active_splash_count()
        );
        let end_z = wf.floating_bodies[0].2.position.z;
        assert!(
            end_z > start_z && end_z > plunge_z,
            "expected waterfall outflow to push log in +Z: start={start_z} end={end_z} plunge={plunge_z}"
        );
        for (_, _, b) in &wf.floating_bodies {
            assert!(b.position.is_finite() && b.linear_velocity.is_finite());
        }
    }

    #[test]
    fn island_integration_contract_matches_subsystem_constants() {
        let c = IslandIntegrationContract::default_rx5500xt();
        assert!(c.validate());
        assert_eq!(c.cloth_grid, (36, 36));
        assert_eq!(c.fog_grid, (32, 16, 32));
        assert_eq!(c.camera_fov_range_deg, (25.0, 110.0));
        assert!(c.single_camera_authority && c.script_command_buffer_only);
    }
}

/// Shared wind, bounds, and RX 5500 XT frame-budget contract before Island integration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IslandIntegrationContract {
    pub shared_wind_max_mps: f32,
    pub cloth_grid: (usize, usize),
    pub cloth_substeps: usize,
    pub cloth_budget_ms: f32,
    pub fog_grid: (usize, usize, usize),
    pub fog_cpu_budget_ms: f32,
    pub fog_gpu_budget_ms: f32,
    pub water_budget_ms: f32,
    pub camera_fov_range_deg: (f32, f32),
    pub camera_pitch_limit_rad: f32,
    pub single_camera_authority: bool,
    pub script_command_buffer_only: bool,
}

impl IslandIntegrationContract {
    pub fn default_rx5500xt() -> Self {
        Self {
            shared_wind_max_mps: 8.0,
            cloth_grid: (
                crate::scene::cloth::DEFAULT_CLOTH_W,
                crate::scene::cloth::DEFAULT_CLOTH_H,
            ),
            cloth_substeps: crate::scene::cloth::DEFAULT_CLOTH_SUBSTEPS,
            cloth_budget_ms: 2.5,
            fog_grid: (
                crate::scene::fog::FOG_W,
                crate::scene::fog::FOG_H,
                crate::scene::fog::FOG_D,
            ),
            fog_cpu_budget_ms: 1.5,
            fog_gpu_budget_ms: 5.0,
            water_budget_ms: 6.5,
            camera_fov_range_deg: (25.0, 110.0),
            camera_pitch_limit_rad: 1.55,
            single_camera_authority: true,
            script_command_buffer_only: true,
        }
    }

    pub fn validate(&self) -> bool {
        self.shared_wind_max_mps.is_finite()
            && self.shared_wind_max_mps > 0.0
            && self.cloth_grid.0 >= 8
            && self.cloth_grid.1 >= 8
            && self.cloth_substeps >= 1
            && self.cloth_budget_ms.is_finite()
            && self.cloth_budget_ms > 0.0
            && self.fog_grid.0 >= 8
            && self.fog_grid.1 >= 8
            && self.fog_grid.2 >= 8
            && self.fog_cpu_budget_ms.is_finite()
            && self.fog_cpu_budget_ms > 0.0
            && self.fog_gpu_budget_ms.is_finite()
            && self.fog_gpu_budget_ms > 0.0
            && self.water_budget_ms.is_finite()
            && self.water_budget_ms > 0.0
            && self.camera_fov_range_deg.0.is_finite()
            && self.camera_fov_range_deg.1.is_finite()
            && self.camera_fov_range_deg.0 < self.camera_fov_range_deg.1
            && self.camera_pitch_limit_rad.is_finite()
            && self.camera_pitch_limit_rad > 0.0
            && self.camera_pitch_limit_rad < std::f32::consts::FRAC_PI_2
            && self.single_camera_authority
            && self.script_command_buffer_only
    }
}
