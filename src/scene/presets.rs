//! Modular scene preset skeletons (`water_lab`, `sea_5x5`, `cloth_lab`, `waterfall_lab`).

use crate::scene::asset::{PrimitiveKind, TransformData};
use crate::scene::buoyancy::FloatingBody;
use crate::scene::camera::MovementMode;
use crate::scene::world::SceneState;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenePreset {
    WaterLab,
    Sea5x5,
    ClothLab,
    WaterfallLab,
}

impl ScenePreset {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "water_lab" => Some(Self::WaterLab),
            "sea_5x5" => Some(Self::Sea5x5),
            "cloth_lab" => Some(Self::ClothLab),
            "waterfall_lab" => Some(Self::WaterfallLab),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::WaterLab => "water_lab",
            Self::Sea5x5 => "sea_5x5",
            Self::ClothLab => "cloth_lab",
            Self::WaterfallLab => "waterfall_lab",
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

fn find_water_center(scene: &SceneState, min_depth: f32, max_depth: f32, fallback: [f32; 2]) -> [f32; 2] {
    let wl = scene.terrain.water_level_m;
    for z in (220..=380).step_by(8) {
        for x in (-60..=60).step_by(8) {
            let d = wl - scene.terrain_heights.sample_height_m(x as f32, z as f32);
            if d >= min_depth && d <= max_depth {
                return [x as f32, z as f32];
            }
        }
    }
    fallback
}

fn frame_camera(scene: &mut SceneState, cam_pos: glam::Vec3, target: glam::Vec3) {
    let dir = (target - cam_pos).normalize_or(glam::Vec3::NEG_Z);
    scene.camera.position = cam_pos;
    scene.camera.yaw_rad = dir.x.atan2(-dir.z);
    scene.camera.pitch_rad = dir.y.clamp(-1.0, 1.0).asin();
    scene.camera.mode = MovementMode::Flying;
}

pub fn setup_preset(scene: &mut SceneState, preset: ScenePreset) {
    scene.preset_spawned = true;
    match preset {
        ScenePreset::WaterLab => scene.setup_water_lab(),
        ScenePreset::Sea5x5 => {
            scene.water_lab_spawned = true;
            let wl = scene.terrain.water_level_m;
            scene.fft_water_grid.water_level_m = wl;
            let center = find_water_center(scene, 6.0, 40.0, [0.0, 295.0]);
            scene.swe_origin_xz = center;
            scene.floating_bodies.clear();

            for gz in 0..5 {
                for gx in 0..5 {
                    let wx = center[0] + (gx as f32 - 2.0) * 4.0;
                    let wz = center[1] + (gz as f32 - 2.0) * 4.0;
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
                glam::Vec3::new(center[0], wl + 12.0, center[1] + 24.0),
                glam::Vec3::new(center[0], wl + 0.5, center[1]),
            );
            log::info!("sea_5x5 initialized at ({:.1}, {:.1}) with 25 bodies", center[0], center[1]);
        }
        ScenePreset::ClothLab => {
            scene.water_sim_enabled = false;
            scene.water_lab_spawned = true;
            let ground_y = scene
                .terrain_heights
                .sample_height_m(0.0, 260.0)
                .max(scene.terrain.water_level_m + 2.0);
            let base = glam::Vec3::new(0.0, ground_y, 260.0);
            let obs_center = base + glam::Vec3::new(0.0, 2.2, 0.85);
            let obs_half = glam::Vec3::splat(0.425);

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
            let mut cloth = crate::scene::cloth::ClothSim::new(
                crate::scene::cloth::DEFAULT_CLOTH_W,
                crate::scene::cloth::DEFAULT_CLOTH_H,
                base + glam::Vec3::new(0.0, 3.85, 0.0),
                4.2,
                2.4,
            );
            cloth.obstacles.push(crate::scene::cloth::ClothBoxObstacle {
                min: obs_center - obs_half,
                max: obs_center + obs_half,
                padding: 0.04,
            });
            scene.cloth_sim = Some(cloth);
            frame_camera(
                scene,
                base + glam::Vec3::new(4.2, 3.2, 6.2),
                base + glam::Vec3::new(0.0, 2.4, 0.4),
            );
            log::info!("cloth_lab initialized at ({:.1}, {:.1}, {:.1}) with 24x24 XPBD cloth", base.x, base.y, base.z);
        }
        ScenePreset::WaterfallLab => {
            scene.water_sim_enabled = true;
            scene.water_lab_spawned = true;
            let wl = scene.terrain.water_level_m;
            scene.fft_water_grid.water_level_m = wl;
            let center = find_water_center(scene, 4.0, 22.0, [0.0, 295.0]);
            scene.swe_origin_xz = center;

            let ledge_pos = glam::Vec3::new(center[0], wl + 5.0, center[1] - 6.0);
            let ledge_h = scene.runtime.create_entity(
                "waterfall_ledge",
                None,
                TransformData {
                    position: ledge_pos.to_array(),
                    rotation_deg: [0.0; 3],
                    scale: [8.0, 1.5, 4.0],
                },
            );
            scene.runtime.set_mesh(ledge_h, Some(PrimitiveKind::Cube));

            scene.floating_bodies.clear();
            for (name, body) in [
                (
                    "waterfall_log",
                    FloatingBody::wood_log(glam::Vec3::new(center[0] - 2.0, wl + 2.2, center[1]), 3.5, 0.32),
                ),
                (
                    "waterfall_rock",
                    FloatingBody::granite_rock(
                        glam::Vec3::new(center[0] + 2.0, wl + 3.0, center[1] - 1.0),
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
            frame_camera(
                scene,
                glam::Vec3::new(center[0] + 8.0, wl + 7.5, center[1] + 14.0),
                glam::Vec3::new(center[0], wl + 2.0, center[1] - 2.0),
            );
            log::info!("waterfall_lab initialized at ({:.1}, {:.1})", center[0], center[1]);
        }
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

        let bad = vec!["verugeng".into(), "--scene=unknown".into()];
        assert_eq!(ScenePreset::parse_cli_args(&bad), None);
    }

    #[test]
    fn setup_preset_populates_each_lab_skeleton_cleanly() {
        let mut sea = SceneState::new(7);
        setup_preset(&mut sea, ScenePreset::Sea5x5);
        assert_eq!(sea.floating_bodies.len(), 25);
        assert!(sea.preset_spawned);

        let mut cloth = SceneState::new(7);
        setup_preset(&mut cloth, ScenePreset::ClothLab);
        assert!(!cloth.water_sim_enabled);
        assert!(cloth.cloth_sim.is_some());
        assert!(cloth.runtime.children_of(None).len() >= 3);

        let mut wf = SceneState::new(7);
        setup_preset(&mut wf, ScenePreset::WaterfallLab);
        assert!(wf.water_sim_enabled);
        assert_eq!(wf.floating_bodies.len(), 2);
    }
}
