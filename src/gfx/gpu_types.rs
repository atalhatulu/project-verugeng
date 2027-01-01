//! std140-aligned GPU uniform structures mirroring `shaders/common/*.glsl`.

use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3, Mat4, Vec3};

use crate::scene::camera::FreeCamera;
use crate::scene::world::SceneState;

pub const CSM_CASCADE_COUNT: usize = 3;
pub const CSM_MAP_SIZE: u32 = 2048;
pub const CSM_SPLITS_M: [f32; CSM_CASCADE_COUNT] = [45.0, 220.0, 1100.0];

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub camera_pos_and_near: [f32; 4],
    pub sun_dir_and_intensity: [f32; 4],
    pub resolution_and_time: [f32; 4],
    pub jitter_and_dt: [f32; 4],
    pub env_params: [f32; 4],
}

impl FrameUniforms {
    pub fn from_scene(scene: &SceneState, width: u32, height: u32) -> Self {
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let view = scene.camera.view_matrix();
        let mut proj = scene.camera.projection_matrix(aspect);
        proj.y_axis.y = -proj.y_axis.y;
        let view_proj = proj * view;
        Self::from_scene_temporal(scene, width, height, view_proj, [0.0, 0.0], 1.0 / 60.0, 0)
    }

    pub fn from_scene_temporal(
        scene: &SceneState,
        width: u32,
        height: u32,
        prev_view_proj: Mat4,
        jitter_ndc: [f32; 2],
        dt_sec: f32,
        frame_index: u64,
    ) -> Self {
        let aspect = (width.max(1) as f64) / (height.max(1) as f64);
        let eye = DVec3::new(
            scene.camera.position.x as f64,
            scene.camera.position.y as f64,
            scene.camera.position.z as f64,
        );
        let fwd_f = scene.camera.forward();
        let fwd = DVec3::new(fwd_f.x as f64, fwd_f.y as f64, fwd_f.z as f64);
        let view_d = DMat4::look_at_rh(eye, eye + fwd, DVec3::Y);
        let mut proj_d = DMat4::perspective_infinite_reverse_rh(
            scene.camera.effective_fov_y_rad() as f64,
            aspect,
            scene.camera.near_m as f64,
        );
        // Vulkan clip-space has Y pointing downward.
        proj_d.y_axis.y = -proj_d.y_axis.y;
        let mut jittered_proj_d = proj_d;
        jittered_proj_d.z_axis.x += jitter_ndc[0] as f64;
        jittered_proj_d.z_axis.y += jitter_ndc[1] as f64;

        let view_proj_d = jittered_proj_d * view_d;
        let inv_view_proj_d = view_proj_d.inverse();
        let view = view_d.as_mat4();
        let jittered_proj = jittered_proj_d.as_mat4();
        let view_proj = view_proj_d.as_mat4();
        let inv_view_proj = inv_view_proj_d.as_mat4();
        let sun_dir = scene.sun.direction();

        Self {
            view: view.to_cols_array_2d(),
            proj: jittered_proj.to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            camera_pos_and_near: [
                scene.camera.position.x,
                scene.camera.position.y,
                scene.camera.position.z,
                scene.camera.near_m,
            ],
            sun_dir_and_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, scene.sun.illuminance_lux],
            resolution_and_time: [
                width.max(1) as f32,
                height.max(1) as f32,
                scene.elapsed_sec as f32,
                if scene.show_reference_ground {
                    1.0
                } else {
                    0.0
                },
            ],
            jitter_and_dt: [
                jitter_ndc[0],
                jitter_ndc[1],
                dt_sec.clamp(0.0, 0.25),
                (frame_index % 1024) as f32,
            ],
            // x: water surface height (m) — single source for every water-level comparison in shaders.
            env_params: [scene.terrain.water_level_m, 0.0, 0.0, 0.0],
        }
    }

    pub fn unjittered_view_proj(scene: &SceneState, width: u32, height: u32) -> Mat4 {
        let aspect = (width.max(1) as f64) / (height.max(1) as f64);
        let eye = DVec3::new(
            scene.camera.position.x as f64,
            scene.camera.position.y as f64,
            scene.camera.position.z as f64,
        );
        let fwd_f = scene.camera.forward();
        let fwd = DVec3::new(fwd_f.x as f64, fwd_f.y as f64, fwd_f.z as f64);
        let view_d = DMat4::look_at_rh(eye, eye + fwd, DVec3::Y);
        let mut proj_d = DMat4::perspective_infinite_reverse_rh(
            scene.camera.effective_fov_y_rad() as f64,
            aspect,
            scene.camera.near_m as f64,
        );
        proj_d.y_axis.y = -proj_d.y_axis.y;
        (proj_d * view_d).as_mat4()
    }
}

/// std140 uniform matching `shaders/common/atmosphere_constants.glsl` (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AtmosphereUniforms {
    pub rayleigh_scattering_and_scale: [f32; 4],
    pub mie_scattering_and_scale: [f32; 4],
    pub ozone_absorption_and_g: [f32; 4],
    pub ground_albedo_and_exposure: [f32; 4],
    pub radii_km: [f32; 4],
    pub weather_and_season: [f32; 4],
    pub tuning_a: [f32; 4],
    pub tuning_b: [f32; 4],
}

impl AtmosphereUniforms {
    pub fn from_scene(scene: &SceneState) -> Self {
        let a = &scene.atmosphere;
        Self {
            rayleigh_scattering_and_scale: [
                a.rayleigh_scattering.x,
                a.rayleigh_scattering.y,
                a.rayleigh_scattering.z,
                a.rayleigh_scale_height_km,
            ],
            mie_scattering_and_scale: [
                a.mie_scattering.x,
                a.mie_scattering.y,
                a.mie_scattering.z,
                a.mie_scale_height_km,
            ],
            ozone_absorption_and_g: [
                a.ozone_absorption.x,
                a.ozone_absorption.y,
                a.ozone_absorption.z,
                a.mie_anisotropy_g,
            ],
            ground_albedo_and_exposure: [
                a.ground_albedo.x,
                a.ground_albedo.y,
                a.ground_albedo.z,
                a.exposure_ev,
            ],
            radii_km: [
                a.planet_radius_km,
                a.atmosphere_radius_km,
                ((scene.debug_view as u32)
                    | if scene.raw_materials { 256 } else { 0 }
                    | if scene.fix_triplanar { 512 } else { 0 }
                    | if scene.fix_sky_sh { 1024 } else { 0 }) as f32,
                (scene.cloud_preset.coverage_boost() + scene.weather.cloud_boost())
                    .clamp(-0.20, 0.72),
            ],
            weather_and_season: [
                scene.season.as_f32(),
                scene.rain_intensity,
                scene.snow_intensity,
                scene.ground_wetness,
            ],
            tuning_a: [
                if scene
                    .runtime
                    .has_feature(crate::scene::runtime::SceneFeature::VolumetricFog)
                {
                    scene.tuning.fog_density_scale
                } else {
                    0.0
                },
                scene.tuning.fog_height_bias,
                scene.tuning.fog_blur_scale,
                scene.tuning.cloud_coverage_offset,
            ],
            tuning_b: [
                scene.tuning.cloud_speed_scale,
                scene.tuning.water_ripple_scale,
                scene.tuning.water_refl_scale,
                scene.tuning.exposure_offset,
            ],
        }
    }
}

/// std140 uniform matching `shaders/common/terrain_constants.glsl` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TerrainUniforms {
    pub world_size_and_elevation: [f32; 4],
    pub clipmap_params: [f32; 4],
    pub detail_params: [f32; 4],
}

impl TerrainUniforms {
    pub fn from_scene(scene: &SceneState, heightmap_res: u32) -> Self {
        let t = &scene.terrain;
        let world_size = t.world_coverage_m();
        Self {
            world_size_and_elevation: [
                world_size,
                t.max_elevation_m,
                heightmap_res as f32,
                (t.seed % 10_000) as f32,
            ],
            clipmap_params: [
                t.base_cell_size_m,
                t.ring_grid_size as f32,
                t.clipmap_rings as f32,
                if scene.show_terrain { 1.0 } else { 0.0 },
            ],
            detail_params: [385.0, 285.0, 0.24, t.water_level_m],
        }
    }
}

/// std140 uniform matching `shaders/common/shadow_constants.glsl` (464 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ShadowUniforms {
    pub cascade_view_proj: [[[f32; 4]; 4]; CSM_CASCADE_COUNT],
    pub cascade_splits_m: [f32; 4],
    pub point_lights_pos_rad: [[f32; 4]; crate::scene::world::MAX_POINT_LIGHTS],
    pub point_lights_col_int: [[f32; 4]; crate::scene::world::MAX_POINT_LIGHTS],
}

/// Returns the active directional shadow-casting light (Sun by day, Moon by night).
pub fn active_shadow_light_dir(sun_dir: Vec3) -> Vec3 {
    let dir = sun_dir.normalize_or_zero();
    if dir.y >= -0.02 { dir } else { -dir }
}

impl ShadowUniforms {
    pub fn from_scene(scene: &SceneState, width: u32, height: u32) -> Self {
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let mats = compute_csm_matrices(
            &scene.camera,
            aspect,
            active_shadow_light_dir(scene.sun.direction()),
            CSM_SPLITS_M,
            CSM_MAP_SIZE,
        );
        let mut point_lights_pos_rad = [[0.0_f32; 4]; crate::scene::world::MAX_POINT_LIGHTS];
        let mut point_lights_col_int = [[0.0_f32; 4]; crate::scene::world::MAX_POINT_LIGHTS];
        if scene.point_lights_enabled {
            for (i, (_h, pos, pl)) in scene
                .runtime
                .iter_point_lights()
                .take(crate::scene::world::MAX_POINT_LIGHTS)
                .enumerate()
            {
                point_lights_pos_rad[i] = [pos.x, pos.y, pos.z, pl.radius];
                point_lights_col_int[i] = [pl.color[0], pl.color[1], pl.color[2], pl.intensity];
            }
        }
        Self {
            cascade_view_proj: [
                mats[0].to_cols_array_2d(),
                mats[1].to_cols_array_2d(),
                mats[2].to_cols_array_2d(),
            ],
            cascade_splits_m: [
                CSM_SPLITS_M[0],
                CSM_SPLITS_M[1],
                CSM_SPLITS_M[2],
                CSM_MAP_SIZE as f32,
            ],
            point_lights_pos_rad,
            point_lights_col_int,
        }
    }
}

/// Computes texel-snapped orthographic cascade matrices in Vulkan depth `[0, 1]`.
pub fn compute_csm_matrices(
    camera: &FreeCamera,
    _aspect: f32,
    sun_dir: Vec3,
    splits: [f32; CSM_CASCADE_COUNT],
    map_size: u32,
) -> [Mat4; CSM_CASCADE_COUNT] {
    let dir = sun_dir.normalize_or_zero();
    let light_dir = if dir.length_squared() > 0.5 {
        dir
    } else {
        Vec3::Y
    };
    let up = if light_dir.y.abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };

    let base_view = Mat4::look_at_rh(light_dir, Vec3::ZERO, up);
    let base_inv = base_view.inverse();

    let mut out = [Mat4::IDENTITY; CSM_CASCADE_COUNT];
    let cam_fwd = camera.forward();
    let cam_pos = camera.position;

    for (i, &split_far) in splits.iter().enumerate() {
        let (radius, center_offset) = if i == 0 {
            (split_far * 0.78, split_far * 0.20)
        } else {
            (split_far * 0.68, split_far * 0.36)
        };
        let center = cam_pos + cam_fwd * center_offset;

        let world_units_per_texel = (radius * 2.0) / map_size as f32;
        let mut center_ls = base_view.transform_point3(center);
        center_ls.x = (center_ls.x / world_units_per_texel).floor() * world_units_per_texel;
        center_ls.y = (center_ls.y / world_units_per_texel).floor() * world_units_per_texel;

        let snapped_world_center = base_inv.transform_point3(center_ls);
        let final_view = Mat4::look_at_rh(
            snapped_world_center + light_dir * (radius * 2.5),
            snapped_world_center,
            up,
        );

        let mut proj = Mat4::orthographic_rh(-radius, radius, -radius, radius, 1.0, radius * 6.0);
        proj.y_axis.y = -proj.y_axis.y;
        out[i] = proj * final_view;
    }
    out
}

fn halton(mut index: u64, base: u64) -> f32 {
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    while index > 0 {
        f /= base as f32;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

/// 16-sample Halton `(2, 3)` sub-pixel jitter converted to Vulkan NDC offsets.
pub fn halton_jitter_ndc(frame_index: u64, width: u32, height: u32) -> [f32; 2] {
    let idx = (frame_index % 16) + 1;
    let jx = (halton(idx, 2) - 0.5) * 2.0 / width.max(1) as f32;
    let jy = (halton(idx, 3) - 0.5) * 2.0 / height.max(1) as f32;
    [jx, jy]
}

#[cfg(test)]
mod tests {
    use glam::Vec4;

    use super::*;

    #[test]
    fn frame_uniforms_matches_std140_layout() {
        assert_eq!(std::mem::size_of::<FrameUniforms>(), 400);
        assert_eq!(std::mem::align_of::<FrameUniforms>(), 4);
        assert_eq!(std::mem::size_of::<FrameUniforms>() % 16, 0);
    }

    #[test]
    fn atmosphere_uniforms_matches_std140_layout() {
        assert_eq!(std::mem::size_of::<AtmosphereUniforms>(), 128);
        assert_eq!(std::mem::align_of::<AtmosphereUniforms>(), 4);
        assert_eq!(std::mem::size_of::<AtmosphereUniforms>() % 16, 0);
    }

    #[test]
    fn atmosphere_uniforms_packs_fix_sky_sh_flag() {
        let mut scene = SceneState::new(7);
        scene.fix_sky_sh = true;
        let on = AtmosphereUniforms::from_scene(&scene);
        assert_ne!((on.radii_km[2] as u32) & 1024, 0);

        scene.fix_sky_sh = false;
        let off = AtmosphereUniforms::from_scene(&scene);
        assert_eq!((off.radii_km[2] as u32) & 1024, 0);
    }

    #[test]
    fn terrain_uniforms_matches_std140_layout() {
        assert_eq!(std::mem::size_of::<TerrainUniforms>(), 48);
        assert_eq!(std::mem::align_of::<TerrainUniforms>(), 4);
        assert_eq!(std::mem::size_of::<TerrainUniforms>() % 16, 0);
    }

    #[test]
    fn shadow_uniforms_matches_std140_layout() {
        assert_eq!(std::mem::size_of::<ShadowUniforms>(), 464);
        assert_eq!(std::mem::align_of::<ShadowUniforms>(), 4);
        assert_eq!(std::mem::size_of::<ShadowUniforms>() % 16, 0);
    }

    #[test]
    fn csm_matrices_and_halton_jitter_are_finite_and_bounded() {
        let scene = SceneState::new(7);
        let shadow = ShadowUniforms::from_scene(&scene, 1920, 1080);
        for mat in shadow.cascade_view_proj {
            for col in mat {
                for v in col {
                    assert!(v.is_finite());
                }
            }
        }
        let j = halton_jitter_ndc(3, 1920, 1080);
        assert!(j[0].abs() < 0.01 && j[1].abs() < 0.01);
    }

    #[test]
    fn csm_texel_snapping_locks_grid_across_sub_texel_camera_motion() {
        let mut cam = FreeCamera::default();
        let sun_dir = Vec3::new(0.4, 0.7, -0.5).normalize();
        let mats_a = compute_csm_matrices(&cam, 16.0 / 9.0, sun_dir, CSM_SPLITS_M, CSM_MAP_SIZE);
        cam.position += Vec3::new(0.37, 0.11, -0.29);
        let mats_b = compute_csm_matrices(&cam, 16.0 / 9.0, sun_dir, CSM_SPLITS_M, CSM_MAP_SIZE);

        let anchor = Vec3::new(12.0, 260.0, -35.0);
        let half_res = CSM_MAP_SIZE as f32 * 0.5;
        for i in 0..CSM_CASCADE_COUNT {
            let pa = mats_a[i].project_point3(anchor);
            let pb = mats_b[i].project_point3(anchor);
            let dtx = (pb.x - pa.x) * half_res;
            let dty = (pb.y - pa.y) * half_res;
            assert!(
                (dtx - dtx.round()).abs() < 1e-2,
                "cascade {i} fractional X texel drift: {dtx}"
            );
            assert!(
                (dty - dty.round()).abs() < 1e-2,
                "cascade {i} fractional Y texel drift: {dty}"
            );
        }
    }

    #[test]
    fn frame_uniforms_from_default_scene_is_finite() {
        let scene = SceneState::new(7);
        let u = FrameUniforms::from_scene(&scene, 1920, 1080);
        for v in u.camera_pos_and_near {
            assert!(v.is_finite());
        }
        for v in u.sun_dir_and_intensity {
            assert!(v.is_finite());
        }
        for col in u.view_proj {
            for v in col {
                assert!(v.is_finite());
            }
        }
    }

    #[test]
    fn inv_view_proj_center_ray_matches_camera_forward() {
        let scene = SceneState::new(7);
        let u = FrameUniforms::from_scene(&scene, 1920, 1080);
        let inv_vp = Mat4::from_cols_array_2d(&u.inv_view_proj);
        let world_pt = inv_vp * Vec4::new(0.0, 0.0, 0.5, 1.0);
        let world_pos = world_pt.truncate() / world_pt.w;
        let ray_dir = (world_pos - scene.camera.position).normalize();
        assert!(ray_dir.dot(scene.camera.forward()) > 0.999);
    }

    #[test]
    fn shadow_light_switches_to_moon_at_night() {
        let mut scene = SceneState::new(7);
        scene.set_time_of_day(7.55);
        let day_l = active_shadow_light_dir(scene.sun.direction());
        assert!((day_l - scene.sun.direction().normalize()).length() < 1e-4);

        scene.set_time_of_day(23.5);
        let night_l = active_shadow_light_dir(scene.sun.direction());
        assert!(night_l.y > 0.0);
        assert!((night_l + scene.sun.direction().normalize()).length() < 1e-4);
    }
}
