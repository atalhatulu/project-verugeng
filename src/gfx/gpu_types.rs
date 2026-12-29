//! std140-aligned GPU uniform structures mirroring `shaders/common/*.glsl`.

use bytemuck::{Pod, Zeroable};

use crate::scene::world::SceneState;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub camera_pos_and_near: [f32; 4],
    pub sun_dir_and_intensity: [f32; 4],
    pub resolution_and_time: [f32; 4],
}

impl FrameUniforms {
    pub fn from_scene(scene: &SceneState, width: u32, height: u32) -> Self {
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let view = scene.camera.view_matrix();
        let mut proj = scene.camera.projection_matrix(aspect);
        // Vulkan clip-space has Y pointing downward.
        proj.y_axis.y = -proj.y_axis.y;
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();
        let sun_dir = scene.sun.direction();

        Self {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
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
        }
    }
}

/// std140 uniform matching `shaders/common/atmosphere_constants.glsl` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AtmosphereUniforms {
    pub rayleigh_scattering_and_scale: [f32; 4],
    pub mie_scattering_and_scale: [f32; 4],
    pub ozone_absorption_and_g: [f32; 4],
    pub ground_albedo_and_exposure: [f32; 4],
    pub radii_km: [f32; 4],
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
            radii_km: [a.planet_radius_km, a.atmosphere_radius_km, 0.0, 0.0],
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
            detail_params: [420.0, 145.0, 0.30, 0.0],
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec4};

    use super::*;

    #[test]
    fn frame_uniforms_matches_std140_layout() {
        assert_eq!(std::mem::size_of::<FrameUniforms>(), 304);
        assert_eq!(std::mem::align_of::<FrameUniforms>(), 4);
        assert_eq!(std::mem::size_of::<FrameUniforms>() % 16, 0);
    }

    #[test]
    fn atmosphere_uniforms_matches_std140_layout() {
        assert_eq!(std::mem::size_of::<AtmosphereUniforms>(), 80);
        assert_eq!(std::mem::align_of::<AtmosphereUniforms>(), 4);
        assert_eq!(std::mem::size_of::<AtmosphereUniforms>() % 16, 0);
    }

    #[test]
    fn terrain_uniforms_matches_std140_layout() {
        assert_eq!(std::mem::size_of::<TerrainUniforms>(), 48);
        assert_eq!(std::mem::align_of::<TerrainUniforms>(), 4);
        assert_eq!(std::mem::size_of::<TerrainUniforms>() % 16, 0);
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
}
