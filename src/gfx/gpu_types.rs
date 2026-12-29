//! std140-aligned GPU uniform structures mirroring `shaders/common/frame_constants.glsl`.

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
        let proj = scene.camera.projection_matrix(aspect);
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
                0.0,
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_uniforms_matches_std140_layout() {
        assert_eq!(std::mem::size_of::<FrameUniforms>(), 304);
        assert_eq!(std::mem::align_of::<FrameUniforms>(), 4);
        assert_eq!(std::mem::size_of::<FrameUniforms>() % 16, 0);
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
}
