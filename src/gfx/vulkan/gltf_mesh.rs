//! Minimal instanced glTF 2.0 / GLB Vulkan renderer with alpha cutout, CSM shadows, LOD, and impostors.

use std::path::{Path, PathBuf};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::gltf_loader::{GltfMaterialData, GltfModelData, GltfVertex, load_gltf_node};
use crate::gfx::gpu_types::{CSM_CASCADE_COUNT, CSM_MAP_SIZE};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::create_shader_module;
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier, cmd_image_barrier_range};

const GLTF_VERT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/mesh/gltf.vert.spv"));
const GLTF_FRAG_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/mesh/gltf.frag.spv"));
const GLTF_SHADOW_VERT_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/mesh/gltf_shadow.vert.spv"
));
const GLTF_SHADOW_FRAG_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/mesh/gltf_shadow.frag.spv"
));

const TARGET_TREE_HEIGHT_M: f32 = 12.2;
const LOD0_DIST_M: f32 = 25.0;
const LOD1_DIST_M: f32 = 75.0;
const MAX_GLTF_INSTANCES: usize = 2048;

#[derive(Clone, Debug)]
pub struct GltfBenchConfig {
    pub raw_path: Option<PathBuf>,
    pub use_lod: bool,
    pub lineup: bool,
    pub force_lod: Option<u32>,
    pub count: usize,
}

impl GltfBenchConfig {
    pub fn is_active(&self) -> bool {
        self.raw_path.is_some() || self.use_lod || self.lineup
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GltfInstance {
    pos_scale: [f32; 4],
    yaw_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GltfPush {
    base_color_factor: [f32; 4],
    alpha_cutoff: f32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GltfShadowPush {
    alpha_cutoff: f32,
    cascade_index: u32,
    _pad0: u32,
    _pad1: u32,
}

struct GpuGltfPrim {
    vb: GpuBuffer,
    ib: GpuBuffer,
    index_count: u32,
    mat_idx: usize,
}

struct GpuGltfMat {
    tex: GpuImage,
    set: vk::DescriptorSet,
    base_color_factor: [f32; 4],
    alpha_cutoff: f32,
}

struct GpuGltfMesh {
    prims: Vec<GpuGltfPrim>,
    mats: Vec<GpuGltfMat>,
    norm_scale: f32,
    y_offset: f32,
    #[allow(dead_code)]
    triangle_count: u32,
}

impl GpuGltfMesh {
    fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        for p in &mut self.prims {
            p.vb.destroy(device, allocator, budget);
            p.ib.destroy(device, allocator, budget);
        }
        for m in &mut self.mats {
            m.tex.destroy(device, allocator, budget);
        }
    }
}

pub struct GltfMeshSystem {
    pool: vk::DescriptorPool,
    scene_set_layout: vk::DescriptorSetLayout,
    mat_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    shadow_pipeline_layout: vk::PipelineLayout,
    draw_pipeline: vk::Pipeline,
    shadow_pipeline: vk::Pipeline,
    scene_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    mat_sampler: vk::Sampler,

    ground_vb: GpuBuffer,
    ground_ib: GpuBuffer,
    ground_inst: GpuBuffer,
    ground_mat_tex: GpuImage,
    ground_mat_set: vk::DescriptorSet,

    inst_bufs: [GpuBuffer; 3], // [lod0/raw, lod1, impostor]
    inst_counts: [u32; 3],
    /// Reused per-LOD staging vectors so updating instances allocates nothing per frame.
    bucket_scratch: [Vec<GltfInstance>; 3],
    base_positions: Vec<[f32; 3]>,
    base_yaws: Vec<f32>,
    lod_mode: bool,
    lineup_mode: bool,
    force_lod: Option<u32>,
    logged_counts: bool,

    meshes: [Option<GpuGltfMesh>; 3], // [raw or lod0, lod1, impostor]
}

impl GltfMeshSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        queue: vk::Queue,
        command_pool: vk::CommandPool,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        hdr_format: vk::Format,
        depth_format: vk::Format,
        frame_buffers: &[vk::Buffer; FRAMES_IN_FLIGHT],
        atmo_buffers: &[vk::Buffer; FRAMES_IN_FLIGHT],
        shadow_buffers: &[vk::Buffer; FRAMES_IN_FLIGHT],
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
        csm_view: vk::ImageView,
        csm_sampler: vk::Sampler,
        sky_sh_buffer: vk::Buffer,
        config: &GltfBenchConfig,
    ) -> Result<Self, EngineError> {
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: (FRAMES_IN_FLIGHT as u32) * 3,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: (FRAMES_IN_FLIGHT as u32) * 3 + 32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: FRAMES_IN_FLIGHT as u32,
            },
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(FRAMES_IN_FLIGHT as u32 + 32)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("gltf desc pool: {e}")))?;

        let scene_bindings = [
            desc_binding(
                0,
                vk::DescriptorType::UNIFORM_BUFFER,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            ),
            desc_binding(
                1,
                vk::DescriptorType::UNIFORM_BUFFER,
                vk::ShaderStageFlags::FRAGMENT,
            ),
            desc_binding(
                7,
                vk::DescriptorType::UNIFORM_BUFFER,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            ),
            desc_binding(
                3,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::ShaderStageFlags::FRAGMENT,
            ),
            desc_binding(
                4,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::ShaderStageFlags::FRAGMENT,
            ),
            desc_binding(
                5,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::ShaderStageFlags::FRAGMENT,
            ),
            desc_binding(
                6,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::ShaderStageFlags::FRAGMENT,
            ),
        ];
        let scene_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&scene_bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("gltf scene layout: {e}")))?;

        let mat_bindings = [desc_binding(
            0,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::ShaderStageFlags::FRAGMENT,
        )];
        let mat_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&mat_bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("gltf mat layout: {e}")))?;

        let set_layouts = [scene_set_layout, mat_set_layout];
        let push_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<GltfPush>() as u32,
        }];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_range),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("gltf pipe layout: {e}")))?;

        let shadow_push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<GltfShadowPush>() as u32,
        }];
        let shadow_pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&shadow_push),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("gltf shadow pipe layout: {e}")))?;

        let draw_pipeline =
            create_draw_pipeline(device, pipeline_layout, hdr_format, depth_format)?;
        let shadow_pipeline = create_shadow_pipeline(device, shadow_pipeline_layout, depth_format)?;

        let scene_layouts = [scene_set_layout; FRAMES_IN_FLIGHT];
        let scene_sets_vec = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&scene_layouts),
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("gltf scene sets: {e}")))?;
        let scene_sets = [scene_sets_vec[0], scene_sets_vec[1]];

        for i in 0..FRAMES_IN_FLIGHT {
            let f_info = [vk::DescriptorBufferInfo {
                buffer: frame_buffers[i],
                offset: 0,
                range: vk::WHOLE_SIZE,
            }];
            let a_info = [vk::DescriptorBufferInfo {
                buffer: atmo_buffers[i],
                offset: 0,
                range: vk::WHOLE_SIZE,
            }];
            let s_info = [vk::DescriptorBufferInfo {
                buffer: shadow_buffers[i],
                offset: 0,
                range: vk::WHOLE_SIZE,
            }];
            let t_info = [vk::DescriptorImageInfo {
                sampler: sky_sampler,
                image_view: transmittance_view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let sv_info = [vk::DescriptorImageInfo {
                sampler: sky_sampler,
                image_view: sky_view_view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let csm_info = [vk::DescriptorImageInfo {
                sampler: csm_sampler,
                image_view: csm_view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let sh_info = [vk::DescriptorBufferInfo {
                buffer: sky_sh_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            }];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(scene_sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&f_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(scene_sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&a_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(scene_sets[i])
                    .dst_binding(7)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&s_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(scene_sets[i])
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&t_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(scene_sets[i])
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&sv_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(scene_sets[i])
                    .dst_binding(5)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&csm_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(scene_sets[i])
                    .dst_binding(6)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&sh_info),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }

        let mat_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::REPEAT),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("gltf sampler: {e}")))?;

        let (ground_vb, ground_ib, ground_inst) = create_ground_buffers(device, allocator, budget)?;
        let (ground_mat_tex, ground_mat_set) = upload_rgba_material(
            device,
            queue,
            command_pool,
            allocator,
            budget,
            pool,
            mat_set_layout,
            mat_sampler,
            &[255, 255, 255, 255],
            1,
            1,
            "gltf_ground_white",
        )?;

        let inst_bytes = (MAX_GLTF_INSTANCES * std::mem::size_of::<GltfInstance>()) as u64;
        let inst_bufs = [
            GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "gltf_inst_0",
                inst_bytes,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                VramCategory::Misc,
            )?,
            GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "gltf_inst_1",
                inst_bytes,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                VramCategory::Misc,
            )?,
            GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "gltf_inst_2",
                inst_bytes,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                VramCategory::Misc,
            )?,
        ];

        let count = config.count.clamp(1, MAX_GLTF_INSTANCES);
        let (base_positions, base_yaws) = build_instance_layout(count);

        let mut meshes: [Option<GpuGltfMesh>; 3] = [None, None, None];
        if config.lineup {
            let raw_path = Path::new("assets/models/fir_sapling/fir_sapling_1k.gltf");
            let lod0_path = Path::new("assets/models/fir_sapling/fir_sapling_a_lod0_20k.glb");
            let lod1_path = Path::new("assets/models/fir_sapling/fir_sapling_a_lod1_4k.glb");
            let m_raw = load_gltf_node(raw_path, Some(0))?;
            let m0 = load_gltf_node(lod0_path, None)?;
            let m1 = load_gltf_node(lod1_path, None)?;
            meshes[0] = Some(upload_gltf_model(
                device,
                queue,
                command_pool,
                allocator,
                budget,
                pool,
                mat_set_layout,
                mat_sampler,
                &m_raw,
                "fir_lineup_raw",
            )?);
            meshes[1] = Some(upload_gltf_model(
                device,
                queue,
                command_pool,
                allocator,
                budget,
                pool,
                mat_set_layout,
                mat_sampler,
                &m0,
                "fir_lineup_lod0",
            )?);
            meshes[2] = Some(upload_gltf_model(
                device,
                queue,
                command_pool,
                allocator,
                budget,
                pool,
                mat_set_layout,
                mat_sampler,
                &m1,
                "fir_lineup_lod1",
            )?);
        } else if config.use_lod {
            let lod0_path = Path::new("assets/models/fir_sapling/fir_sapling_a_lod0_20k.glb");
            let lod1_path = Path::new("assets/models/fir_sapling/fir_sapling_a_lod1_4k.glb");
            let imp_path = Path::new("assets/models/fir_sapling/fir_sapling_impostor.png");
            let m0 = load_gltf_node(lod0_path, None)?;
            let m1 = load_gltf_node(lod1_path, None)?;
            meshes[0] = Some(upload_gltf_model(
                device,
                queue,
                command_pool,
                allocator,
                budget,
                pool,
                mat_set_layout,
                mat_sampler,
                &m0,
                "fir_lod0",
            )?);
            meshes[1] = Some(upload_gltf_model(
                device,
                queue,
                command_pool,
                allocator,
                budget,
                pool,
                mat_set_layout,
                mat_sampler,
                &m1,
                "fir_lod1",
            )?);
            meshes[2] = Some(build_impostor_mesh(
                device,
                queue,
                command_pool,
                allocator,
                budget,
                pool,
                mat_set_layout,
                mat_sampler,
                imp_path,
            )?);
        } else if let Some(ref p) = config.raw_path {
            let m = load_gltf_node(p, Some(0))?;
            meshes[0] = Some(upload_gltf_model(
                device,
                queue,
                command_pool,
                allocator,
                budget,
                pool,
                mat_set_layout,
                mat_sampler,
                &m,
                "fir_raw",
            )?);
        }

        Ok(Self {
            pool,
            scene_set_layout,
            mat_set_layout,
            pipeline_layout,
            shadow_pipeline_layout,
            draw_pipeline,
            shadow_pipeline,
            scene_sets,
            mat_sampler,
            ground_vb,
            ground_ib,
            ground_inst,
            ground_mat_tex,
            ground_mat_set,
            inst_bufs,
            inst_counts: [0; 3],
            bucket_scratch: [Vec::new(), Vec::new(), Vec::new()],
            base_positions,
            base_yaws,
            lod_mode: config.use_lod,
            lineup_mode: config.lineup,
            force_lod: config.force_lod,
            logged_counts: false,
            meshes,
        })
    }

    pub fn is_active(&self) -> bool {
        self.meshes[0].is_some()
    }

    pub fn is_lineup(&self) -> bool {
        self.lineup_mode
    }

    pub fn update_instances(&mut self, cam_pos: [f32; 3]) {
        if !self.is_active() {
            self.inst_counts = [0; 3];
            return;
        }
        let mut buckets = std::mem::take(&mut self.bucket_scratch);
        for bucket in &mut buckets {
            bucket.clear();
        }
        if self.lineup_mode {
            let xs = [-6.0_f32, 0.0_f32, 6.0_f32];
            for (b, &x) in xs.iter().enumerate() {
                if let Some(ref mesh) = self.meshes[b] {
                    buckets[b].push(GltfInstance {
                        pos_scale: [x, mesh.y_offset, 0.0, mesh.norm_scale],
                        yaw_pad: [0.0; 4],
                    });
                }
            }
        } else {
            for (i, &pos) in self.base_positions.iter().enumerate() {
                let dx = pos[0] - cam_pos[0];
                let dy = (pos[1] + TARGET_TREE_HEIGHT_M * 0.5) - cam_pos[1];
                let dz = pos[2] - cam_pos[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let bucket = if !self.lod_mode {
                    0
                } else if let Some(f) = self.force_lod {
                    (f as usize).min(2)
                } else if dist < LOD0_DIST_M {
                    0
                } else if dist < LOD1_DIST_M {
                    1
                } else {
                    2
                };
                if let Some(ref mesh) = self.meshes[bucket] {
                    buckets[bucket].push(GltfInstance {
                        pos_scale: [pos[0], pos[1] + mesh.y_offset, pos[2], mesh.norm_scale],
                        yaw_pad: [self.base_yaws[i], 0.0, 0.0, 0.0],
                    });
                }
            }
        }
        for b in 0..3 {
            self.inst_counts[b] = buckets[b].len() as u32;
            if !buckets[b].is_empty() {
                let _ = self.inst_bufs[b].write_slice(&buckets[b]);
            }
        }
        self.bucket_scratch = buckets;
        if !self.logged_counts {
            self.logged_counts = true;
            let total = self.inst_counts[0] + self.inst_counts[1] + self.inst_counts[2];
            log::info!(
                "glTF bench stats: total={} (LOD0/raw={}, LOD1={}, impostor={}), shadows=ON (3 CSM cascades)",
                total,
                self.inst_counts[0],
                self.inst_counts[1],
                self.inst_counts[2],
            );
        }
    }

    pub fn record_shadows(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        csm_map: &GpuImage,
    ) {
        if !self.is_active() {
            return;
        }
        cmd_image_barrier_range(
            device,
            cmd,
            csm_map.image,
            vk::ImageAspectFlags::DEPTH,
            0,
            1,
            0,
            CSM_CASCADE_COUNT as u32,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::SHADER_SAMPLED_READ,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        );
        let vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: CSM_MAP_SIZE as f32,
            height: CSM_MAP_SIZE as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let sc = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: CSM_MAP_SIZE,
                height: CSM_MAP_SIZE,
            },
        }];
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.shadow_pipeline);
            device.cmd_set_viewport(cmd, 0, &vp);
            device.cmd_set_scissor(cmd, 0, &sc);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline_layout,
                0,
                &[self.scene_sets[frame_idx]],
                &[],
            );
            for (cascade, csm_layer_view) in csm_map
                .layer_views
                .iter()
                .enumerate()
                .take(CSM_CASCADE_COUNT)
            {
                let da = vk::RenderingAttachmentInfo::default()
                    .image_view(*csm_layer_view)
                    .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let ri = vk::RenderingInfo::default()
                    .render_area(sc[0])
                    .layer_count(1)
                    .depth_attachment(&da);
                device.cmd_begin_rendering(cmd, &ri);
                for b in 0..3 {
                    let count = self.inst_counts[b];
                    if count == 0 {
                        continue;
                    }
                    let Some(ref mesh) = self.meshes[b] else {
                        continue;
                    };
                    for prim in &mesh.prims {
                        let mat = &mesh.mats[prim.mat_idx];
                        let push = GltfShadowPush {
                            alpha_cutoff: mat.alpha_cutoff,
                            cascade_index: cascade as u32,
                            _pad0: 0,
                            _pad1: 0,
                        };
                        device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.shadow_pipeline_layout,
                            1,
                            &[mat.set],
                            &[],
                        );
                        device.cmd_push_constants(
                            cmd,
                            self.shadow_pipeline_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&push),
                        );
                        device.cmd_bind_vertex_buffers(
                            cmd,
                            0,
                            &[prim.vb.buffer, self.inst_bufs[b].buffer],
                            &[0, 0],
                        );
                        device.cmd_bind_index_buffer(cmd, prim.ib.buffer, 0, vk::IndexType::UINT32);
                        device.cmd_draw_indexed(cmd, prim.index_count, count, 0, 0, 0);
                    }
                }
                device.cmd_end_rendering(cmd);
            }
        }
        cmd_image_barrier_range(
            device,
            cmd,
            csm_map.image,
            vk::ImageAspectFlags::DEPTH,
            0,
            1,
            0,
            CSM_CASCADE_COUNT as u32,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS,
            vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
        );
    }

    pub fn record_draw(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        hdr_image: &GpuImage,
        depth_image: &GpuImage,
    ) {
        if !self.is_active() {
            return;
        }
        let color_att = [vk::RenderingAttachmentInfo::default()
            .image_view(hdr_image.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(depth_image.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: hdr_image.extent.width,
                height: hdr_image.extent.height,
            },
        };
        let vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: hdr_image.extent.width as f32,
            height: hdr_image.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let ri = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(&color_att)
            .depth_attachment(&depth_att);

        unsafe {
            device.cmd_begin_rendering(cmd, &ri);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.draw_pipeline);
            device.cmd_set_viewport(cmd, 0, &vp);
            device.cmd_set_scissor(cmd, 0, &[render_area]);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[self.scene_sets[frame_idx]],
                &[],
            );

            // Shadow-receiving flat ground plane at y = 0.
            let g_push = GltfPush {
                base_color_factor: [1.0, 1.0, 1.0, 1.0],
                alpha_cutoff: 0.0,
                flags: 1,
                _pad0: 0,
                _pad1: 0,
            };
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                1,
                &[self.ground_mat_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&g_push),
            );
            device.cmd_bind_vertex_buffers(
                cmd,
                0,
                &[self.ground_vb.buffer, self.ground_inst.buffer],
                &[0, 0],
            );
            device.cmd_bind_index_buffer(cmd, self.ground_ib.buffer, 0, vk::IndexType::UINT32);
            device.cmd_draw_indexed(cmd, 6, 1, 0, 0, 0);

            for b in 0..3 {
                let count = self.inst_counts[b];
                if count == 0 {
                    continue;
                }
                let Some(ref mesh) = self.meshes[b] else {
                    continue;
                };
                for prim in &mesh.prims {
                    let mat = &mesh.mats[prim.mat_idx];
                    let push = GltfPush {
                        base_color_factor: mat.base_color_factor,
                        alpha_cutoff: mat.alpha_cutoff,
                        flags: 0,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        1,
                        &[mat.set],
                        &[],
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.pipeline_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    device.cmd_bind_vertex_buffers(
                        cmd,
                        0,
                        &[prim.vb.buffer, self.inst_bufs[b].buffer],
                        &[0, 0],
                    );
                    device.cmd_bind_index_buffer(cmd, prim.ib.buffer, 0, vk::IndexType::UINT32);
                    device.cmd_draw_indexed(cmd, prim.index_count, count, 0, 0, 0);
                }
            }
            device.cmd_end_rendering(cmd);
        }
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        for m in &mut self.meshes {
            if let Some(mut mesh) = m.take() {
                mesh.destroy(device, allocator, budget);
            }
        }
        for b in &mut self.inst_bufs {
            b.destroy(device, allocator, budget);
        }
        self.ground_vb.destroy(device, allocator, budget);
        self.ground_ib.destroy(device, allocator, budget);
        self.ground_inst.destroy(device, allocator, budget);
        self.ground_mat_tex.destroy(device, allocator, budget);
        unsafe {
            device.destroy_sampler(self.mat_sampler, None);
            device.destroy_pipeline(self.draw_pipeline, None);
            device.destroy_pipeline(self.shadow_pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.scene_set_layout, None);
            device.destroy_descriptor_set_layout(self.mat_set_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
        }
    }
}

fn desc_binding(
    binding: u32,
    ty: vk::DescriptorType,
    stages: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(ty)
        .descriptor_count(1)
        .stage_flags(stages)
}

fn build_instance_layout(count: usize) -> (Vec<[f32; 3]>, Vec<f32>) {
    let mut positions = Vec::with_capacity(count);
    let mut yaws = Vec::with_capacity(count);
    if count == 1 {
        positions.push([4.5, 0.0, 0.0]);
        yaws.push(0.0);
        return (positions, yaws);
    }
    let side = (count as f32).sqrt().ceil() as usize;
    let spacing = 7.5_f32;
    let half = (side as f32 - 1.0) * 0.5;
    for i in 0..count {
        let gx = (i % side) as f32 - half;
        let gz = (i / side) as f32 - half;
        positions.push([gx * spacing + 4.5, 0.0, gz * spacing]);
        yaws.push((i as f32) * std::f32::consts::GOLDEN_RATIO * std::f32::consts::TAU);
    }
    (positions, yaws)
}

fn create_ground_buffers(
    device: &ash::Device,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
) -> Result<(GpuBuffer, GpuBuffer, GpuBuffer), EngineError> {
    let s = 200.0_f32;
    let verts = [
        GltfVertex {
            pos: [-s, 0.0, -s],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
        },
        GltfVertex {
            pos: [s, 0.0, -s],
            normal: [0.0, 1.0, 0.0],
            uv: [1.0, 0.0],
        },
        GltfVertex {
            pos: [s, 0.0, s],
            normal: [0.0, 1.0, 0.0],
            uv: [1.0, 1.0],
        },
        GltfVertex {
            pos: [-s, 0.0, s],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 1.0],
        },
    ];
    let indices: [u32; 6] = [0, 2, 1, 0, 3, 2];
    let inst = [GltfInstance {
        pos_scale: [0.0, 0.0, 0.0, 1.0],
        yaw_pad: [0.0; 4],
    }];
    let mut vb = GpuBuffer::new_host_visible(
        device,
        allocator,
        budget,
        "gltf_ground_vb",
        std::mem::size_of_val(&verts) as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        VramCategory::Misc,
    )?;
    vb.write_slice(&verts)?;
    let mut ib = GpuBuffer::new_host_visible(
        device,
        allocator,
        budget,
        "gltf_ground_ib",
        std::mem::size_of_val(&indices) as u64,
        vk::BufferUsageFlags::INDEX_BUFFER,
        VramCategory::Misc,
    )?;
    ib.write_slice(&indices)?;
    let mut inst_buf = GpuBuffer::new_host_visible(
        device,
        allocator,
        budget,
        "gltf_ground_inst",
        std::mem::size_of_val(&inst) as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        VramCategory::Misc,
    )?;
    inst_buf.write_slice(&inst)?;
    Ok((vb, ib, inst_buf))
}

#[allow(clippy::too_many_arguments)]
fn upload_gltf_model(
    device: &ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    pool: vk::DescriptorPool,
    mat_layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    model: &GltfModelData,
    label: &str,
) -> Result<GpuGltfMesh, EngineError> {
    let mut mats = Vec::with_capacity(model.materials.len());
    for (mi, m) in model.materials.iter().enumerate() {
        mats.push(upload_material_data(
            device,
            queue,
            command_pool,
            allocator,
            budget,
            pool,
            mat_layout,
            sampler,
            m,
            &format!("{label}_m{mi}"),
        )?);
    }
    let mut prims = Vec::with_capacity(model.primitives.len());
    for (pi, p) in model.primitives.iter().enumerate() {
        let mut vb = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            &format!("{label}_vb{pi}"),
            std::mem::size_of_val(p.vertices.as_slice()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            VramCategory::Misc,
        )?;
        vb.write_slice(&p.vertices)?;
        let mut ib = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            &format!("{label}_ib{pi}"),
            std::mem::size_of_val(p.indices.as_slice()) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            VramCategory::Misc,
        )?;
        ib.write_slice(&p.indices)?;
        prims.push(GpuGltfPrim {
            vb,
            ib,
            index_count: p.indices.len() as u32,
            mat_idx: p.material_index.min(mats.len() - 1),
        });
    }
    let norm_scale = TARGET_TREE_HEIGHT_M / model.height();
    let y_offset = -model.min_bounds[1] * norm_scale;
    Ok(GpuGltfMesh {
        prims,
        mats,
        norm_scale,
        y_offset,
        triangle_count: model.triangle_count,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_impostor_mesh(
    device: &ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    pool: vk::DescriptorPool,
    mat_layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    png_path: &Path,
) -> Result<GpuGltfMesh, EngineError> {
    let img = image::open(png_path)
        .map_err(|e| EngineError::Vulkan(format!("impostor {}: {e}", png_path.display())))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    let (tex, set) = upload_rgba_material(
        device,
        queue,
        command_pool,
        allocator,
        budget,
        pool,
        mat_layout,
        sampler,
        img.as_raw(),
        w,
        h,
        "fir_impostor",
    )?;
    // Two crossed quads (4 triangles) matching TARGET_TREE_HEIGHT_M.
    let hw = TARGET_TREE_HEIGHT_M * 0.42;
    let th = TARGET_TREE_HEIGHT_M;
    let verts = [
        GltfVertex {
            pos: [-hw, 0.0, 0.0],
            normal: [0.0, 0.3, 1.0],
            uv: [0.0, 1.0],
        },
        GltfVertex {
            pos: [hw, 0.0, 0.0],
            normal: [0.0, 0.3, 1.0],
            uv: [1.0, 1.0],
        },
        GltfVertex {
            pos: [hw, th, 0.0],
            normal: [0.0, 0.3, 1.0],
            uv: [1.0, 0.0],
        },
        GltfVertex {
            pos: [-hw, th, 0.0],
            normal: [0.0, 0.3, 1.0],
            uv: [0.0, 0.0],
        },
        GltfVertex {
            pos: [0.0, 0.0, -hw],
            normal: [1.0, 0.3, 0.0],
            uv: [0.0, 1.0],
        },
        GltfVertex {
            pos: [0.0, 0.0, hw],
            normal: [1.0, 0.3, 0.0],
            uv: [1.0, 1.0],
        },
        GltfVertex {
            pos: [0.0, th, hw],
            normal: [1.0, 0.3, 0.0],
            uv: [1.0, 0.0],
        },
        GltfVertex {
            pos: [0.0, th, -hw],
            normal: [1.0, 0.3, 0.0],
            uv: [0.0, 0.0],
        },
    ];
    let indices: [u32; 12] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let mut vb = GpuBuffer::new_host_visible(
        device,
        allocator,
        budget,
        "fir_imp_vb",
        std::mem::size_of_val(&verts) as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        VramCategory::Misc,
    )?;
    vb.write_slice(&verts)?;
    let mut ib = GpuBuffer::new_host_visible(
        device,
        allocator,
        budget,
        "fir_imp_ib",
        std::mem::size_of_val(&indices) as u64,
        vk::BufferUsageFlags::INDEX_BUFFER,
        VramCategory::Misc,
    )?;
    ib.write_slice(&indices)?;
    Ok(GpuGltfMesh {
        prims: vec![GpuGltfPrim {
            vb,
            ib,
            index_count: 12,
            mat_idx: 0,
        }],
        mats: vec![GpuGltfMat {
            tex,
            set,
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            alpha_cutoff: 0.45,
        }],
        norm_scale: 1.0,
        y_offset: 0.0,
        triangle_count: 4,
    })
}

#[allow(clippy::too_many_arguments)]
fn upload_material_data(
    device: &ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    pool: vk::DescriptorPool,
    mat_layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    m: &GltfMaterialData,
    label: &str,
) -> Result<GpuGltfMat, EngineError> {
    let (tex, set) = upload_rgba_material(
        device,
        queue,
        command_pool,
        allocator,
        budget,
        pool,
        mat_layout,
        sampler,
        &m.base_color_rgba,
        m.tex_width,
        m.tex_height,
        label,
    )?;
    Ok(GpuGltfMat {
        tex,
        set,
        base_color_factor: m.base_color_factor,
        alpha_cutoff: m.alpha_cutoff,
    })
}

#[allow(clippy::too_many_arguments)]
fn upload_rgba_material(
    device: &ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    pool: vk::DescriptorPool,
    mat_layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    rgba: &[u8],
    width: u32,
    height: u32,
    label: &str,
) -> Result<(GpuImage, vk::DescriptorSet), EngineError> {
    let img = GpuImage::new(
        device,
        allocator,
        budget,
        label,
        vk::Extent2D { width, height },
        vk::Format::R8G8B8A8_SRGB,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageAspectFlags::COLOR,
        VramCategory::Misc,
    )?;
    let mut staging = GpuBuffer::new_host_visible(
        device,
        allocator,
        budget,
        &format!("{label}_stg"),
        rgba.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        VramCategory::Misc,
    )?;
    staging.write_slice(rgba)?;

    let cmd = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("gltf cmd alloc: {e}")))?[0];
    unsafe {
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| EngineError::Vulkan(format!("gltf cmd begin: {e}")))?;
        cmd_image_barrier(
            device,
            cmd,
            img.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })];
        device.cmd_copy_buffer_to_image(
            cmd,
            staging.buffer,
            img.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
        );
        cmd_image_barrier(
            device,
            cmd,
            img.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        device
            .end_command_buffer(cmd)
            .map_err(|e| EngineError::Vulkan(format!("gltf cmd end: {e}")))?;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        device
            .queue_submit(queue, &submit, vk::Fence::null())
            .map_err(|e| EngineError::Vulkan(format!("gltf upload submit: {e}")))?;
        device
            .queue_wait_idle(queue)
            .map_err(|e| EngineError::Vulkan(format!("gltf wait idle: {e}")))?;
        device.free_command_buffers(command_pool, &cmds);
    }
    staging.destroy(device, allocator, budget);

    let set = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&[mat_layout]),
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("gltf mat set: {e}")))?[0];
    let info = [vk::DescriptorImageInfo {
        sampler,
        image_view: img.view,
        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    }];
    let write = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .image_info(&info)];
    unsafe { device.update_descriptor_sets(&write, &[]) };

    Ok((img, set))
}

fn create_draw_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    hdr_format: vk::Format,
    depth_format: vk::Format,
) -> Result<vk::Pipeline, EngineError> {
    let vert = create_shader_module(device, GLTF_VERT_SPV)?;
    let frag = create_shader_module(device, GLTF_FRAG_SPV)?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];
    let bindings = [
        vk::VertexInputBindingDescription {
            binding: 0,
            stride: std::mem::size_of::<GltfVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        },
        vk::VertexInputBindingDescription {
            binding: 1,
            stride: std::mem::size_of::<GltfInstance>() as u32,
            input_rate: vk::VertexInputRate::INSTANCE,
        },
    ];
    let attrs = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 12,
        },
        vk::VertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 24,
        },
        vk::VertexInputAttributeDescription {
            location: 3,
            binding: 1,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 4,
            binding: 1,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 16,
        },
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let color_formats = [hdr_format];
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(depth_format);
    let ci = [vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering)
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(layout)];
    let pipe = unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &ci, None) }
        .map_err(|(_, e)| EngineError::Vulkan(format!("gltf draw pipe: {e}")))?[0];
    unsafe {
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
    }
    Ok(pipe)
}

fn create_shadow_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    depth_format: vk::Format,
) -> Result<vk::Pipeline, EngineError> {
    let vert = create_shader_module(device, GLTF_SHADOW_VERT_SPV)?;
    let frag = create_shader_module(device, GLTF_SHADOW_FRAG_SPV)?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];
    let bindings = [
        vk::VertexInputBindingDescription {
            binding: 0,
            stride: std::mem::size_of::<GltfVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        },
        vk::VertexInputBindingDescription {
            binding: 1,
            stride: std::mem::size_of::<GltfInstance>() as u32,
            input_rate: vk::VertexInputRate::INSTANCE,
        },
    ];
    // gltf_shadow.vert only reads position (0), uv (2) and the per-instance attributes (3, 4);
    // the normal attribute is not part of the shadow vertex stage.
    let attrs = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 24,
        },
        vk::VertexInputAttributeDescription {
            location: 3,
            binding: 1,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 4,
            binding: 1,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 16,
        },
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .depth_bias_enable(true)
        .depth_bias_constant_factor(1.5)
        .depth_bias_slope_factor(1.5)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&[]);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&[])
        .depth_attachment_format(depth_format);
    let ci = [vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering)
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(layout)];
    let pipe = unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &ci, None) }
        .map_err(|(_, e)| EngineError::Vulkan(format!("gltf shadow pipe: {e}")))?[0];
    unsafe {
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
    }
    Ok(pipe)
}
