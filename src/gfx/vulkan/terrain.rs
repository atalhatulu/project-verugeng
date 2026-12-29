//! Procedural eroded heightmap + 6-ring Geometry Clipmap terrain system.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::{create_compute_pipeline, create_shader_module};
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier};
use crate::scene::terrain::TerrainHeightField;

pub const HEIGHTMAP_RES: u32 = 1024;
const RING_GRID_HALF: i32 = 64; // 128 x 128 cells per ring.
const INNER_HOLE_HALF: i32 = 32; // Hollow interior matches next finer ring.

const HEIGHTMAP_COMP_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/heightmap.comp.spv"
));
const ERODE_COMP_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/terrain/erode.comp.spv"));
const NORMAL_WEAR_COMP_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/normal_wear.comp.spv"
));
const CLIPMAP_VERT_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/clipmap.vert.spv"
));
const CLIPMAP_FRAG_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/clipmap.frag.spv"
));

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TerrainPush {
    ring_origin_xz: [f32; 2],
    cell_size: f32,
    ring_index: u32,
    ring_half_extent: f32,
    morph_start: f32,
    _pad: [f32; 2],
}

pub struct TerrainSystem {
    heightmap_a: GpuImage,
    heightmap_b: GpuImage,
    normal_wear: GpuImage,
    sampler: vk::Sampler,

    vertex_buffer: GpuBuffer,
    solid_index_buffer: GpuBuffer,
    solid_index_count: u32,
    ring_index_buffer: GpuBuffer,
    ring_index_count: u32,

    pool: vk::DescriptorPool,
    heightmap_set_layout: vk::DescriptorSetLayout,
    heightmap_pipeline_layout: vk::PipelineLayout,
    heightmap_pipeline: vk::Pipeline,
    heightmap_set: vk::DescriptorSet,

    erode_set_layout: vk::DescriptorSetLayout,
    erode_pipeline_layout: vk::PipelineLayout,
    erode_pipeline: vk::Pipeline,
    erode_sets: [vk::DescriptorSet; 2],

    normal_set_layout: vk::DescriptorSetLayout,
    normal_pipeline_layout: vk::PipelineLayout,
    normal_pipeline: vk::Pipeline,
    normal_set: vk::DescriptorSet,

    draw_set_layout: vk::DescriptorSetLayout,
    draw_pipeline_layout: vk::PipelineLayout,
    pub draw_pipeline: vk::Pipeline,
    draw_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    hdr_format: vk::Format,
    depth_format: vk::Format,

    final_height_is_b: bool,
    ring_count: u32,
    base_cell_size_m: f32,
    world_size_m: f32,
}

impl TerrainSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        terrain_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
        hdr_format: vk::Format,
        depth_format: vk::Format,
        ring_count: u32,
        base_cell_size_m: f32,
        world_size_m: f32,
    ) -> Result<Self, EngineError> {
        let hm_extent = vk::Extent2D {
            width: HEIGHTMAP_RES,
            height: HEIGHTMAP_RES,
        };
        let hm_usage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC;

        let heightmap_a = GpuImage::new(
            device,
            allocator,
            budget,
            "terrain_heightmap_a",
            hm_extent,
            vk::Format::R32_SFLOAT,
            hm_usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Terrain,
        )?;
        let heightmap_b = GpuImage::new(
            device,
            allocator,
            budget,
            "terrain_heightmap_b",
            hm_extent,
            vk::Format::R32_SFLOAT,
            hm_usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Terrain,
        )?;
        let normal_wear = GpuImage::new(
            device,
            allocator,
            budget,
            "terrain_normal_wear",
            hm_extent,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Terrain,
        )?;

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        let sampler = unsafe { device.create_sampler(&sampler_info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create terrain sampler failed: {e}")))?;

        let (verts, solid_idx, ring_idx) = build_clipmap_mesh(RING_GRID_HALF, INNER_HOLE_HALF);
        let vertex_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "clipmap_vertices",
            std::mem::size_of_val(verts.as_slice()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            VramCategory::Terrain,
        )?;
        let solid_index_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "clipmap_solid_indices",
            std::mem::size_of_val(solid_idx.as_slice()) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            VramCategory::Terrain,
        )?;
        let ring_index_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "clipmap_ring_indices",
            std::mem::size_of_val(ring_idx.as_slice()) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            VramCategory::Terrain,
        )?;

        let mut vertex_buffer = vertex_buffer;
        let mut solid_index_buffer = solid_index_buffer;
        let mut ring_index_buffer = ring_index_buffer;
        vertex_buffer.write_slice(&verts)?;
        solid_index_buffer.write_slice(&solid_idx)?;
        ring_index_buffer.write_slice(&ring_idx)?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 16,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 12,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 16,
            },
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(8)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create terrain desc pool failed: {e}")))?;

        let heightmap_set_layout = create_set_layout(
            device,
            &[
                binding(
                    0,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    2,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let heightmap_pipeline_layout = create_pipe_layout(device, heightmap_set_layout, &[])?;
        let heightmap_pipeline =
            create_compute_pipeline(device, heightmap_pipeline_layout, HEIGHTMAP_COMP_SPV)?;

        let erode_set_layout = create_set_layout(
            device,
            &[
                binding(
                    0,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    1,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    2,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let erode_pipeline_layout = create_pipe_layout(device, erode_set_layout, &[])?;
        let erode_pipeline =
            create_compute_pipeline(device, erode_pipeline_layout, ERODE_COMP_SPV)?;

        let normal_set_layout = create_set_layout(
            device,
            &[
                binding(
                    0,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    1,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    2,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let normal_pipeline_layout = create_pipe_layout(device, normal_set_layout, &[])?;
        let normal_pipeline =
            create_compute_pipeline(device, normal_pipeline_layout, NORMAL_WEAR_COMP_SPV)?;

        let draw_set_layout = create_set_layout(
            device,
            &[
                binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    1,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    2,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    3,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::VERTEX,
                ),
                binding(
                    4,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    5,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    6,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
            ],
        )?;
        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: std::mem::size_of::<TerrainPush>() as u32,
        }];
        let draw_pipeline_layout = create_pipe_layout(device, draw_set_layout, &push_ranges)?;
        let draw_pipeline = create_clipmap_pipeline(
            device,
            draw_pipeline_layout,
            CLIPMAP_VERT_SPV,
            CLIPMAP_FRAG_SPV,
            hdr_format,
            depth_format,
        )?;

        let heightmap_set = alloc_set(device, pool, heightmap_set_layout)?;
        let erode_sets = [
            alloc_set(device, pool, erode_set_layout)?,
            alloc_set(device, pool, erode_set_layout)?,
        ];
        let normal_set = alloc_set(device, pool, normal_set_layout)?;
        let draw_sets = [
            alloc_set(device, pool, draw_set_layout)?,
            alloc_set(device, pool, draw_set_layout)?,
        ];

        let sys = Self {
            heightmap_a,
            heightmap_b,
            normal_wear,
            sampler,
            vertex_buffer,
            solid_index_buffer,
            solid_index_count: solid_idx.len() as u32,
            ring_index_buffer,
            ring_index_count: ring_idx.len() as u32,
            pool,
            heightmap_set_layout,
            heightmap_pipeline_layout,
            heightmap_pipeline,
            heightmap_set,
            erode_set_layout,
            erode_pipeline_layout,
            erode_pipeline,
            erode_sets,
            normal_set_layout,
            normal_pipeline_layout,
            normal_pipeline,
            normal_set,
            draw_set_layout,
            draw_pipeline_layout,
            draw_pipeline,
            draw_sets,
            hdr_format,
            depth_format,
            final_height_is_b: false,
            ring_count,
            base_cell_size_m,
            world_size_m,
        };

        sys.write_descriptors(
            device,
            frame_ubos,
            atmo_ubos,
            terrain_ubos,
            transmittance_view,
            sky_view_view,
            sky_sampler,
        );
        Ok(sys)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_descriptors(
        &self,
        device: &ash::Device,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        terrain_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
    ) {
        let t_ubo_0 = [vk::DescriptorBufferInfo::default()
            .buffer(terrain_ubos[0].buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let hm_a_store = [vk::DescriptorImageInfo::default()
            .image_view(self.heightmap_a.view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let hm_b_store = [vk::DescriptorImageInfo::default()
            .image_view(self.heightmap_b.view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let nw_store = [vk::DescriptorImageInfo::default()
            .image_view(self.normal_wear.view)
            .image_layout(vk::ImageLayout::GENERAL)];

        let writes_init = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.heightmap_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_a_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.heightmap_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&t_ubo_0),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[0])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_a_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[0])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_b_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[0])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&t_ubo_0),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[1])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_b_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[1])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_a_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[1])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&t_ubo_0),
            vk::WriteDescriptorSet::default()
                .dst_set(self.normal_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_a_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.normal_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&nw_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.normal_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&t_ubo_0),
        ];
        unsafe { device.update_descriptor_sets(&writes_init, &[]) };

        let hm_sample = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(self.heightmap_a.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let nw_sample = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(self.normal_wear.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let trans_sample = [vk::DescriptorImageInfo::default()
            .sampler(sky_sampler)
            .image_view(transmittance_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let sky_sample = [vk::DescriptorImageInfo::default()
            .sampler(sky_sampler)
            .image_view(sky_view_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];

        for i in 0..FRAMES_IN_FLIGHT {
            let f_buf = [vk::DescriptorBufferInfo::default()
                .buffer(frame_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let a_buf = [vk::DescriptorBufferInfo::default()
                .buffer(atmo_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let t_buf = [vk::DescriptorBufferInfo::default()
                .buffer(terrain_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];

            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&f_buf),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&a_buf),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&t_buf),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&hm_sample),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&nw_sample),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(5)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&trans_sample),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(6)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&sky_sample),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
    }

    /// Runs one-time GPU heightmap generation, static thermal erosion, normal/wear bake,
    /// and a single startup readback for walking/jumping ground contact.
    pub fn generate_and_readback_heights(
        &mut self,
        device: &ash::Device,
        queue: vk::Queue,
        command_pool: vk::CommandPool,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        erosion_iterations: u32,
    ) -> Result<TerrainHeightField, EngineError> {
        let byte_count = (HEIGHTMAP_RES as u64) * (HEIGHTMAP_RES as u64) * 4;
        let mut readback = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "terrain_height_readback_staging",
            byte_count,
            vk::BufferUsageFlags::TRANSFER_DST,
            VramCategory::Misc,
        )?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| EngineError::Vulkan(format!("alloc init cmd failed: {e}")))?[0];

        unsafe {
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| EngineError::Vulkan(format!("begin init cmd failed: {e}")))?;
        }

        let groups = HEIGHTMAP_RES.div_ceil(8);
        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_a.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_b.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        cmd_image_barrier(
            device,
            cmd,
            self.normal_wear.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );

        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.heightmap_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.heightmap_pipeline_layout,
                0,
                &[self.heightmap_set],
                &[],
            );
            device.cmd_dispatch(cmd, groups, groups, 1);
        }

        let mut src_is_a = true;
        // Keep even iteration count so final result always lands in heightmap_a.
        let iters = if erosion_iterations.is_multiple_of(2) {
            erosion_iterations
        } else {
            erosion_iterations + 1
        };

        for _ in 0..iters {
            let (src_img, dst_img, set_idx) = if src_is_a {
                (self.heightmap_a.image, self.heightmap_b.image, 0)
            } else {
                (self.heightmap_b.image, self.heightmap_a.image, 1)
            };
            cmd_image_barrier(
                device,
                cmd,
                src_img,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            );
            cmd_image_barrier(
                device,
                cmd,
                dst_img,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.erode_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.erode_pipeline_layout,
                    0,
                    &[self.erode_sets[set_idx]],
                    &[],
                );
                device.cmd_dispatch(cmd, groups, groups, 1);
            }
            src_is_a = !src_is_a;
        }
        self.final_height_is_b = !src_is_a;

        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_a.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ,
        );
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.normal_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.normal_pipeline_layout,
                0,
                &[self.normal_set],
                &[],
            );
            device.cmd_dispatch(cmd, groups, groups, 1);
        }

        // Copy heightmap_a to staging buffer for one-time CPU readback.
        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_a.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        let region = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: HEIGHTMAP_RES,
                height: HEIGHTMAP_RES,
                depth: 1,
            })];
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd,
                self.heightmap_a.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                &region,
            );
        }

        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_a.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
            vk::PipelineStageFlags2::VERTEX_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        cmd_image_barrier(
            device,
            cmd,
            self.normal_wear.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        unsafe {
            device
                .end_command_buffer(cmd)
                .map_err(|e| EngineError::Vulkan(format!("end init cmd failed: {e}")))?;
            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| EngineError::Vulkan(format!("create init fence failed: {e}")))?;
            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
            device
                .queue_submit2(queue, &submit, fence)
                .map_err(|e| EngineError::Vulkan(format!("init queue_submit2 failed: {e}")))?;
            device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| EngineError::Vulkan(format!("wait init fence failed: {e}")))?;
            device.destroy_fence(fence, None);
            device.free_command_buffers(command_pool, &[cmd]);
        }

        let samples: Vec<f32> =
            readback.read_slice_f32((HEIGHTMAP_RES * HEIGHTMAP_RES) as usize)?;
        readback.destroy(device, allocator, budget);

        Ok(TerrainHeightField::from_samples(
            HEIGHTMAP_RES,
            self.world_size_m,
            samples,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_terrain(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        hdr_image: &GpuImage,
        depth_image: &GpuImage,
        camera_xz: [f32; 2],
        draw_enabled: bool,
    ) {
        let color_att = [vk::RenderingAttachmentInfo::default()
            .image_view(hdr_image.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            })];
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(depth_image.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            });
        let rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: hdr_image.extent,
            })
            .layer_count(1)
            .color_attachments(&color_att)
            .depth_attachment(&depth_att);

        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: hdr_image.extent.width as f32,
            height: hdr_image.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: hdr_image.extent,
        }];

        unsafe {
            device.cmd_begin_rendering(cmd, &rendering);
            device.cmd_set_viewport(cmd, 0, &viewport);
            device.cmd_set_scissor(cmd, 0, &scissor);

            if draw_enabled {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.draw_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.draw_pipeline_layout,
                    0,
                    &[self.draw_sets[frame_idx]],
                    &[],
                );
                device.cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer.buffer], &[0]);

                for ring in 0..self.ring_count {
                    let cell_size = self.base_cell_size_m * (1u32 << ring) as f32;
                    let snap = cell_size * 2.0;
                    let origin_x = (camera_xz[0] / snap).floor() * snap;
                    let origin_z = (camera_xz[1] / snap).floor() * snap;
                    let half_ext = RING_GRID_HALF as f32 * cell_size;
                    let push = TerrainPush {
                        ring_origin_xz: [origin_x, origin_z],
                        cell_size,
                        ring_index: ring,
                        ring_half_extent: half_ext,
                        morph_start: half_ext * 0.80,
                        _pad: [0.0; 2],
                    };
                    device.cmd_push_constants(
                        cmd,
                        self.draw_pipeline_layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    if ring == 0 {
                        device.cmd_bind_index_buffer(
                            cmd,
                            self.solid_index_buffer.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        device.cmd_draw_indexed(cmd, self.solid_index_count, 1, 0, 0, 0);
                    } else {
                        device.cmd_bind_index_buffer(
                            cmd,
                            self.ring_index_buffer.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        device.cmd_draw_indexed(cmd, self.ring_index_count, 1, 0, 0, 0);
                    }
                }
            }

            device.cmd_end_rendering(cmd);
        }
    }

    pub fn create_draw_pipeline_from_spv(
        &self,
        device: &ash::Device,
        vert_spv: &[u8],
        frag_spv: &[u8],
    ) -> Result<vk::Pipeline, EngineError> {
        create_clipmap_pipeline(
            device,
            self.draw_pipeline_layout,
            vert_spv,
            frag_spv,
            self.hdr_format,
            self.depth_format,
        )
    }

    pub fn swap_draw_pipeline(&mut self, new_pipeline: vk::Pipeline) -> vk::Pipeline {
        std::mem::replace(&mut self.draw_pipeline, new_pipeline)
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        unsafe {
            device.destroy_pipeline(self.draw_pipeline, None);
            device.destroy_pipeline_layout(self.draw_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.draw_set_layout, None);

            device.destroy_pipeline(self.normal_pipeline, None);
            device.destroy_pipeline_layout(self.normal_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.normal_set_layout, None);

            device.destroy_pipeline(self.erode_pipeline, None);
            device.destroy_pipeline_layout(self.erode_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.erode_set_layout, None);

            device.destroy_pipeline(self.heightmap_pipeline, None);
            device.destroy_pipeline_layout(self.heightmap_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.heightmap_set_layout, None);

            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.sampler, None);
        }
        self.ring_index_buffer.destroy(device, allocator, budget);
        self.solid_index_buffer.destroy(device, allocator, budget);
        self.vertex_buffer.destroy(device, allocator, budget);
        self.normal_wear.destroy(device, allocator, budget);
        self.heightmap_b.destroy(device, allocator, budget);
        self.heightmap_a.destroy(device, allocator, budget);
    }
}

fn build_clipmap_mesh(half: i32, hole_half: i32) -> (Vec<[f32; 2]>, Vec<u32>, Vec<u32>) {
    let side = (half * 2 + 1) as usize;
    let mut verts = Vec::with_capacity(side * side);
    for z in -half..=half {
        for x in -half..=half {
            verts.push([x as f32, z as f32]);
        }
    }

    let cells = (half * 2) as usize;
    let mut solid = Vec::with_capacity(cells * cells * 6);
    let mut ring = Vec::with_capacity(cells * cells * 6);
    for z in -half..half {
        for x in -half..half {
            let i00 = ((z + half) as usize * side + (x + half) as usize) as u32;
            let i10 = i00 + 1;
            let i01 = i00 + side as u32;
            let i11 = i01 + 1;
            let tris = [i00, i01, i10, i10, i01, i11];
            solid.extend_from_slice(&tris);

            let inside_hole = x >= -hole_half && x < hole_half && z >= -hole_half && z < hole_half;
            if !inside_hole {
                ring.extend_from_slice(&tris);
            }
        }
    }
    (verts, solid, ring)
}

fn create_clipmap_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert_spv: &[u8],
    frag_spv: &[u8],
    color_format: vk::Format,
    depth_format: vk::Format,
) -> Result<vk::Pipeline, EngineError> {
    let vert_module = create_shader_module(device, vert_spv)?;
    let frag_module = create_shader_module(device, frag_spv)?;

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_module)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_module)
            .name(c"main"),
    ];

    let binding_desc = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: std::mem::size_of::<[f32; 2]>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attr_desc = [vk::VertexInputAttributeDescription {
        location: 0,
        binding: 0,
        format: vk::Format::R32G32_SFLOAT,
        offset: 0,
    }];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_desc);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [color_format];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(depth_format);

    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info)];

    let result =
        unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) };
    unsafe {
        device.destroy_shader_module(vert_module, None);
        device.destroy_shader_module(frag_module, None);
    }
    result
        .map(|p| p[0])
        .map_err(|(_, e)| EngineError::Vulkan(format!("create clipmap pipeline failed: {e}")))
}

fn binding(
    idx: u32,
    ty: vk::DescriptorType,
    stage_flags: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(idx)
        .descriptor_type(ty)
        .descriptor_count(1)
        .stage_flags(stage_flags)
}

fn create_set_layout(
    device: &ash::Device,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
) -> Result<vk::DescriptorSetLayout, EngineError> {
    unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create terrain set layout failed: {e}")))
}

fn create_pipe_layout(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
    push_ranges: &[vk::PushConstantRange],
) -> Result<vk::PipelineLayout, EngineError> {
    let layouts = [set_layout];
    unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts)
                .push_constant_ranges(push_ranges),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create terrain pipe layout failed: {e}")))
}

fn alloc_set(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
) -> Result<vk::DescriptorSet, EngineError> {
    let layouts = [layout];
    unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts),
        )
    }
    .map(|v| v[0])
    .map_err(|e| EngineError::Vulkan(format!("alloc terrain desc set failed: {e}")))
}
