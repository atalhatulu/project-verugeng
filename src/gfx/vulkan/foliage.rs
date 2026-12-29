//! GPU-scattered procedural alpine foliage & rocks drawn via `vkCmdDrawIndexedIndirectCount`.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::{create_compute_pipeline, create_shader_module};
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier};

const SCATTER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/foliage/scatter.comp.spv"
));
const FOLIAGE_VERT_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/foliage/foliage.vert.spv"
));
const FOLIAGE_FRAG_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/foliage/foliage.frag.spv"
));

pub const MAX_INSTANCES_PER_TYPE: u32 = 4096;
const ARCHETYPE_COUNT: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FoliageVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    color_sway: [f32; 4],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawIndexedIndirectCommand {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScatterPush {
    center_xz: [f32; 2],
    grid_spacing: f32,
    grid_side: u32,
    max_per_type: u32,
    archetype: u32,
}

pub struct FoliageSystem {
    vertex_buffer: GpuBuffer,
    index_buffer: GpuBuffer,
    instance_buffer: GpuBuffer,
    indirect_buffer: GpuBuffer,
    count_buffer: GpuBuffer,
    base_cmds: [DrawIndexedIndirectCommand; ARCHETYPE_COUNT],
    branch_tex: GpuImage,
    branch_sampler: vk::Sampler,
    bark_tex: GpuImage,
    bark_sampler: vk::Sampler,
    depth_sampler: vk::Sampler,

    pool: vk::DescriptorPool,
    scatter_layout: vk::DescriptorSetLayout,
    scatter_pipe_layout: vk::PipelineLayout,
    scatter_pipe: vk::Pipeline,
    scatter_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    draw_layout: vk::DescriptorSetLayout,
    draw_pipe_layout: vk::PipelineLayout,
    draw_pipe: vk::Pipeline,
    draw_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    hdr_format: vk::Format,
    depth_format: vk::Format,
}

impl FoliageSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        queue: vk::Queue,
        command_pool: vk::CommandPool,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        hdr_format: vk::Format,
        depth_format: vk::Format,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        terrain_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        shadow_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        heightmap_view: vk::ImageView,
        normal_wear_view: vk::ImageView,
        terrain_sampler: vk::Sampler,
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
        csm_view: vk::ImageView,
        csm_sampler: vk::Sampler,
        froxel_view: vk::ImageView,
        post_sampler: vk::Sampler,
        weather_view: vk::ImageView,
        weather_sampler: vk::Sampler,
        depth_view: vk::ImageView,
    ) -> Result<Self, EngineError> {
        let (verts, indices, base_cmds) = build_procedural_meshes();

        let mut vertex_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "foliage_vertices",
            std::mem::size_of_val(verts.as_slice()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            VramCategory::Geometry,
        )?;
        vertex_buffer.write_slice(&verts)?;

        let mut index_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "foliage_indices",
            std::mem::size_of_val(indices.as_slice()) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            VramCategory::Geometry,
        )?;
        index_buffer.write_slice(&indices)?;

        let instance_bytes = (ARCHETYPE_COUNT as u64) * (MAX_INSTANCES_PER_TYPE as u64) * 32; // 2x vec4
        let instance_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "foliage_instances",
            instance_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            VramCategory::Geometry,
        )?;

        let mut indirect_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "foliage_indirect",
            std::mem::size_of_val(&base_cmds) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST,
            VramCategory::Geometry,
        )?;
        indirect_buffer.write_slice(&base_cmds)?;

        let mut count_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "foliage_draw_count",
            4,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST,
            VramCategory::Geometry,
        )?;
        count_buffer.write_slice(&[ARCHETYPE_COUNT as u32])?;

        let pixels = build_spruce_branch_texture();
        let branch_extent = vk::Extent2D {
            width: 512,
            height: 512,
        };
        let branch_tex = GpuImage::new(
            device,
            allocator,
            budget,
            "spruce_branch_tex",
            branch_extent,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Geometry,
        )?;
        let mut staging = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "spruce_branch_staging",
            pixels.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            VramCategory::Geometry,
        )?;
        staging.write_slice(&pixels)?;

        let upload_cmd = unsafe {
            device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| EngineError::Vulkan(format!("alloc branch upload cmd failed: {e}")))?
                [0]
        };
        unsafe {
            device
                .begin_command_buffer(
                    upload_cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| EngineError::Vulkan(format!("begin branch upload cmd failed: {e}")))?;
        }
        cmd_image_barrier(
            device,
            upload_cmd,
            branch_tex.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let region = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width: branch_extent.width,
                height: branch_extent.height,
                depth: 1,
            })];
        unsafe {
            device.cmd_copy_buffer_to_image(
                upload_cmd,
                staging.buffer,
                branch_tex.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );
        }
        cmd_image_barrier(
            device,
            upload_cmd,
            branch_tex.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );
        unsafe {
            device
                .end_command_buffer(upload_cmd)
                .map_err(|e| EngineError::Vulkan(format!("end branch upload cmd failed: {e}")))?;
            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| {
                    EngineError::Vulkan(format!("create branch upload fence failed: {e}"))
                })?;
            let cmds = [upload_cmd];
            let submits = [vk::SubmitInfo::default().command_buffers(&cmds)];
            device
                .queue_submit(queue, &submits, fence)
                .map_err(|e| EngineError::Vulkan(format!("submit branch upload failed: {e}")))?;
            device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| {
                    EngineError::Vulkan(format!("wait branch upload fence failed: {e}"))
                })?;
            device.destroy_fence(fence, None);
            device.free_command_buffers(command_pool, &cmds);
        }
        staging.destroy(device, allocator, budget);

        let branch_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create branch sampler failed: {e}")))?;

        let bark_pixels = build_spruce_bark_texture();
        let bark_extent = vk::Extent2D {
            width: 256,
            height: 512,
        };
        let bark_tex = GpuImage::new(
            device,
            allocator,
            budget,
            "spruce_bark_tex",
            bark_extent,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Geometry,
        )?;
        let mut bark_staging = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "spruce_bark_staging",
            bark_pixels.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            VramCategory::Geometry,
        )?;
        bark_staging.write_slice(&bark_pixels)?;

        let bark_upload_cmd = unsafe {
            device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| EngineError::Vulkan(format!("alloc bark upload cmd failed: {e}")))?[0]
        };
        unsafe {
            device
                .begin_command_buffer(
                    bark_upload_cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| EngineError::Vulkan(format!("begin bark upload cmd failed: {e}")))?;
        }
        cmd_image_barrier(
            device,
            bark_upload_cmd,
            bark_tex.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let bark_region = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width: bark_extent.width,
                height: bark_extent.height,
                depth: 1,
            })];
        unsafe {
            device.cmd_copy_buffer_to_image(
                bark_upload_cmd,
                bark_staging.buffer,
                bark_tex.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &bark_region,
            );
        }
        cmd_image_barrier(
            device,
            bark_upload_cmd,
            bark_tex.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );
        unsafe {
            device
                .end_command_buffer(bark_upload_cmd)
                .map_err(|e| EngineError::Vulkan(format!("end bark upload cmd failed: {e}")))?;
            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| {
                    EngineError::Vulkan(format!("create bark upload fence failed: {e}"))
                })?;
            let cmds = [bark_upload_cmd];
            let submits = [vk::SubmitInfo::default().command_buffers(&cmds)];
            device
                .queue_submit(queue, &submits, fence)
                .map_err(|e| EngineError::Vulkan(format!("submit bark upload failed: {e}")))?;
            device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| EngineError::Vulkan(format!("wait bark upload fence failed: {e}")))?;
            device.destroy_fence(fence, None);
            device.free_command_buffers(command_pool, &cmds);
        }
        bark_staging.destroy(device, allocator, budget);

        let bark_sampler = unsafe {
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
        .map_err(|e| EngineError::Vulkan(format!("create bark sampler failed: {e}")))?;

        let depth_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create foliage depth sampler failed: {e}")))?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 16,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 12,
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
        .map_err(|e| EngineError::Vulkan(format!("create foliage desc pool failed: {e}")))?;

        let c = vk::ShaderStageFlags::COMPUTE;
        let vf = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let f = vk::ShaderStageFlags::FRAGMENT;
        let v = vk::ShaderStageFlags::VERTEX;

        let scatter_layout = create_layout(
            device,
            &[
                b_desc(0, vk::DescriptorType::UNIFORM_BUFFER, c),
                b_desc(2, vk::DescriptorType::UNIFORM_BUFFER, c),
                b_desc(3, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, c),
                b_desc(4, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, c),
                b_desc(5, vk::DescriptorType::STORAGE_BUFFER, c),
                b_desc(6, vk::DescriptorType::STORAGE_BUFFER, c),
                b_desc(7, vk::DescriptorType::STORAGE_BUFFER, c),
                b_desc(8, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, c),
            ],
        )?;
        let scatter_pipe_layout = create_pipe_layout(
            device,
            scatter_layout,
            &[vk::PushConstantRange {
                stage_flags: c,
                offset: 0,
                size: std::mem::size_of::<ScatterPush>() as u32,
            }],
        )?;
        let scatter_pipe = create_compute_pipeline(device, scatter_pipe_layout, SCATTER_SPV)?;

        let draw_layout = create_layout(
            device,
            &[
                b_desc(0, vk::DescriptorType::UNIFORM_BUFFER, vf),
                b_desc(1, vk::DescriptorType::UNIFORM_BUFFER, f),
                b_desc(5, vk::DescriptorType::STORAGE_BUFFER, v),
                b_desc(7, vk::DescriptorType::UNIFORM_BUFFER, f),
                b_desc(8, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(9, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(10, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(11, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(12, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(13, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(14, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
            ],
        )?;
        let draw_pipe_layout = create_pipe_layout(device, draw_layout, &[])?;
        let draw_pipe = create_foliage_pipeline(
            device,
            draw_pipe_layout,
            FOLIAGE_VERT_SPV,
            FOLIAGE_FRAG_SPV,
            hdr_format,
            depth_format,
        )?;

        let scatter_sets = [
            alloc_set(device, pool, scatter_layout)?,
            alloc_set(device, pool, scatter_layout)?,
        ];
        let draw_sets = [
            alloc_set(device, pool, draw_layout)?,
            alloc_set(device, pool, draw_layout)?,
        ];

        let hm_info = [img_info(terrain_sampler, heightmap_view)];
        let nw_info = [img_info(terrain_sampler, normal_wear_view)];
        let inst_info = [buf_info(instance_buffer.buffer)];
        let ind_info = [buf_info(indirect_buffer.buffer)];
        let cnt_info = [buf_info(count_buffer.buffer)];
        let trans_info = [img_info(sky_sampler, transmittance_view)];
        let sky_info = [img_info(sky_sampler, sky_view_view)];
        let csm_info = [img_info(csm_sampler, csm_view)];
        let frox_info = [img_info(post_sampler, froxel_view)];
        let weather_info = [img_info(weather_sampler, weather_view)];
        let branch_info = [img_info(branch_sampler, branch_tex.view)];
        let bark_info = [img_info(bark_sampler, bark_tex.view)];
        let depth_info = [vk::DescriptorImageInfo {
            sampler: depth_sampler,
            image_view: depth_view,
            image_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        }];

        for i in 0..FRAMES_IN_FLIGHT {
            let f_buf = [buf_info(frame_ubos[i].buffer)];
            let a_buf = [buf_info(atmo_ubos[i].buffer)];
            let t_buf = [buf_info(terrain_ubos[i].buffer)];
            let s_buf = [buf_info(shadow_ubos[i].buffer)];

            let sw = [
                w_ubo(scatter_sets[i], 0, &f_buf),
                w_ubo(scatter_sets[i], 2, &t_buf),
                w_samp(scatter_sets[i], 3, &hm_info),
                w_samp(scatter_sets[i], 4, &nw_info),
                w_ssbo(scatter_sets[i], 5, &inst_info),
                w_ssbo(scatter_sets[i], 6, &ind_info),
                w_ssbo(scatter_sets[i], 7, &cnt_info),
                w_samp(scatter_sets[i], 8, &depth_info),
                w_ubo(draw_sets[i], 0, &f_buf),
                w_ubo(draw_sets[i], 1, &a_buf),
                w_ssbo(draw_sets[i], 5, &inst_info),
                w_ubo(draw_sets[i], 7, &s_buf),
                w_samp(draw_sets[i], 8, &trans_info),
                w_samp(draw_sets[i], 9, &sky_info),
                w_samp(draw_sets[i], 10, &csm_info),
                w_samp(draw_sets[i], 11, &frox_info),
                w_samp(draw_sets[i], 12, &weather_info),
                w_samp(draw_sets[i], 13, &branch_info),
                w_samp(draw_sets[i], 14, &bark_info),
            ];
            unsafe { device.update_descriptor_sets(&sw, &[]) };
        }

        Ok(Self {
            vertex_buffer,
            index_buffer,
            instance_buffer,
            indirect_buffer,
            count_buffer,
            base_cmds,
            branch_tex,
            branch_sampler,
            bark_tex,
            bark_sampler,
            depth_sampler,
            pool,
            scatter_layout,
            scatter_pipe_layout,
            scatter_pipe,
            scatter_sets,
            draw_layout,
            draw_pipe_layout,
            draw_pipe,
            draw_sets,
            hdr_format,
            depth_format,
        })
    }

    pub fn record_scatter(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        cam_xz: [f32; 2],
    ) {
        // Reset instanceCount fields while keeping index/vertex offsets intact.
        unsafe {
            device.cmd_update_buffer(
                cmd,
                self.indirect_buffer.buffer,
                0,
                bytemuck::cast_slice(&self.base_cmds),
            );
        }
        let reset_barrier = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
            .buffer(self.indirect_buffer.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&reset_barrier),
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.scatter_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.scatter_pipe_layout,
                0,
                &[self.scatter_sets[frame_idx]],
                &[],
            );
        }

        // (archetype, grid_spacing_m, grid_side)
        let passes = [
            (0u32, 11.0_f32, 144u32),
            (6u32, 20.0_f32, 72u32),
            (7u32, 5.5_f32, 72u32),
        ];
        for (archetype, spacing, side) in passes {
            let push = ScatterPush {
                center_xz: cam_xz,
                grid_spacing: spacing,
                grid_side: side,
                max_per_type: MAX_INSTANCES_PER_TYPE,
                archetype,
            };
            let groups = (side * side).div_ceil(64);
            unsafe {
                device.cmd_push_constants(
                    cmd,
                    self.scatter_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_dispatch(cmd, groups, 1, 1);
            }
        }

        let barriers = [
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)
                .buffer(self.indirect_buffer.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE),
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)
                .buffer(self.count_buffer.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE),
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::VERTEX_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .buffer(self.instance_buffer.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE),
        ];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&barriers),
            );
        }
    }

    pub fn record_tree_lab(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        let mut cmds = self.base_cmds;
        for c in cmds.iter_mut() {
            c.instance_count = 0;
        }
        cmds[0].instance_count = 1;
        cmds[4].instance_count = 1;
        cmds[5].instance_count = 1;

        let draw_count: [u32; 1] = [ARCHETYPE_COUNT as u32];
        let showcase: [(usize, [f32; 8]); 3] = [
            (0, [-8.0, 0.0, 0.0, 1.0, 0.4, 0.0, 0.18, 0.0]),
            (4, [0.0, 0.0, 0.0, 1.0, 0.4, 4.0, 0.42, 0.0]),
            (5, [8.0, 0.0, 0.0, 1.0, 0.4, 5.0, 0.67, 0.0]),
        ];

        unsafe {
            device.cmd_update_buffer(
                cmd,
                self.indirect_buffer.buffer,
                0,
                bytemuck::cast_slice(&cmds),
            );
            device.cmd_update_buffer(
                cmd,
                self.count_buffer.buffer,
                0,
                bytemuck::cast_slice(&draw_count),
            );
            for (arch_idx, inst) in showcase {
                let offset = (arch_idx * MAX_INSTANCES_PER_TYPE as usize * 32) as u64;
                device.cmd_update_buffer(
                    cmd,
                    self.instance_buffer.buffer,
                    offset,
                    bytemuck::cast_slice(&inst),
                );
            }
        }

        let barriers = [
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)
                .buffer(self.indirect_buffer.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE),
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)
                .buffer(self.count_buffer.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE),
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::VERTEX_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .buffer(self.instance_buffer.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE),
        ];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&barriers),
            );
        }
    }

    pub fn record_foliage(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        hdr_image: &GpuImage,
        depth_image: &GpuImage,
    ) {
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
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.draw_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.draw_pipe_layout,
                0,
                &[self.draw_sets[frame_idx]],
                &[],
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer.buffer], &[0]);
            device.cmd_bind_index_buffer(cmd, self.index_buffer.buffer, 0, vk::IndexType::UINT32);
            device.cmd_draw_indexed_indirect_count(
                cmd,
                self.indirect_buffer.buffer,
                0,
                self.count_buffer.buffer,
                0,
                ARCHETYPE_COUNT as u32,
                std::mem::size_of::<DrawIndexedIndirectCommand>() as u32,
            );
            device.cmd_end_rendering(cmd);
        }
    }

    pub fn update_depth_view(&self, device: &ash::Device, depth_view: vk::ImageView) {
        let depth_info = [vk::DescriptorImageInfo {
            sampler: self.depth_sampler,
            image_view: depth_view,
            image_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        }];
        let writes = [
            w_samp(self.scatter_sets[0], 8, &depth_info),
            w_samp(self.scatter_sets[1], 8, &depth_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }

    pub fn reload_pipeline(
        &mut self,
        device: &ash::Device,
        vert_spv: &[u8],
        frag_spv: &[u8],
    ) -> Result<vk::Pipeline, EngineError> {
        let new_pipe = create_foliage_pipeline(
            device,
            self.draw_pipe_layout,
            vert_spv,
            frag_spv,
            self.hdr_format,
            self.depth_format,
        )?;
        Ok(std::mem::replace(&mut self.draw_pipe, new_pipe))
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        unsafe {
            device.destroy_pipeline(self.draw_pipe, None);
            device.destroy_pipeline_layout(self.draw_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.draw_layout, None);
            device.destroy_pipeline(self.scatter_pipe, None);
            device.destroy_pipeline_layout(self.scatter_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.scatter_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.depth_sampler, None);
            device.destroy_sampler(self.bark_sampler, None);
            device.destroy_sampler(self.branch_sampler, None);
        }
        self.bark_tex.destroy(device, allocator, budget);
        self.branch_tex.destroy(device, allocator, budget);
        self.count_buffer.destroy(device, allocator, budget);
        self.indirect_buffer.destroy(device, allocator, budget);
        self.instance_buffer.destroy(device, allocator, budget);
        self.index_buffer.destroy(device, allocator, budget);
        self.vertex_buffer.destroy(device, allocator, budget);
    }
}

#[allow(dead_code)]
struct SpruceVariant {
    height: f32,
    lean: [f32; 2],
    base_r: f32,
    tiers: usize,
    jitter: f32,
    green_tint: [f32; 3],
    seed_off: f32,
}

fn build_procedural_meshes() -> (
    Vec<FoliageVertex>,
    Vec<u32>,
    [DrawIndexedIndirectCommand; ARCHETYPE_COUNT],
) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    let variants = [
        // 0: Classic Tall Alpine
        SpruceVariant {
            height: 10.6,
            lean: [0.18, -0.10],
            base_r: 2.85,
            tiers: 12,
            jitter: 0.14,
            green_tint: [0.036, 0.088, 0.034],
            seed_off: 1.0,
        },
        // 1: Full Mature Broad
        SpruceVariant {
            height: 10.0,
            lean: [-0.14, 0.16],
            base_r: 3.20,
            tiers: 11,
            jitter: 0.18,
            green_tint: [0.032, 0.082, 0.032],
            seed_off: 2.7,
        },
        // 2: Wind-Sculpted Gnarled
        SpruceVariant {
            height: 9.5,
            lean: [0.36, -0.22],
            base_r: 2.65,
            tiers: 10,
            jitter: 0.28,
            green_tint: [0.038, 0.084, 0.030],
            seed_off: 4.3,
        },
        // 3: Slender Young Spruce
        SpruceVariant {
            height: 8.8,
            lean: [-0.08, -0.06],
            base_r: 2.25,
            tiers: 10,
            jitter: 0.12,
            green_tint: [0.044, 0.102, 0.038],
            seed_off: 6.1,
        },
    ];

    let mut cmds = [DrawIndexedIndirectCommand {
        index_count: 0,
        instance_count: 0,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    }; ARCHETYPE_COUNT];

    for (vi, var) in variants.iter().enumerate() {
        let fi = indices.len() as u32;
        push_spruce_variant(&mut verts, &mut indices, var);
        let ic = indices.len() as u32 - fi;
        cmds[vi] = DrawIndexedIndirectCommand {
            index_count: ic,
            instance_count: 0,
            first_index: fi,
            vertex_offset: 0,
            first_instance: (vi as u32) * MAX_INSTANCES_PER_TYPE,
        };
    }

    // 4: LOD1 Mid-distance Spruce
    let lod1_fi = indices.len() as u32;
    push_spruce_lod1(&mut verts, &mut indices);
    let lod1_ic = indices.len() as u32 - lod1_fi;
    cmds[4] = DrawIndexedIndirectCommand {
        index_count: lod1_ic,
        instance_count: 0,
        first_index: lod1_fi,
        vertex_offset: 0,
        first_instance: 4 * MAX_INSTANCES_PER_TYPE,
    };

    // 5: LOD2 Crossed-card Billboard Spruce
    let lod2_fi = indices.len() as u32;
    push_spruce_lod2_billboard(&mut verts, &mut indices);
    let lod2_ic = indices.len() as u32 - lod2_fi;
    cmds[5] = DrawIndexedIndirectCommand {
        index_count: lod2_ic,
        instance_count: 0,
        first_index: lod2_fi,
        vertex_offset: 0,
        first_instance: 5 * MAX_INSTANCES_PER_TYPE,
    };

    // 6: Procedural Boulder / Rock
    let rock_fi = indices.len() as u32;
    push_rock(&mut verts, &mut indices, 1.0, [0.16, 0.155, 0.145]);
    let rock_ic = indices.len() as u32 - rock_fi;
    cmds[6] = DrawIndexedIndirectCommand {
        index_count: rock_ic,
        instance_count: 0,
        first_index: rock_fi,
        vertex_offset: 0,
        first_instance: 6 * MAX_INSTANCES_PER_TYPE,
    };

    // 7: Alpine Grass Tuft (3 crossed blades)
    let grass_fi = indices.len() as u32;
    for angle in [0.0_f32, 1.047, 2.094] {
        push_grass_blade(&mut verts, &mut indices, angle, [0.09, 0.16, 0.045]);
    }
    let grass_ic = indices.len() as u32 - grass_fi;
    cmds[7] = DrawIndexedIndirectCommand {
        index_count: grass_ic,
        instance_count: 0,
        first_index: grass_fi,
        vertex_offset: 0,
        first_instance: 7 * MAX_INSTANCES_PER_TYPE,
    };

    (verts, indices, cmds)
}

fn variant_hash(seed: u32, a: u32, b: u32) -> f32 {
    let x = seed
        .wrapping_mul(747796405)
        .wrapping_add(a.wrapping_mul(73856093))
        .wrapping_add(b.wrapping_mul(19349663));
    let x = ((x >> ((x >> 28).wrapping_add(4))) ^ x).wrapping_mul(277803737);
    let x = (x >> 22) ^ x;
    (x % 1000) as f32 / 1000.0
}

fn build_spruce_branch_texture() -> Vec<u8> {
    const W: usize = 512;
    const H: usize = 512;
    let mut pixels = vec![0u8; W * H * 4];

    let blend_pixel = |buf: &mut [u8], x: i32, y: i32, rgb: [u8; 3], a: f32| {
        if x < 0 || y < 0 || x >= W as i32 || y >= H as i32 || a <= 0.001 {
            return;
        }
        let idx = (y as usize * W + x as usize) * 4;
        let alpha = a.clamp(0.0, 1.0);
        let src_a = (alpha * 255.0).round() as u8;
        if src_a >= buf[idx + 3] {
            buf[idx] = rgb[0];
            buf[idx + 1] = rgb[1];
            buf[idx + 2] = rgb[2];
            buf[idx + 3] = 255;
        }
    };

    let draw_segment = |buf: &mut [u8],
                        x0: f32,
                        y0: f32,
                        x1: f32,
                        y1: f32,
                        r0: f32,
                        r1: f32,
                        c0: [f32; 3],
                        c1: [f32; 3]| {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len_sq = dx * dx + dy * dy;
        if len_sq < 1e-4 {
            return;
        }
        let max_r = r0.max(r1) + 1.5;
        let min_x = (x0.min(x1) - max_r).floor() as i32;
        let max_x = (x0.max(x1) + max_r).ceil() as i32;
        let min_y = (y0.min(y1) - max_r).floor() as i32;
        let max_y = (y0.max(y1) + max_r).ceil() as i32;
        for py in min_y.max(0)..=max_y.min(H as i32 - 1) {
            for px in min_x.max(0)..=max_x.min(W as i32 - 1) {
                let fx = px as f32 + 0.5;
                let fy = py as f32 + 0.5;
                let t = (((fx - x0) * dx + (fy - y0) * dy) / len_sq).clamp(0.0, 1.0);
                let cx = x0 + dx * t;
                let cy = y0 + dy * t;
                let dist = ((fx - cx) * (fx - cx) + (fy - cy) * (fy - cy)).sqrt();
                let r = r0 + (r1 - r0) * t;
                let cov = (r + 0.75 - dist).clamp(0.0, 1.0);
                if cov > 0.05 {
                    let rgb = [
                        (c0[0] + (c1[0] - c0[0]) * t).round().clamp(0.0, 255.0) as u8,
                        (c0[1] + (c1[1] - c0[1]) * t).round().clamp(0.0, 255.0) as u8,
                        (c0[2] + (c1[2] - c0[2]) * t).round().clamp(0.0, 255.0) as u8,
                    ];
                    blend_pixel(buf, px, py, rgb, cov);
                }
            }
        }
    };

    let hash = |a: u32, b: u32| -> f32 {
        let mut x = a
            .wrapping_mul(374761393)
            .wrapping_add(b.wrapping_mul(668265263));
        x = (x ^ (x >> 13)).wrapping_mul(1274126177);
        x = x ^ (x >> 16);
        (x % 1000) as f32 / 1000.0
    };

    let needle_base = [36.0_f32, 68.0, 30.0];
    let needle_mid = [78.0_f32, 132.0, 54.0];
    let needle_tip = [112.0_f32, 166.0, 74.0];
    let bark = [92.0_f32, 62.0, 38.0];
    let bark_tip = [78.0_f32, 54.0, 34.0];

    let stem_x = W as f32 * 0.50;
    let stem_y0 = H as f32 * 0.02;
    let stem_y1 = H as f32 * 0.94;

    // 1. Central tapering woody stem
    draw_segment(
        &mut pixels,
        stem_x,
        stem_y0,
        stem_x,
        stem_y1,
        7.5,
        2.0,
        bark,
        bark_tip,
    );

    // 2. Needles radiating along the central stem
    let stem_needle_pairs = 52u32;
    for i in 0..stem_needle_pairs {
        let t = i as f32 / (stem_needle_pairs - 1) as f32;
        let ny = stem_y0 + (stem_y1 - stem_y0) * (0.04 + 0.94 * t);
        let taper = 1.0 - 0.55 * t.powf(1.2);
        for side in [-1.0_f32, 1.0_f32] {
            let h = hash(i, if side < 0.0 { 1 } else { 2 });
            let ang_deg = 28.0 + 34.0 * h;
            let ang = ang_deg.to_radians();
            let len = (24.0 + 26.0 * h) * taper;
            let nx1 = stem_x + side * ang.sin() * len;
            let ny1 = ny + ang.cos() * len;
            let c0 = [
                needle_base[0] * (0.85 + 0.25 * t),
                needle_base[1] * (0.85 + 0.25 * t),
                needle_base[2] * (0.85 + 0.25 * t),
            ];
            let c1 = [
                needle_mid[0] + (needle_tip[0] - needle_mid[0]) * (0.4 + 0.6 * t),
                needle_mid[1] + (needle_tip[1] - needle_mid[1]) * (0.4 + 0.6 * t),
                needle_mid[2] + (needle_tip[2] - needle_mid[2]) * (0.4 + 0.6 * t),
            ];
            draw_segment(&mut pixels, stem_x, ny, nx1, ny1, 2.2, 0.7, c0, c1);
        }
    }

    // 3. 12 alternating lateral woody twiglets + dense spruce needles
    let twig_count = 12u32;
    for ti in 0..twig_count {
        let t = ti as f32 / (twig_count - 1) as f32;
        let side = if ti % 2 == 0 { -1.0_f32 } else { 1.0_f32 };
        let h = hash(ti + 100, 7);
        let h2 = hash(ti + 200, 13);
        let root_y = stem_y0 + (stem_y1 - stem_y0) * (0.08 + 0.80 * t);
        let ang_deg = 38.0 + 14.0 * h;
        let ang = ang_deg.to_radians();
        let envelope = (1.0 - 0.72 * t.powf(1.05)) * (0.86 + 0.24 * h2);
        let twig_len = 195.0 * envelope;
        let tx1 = stem_x + side * ang.sin() * twig_len;
        let ty1 = root_y + ang.cos() * twig_len;
        let r0 = 3.8 * (1.0 - 0.55 * t);
        draw_segment(
            &mut pixels,
            stem_x,
            root_y,
            tx1,
            ty1,
            r0,
            1.1,
            bark,
            bark_tip,
        );

        let needles_per_side = (18.0 * envelope).round().max(8.0) as u32;
        for ni in 0..needles_per_side {
            let nt = ni as f32 / (needles_per_side - 1).max(1) as f32;
            let bx = stem_x + (tx1 - stem_x) * (0.06 + 0.92 * nt);
            let by = root_y + (ty1 - root_y) * (0.06 + 0.92 * nt);
            let ntaper = (1.0 - 0.62 * nt.powf(1.15)) * (0.78 + 0.35 * (1.0 - t * 0.5));
            for nside in [-1.0_f32, 1.0_f32] {
                let nh = hash(ti * 100 + ni, if nside < 0.0 { 3 } else { 4 });
                let n_ang = ang + nside * (28.0 + 34.0 * nh).to_radians();
                let nlen = (22.0 + 32.0 * nh) * ntaper;
                let nx1 = bx + side * n_ang.sin() * nlen;
                let ny1 = by + n_ang.cos() * nlen;
                let ao = 0.75 + 0.25 * nt;
                let c0 = [
                    needle_base[0] * ao,
                    needle_base[1] * ao,
                    needle_base[2] * ao,
                ];
                let c1 = [
                    needle_mid[0] + (needle_tip[0] - needle_mid[0]) * nt,
                    needle_mid[1] + (needle_tip[1] - needle_mid[1]) * nt,
                    needle_mid[2] + (needle_tip[2] - needle_mid[2]) * nt,
                ];
                draw_segment(&mut pixels, bx, by, nx1, ny1, 2.3, 0.75, c0, c1);
            }
        }
    }

    pixels
}

fn build_spruce_bark_texture() -> Vec<u8> {
    const W: usize = 256;
    const H: usize = 512;
    let mut pixels = vec![0u8; W * H * 4];

    let hash = |x: i32, y: i32, seed: u32| -> f32 {
        let mut h = (x as u32)
            .wrapping_mul(374761393)
            .wrapping_add((y as u32).wrapping_mul(668265263))
            .wrapping_add(seed.wrapping_mul(1442695041));
        h = (h ^ (h >> 13)).wrapping_mul(1274126177);
        h = h ^ (h >> 16);
        (h & 0xFFFF) as f32 / 65535.0
    };

    let tile_noise = |u: f32, v: f32, freq_u: i32, freq_v: i32, seed: u32| -> f32 {
        let x = u * freq_u as f32;
        let y = v * freq_v as f32;
        let ix = x.floor() as i32;
        let iy = y.floor() as i32;
        let fx = x - ix as f32;
        let fy = y - iy as f32;
        let sx = fx * fx * (3.0 - 2.0 * fx);
        let sy = fy * fy * (3.0 - 2.0 * fy);
        let x0 = ix.rem_euclid(freq_u);
        let x1 = (ix + 1).rem_euclid(freq_u);
        let y0 = iy.rem_euclid(freq_v);
        let y1 = (iy + 1).rem_euclid(freq_v);
        let n00 = hash(x0, y0, seed);
        let n10 = hash(x1, y0, seed);
        let n01 = hash(x0, y1, seed);
        let n11 = hash(x1, y1, seed);
        let nx0 = n00 + (n10 - n00) * sx;
        let nx1 = n01 + (n11 - n01) * sx;
        nx0 + (nx1 - nx0) * sy
    };

    for py in 0..H {
        let v = py as f32 / H as f32;
        for px in 0..W {
            let u = px as f32 / W as f32;

            // Layered vertical bark fissures
            let warp = (tile_noise(u, v, 6, 8, 11) - 0.5) * 0.08;
            let f1 = tile_noise(u + warp, v, 14, 4, 1);
            let f2 = tile_noise(u + warp * 0.5, v, 28, 8, 2);
            let f3 = tile_noise(u, v, 52, 18, 3);
            let fissure = (f1 * 0.55 + f2 * 0.30 + f3 * 0.15).clamp(0.0, 1.0);

            // Fine horizontal cracks breaking plates into scaly segments
            let h_crack = tile_noise(u, v, 8, 36, 5);
            let h_mask = if h_crack < 0.24 {
                (h_crack / 0.24).clamp(0.0, 1.0)
            } else {
                1.0
            };

            // Deep charcoal fissures vs scaly reddish-brown / grey-brown plates
            let ridge = (fissure * h_mask).clamp(0.0, 1.0);
            let plate_var = tile_noise(u, v, 10, 14, 7);
            let charcoal = [28.0_f32, 23.0, 21.0];
            let reddish = [108.0_f32, 68.0, 48.0];
            let grey_plate = [96.0_f32, 86.0, 78.0];

            let plate_mix = (plate_var * 0.7 + 0.15).clamp(0.0, 1.0);
            let plate = [
                reddish[0] + (grey_plate[0] - reddish[0]) * plate_mix,
                reddish[1] + (grey_plate[1] - reddish[1]) * plate_mix,
                reddish[2] + (grey_plate[2] - reddish[2]) * plate_mix,
            ];

            let t_ridge = ridge.powf(0.85);
            let mut r = charcoal[0] + (plate[0] - charcoal[0]) * t_ridge;
            let mut g = charcoal[1] + (plate[1] - charcoal[1]) * t_ridge;
            let mut b = charcoal[2] + (plate[2] - charcoal[2]) * t_ridge;

            // Subtle pale-green lichen flecks
            let lichen_n = tile_noise(u, v, 24, 32, 19);
            if lichen_n > 0.78 && ridge > 0.45 {
                let la = ((lichen_n - 0.78) / 0.22).clamp(0.0, 1.0) * 0.55;
                r = r + (132.0 - r) * la;
                g = g + (148.0 - g) * la;
                b = b + (116.0 - b) * la;
            }

            // Dark damp moss gradient near v = 0.0..0.18
            if v < 0.18 {
                let moss_t = (1.0 - v / 0.18).powf(1.25);
                let moss_n = tile_noise(u, v, 16, 16, 23);
                let ma = (moss_t * (0.45 + 0.55 * moss_n)).clamp(0.0, 0.85);
                r = r + (32.0 - r) * ma;
                g = g + (54.0 - g) * ma;
                b = b + (24.0 - b) * ma;
            }

            let idx = (py * W + px) * 4;
            pixels[idx] = r.round().clamp(0.0, 255.0) as u8;
            pixels[idx + 1] = g.round().clamp(0.0, 255.0) as u8;
            pixels[idx + 2] = b.round().clamp(0.0, 255.0) as u8;
            pixels[idx + 3] = 255;
        }
    }

    pixels
}

fn push_spruce_variant(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    var: &SpruceVariant,
) {
    let trunk_top = var.height * 0.88;
    let seed = (var.seed_off * 1000.0) as u32;
    push_bent_trunk(verts, indices, var.height, var.lean);

    let y_start = 1.45_f32;
    let y_end = var.height * 0.72;
    let denom = (var.tiers.saturating_sub(1)).max(1) as f32;

    for ti in 0..var.tiers {
        let h_frac = ti as f32 / denom;
        let y_base = y_start + (y_end - y_start) * h_frac;
        let radius = var.base_r * (1.0 - 0.62 * h_frac.powf(0.92));
        let count = if h_frac < 0.35 {
            7u32
        } else if h_frac < 0.72 {
            6u32
        } else {
            5u32
        };

        let trunk_t = (y_base / trunk_top).clamp(0.0, 1.0);
        let cx = var.lean[0] * trunk_t * trunk_t;
        let cz = var.lean[1] * trunk_t * trunk_t;
        let pitch_deg = -24.0 + h_frac * 14.0;
        let pitch = pitch_deg.to_radians();
        let tier_twist = (ti as f32) * 0.79 + var.seed_off;
        for bi in 0..count {
            let h = variant_hash(seed, ti as u32, bi);
            let h2 = variant_hash(seed.wrapping_add(17), ti as u32, bi);
            let azimuth =
                tier_twist + (bi as f32 / count as f32) * std::f32::consts::TAU + (h - 0.5) * 0.42;
            let len_mult = (1.0 - var.jitter) + h2 * (2.0 * var.jitter);
            let bough_len = radius * len_mult.max(0.55);
            let tip_dy = bough_len * pitch.tan();
            let root = Vec3::new(cx, y_base, cz);
            let sway_root = 0.06 * h_frac;
            let sway_tip = 0.22 + 0.78 * h_frac;
            let frond_w = bough_len * (0.42 + 0.12 * h);
            let arch = 0.14 * bough_len;

            if h_frac < 0.72 {
                push_woody_limb(
                    verts,
                    indices,
                    root,
                    azimuth,
                    bough_len * 0.62,
                    tip_dy * 0.55,
                    0.055 * (1.0 - 0.45 * h_frac),
                    sway_root,
                    sway_tip * 0.55,
                );
            }

            // Main drooping frond card
            push_frond_card(
                verts, indices, root, azimuth, bough_len, frond_w, tip_dy, arch, 0.0, sway_root,
                sway_tip,
            );
            // Angled lateral / rolled overlapping frond cards (+-30 deg)
            let lat_angle = 30.0_f32.to_radians();
            let lat_len = bough_len * 0.72;
            let lat_w = frond_w * 0.72;
            let lat_dy = tip_dy * 0.70;
            let lat_root = root
                + Vec3::new(azimuth.cos(), 0.0, azimuth.sin()) * (bough_len * 0.28)
                + Vec3::Y * (tip_dy * 0.22);
            let lat_sway_root = sway_root + (sway_tip - sway_root) * 0.28;
            for sign in [-1.0_f32, 1.0_f32] {
                push_frond_card(
                    verts,
                    indices,
                    lat_root,
                    azimuth + sign * lat_angle,
                    lat_len,
                    lat_w,
                    lat_dy,
                    arch * 0.8,
                    sign * 0.28,
                    lat_sway_root,
                    sway_tip,
                );
            }
        }

        // Break up continuous brown upper-mid trunk stripe (0.42..0.88 * height)
        if y_base >= var.height * 0.42 && y_base <= var.height * 0.88 {
            for hi in 0..2u32 {
                let hh = variant_hash(seed.wrapping_add(89), ti as u32, hi);
                let hug_az = tier_twist + (hi as f32) * std::f32::consts::PI + (hh - 0.5) * 0.65;
                let hug_off = radius * 0.15;
                let hug_root = Vec3::new(
                    cx + hug_az.cos() * hug_off,
                    y_base,
                    cz + hug_az.sin() * hug_off,
                );
                let hug_len = (radius * 0.52).max(0.45);
                let hug_w = (hug_len * 0.58).max(0.28);
                let hug_dy = -hug_len * 0.88;
                push_frond_card(
                    verts,
                    indices,
                    hug_root,
                    hug_az,
                    hug_len,
                    hug_w,
                    hug_dy,
                    0.06 * hug_len,
                    0.0,
                    0.08 * h_frac,
                    0.22 + 0.65 * h_frac,
                );
            }
        }

        // Staggered inter-tier fill fronds
        if ti + 1 < var.tiers {
            let h_mid = (ti as f32 + 0.5) / denom;
            let y_mid = y_start + (y_end - y_start) * h_mid;
            let r_mid = var.base_r * (1.0 - 0.62 * h_mid.powf(0.92));
            let mid_t = (y_mid / trunk_top).clamp(0.0, 1.0);
            let mcx = var.lean[0] * mid_t * mid_t;
            let mcz = var.lean[1] * mid_t * mid_t;
            let mid_count = (count / 2).max(3);
            let mid_twist = tier_twist + std::f32::consts::PI / count as f32;
            for bi in 0..mid_count {
                let h = variant_hash(seed.wrapping_add(53), ti as u32, bi);
                if h < 0.16 {
                    continue;
                }
                let azimuth = mid_twist
                    + (bi as f32 / mid_count as f32) * std::f32::consts::TAU
                    + (h - 0.5) * 0.35;
                let bough_len = r_mid * 0.72 * (0.85 + 0.28 * h);
                let frond_w = bough_len * 0.44;
                push_frond_card(
                    verts,
                    indices,
                    Vec3::new(mcx, y_mid, mcz),
                    azimuth,
                    bough_len,
                    frond_w,
                    bough_len * pitch.tan() * 0.85,
                    0.12 * bough_len,
                    0.0,
                    0.08 * h_mid,
                    0.22 + 0.78 * h_mid,
                );
            }
        }
    }

    // Wrap upper crown (0.74..0.97 * h) tightly with dense overlapping frond whorls
    let apex_whorls: [(f32, f32, u32); 5] = [
        (0.74, 1.15, 6),
        (0.80, 0.90, 5),
        (0.86, 0.68, 5),
        (0.92, 0.46, 4),
        (0.97, 0.26, 4),
    ];
    for (wi, (h_ratio, r_whorl, count)) in apex_whorls.iter().enumerate() {
        let y_w = var.height * *h_ratio;
        let trunk_t = (y_w / trunk_top).clamp(0.0, 1.0);
        let root = Vec3::new(
            var.lean[0] * trunk_t * trunk_t,
            y_w,
            var.lean[1] * trunk_t * trunk_t,
        );
        let twist = var.seed_off + (wi as f32) * 0.92;
        for bi in 0..*count {
            let az = twist + (bi as f32 / *count as f32) * std::f32::consts::TAU;
            let len = *r_whorl;
            let w = (len * 0.58).max(0.16);
            let tip_dy = -len * 0.72;
            push_frond_card(
                verts,
                indices,
                root,
                az,
                len,
                w,
                tip_dy,
                0.08 * len,
                0.0,
                0.24 + (wi as f32) * 0.14,
                0.92,
            );
        }
    }

    // Crown apex (0.93..1.01 * height) with 3 tiny crossed vertical frond cards
    let crown_y0 = var.height * 0.93;
    let crown_y1 = var.height * 1.01;
    let crown_h = crown_y1 - crown_y0;
    let crown_t = (crown_y0 / trunk_top).clamp(0.0, 1.0);
    let crown_cx = var.lean[0] * crown_t * crown_t;
    let crown_cz = var.lean[1] * crown_t * crown_t;
    for ci in 0..3u32 {
        let az = var.seed_off + (ci as f32 / 3.0) * std::f32::consts::PI;
        let (sa, ca) = az.sin_cos();
        let half_w = 0.20_f32;
        let side = Vec3::new(ca * half_w, 0.0, sa * half_w);
        let n = Vec3::new(-sa, 0.22, ca).normalize().to_array();
        let base = verts.len() as u32;
        let p_bl = Vec3::new(crown_cx, crown_y0, crown_cz) - side;
        let p_br = Vec3::new(crown_cx, crown_y0, crown_cz) + side;
        let p_tl = Vec3::new(crown_cx, crown_y1, crown_cz) - side;
        let p_tr = Vec3::new(crown_cx, crown_y1, crown_cz) + side;
        let ao_b = 0.85_f32;
        let ao_t = 1.0_f32;
        verts.push(FoliageVertex {
            pos: p_bl.to_array(),
            normal: n,
            color_sway: [ao_b, ao_b, ao_b, 0.82],
            uv: [0.0, 0.0],
        });
        verts.push(FoliageVertex {
            pos: p_br.to_array(),
            normal: n,
            color_sway: [ao_b, ao_b, ao_b, 0.82],
            uv: [1.0, 0.0],
        });
        verts.push(FoliageVertex {
            pos: p_tl.to_array(),
            normal: n,
            color_sway: [ao_t, ao_t, ao_t, (0.95 + crown_h * 0.02).min(1.0)],
            uv: [0.0, 1.0],
        });
        verts.push(FoliageVertex {
            pos: p_tr.to_array(),
            normal: n,
            color_sway: [ao_t, ao_t, ao_t, (0.95 + crown_h * 0.02).min(1.0)],
            uv: [1.0, 1.0],
        });
        indices.extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    }
}

fn push_bent_trunk(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    height: f32,
    lean: [f32; 2],
) {
    let base = verts.len() as u32;
    let v_segs = 8u32;
    let sides = 8u32;
    let y_min = -0.55_f32;
    let y_max = height * 0.96;
    let r0 = 0.34_f32;
    let r1 = 0.045_f32;
    let c0 = [0.085_f32, 0.058, 0.036];
    let c1 = [0.125_f32, 0.082, 0.050];

    for v in 0..=v_segs {
        let t = v as f32 / v_segs as f32;
        let y = y_min + (y_max - y_min) * t;
        let t_above = (y / y_max).clamp(0.0, 1.0);
        let r_base = r0 + (r1 - r0) * t_above;
        let cx = lean[0] * t_above * t_above;
        let cz = lean[1] * t_above * t_above;
        let sway = if y <= 0.5 {
            0.0
        } else {
            0.14 * ((y - 0.5) / (y_max - 0.5).max(0.1)).clamp(0.0, 1.0)
        };
        let ao = if y <= 0.1 {
            0.30
        } else {
            0.30 + 0.70 * (y / 1.4).clamp(0.0, 1.0)
        };
        let flare_t = ((0.6 - y) / (0.6 - y_min)).clamp(0.0, 1.0);
        for i in 0..sides {
            let a = (i as f32 / sides as f32) * std::f32::consts::TAU;
            let (s, c) = a.sin_cos();
            let ridge = 1.0 + 0.09 * (a * 5.0 + y * 1.9).sin();
            let buttress = 1.0 + 0.58 * flare_t * flare_t * (0.65 + 0.35 * (6.0 * a).cos());
            let r = r_base * ridge * buttress;
            let streak = 1.0 + 0.16 * (a * 3.0 + y * 1.2).cos();
            let col = [
                (c0[0] + (c1[0] - c0[0]) * t_above) * ao * streak,
                (c0[1] + (c1[1] - c0[1]) * t_above) * ao * streak,
                (c0[2] + (c1[2] - c0[2]) * t_above) * ao * streak,
            ];
            let n = Vec3::new(c, 0.1, s).normalize();
            verts.push(FoliageVertex {
                pos: [cx + c * r, y, cz + s * r],
                normal: n.to_array(),
                color_sway: [col[0], col[1], col[2], sway],
                uv: [2.0 + (i as f32 / sides as f32) * 2.0, t * 4.0],
            });
        }
    }

    for v in 0..v_segs {
        for i in 0..sides {
            let ni = (i + 1) % sides;
            let b0 = base + v * sides + i;
            let b1 = base + v * sides + ni;
            let t0 = base + (v + 1) * sides + i;
            let t1 = base + (v + 1) * sides + ni;
            indices.extend_from_slice(&[b0, b1, t0, t0, b1, t1]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_woody_limb(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    root: Vec3,
    azimuth: f32,
    length: f32,
    tip_dy: f32,
    r0: f32,
    sway_root: f32,
    sway_tip: f32,
) {
    let (sa, ca) = azimuth.sin_cos();
    let fwd = Vec3::new(ca, 0.0, sa);
    let side = Vec3::new(-sa, 0.0, ca);
    let tip = root + fwd * length + Vec3::Y * tip_dy;
    let axis = (tip - root).normalize_or_zero();
    let up = axis.cross(side).normalize_or_zero();
    let r1 = r0 * 0.30;
    let bark_root = [0.072_f32, 0.048, 0.030];
    let bark_tip = [0.095_f32, 0.064, 0.040];
    let base = verts.len() as u32;
    let sides = 4u32;
    for si in 0..sides {
        let u = si as f32 / sides as f32;
        let a = u * std::f32::consts::TAU;
        let (sn, cs) = a.sin_cos();
        let radial = side * cs + up * sn;
        let n = radial.normalize_or_zero().to_array();
        verts.push(FoliageVertex {
            pos: (root + radial * r0).to_array(),
            normal: n,
            color_sway: [bark_root[0], bark_root[1], bark_root[2], sway_root],
            uv: [2.0 + u, 0.0],
        });
        verts.push(FoliageVertex {
            pos: (tip + radial * r1).to_array(),
            normal: n,
            color_sway: [bark_tip[0], bark_tip[1], bark_tip[2], sway_tip],
            uv: [2.0 + u, length * 0.8],
        });
    }
    for si in 0..sides {
        let ni = (si + 1) % sides;
        let b0 = base + si * 2;
        let t0 = b0 + 1;
        let b1 = base + ni * 2;
        let t1 = b1 + 1;
        indices.extend_from_slice(&[b0, b1, t0, t0, b1, t1]);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_frond_card(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    root: Vec3,
    azimuth: f32,
    length: f32,
    width: f32,
    tip_dy: f32,
    arch_h: f32,
    roll: f32,
    sway_root: f32,
    sway_tip: f32,
) {
    let (sa, ca) = azimuth.sin_cos();
    let fwd = Vec3::new(ca, 0.0, sa);
    let side_flat = Vec3::new(-sa, 0.0, ca);
    let (sr, cr) = roll.sin_cos();
    let side = side_flat * cr + Vec3::Y * sr;
    let up = (side_flat * (-sr) + Vec3::Y * cr).normalize_or_zero();

    let rows = 3usize;
    let cols = 2usize;
    let base = verts.len() as u32;
    for r in 0..=rows {
        let v = r as f32 / rows as f32;
        let arch = (v * std::f32::consts::PI).sin() * arch_h;
        let spine = root + fwd * (length * v) + Vec3::Y * (tip_dy * v + arch);
        let sway = sway_root + (sway_tip - sway_root) * v;
        let ao = 0.38 + (1.05 - 0.38) * v;
        for c in 0..=cols {
            let u = c as f32 / cols as f32;
            let across = u - 0.5;
            let cup = across.abs() * width * 0.16;
            let pos = spine + side * (across * width) + up * cup;
            let crown_n =
                Vec3::new(pos.x, (pos.y - root.y) * 0.45 + 0.55, pos.z).normalize_or_zero();
            let normal = (up * 0.35 + crown_n * 0.65).normalize_or_zero().to_array();
            verts.push(FoliageVertex {
                pos: pos.to_array(),
                normal,
                color_sway: [ao, ao, ao, sway],
                uv: [u, v],
            });
        }
    }
    let stride = (cols + 1) as u32;
    for r in 0..rows as u32 {
        for c in 0..cols as u32 {
            let i00 = base + r * stride + c;
            let i10 = i00 + 1;
            let i01 = i00 + stride;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i10, i01, i01, i10, i11]);
        }
    }
}

fn push_spruce_lod1(verts: &mut Vec<FoliageVertex>, indices: &mut Vec<u32>) {
    // 6-sided tapered trunk: y = -0.45 .. 9.6, radius 0.32 -> 0.06, bark brown with base AO 0.35x
    let trunk_base = verts.len() as u32;
    let sides = 6u32;
    let y0 = -0.45_f32;
    let y1 = 9.6_f32;
    let r0 = 0.32_f32;
    let r1 = 0.06_f32;
    let bark = [0.095_f32, 0.064, 0.040];
    for si in 0..sides {
        let a = (si as f32 / sides as f32) * std::f32::consts::TAU;
        let (sa, ca) = a.sin_cos();
        let n = Vec3::new(ca, 0.08, sa).normalize().to_array();
        verts.push(FoliageVertex {
            pos: [ca * r0, y0, sa * r0],
            normal: n,
            color_sway: [bark[0] * 0.35, bark[1] * 0.35, bark[2] * 0.35, 0.0],
            uv: [-1.0, -1.0],
        });
        verts.push(FoliageVertex {
            pos: [ca * r1, y1, sa * r1],
            normal: n,
            color_sway: [bark[0] * 1.0, bark[1] * 1.0, bark[2] * 1.0, 0.14],
            uv: [-1.0, -1.0],
        });
    }
    for si in 0..sides {
        let ni = (si + 1) % sides;
        let b0 = trunk_base + si * 2;
        let t0 = b0 + 1;
        let b1 = trunk_base + ni * 2;
        let t1 = b1 + 1;
        indices.extend_from_slice(&[b0, b1, t0, t0, b1, t1]);
    }

    // 5 overlapping 6-sided drooping skirt whorls + tight conical tip (8.2..10.2 m)
    let green = [0.036_f32, 0.088, 0.034];
    let whorls: [(f32, f32, f32, f32); 5] = [
        (1.6, 2.90, 2.10, 0.38),
        (3.3, 2.45, 1.95, 0.54),
        (5.0, 1.95, 1.80, 0.72),
        (6.7, 1.38, 1.65, 0.88),
        (8.2, 0.82, 1.90, 1.02),
    ];
    for (wi, (y_base, radius, height, ao_top)) in whorls.iter().enumerate() {
        let twist = (wi as f32) * 0.52;
        let base = verts.len() as u32;
        let sway_b = 0.18 + (wi as f32) * 0.12;
        let sway_t = 0.25 + (wi as f32) * 0.14;
        let inner_ao = (*ao_top * 0.58).max(0.38);
        let apex_idx = base + sides;
        for si in 0..sides {
            let a = twist + (si as f32 / sides as f32) * std::f32::consts::TAU;
            let (sa, ca) = a.sin_cos();
            let r_j = radius * if si % 2 == 0 { 1.06 } else { 0.94 };
            let n = Vec3::new(ca * 0.72, 0.69, sa * 0.72).normalize().to_array();
            verts.push(FoliageVertex {
                pos: [ca * r_j, *y_base - height * 0.28, sa * r_j],
                normal: n,
                color_sway: [
                    green[0] * inner_ao,
                    green[1] * inner_ao,
                    green[2] * inner_ao,
                    sway_b,
                ],
                uv: [-1.0, -1.0],
            });
        }
        verts.push(FoliageVertex {
            pos: [0.0, *y_base + height * 0.72, 0.0],
            normal: [0.0, 1.0, 0.0],
            color_sway: [
                green[0] * *ao_top,
                green[1] * *ao_top,
                green[2] * *ao_top,
                sway_t,
            ],
            uv: [-1.0, -1.0],
        });
        for si in 0..sides {
            let ni = (si + 1) % sides;
            indices.extend_from_slice(&[base + si, base + ni, apex_idx]);
        }
    }

    // Tight conical tip: 8.2 .. 10.2 m, radius 0.62 -> 0.05
    let tip_base = verts.len() as u32;
    let r_tip = 0.62_f32;
    for si in 0..sides {
        let a = (si as f32 / sides as f32) * std::f32::consts::TAU;
        let (sa, ca) = a.sin_cos();
        let n = Vec3::new(ca * 0.55, 0.83, sa * 0.55).normalize().to_array();
        verts.push(FoliageVertex {
            pos: [ca * r_tip, 8.2, sa * r_tip],
            normal: n,
            color_sway: [green[0] * 0.90, green[1] * 0.90, green[2] * 0.90, 0.82],
            uv: [-1.0, -1.0],
        });
    }
    verts.push(FoliageVertex {
        pos: [0.0, 10.2, 0.0],
        normal: [0.0, 1.0, 0.0],
        color_sway: [green[0] * 1.08, green[1] * 1.08, green[2] * 1.08, 1.0],
        uv: [-1.0, -1.0],
    });
    let tip_apex = tip_base + sides;
    for si in 0..sides {
        let ni = (si + 1) % sides;
        indices.extend_from_slice(&[tip_base + si, tip_base + ni, tip_apex]);
    }
}

fn push_spruce_lod2_billboard(verts: &mut Vec<FoliageVertex>, indices: &mut Vec<u32>) {
    // 3 crossed vertical spruce-silhouette cards at 0, 60, 120 deg
    // 4 stacked triangles per card from y = 0.2 .. 10.2 m tapering width 2.9 -> 2.3 -> 1.6 -> 0.85 m
    let c_bot = [0.018_f32, 0.044, 0.016];
    let c_top = [0.048_f32, 0.115, 0.040];
    let tiers: [(f32, f32, f32); 4] = [
        (0.2, 3.4, 2.90),
        (2.4, 5.8, 2.30),
        (4.8, 8.2, 1.60),
        (7.2, 10.2, 0.85),
    ];

    for angle_deg in [0.0_f32, 60.0, 120.0] {
        let rad = angle_deg.to_radians();
        let (sa, ca) = rad.sin_cos();
        let right = Vec3::new(ca, 0.0, sa);
        let n = Vec3::new(-sa, 0.25, ca).normalize().to_array();
        for (y_b, y_t, half_w) in tiers {
            let t_b = ((y_b - 0.2) / 10.0).clamp(0.0, 1.0);
            let t_t = ((y_t - 0.2) / 10.0).clamp(0.0, 1.0);
            let cb = [
                c_bot[0] + (c_top[0] - c_bot[0]) * t_b,
                c_bot[1] + (c_top[1] - c_bot[1]) * t_b,
                c_bot[2] + (c_top[2] - c_bot[2]) * t_b,
            ];
            let ct = [
                c_bot[0] + (c_top[0] - c_bot[0]) * t_t,
                c_bot[1] + (c_top[1] - c_bot[1]) * t_t,
                c_bot[2] + (c_top[2] - c_bot[2]) * t_t,
            ];
            let base = verts.len() as u32;
            let pl = right * (-half_w) + Vec3::Y * y_b;
            let pr = right * half_w + Vec3::Y * y_b;
            let pt = Vec3::Y * y_t;
            verts.push(FoliageVertex {
                pos: pl.to_array(),
                normal: n,
                color_sway: [cb[0], cb[1], cb[2], t_b * 0.7],
                uv: [-1.0, -1.0],
            });
            verts.push(FoliageVertex {
                pos: pr.to_array(),
                normal: n,
                color_sway: [cb[0], cb[1], cb[2], t_b * 0.7],
                uv: [-1.0, -1.0],
            });
            verts.push(FoliageVertex {
                pos: pt.to_array(),
                normal: n,
                color_sway: [ct[0], ct[1], ct[2], t_t],
                uv: [-1.0, -1.0],
            });
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }
}

fn push_rock(verts: &mut Vec<FoliageVertex>, indices: &mut Vec<u32>, radius: f32, color: [f32; 3]) {
    let base = verts.len() as u32;
    let rings = 4u32;
    let segs = 7u32;
    for r in 0..=rings {
        let phi = (r as f32 / rings as f32) * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        let cp_flat = if cp < -0.3 {
            -0.3 + (cp + 0.3) * 0.25
        } else {
            cp
        };
        let ao = 0.55 + ((cp_flat + 0.475) / 1.475).clamp(0.0, 1.0) * (1.05 - 0.55);
        for s in 0..segs {
            let theta = (s as f32 / segs as f32) * std::f32::consts::TAU;
            let (st, ct) = theta.sin_cos();
            let dir = Vec3::new(sp * ct, cp_flat * 0.78, sp * st);
            let wobble = 0.76 + 0.28 * (theta * 2.0 + phi * 1.5).sin().abs();
            let pos = dir * (radius * wobble);
            verts.push(FoliageVertex {
                pos: pos.to_array(),
                normal: dir.normalize_or_zero().to_array(),
                color_sway: [color[0] * ao, color[1] * ao, color[2] * ao, 0.0],
                uv: [-1.0, -1.0],
            });
        }
    }
    for r in 0..rings {
        for s in 0..segs {
            let ns = (s + 1) % segs;
            let i00 = base + r * segs + s;
            let i10 = base + r * segs + ns;
            let i01 = base + (r + 1) * segs + s;
            let i11 = base + (r + 1) * segs + ns;
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
}

fn push_grass_blade(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    yaw: f32,
    color: [f32; 3],
) {
    let (s, c) = yaw.sin_cos();
    let dx = c * 0.45;
    let dz = s * 0.45;
    let base = verts.len() as u32;
    verts.push(FoliageVertex {
        pos: [-dx, 0.0, -dz],
        normal: [0.0, 1.0, 0.0],
        color_sway: [color[0] * 0.7, color[1] * 0.7, color[2] * 0.7, 0.0],
        uv: [-1.0, -1.0],
    });
    verts.push(FoliageVertex {
        pos: [dx, 0.0, dz],
        normal: [0.0, 1.0, 0.0],
        color_sway: [color[0] * 0.7, color[1] * 0.7, color[2] * 0.7, 0.0],
        uv: [-1.0, -1.0],
    });
    verts.push(FoliageVertex {
        pos: [s * 0.12, 1.05, c * 0.12],
        normal: [0.0, 1.0, 0.0],
        color_sway: [color[0] * 1.25, color[1] * 1.25, color[2] * 1.15, 0.9],
        uv: [-1.0, -1.0],
    });
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

fn create_foliage_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert_spv: &[u8],
    frag_spv: &[u8],
    color_format: vk::Format,
    depth_format: vk::Format,
) -> Result<vk::Pipeline, EngineError> {
    let vert = create_shader_module(device, vert_spv)?;
    let frag = create_shader_module(device, frag_spv)?;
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
    let bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: std::mem::size_of::<FoliageVertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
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
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 24,
        },
        vk::VertexInputAttributeDescription {
            location: 3,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 40,
        },
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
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
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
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
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
    }
    result
        .map(|p| p[0])
        .map_err(|(_, e)| EngineError::Vulkan(format!("create foliage pipeline failed: {e}")))
}

fn b_desc(
    binding: u32,
    ty: vk::DescriptorType,
    stage: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(ty)
        .descriptor_count(1)
        .stage_flags(stage)
}
fn create_layout(
    device: &ash::Device,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
) -> Result<vk::DescriptorSetLayout, EngineError> {
    unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create foliage set layout failed: {e}")))
}
fn create_pipe_layout(
    device: &ash::Device,
    layout: vk::DescriptorSetLayout,
    push: &[vk::PushConstantRange],
) -> Result<vk::PipelineLayout, EngineError> {
    let layouts = [layout];
    unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts)
                .push_constant_ranges(push),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create foliage pipe layout failed: {e}")))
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
    .map_err(|e| EngineError::Vulkan(format!("alloc foliage desc set failed: {e}")))
}
fn buf_info(buffer: vk::Buffer) -> vk::DescriptorBufferInfo {
    vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)
}
fn img_info(sampler: vk::Sampler, view: vk::ImageView) -> vk::DescriptorImageInfo {
    vk::DescriptorImageInfo::default()
        .sampler(sampler)
        .image_view(view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
}
fn w_ubo<'a>(
    dst_set: vk::DescriptorSet,
    binding: u32,
    info: &'a [vk::DescriptorBufferInfo],
) -> vk::WriteDescriptorSet<'a> {
    vk::WriteDescriptorSet::default()
        .dst_set(dst_set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .buffer_info(info)
}
fn w_ssbo<'a>(
    dst_set: vk::DescriptorSet,
    binding: u32,
    info: &'a [vk::DescriptorBufferInfo],
) -> vk::WriteDescriptorSet<'a> {
    vk::WriteDescriptorSet::default()
        .dst_set(dst_set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(info)
}
fn w_samp<'a>(
    dst_set: vk::DescriptorSet,
    binding: u32,
    info: &'a [vk::DescriptorImageInfo],
) -> vk::WriteDescriptorSet<'a> {
    vk::WriteDescriptorSet::default()
        .dst_set(dst_set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .image_info(info)
}
