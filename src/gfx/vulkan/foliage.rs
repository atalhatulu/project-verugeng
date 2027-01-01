//! GPU-scattered procedural alpine foliage & rocks drawn via `vkCmdDrawIndexedIndirectCount`.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::gpu_types::{CSM_CASCADE_COUNT, CSM_MAP_SIZE};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::{create_compute_pipeline, create_shader_module};
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier, cmd_image_barrier_range};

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
const FOLIAGE_SHADOW_VERT_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/foliage/foliage_shadow.vert.spv"
));
const FOLIAGE_SHADOW_FRAG_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/foliage/foliage_shadow.frag.spv"
));

pub const MAX_INSTANCES_PER_TYPE: u32 = 65536;
const ARCHETYPE_COUNT: usize = 11;
const INDIRECT_CMD_COUNT: usize = 16;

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
    base_cmds: [DrawIndexedIndirectCommand; INDIRECT_CMD_COUNT],
    orb_first_index: u32,
    orb_index_count: u32,
    mat_sphere_first_index: u32,
    mat_sphere_index_count: u32,
    #[allow(dead_code)]
    birch_first_index: u32,
    birch_index_count: u32,
    #[allow(dead_code)]
    oak_first_index: u32,
    oak_index_count: u32,
    branch_tex: GpuImage,
    branch_sampler: vk::Sampler,
    bark_tex: GpuImage,
    bark_sampler: vk::Sampler,
    rock_tex: GpuImage,
    impostor_tex: GpuImage,
    depth_sampler: vk::Sampler,

    pool: vk::DescriptorPool,
    scatter_layout: vk::DescriptorSetLayout,
    scatter_pipe_layout: vk::PipelineLayout,
    scatter_pipe: vk::Pipeline,
    scatter_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    draw_layout: vk::DescriptorSetLayout,
    draw_pipe_layout: vk::PipelineLayout,
    draw_pipe: vk::Pipeline,
    shadow_pipe_layout: vk::PipelineLayout,
    shadow_pipe: vk::Pipeline,
    wireframe_pipe: Option<vk::Pipeline>,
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
        sky_sh_buffer: vk::Buffer,
        csm_view: vk::ImageView,
        csm_sampler: vk::Sampler,
        froxel_view: vk::ImageView,
        post_sampler: vk::Sampler,
        weather_view: vk::ImageView,
        weather_sampler: vk::Sampler,
        depth_view: vk::ImageView,
        pbr_albedo_view: vk::ImageView,
        pbr_norm_orm_view: vk::ImageView,
        pbr_sampler: vk::Sampler,
        wireframe_supported: bool,
    ) -> Result<Self, EngineError> {
        let ProceduralMeshes {
            verts,
            indices,
            base_cmds,
            orb_first_index,
            orb_index_count,
            mat_sphere_first_index,
            mat_sphere_index_count,
            birch_first_index,
            birch_index_count,
            oak_first_index,
            oak_index_count,
        } = build_procedural_meshes();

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
            width: 512,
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

        let rock_pixels = build_broadleaf_atlas_rgba();
        let rock_extent = vk::Extent2D {
            width: 512,
            height: 1024,
        };
        let rock_tex = GpuImage::new(
            device,
            allocator,
            budget,
            "broadleaf_atlas_tex",
            rock_extent,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Geometry,
        )?;
        let mut rock_staging = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "broadleaf_atlas_staging",
            rock_pixels.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            VramCategory::Geometry,
        )?;
        rock_staging.write_slice(&rock_pixels)?;

        let rock_upload_cmd = unsafe {
            device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| EngineError::Vulkan(format!("alloc rock upload cmd failed: {e}")))?[0]
        };
        unsafe {
            device
                .begin_command_buffer(
                    rock_upload_cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| EngineError::Vulkan(format!("begin rock upload cmd failed: {e}")))?;
        }
        cmd_image_barrier(
            device,
            rock_upload_cmd,
            rock_tex.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let rock_region = [vk::BufferImageCopy::default()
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
                width: rock_extent.width,
                height: rock_extent.height,
                depth: 1,
            })];
        unsafe {
            device.cmd_copy_buffer_to_image(
                rock_upload_cmd,
                rock_staging.buffer,
                rock_tex.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &rock_region,
            );
        }
        cmd_image_barrier(
            device,
            rock_upload_cmd,
            rock_tex.image,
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
                .end_command_buffer(rock_upload_cmd)
                .map_err(|e| EngineError::Vulkan(format!("end rock upload cmd failed: {e}")))?;
            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| {
                    EngineError::Vulkan(format!("create rock upload fence failed: {e}"))
                })?;
            let cmds = [rock_upload_cmd];
            let submits = [vk::SubmitInfo::default().command_buffers(&cmds)];
            device
                .queue_submit(queue, &submits, fence)
                .map_err(|e| EngineError::Vulkan(format!("submit rock upload failed: {e}")))?;
            device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| EngineError::Vulkan(format!("wait rock upload fence failed: {e}")))?;
            device.destroy_fence(fence, None);
            device.free_command_buffers(command_pool, &cmds);
        }
        rock_staging.destroy(device, allocator, budget);

        let impostor_pixels = build_spruce_impostor_texture(
            &verts,
            &indices[0..base_cmds[0].index_count as usize],
            &pixels,
            &bark_pixels,
        );
        let impostor_extent = vk::Extent2D {
            width: 256,
            height: 256,
        };
        let impostor_tex = GpuImage::new(
            device,
            allocator,
            budget,
            "spruce_impostor_tex",
            impostor_extent,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Geometry,
        )?;
        let mut impostor_staging = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "spruce_impostor_staging",
            impostor_pixels.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            VramCategory::Geometry,
        )?;
        impostor_staging.write_slice(&impostor_pixels)?;

        let impostor_upload_cmd = unsafe {
            device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| {
                    EngineError::Vulkan(format!("alloc impostor upload cmd failed: {e}"))
                })?[0]
        };
        unsafe {
            device
                .begin_command_buffer(
                    impostor_upload_cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| {
                    EngineError::Vulkan(format!("begin impostor upload cmd failed: {e}"))
                })?;
        }
        cmd_image_barrier(
            device,
            impostor_upload_cmd,
            impostor_tex.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let impostor_region = [vk::BufferImageCopy::default()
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
                width: impostor_extent.width,
                height: impostor_extent.height,
                depth: 1,
            })];
        unsafe {
            device.cmd_copy_buffer_to_image(
                impostor_upload_cmd,
                impostor_staging.buffer,
                impostor_tex.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &impostor_region,
            );
        }
        cmd_image_barrier(
            device,
            impostor_upload_cmd,
            impostor_tex.image,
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
                .end_command_buffer(impostor_upload_cmd)
                .map_err(|e| EngineError::Vulkan(format!("end impostor upload cmd failed: {e}")))?;
            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| {
                    EngineError::Vulkan(format!("create impostor upload fence failed: {e}"))
                })?;
            let cmds = [impostor_upload_cmd];
            let submits = [vk::SubmitInfo::default().command_buffers(&cmds)];
            device
                .queue_submit(queue, &submits, fence)
                .map_err(|e| EngineError::Vulkan(format!("submit impostor upload failed: {e}")))?;
            device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| {
                    EngineError::Vulkan(format!("wait impostor upload fence failed: {e}"))
                })?;
            device.destroy_fence(fence, None);
            device.free_command_buffers(command_pool, &cmds);
        }
        impostor_staging.destroy(device, allocator, budget);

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
                descriptor_count: 44,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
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
                b_desc(1, vk::DescriptorType::UNIFORM_BUFFER, vf),
                b_desc(5, vk::DescriptorType::STORAGE_BUFFER, v),
                b_desc(7, vk::DescriptorType::UNIFORM_BUFFER, vf),
                b_desc(8, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(9, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(10, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(11, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(12, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(13, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(14, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(15, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(16, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(17, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(18, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
                b_desc(19, vk::DescriptorType::STORAGE_BUFFER, f),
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
            vk::PolygonMode::FILL,
        )?;
        let shadow_pipe_layout = create_pipe_layout(
            device,
            draw_layout,
            &[vk::PushConstantRange {
                stage_flags: v,
                offset: 0,
                size: 4,
            }],
        )?;
        let shadow_pipe = create_foliage_shadow_pipeline(
            device,
            shadow_pipe_layout,
            FOLIAGE_SHADOW_VERT_SPV,
            FOLIAGE_SHADOW_FRAG_SPV,
        )?;
        let wireframe_pipe = if wireframe_supported {
            Some(create_foliage_pipeline(
                device,
                draw_pipe_layout,
                FOLIAGE_VERT_SPV,
                FOLIAGE_FRAG_SPV,
                hdr_format,
                depth_format,
                vk::PolygonMode::LINE,
            )?)
        } else {
            None
        };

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
        let rock_info = [img_info(branch_sampler, rock_tex.view)];
        let impostor_info = [img_info(branch_sampler, impostor_tex.view)];
        let pbr_albedo_info = [img_info(pbr_sampler, pbr_albedo_view)];
        let pbr_norm_orm_info = [img_info(pbr_sampler, pbr_norm_orm_view)];
        let sky_sh_info = [buf_info(sky_sh_buffer)];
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
                w_samp(draw_sets[i], 15, &impostor_info),
                w_samp(draw_sets[i], 16, &rock_info),
                w_samp(draw_sets[i], 17, &pbr_albedo_info),
                w_samp(draw_sets[i], 18, &pbr_norm_orm_info),
                w_ssbo(draw_sets[i], 19, &sky_sh_info),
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
            orb_first_index,
            orb_index_count,
            mat_sphere_first_index,
            mat_sphere_index_count,
            birch_first_index,
            birch_index_count,
            oak_first_index,
            oak_index_count,
            branch_tex,
            branch_sampler,
            bark_tex,
            bark_sampler,
            rock_tex,
            impostor_tex,
            depth_sampler,
            pool,
            scatter_layout,
            scatter_pipe_layout,
            scatter_pipe,
            scatter_sets,
            draw_layout,
            draw_pipe_layout,
            draw_pipe,
            shadow_pipe_layout,
            shadow_pipe,
            wireframe_pipe,
            draw_sets,
            hdr_format,
            depth_format,
        })
    }

    pub fn lod_triangle_counts(&self) -> [u32; 3] {
        [
            self.base_cmds[0].index_count / 3,
            self.base_cmds[4].index_count / 3,
            self.base_cmds[5].index_count / 3,
        ]
    }

    pub fn asset_triangle_counts(&self) -> [u32; 7] {
        [
            self.base_cmds[0].index_count / 3,
            self.base_cmds[4].index_count / 3,
            self.base_cmds[5].index_count / 3,
            self.base_cmds[6].index_count / 3,
            self.base_cmds[7].index_count / 3,
            self.oak_index_count / 3,
            self.birch_index_count / 3,
        ]
    }

    pub fn record_scatter(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        cam_xz: [f32; 2],
        include_grass: bool,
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
            (0u32, 6.2_f32, 256u32),  // trees
            (6u32, 8.0_f32, 144u32),  // macro boulders
            (6u32, 1.4_f32, 128u32),  // small/medium broken hillside & shoreline scree rocks
            (7u32, 3.6_f32, 168u32),  // denser low Nordic shrubs
            (8u32, 0.30_f32, 192u32), // near ultra-dense grass carpet (0-29 m)
            (8u32, 0.75_f32, 208u32), // mid-field 3D grass tussocks (25-78 m)
        ];
        for (archetype, spacing, side) in passes {
            if archetype == 8 && !include_grass {
                continue;
            }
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

    pub fn record_tree_lab(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        lab_item: crate::scene::world::LabItem,
        side_by_side: bool,
    ) {
        use crate::scene::world::LabItem;
        let mut cmds = self.base_cmds;
        for c in cmds.iter_mut() {
            c.instance_count = 0;
        }
        let (slot_idx, inst): (usize, [f32; 8]) = if let Some(layer) = lab_item.pbr_layer() {
            cmds[0].first_index = self.mat_sphere_first_index;
            cmds[0].index_count = self.mat_sphere_index_count;
            cmds[0].instance_count = 1;
            (0, [0.0, 2.0, 0.0, 1.0, 0.0, 10.0, 0.0, layer as f32])
        } else {
            match lab_item {
                LabItem::SpruceLod0 => {
                    cmds[0].instance_count = 1;
                    cmds[11].instance_count = 1;
                    let x = if side_by_side { -4.5 } else { 0.0 };
                    (0, [x, 0.0, 0.0, 1.0, 0.4, 0.0, 0.18, 0.0])
                }
                LabItem::SpruceLod1 => {
                    cmds[4].instance_count = 1;
                    (4, [0.0, 0.0, 0.0, 1.0, 0.4, 4.0, 0.42, 0.0])
                }
                LabItem::SpruceLod2 => {
                    cmds[5].instance_count = 1;
                    (5, [0.0, 0.0, 0.0, 1.0, 0.4, 5.0, 0.67, 0.0])
                }
                LabItem::AncientOak => {
                    cmds[9].instance_count = 1;
                    (9, [0.0, 0.0, 0.0, 1.0, 0.4, 1.0, 0.31, 0.0])
                }
                LabItem::SilverBirch => {
                    cmds[10].instance_count = 1;
                    (10, [0.0, 0.0, 0.0, 1.0, 0.4, 2.0, 0.73, 1.0])
                }
                LabItem::GraniteRock => {
                    cmds[6].instance_count = 1;
                    (6, [0.0, 0.35, 0.0, 1.25, 0.3, 6.0, 0.21, 0.50])
                }
                LabItem::NordicShrub => {
                    cmds[7].instance_count = 1;
                    (7, [0.0, 0.0, 0.0, 1.35, 0.2, 7.0, 0.19, 0.15])
                }
                LabItem::MeadowGrass => {
                    cmds[8].instance_count = 1;
                    (8, [0.0, 0.0, 0.0, 1.65, 0.2, 8.0, 0.45, 0.35])
                }
                _ => unreachable!("handled by pbr_layer()"),
            }
        };

        let draw_count: [u32; 1] = [ARCHETYPE_COUNT as u32];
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
            let offset = (slot_idx * MAX_INSTANCES_PER_TYPE as usize * 32) as u64;
            device.cmd_update_buffer(
                cmd,
                self.instance_buffer.buffer,
                offset,
                bytemuck::cast_slice(&inst),
            );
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
        wireframe: bool,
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
            let active_pipe = if wireframe {
                self.wireframe_pipe.unwrap_or(self.draw_pipe)
            } else {
                self.draw_pipe
            };
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, active_pipe);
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
            device.cmd_draw_indexed(
                cmd,
                self.orb_index_count,
                crate::scene::world::MAX_POINT_LIGHTS as u32,
                self.orb_first_index,
                0,
                0,
            );
            device.cmd_end_rendering(cmd);
        }
    }

    pub fn record_shadows(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        csm_map: &GpuImage,
        updated_cascades: [bool; CSM_CASCADE_COUNT],
    ) {
        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: CSM_MAP_SIZE as f32,
            height: CSM_MAP_SIZE as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: CSM_MAP_SIZE,
                height: CSM_MAP_SIZE,
            },
        }];

        for cascade in 0..CSM_CASCADE_COUNT {
            if !updated_cascades[cascade] {
                continue;
            }
            cmd_image_barrier_range(
                device,
                cmd,
                csm_map.image,
                vk::ImageAspectFlags::DEPTH,
                0,
                1,
                cascade as u32,
                1,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );
            let depth_att = vk::RenderingAttachmentInfo::default()
                .image_view(csm_map.layer_views[cascade])
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            let rendering = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: CSM_MAP_SIZE,
                        height: CSM_MAP_SIZE,
                    },
                })
                .layer_count(1)
                .depth_attachment(&depth_att);
            let cascade_idx = cascade as u32;
            unsafe {
                device.cmd_begin_rendering(cmd, &rendering);
                device.cmd_set_viewport(cmd, 0, &viewport);
                device.cmd_set_scissor(cmd, 0, &scissor);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.shadow_pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.shadow_pipe_layout,
                    0,
                    &[self.draw_sets[frame_idx]],
                    &[],
                );
                device.cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer.buffer], &[0]);
                device.cmd_bind_index_buffer(
                    cmd,
                    self.index_buffer.buffer,
                    0,
                    vk::IndexType::UINT32,
                );
                device.cmd_push_constants(
                    cmd,
                    self.shadow_pipe_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&cascade_idx),
                );
                let (offset, draw_count) = if cascade == 0 {
                    (0u64, 4u32)
                } else {
                    (
                        (11 * std::mem::size_of::<DrawIndexedIndirectCommand>()) as u64,
                        5u32,
                    )
                };
                device.cmd_draw_indexed_indirect(
                    cmd,
                    self.indirect_buffer.buffer,
                    offset,
                    draw_count,
                    std::mem::size_of::<DrawIndexedIndirectCommand>() as u32,
                );
                // Boulders (archetype 6) cast crisp CSM shadows.
                device.cmd_draw_indexed_indirect(
                    cmd,
                    self.indirect_buffer.buffer,
                    (6 * std::mem::size_of::<DrawIndexedIndirectCommand>()) as u64,
                    1,
                    std::mem::size_of::<DrawIndexedIndirectCommand>() as u32,
                );
                // Ancient Oak (9) & Silver Birch (10) cast CSM shadows in all cascades.
                device.cmd_draw_indexed_indirect(
                    cmd,
                    self.indirect_buffer.buffer,
                    (9 * std::mem::size_of::<DrawIndexedIndirectCommand>()) as u64,
                    2,
                    std::mem::size_of::<DrawIndexedIndirectCommand>() as u32,
                );
                device.cmd_end_rendering(cmd);
            }
            cmd_image_barrier_range(
                device,
                cmd,
                csm_map.image,
                vk::ImageAspectFlags::DEPTH,
                0,
                1,
                cascade as u32,
                1,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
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
    ) -> Result<(vk::Pipeline, Option<vk::Pipeline>), EngineError> {
        let new_pipe = create_foliage_pipeline(
            device,
            self.draw_pipe_layout,
            vert_spv,
            frag_spv,
            self.hdr_format,
            self.depth_format,
            vk::PolygonMode::FILL,
        )?;
        let old_wire = if self.wireframe_pipe.is_some() {
            let new_wire = create_foliage_pipeline(
                device,
                self.draw_pipe_layout,
                vert_spv,
                frag_spv,
                self.hdr_format,
                self.depth_format,
                vk::PolygonMode::LINE,
            )?;
            self.wireframe_pipe.replace(new_wire)
        } else {
            None
        };
        Ok((std::mem::replace(&mut self.draw_pipe, new_pipe), old_wire))
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        unsafe {
            if let Some(wire) = self.wireframe_pipe.take() {
                device.destroy_pipeline(wire, None);
            }
            device.destroy_pipeline(self.shadow_pipe, None);
            device.destroy_pipeline_layout(self.shadow_pipe_layout, None);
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
        self.impostor_tex.destroy(device, allocator, budget);
        self.rock_tex.destroy(device, allocator, budget);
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

struct ProceduralMeshes {
    verts: Vec<FoliageVertex>,
    indices: Vec<u32>,
    base_cmds: [DrawIndexedIndirectCommand; INDIRECT_CMD_COUNT],
    orb_first_index: u32,
    orb_index_count: u32,
    mat_sphere_first_index: u32,
    mat_sphere_index_count: u32,
    #[allow(dead_code)]
    birch_first_index: u32,
    birch_index_count: u32,
    #[allow(dead_code)]
    oak_first_index: u32,
    oak_index_count: u32,
}

fn build_procedural_meshes() -> ProceduralMeshes {
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    let variants = [
        // 0: Classic Tall Alpine
        SpruceVariant {
            height: 12.2,
            lean: [0.24, -0.14],
            base_r: 3.05,
            tiers: 11,
            jitter: 0.16,
            green_tint: [0.036, 0.088, 0.034],
            seed_off: 1.0,
        },
        // 1: Full Mature Broad
        SpruceVariant {
            height: 10.6,
            lean: [-0.20, 0.22],
            base_r: 3.35,
            tiers: 10,
            jitter: 0.20,
            green_tint: [0.032, 0.082, 0.032],
            seed_off: 2.7,
        },
        // 2: Wind-Sculpted Gnarled
        SpruceVariant {
            height: 8.9,
            lean: [0.46, -0.28],
            base_r: 2.55,
            tiers: 9,
            jitter: 0.30,
            green_tint: [0.038, 0.084, 0.030],
            seed_off: 4.3,
        },
        // 3: Slender Young Spruce
        SpruceVariant {
            height: 7.6,
            lean: [-0.11, -0.09],
            base_r: 2.05,
            tiers: 8,
            jitter: 0.14,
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
    }; INDIRECT_CMD_COUNT];

    for (vi, var) in variants.iter().enumerate() {
        let fi = indices.len() as u32;
        push_spruce_lod(&mut verts, &mut indices, var, false);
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
    push_spruce_lod(&mut verts, &mut indices, &variants[0], true);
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

    // 6: Procedural Fractured Granite Boulder
    let rock_fi = indices.len() as u32;
    push_fractured_granite_boulder(&mut verts, &mut indices);
    let rock_ic = indices.len() as u32 - rock_fi;
    cmds[6] = DrawIndexedIndirectCommand {
        index_count: rock_ic,
        instance_count: 0,
        first_index: rock_fi,
        vertex_offset: 0,
        first_instance: 6 * MAX_INSTANCES_PER_TYPE,
    };

    // 7: Nordic Shrub Cluster (14-card / 28-tri splayed dome reusing u_branch_tex)
    let shrub_fi = indices.len() as u32;
    push_nordic_shrub_cluster(&mut verts, &mut indices);
    let shrub_ic = indices.len() as u32 - shrub_fi;
    cmds[7] = DrawIndexedIndirectCommand {
        index_count: shrub_ic,
        instance_count: 0,
        first_index: shrub_fi,
        vertex_offset: 0,
        first_instance: 7 * MAX_INSTANCES_PER_TYPE,
    };

    // 8: 3D Grass Clump (7 curved, tapered blades = 35 tris, zero discard)
    let grass_fi = indices.len() as u32;
    push_grass_clump(&mut verts, &mut indices);
    let grass_ic = indices.len() as u32 - grass_fi;
    cmds[8] = DrawIndexedIndirectCommand {
        index_count: grass_ic,
        instance_count: 0,
        first_index: grass_fi,
        vertex_offset: 0,
        first_instance: 8 * MAX_INSTANCES_PER_TYPE,
    };

    let orb_first_index = indices.len() as u32;
    push_light_orb_sphere(&mut verts, &mut indices);
    let orb_index_count = indices.len() as u32 - orb_first_index;

    let mat_sphere_first_index = indices.len() as u32;
    push_material_sphere(&mut verts, &mut indices);
    let mat_sphere_index_count = indices.len() as u32 - mat_sphere_first_index;

    let birch_first_index = indices.len() as u32;
    push_silver_birch(&mut verts, &mut indices);
    let birch_index_count = indices.len() as u32 - birch_first_index;

    let oak_first_index = indices.len() as u32;
    push_ancient_oak(&mut verts, &mut indices);
    let oak_index_count = indices.len() as u32 - oak_first_index;

    // 9: Ancient Oak, 10: Silver Birch (main island mixed forest scatter)
    cmds[9] = DrawIndexedIndirectCommand {
        index_count: oak_index_count,
        instance_count: 0,
        first_index: oak_first_index,
        vertex_offset: 0,
        first_instance: 9 * MAX_INSTANCES_PER_TYPE,
    };
    cmds[10] = DrawIndexedIndirectCommand {
        index_count: birch_index_count,
        instance_count: 0,
        first_index: birch_first_index,
        vertex_offset: 0,
        first_instance: 10 * MAX_INSTANCES_PER_TYPE,
    };

    // 11..15: Shadow impostors for arch in 0..5
    for arch in 0..5usize {
        cmds[11 + arch] = DrawIndexedIndirectCommand {
            index_count: cmds[5].index_count,
            instance_count: 0,
            first_index: cmds[5].first_index,
            vertex_offset: 0,
            first_instance: (arch as u32) * MAX_INSTANCES_PER_TYPE,
        };
    }

    ProceduralMeshes {
        verts,
        indices,
        base_cmds: cmds,
        orb_first_index,
        orb_index_count,
        mat_sphere_first_index,
        mat_sphere_index_count,
        birch_first_index,
        birch_index_count,
        oak_first_index,
        oak_index_count,
    }
}

#[allow(clippy::too_many_arguments)]
fn push_tapered_limb(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    pts: &[Vec3],
    radii: &[f32],
    sides: u32,
    base_color: [f32; 3],
    dark_base_y: f32,
    dark_color: [f32; 3],
    buttress_amp: f32,
    buttress_lobes: f32,
    sway_base: f32,
    sway_tip: f32,
    uv_v_scale: f32,
) {
    let base = verts.len() as u32;
    let n_pts = pts.len();
    for (pi, &p) in pts.iter().enumerate() {
        let t = pi as f32 / (n_pts.saturating_sub(1)).max(1) as f32;
        let dir = if pi + 1 < n_pts {
            (pts[pi + 1] - p).normalize_or_zero()
        } else {
            (p - pts[pi - 1]).normalize_or_zero()
        };
        let ref_up = if dir.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
        let tangent = dir.cross(ref_up).normalize_or_zero();
        let bitangent = dir.cross(tangent).normalize_or_zero();
        let r0 = radii[pi];
        let flare_t = if dark_base_y > 0.0 {
            ((0.9 - p.y) / 1.4).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bark_blend = if dark_base_y > 0.0 {
            (p.y / dark_base_y).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let col = [
            dark_color[0] + (base_color[0] - dark_color[0]) * bark_blend,
            dark_color[1] + (base_color[1] - dark_color[1]) * bark_blend,
            dark_color[2] + (base_color[2] - dark_color[2]) * bark_blend,
        ];
        let sway = sway_base + (sway_tip - sway_base) * t;
        for si in 0..=sides {
            let u = si as f32 / sides as f32;
            let a = u * std::f32::consts::TAU;
            let (s, c) = a.sin_cos();
            let lobe =
                1.0 + buttress_amp * flare_t * flare_t * (0.6 + 0.4 * (buttress_lobes * a).cos());
            let radial_dir = tangent * c + bitangent * s;
            let pos = p + radial_dir * (r0 * lobe);
            verts.push(FoliageVertex {
                pos: pos.to_array(),
                normal: radial_dir.normalize_or_zero().to_array(),
                color_sway: [col[0], col[1], col[2], sway],
                uv: [2.0 + u, t * uv_v_scale],
            });
        }
    }
    let stride = sides + 1;
    for pi in 0..(n_pts - 1) as u32 {
        for si in 0..sides {
            let b0 = base + pi * stride + si;
            let b1 = b0 + 1;
            let t0 = base + (pi + 1) * stride + si;
            let t1 = t0 + 1;
            indices.extend_from_slice(&[b0, b1, t0, t0, b1, t1]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_broadleaf_cross(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    yaw: f32,
    width: f32,
    height: f32,
    droop: f32,
    color: [f32; 3],
    ao: f32,
    sway_top: f32,
    sway_bot: f32,
    v_min: f32,
    v_max: f32,
    crown_center: Vec3,
) {
    let hw = width * 0.5;
    let hh = height * 0.5;
    let canopy_out = (center - crown_center).normalize_or_zero();
    for ci in 0..2u32 {
        let az = yaw + (ci as f32) * std::f32::consts::FRAC_PI_2;
        let (sa, ca) = az.sin_cos();
        let right = Vec3::new(ca * hw, 0.0, sa * hw);
        let fwd = Vec3::new(-sa, 0.0, ca);
        let card_n = (fwd + Vec3::Y * 0.25).normalize_or_zero();
        let n = (canopy_out * 0.75 + card_n * 0.25)
            .normalize_or_zero()
            .to_array();
        let p_bl = center - right - Vec3::Y * hh + fwd * (droop * 0.35);
        let p_br = center + right - Vec3::Y * hh + fwd * (droop * 0.35);
        let p_tl = center - right + Vec3::Y * hh;
        let p_tr = center + right + Vec3::Y * hh;
        let base = verts.len() as u32;
        let c = [color[0] * ao, color[1] * ao, color[2] * ao];
        verts.push(FoliageVertex {
            pos: p_bl.to_array(),
            normal: n,
            color_sway: [c[0], c[1], c[2], sway_bot],
            uv: [-3.0, v_min],
        });
        verts.push(FoliageVertex {
            pos: p_br.to_array(),
            normal: n,
            color_sway: [c[0], c[1], c[2], sway_bot],
            uv: [-2.0, v_min],
        });
        verts.push(FoliageVertex {
            pos: p_tl.to_array(),
            normal: n,
            color_sway: [c[0], c[1], c[2], sway_top],
            uv: [-3.0, v_max],
        });
        verts.push(FoliageVertex {
            pos: p_tr.to_array(),
            normal: n,
            color_sway: [c[0], c[1], c[2], sway_top],
            uv: [-2.0, v_max],
        });
        indices.extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    }
}

fn push_silver_birch(verts: &mut Vec<FoliageVertex>, indices: &mut Vec<u32>) {
    let white_bark = [0.78_f32, 0.76, 0.72];
    let dark_base = [0.16_f32, 0.14, 0.12];
    let leaf_col = [0.18_f32, 0.30, 0.09];
    let height = 11.2_f32;
    let segs = 10usize;
    let crown_center = Vec3::new(0.0, 7.2, 0.0);
    let mut trunk_pts = Vec::with_capacity(segs + 1);
    let mut trunk_r = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let t = i as f32 / segs as f32;
        let y = -0.35 + (height + 0.35) * t;
        let x = 0.20 * (t * 2.1).sin() * t + 0.14 * t * t;
        let z = -0.14 * (t * 1.9).cos() * t;
        let r = 0.24 * (1.0 - t * 0.90).powf(0.95) + 0.015;
        trunk_pts.push(Vec3::new(x, y, z));
        trunk_r.push(r);
    }
    push_tapered_limb(
        verts, indices, &trunk_pts, &trunk_r, 8, white_bark, 1.5, dark_base, 0.28, 4.0, 0.0, 0.28,
        5.5,
    );

    // 14 smooth, ascending 5-point curved limbs (no /\ coat-hanger bends, no naked vertical sticks).
    let limb_count = 14u32;
    for li in 0..limb_count {
        let h0 = variant_hash(2027, li, 0);
        let h1 = variant_hash(2027, li, 1);
        let h2 = variant_hash(2027, li, 2);
        let h_frac = 0.28 + (li as f32 / (limb_count - 1) as f32) * 0.62;
        let ti = (h_frac * segs as f32).clamp(0.0, (segs - 1) as f32);
        let idx = ti as usize;
        let frac = ti - idx as f32;
        let root = trunk_pts[idx].lerp(trunk_pts[idx + 1], frac);
        let az = (li as f32) * 2.39996 + (h0 - 0.5) * 0.40;
        let dir_xz = Vec3::new(az.cos(), 0.0, az.sin());
        let spread = (1.9 + 1.15 * h1) * (1.0 - 0.55 * (h_frac - 0.28) / 0.62);
        let rise = spread * (0.65 + 0.35 * h2) + 0.45;
        let mut pts = [Vec3::ZERO; 5];
        let mut rads = [0.0_f32; 5];
        let r0 = 0.058 * (1.0 - 0.48 * h_frac);
        for k in 0..5usize {
            let s = k as f32 / 4.0;
            // Smooth parabolic upward-and-outward arc: y rises steadily.
            pts[k] = root + dir_xz * (spread * s) + Vec3::Y * (rise * s.powf(0.82));
            rads[k] = r0 * (1.0 - 0.78 * s);
        }
        push_tapered_limb(
            verts,
            indices,
            &pts,
            &rads,
            5,
            white_bark,
            0.0,
            white_bark,
            0.0,
            1.0,
            0.10 + 0.14 * h_frac,
            0.44 + 0.22 * h_frac,
            2.0,
        );

        // Wrap overlapping crossed leaf-spray cards around, along & covering each limb (30%..105%).
        let card_steps = 4u32;
        for wi in 0..card_steps {
            let wh = variant_hash(2111, li, wi);
            let wt = 0.30 + (wi as f32 / (card_steps - 1) as f32) * 0.75;
            let seg_f = (wt.clamp(0.0, 1.0)) * 4.0;
            let si = (seg_f as usize).min(3);
            let sf = seg_f - si as f32;
            let anchor = pts[si].lerp(pts[si + 1], sf);
            let off = Vec3::new((wh - 0.5) * 0.48, (h2 - 0.5) * 0.32, (h1 - 0.5) * 0.48);
            let ao = 0.48 + 0.52 * (0.45 * h_frac + 0.55 * (wi as f32 / 3.0));
            let w_card = 0.95 + 0.65 * wh;
            let h_card = 1.20 + 0.60 * h2;
            push_broadleaf_cross(
                verts,
                indices,
                anchor + off,
                az + (wi as f32) * 1.05 + (wh - 0.5) * 0.45,
                w_card,
                h_card,
                (wh - 0.5) * 0.35,
                leaf_col,
                ao,
                0.42,
                0.86,
                0.51,
                0.99,
                crown_center,
            );
        }
    }

    // Tapered conical-oval upper crown (y = 7.8..11.5 m)
    for ci in 0..10u32 {
        let ch = variant_hash(2237, ci, 0);
        let t = ci as f32 / 9.0;
        let y = 7.8 + t * 3.7;
        let r = (1.0 - t * 0.85) * 1.15;
        let az = (ci as f32) * 2.39996;
        let p = Vec3::new(az.cos() * r, y, az.sin() * r);
        push_broadleaf_cross(
            verts,
            indices,
            p,
            az,
            1.15 - 0.25 * t + 0.25 * ch,
            1.35 + 0.25 * ch,
            (ch - 0.5) * 0.30,
            leaf_col,
            0.78 + 0.22 * t,
            0.85,
            0.48,
            0.51,
            0.99,
            crown_center,
        );
    }
}

fn push_ancient_oak(verts: &mut Vec<FoliageVertex>, indices: &mut Vec<u32>) {
    let dark_bark = [0.14_f32, 0.10, 0.075];
    let leaf_col = [0.075_f32, 0.155, 0.045];
    let height = 9.8_f32;
    let segs = 8usize;
    let crown_center = Vec3::new(0.0, 6.8, 0.0);
    let mut trunk_pts = Vec::with_capacity(segs + 1);
    let mut trunk_r = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let t = i as f32 / segs as f32;
        let y = -0.45 + (height * 0.56 + 0.45) * t;
        let x = 0.28 * (t * 2.8).sin() * t;
        let z = 0.22 * (t * 2.3).cos() * t;
        // Smooth taper to a narrow neck so no flat-cut thick stump is visible at the top.
        let r = 0.62 * (1.0 - t * 0.80).powf(0.85);
        trunk_pts.push(Vec3::new(x, y, z));
        trunk_r.push(r);
    }
    push_tapered_limb(
        verts,
        indices,
        &trunk_pts,
        &trunk_r,
        10,
        dark_bark,
        1.8,
        [0.09, 0.07, 0.05],
        0.48,
        5.0,
        0.0,
        0.08,
        4.5,
    );

    // 3 ascending central crown leader boughs climbing from trunk split (y ~ 4.8 m) to 8.2..9.6 m.
    let split_root = trunk_pts[segs - 1];
    for li in 0..3u32 {
        let lh = variant_hash(3001, li, 0);
        let az = (li as f32 / 3.0) * std::f32::consts::TAU + 0.35;
        let dir_xz = Vec3::new(az.cos(), 0.0, az.sin());
        let h_top = 8.2 + lh * 1.4;
        let p1 = split_root + dir_xz * 0.55 + Vec3::Y * 1.1;
        let p2 = split_root + dir_xz * 1.25 + Vec3::Y * 2.5;
        let p3 = Vec3::new(dir_xz.x * 1.85, h_top, dir_xz.z * 1.85);
        push_tapered_limb(
            verts,
            indices,
            &[split_root, p1, p2, p3],
            &[0.18, 0.13, 0.08, 0.035],
            5,
            dark_bark,
            0.0,
            dark_bark,
            0.0,
            1.0,
            0.08,
            0.30,
            2.6,
        );
        for ci in 0..4u32 {
            let ch = variant_hash(3011, li, ci);
            let off = Vec3::new((ch - 0.5) * 1.2, (ci as f32 - 1.5) * 0.42, (lh - 0.5) * 1.2);
            push_broadleaf_cross(
                verts,
                indices,
                p2.lerp(p3, ci as f32 / 3.0) + off,
                az + (ci as f32) * 1.1,
                1.35 + 0.45 * ch,
                1.25 + 0.40 * ch,
                0.22,
                leaf_col,
                0.68 + 0.32 * (ci as f32 / 3.0),
                0.42,
                0.18,
                0.01,
                0.49,
                crown_center,
            );
        }
    }

    let bough_count = 7u32;
    for bi in 0..bough_count {
        let h0 = variant_hash(3019, bi, 0);
        let h1 = variant_hash(3019, bi, 1);
        let h2 = variant_hash(3019, bi, 2);
        let az = (bi as f32 / bough_count as f32) * std::f32::consts::TAU + (h0 - 0.5) * 0.35;
        let root_t = 0.62 + 0.36 * h1;
        let idx = (root_t * (segs - 1) as f32) as usize;
        let root = trunk_pts[idx];
        let dir_xz = Vec3::new(az.cos(), 0.0, az.sin());
        let spread = 4.6 + 1.8 * h2;
        let rise = 2.6 + 1.6 * h1;
        let p1 = root + dir_xz * (spread * 0.36) + Vec3::Y * (rise * 0.55);
        let p2 = root + dir_xz * (spread * 0.72) + Vec3::Y * (rise * 0.88 - 0.35 * h0);
        let p3 = root + dir_xz * spread + Vec3::Y * (rise * 0.72 + 0.45 * h2);
        let r0 = 0.24 + 0.06 * h1;
        push_tapered_limb(
            verts,
            indices,
            &[root, p1, p2, p3],
            &[r0, r0 * 0.68, r0 * 0.42, r0 * 0.18],
            6,
            dark_bark,
            0.0,
            dark_bark,
            0.0,
            1.0,
            0.06,
            0.26,
            3.0,
        );

        // Secondary & tertiary forks + domed multi-lobed broadleaf clusters
        for si in 0..4u32 {
            let sign = if si % 2 == 0 { -1.0_f32 } else { 1.0_f32 };
            let sh = variant_hash(3121, bi, si);
            let sub_az = az + sign * (0.42 + 0.32 * sh);
            let sub_dir = Vec3::new(sub_az.cos(), 0.0, sub_az.sin());
            let sub_root = p1.lerp(p2, 0.22 + 0.24 * (si as f32));
            let sub_mid = sub_root + sub_dir * (0.95 + 0.55 * sh) + Vec3::Y * (0.45 + 0.35 * h1);
            let sub_tip = sub_root + sub_dir * (1.85 + 1.05 * sh) + Vec3::Y * (0.85 + 0.75 * h1);
            push_tapered_limb(
                verts,
                indices,
                &[sub_root, sub_mid, sub_tip],
                &[r0 * 0.42, r0 * 0.26, r0 * 0.12],
                5,
                dark_bark,
                0.0,
                dark_bark,
                0.0,
                1.0,
                0.14,
                0.38,
                1.8,
            );
            let inner_ao = 0.72 + 0.24 * sh;
            push_broadleaf_cross(
                verts,
                indices,
                sub_tip + Vec3::Y * 0.22,
                sub_az,
                1.25 + 0.35 * sh,
                1.15 + 0.30 * h0,
                0.18,
                leaf_col,
                inner_ao,
                0.42,
                0.18,
                0.01,
                0.49,
                Vec3::new(0.0, 7.0, 0.0),
            );
            push_broadleaf_cross(
                verts,
                indices,
                sub_mid + Vec3::Y * 0.35,
                sub_az + 0.7,
                1.15 + 0.25 * sh,
                1.05 + 0.25 * h2,
                0.16,
                leaf_col,
                inner_ao * 0.92,
                0.38,
                0.16,
                0.01,
                0.49,
                Vec3::new(0.0, 7.0, 0.0),
            );
        }
        // Outer dome lobe cards
        push_broadleaf_cross(
            verts,
            indices,
            p2 + Vec3::Y * 0.45,
            az + 0.5,
            1.65,
            1.45,
            0.18,
            leaf_col,
            0.78,
            0.35,
            0.16,
            0.01,
            0.49,
            Vec3::new(0.0, 7.0, 0.0),
        );
        push_broadleaf_cross(
            verts,
            indices,
            p3 + Vec3::Y * 0.35,
            az,
            1.55 + 0.35 * h1,
            1.45 + 0.35 * h2,
            0.20,
            leaf_col,
            0.96,
            0.48,
            0.20,
            0.01,
            0.49,
            Vec3::new(0.0, 7.0, 0.0),
        );
    }

    // Broad central crown dome
    let crown_top = trunk_pts[segs] + Vec3::Y * 2.5;
    for ci in 0..4u32 {
        let az = (ci as f32 / 4.0) * std::f32::consts::TAU;
        let off = Vec3::new(az.cos() * 1.45, 0.35 * (ci as f32 % 2.0), az.sin() * 1.45);
        push_broadleaf_cross(
            verts,
            indices,
            crown_top + off,
            az,
            1.65,
            1.55,
            0.16,
            leaf_col,
            0.94,
            0.44,
            0.18,
            0.01,
            0.49,
            Vec3::new(0.0, 7.0, 0.0),
        );
    }
}

fn push_material_sphere(verts: &mut Vec<FoliageVertex>, indices: &mut Vec<u32>) {
    const RINGS: u32 = 32;
    const SEGS: u32 = 48;
    const RADIUS: f32 = 1.6;
    let base = verts.len() as u32;
    for r in 0..=RINGS {
        let v = r as f32 / RINGS as f32;
        let phi = v * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for s in 0..=SEGS {
            let u = s as f32 / SEGS as f32;
            let theta = u * std::f32::consts::TAU;
            let (st, ct) = theta.sin_cos();
            let nx = sp * ct;
            let ny = cp;
            let nz = sp * st;
            verts.push(FoliageVertex {
                pos: [nx * RADIUS, ny * RADIUS, nz * RADIUS],
                normal: [nx, ny, nz],
                color_sway: [1.0, 1.0, 1.0, 0.0],
                uv: [u, v],
            });
        }
    }
    let stride = SEGS + 1;
    for r in 0..RINGS {
        for s in 0..SEGS {
            let a = base + r * stride + s;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
}

fn push_light_orb_sphere(verts: &mut Vec<FoliageVertex>, indices: &mut Vec<u32>) {
    const RINGS: u32 = 12;
    const SEGS: u32 = 16;
    let base = verts.len() as u32;
    for r in 0..=RINGS {
        let v = r as f32 / RINGS as f32;
        let phi = v * std::f32::consts::PI;
        let y = phi.cos();
        let sr = phi.sin();
        for s in 0..=SEGS {
            let u = s as f32 / SEGS as f32;
            let theta = u * std::f32::consts::TAU;
            let x = sr * theta.cos();
            let z = sr * theta.sin();
            verts.push(FoliageVertex {
                pos: [x, y, z],
                normal: [x, y, z],
                color_sway: [1.0, 1.0, 1.0, 0.0],
                uv: [-9.0, 0.0],
            });
        }
    }
    let stride = SEGS + 1;
    for r in 0..RINGS {
        for s in 0..SEGS {
            let a = base + r * stride + s;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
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

fn build_broadleaf_atlas_rgba() -> Vec<u8> {
    let w = 512usize;
    let h = 1024usize;
    let mut px = vec![0u8; w * h * 4];

    let mut set_px = |x: i32, y: i32, r: u8, g: u8, b: u8, a: u8| {
        if x >= 0 && x < w as i32 && y >= 0 && y < h as i32 {
            let i = (y as usize * w + x as usize) * 4;
            if a >= px[i + 3] || a > 200 {
                px[i] = r;
                px[i + 1] = g;
                px[i + 2] = b;
                px[i + 3] = a;
            }
        }
    };

    // Helper: draw a woody stem segment
    let draw_stem = |x0: f32,
                     y0: f32,
                     x1: f32,
                     y1: f32,
                     rad: f32,
                     col: [u8; 3],
                     set: &mut dyn FnMut(i32, i32, u8, u8, u8, u8)| {
        let steps = ((x1 - x0).hypot(y1 - y0) * 1.5).max(8.0) as i32;
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let cx = x0 + (x1 - x0) * t;
            let cy = y0 + (y1 - y0) * t;
            let r = rad.max(1.0);
            let ri = r.ceil() as i32;
            for dy in -ri..=ri {
                for dx in -ri..=ri {
                    if (dx * dx + dy * dy) as f32 <= r * r {
                        set(cx as i32 + dx, cy as i32 + dy, col[0], col[1], col[2], 255);
                    }
                }
            }
        }
    };

    // Top half (y in 0..512): dense Oak twig spray (dark woody stems + ~64 lobed oak leaves)
    draw_stem(256.0, 490.0, 256.0, 50.0, 4.5, [52, 38, 28], &mut set_px);
    for b in 0..7u32 {
        let side = if b % 2 == 0 { -1.0_f32 } else { 1.0_f32 };
        let by = 430.0 - (b as f32) * 56.0;
        let bx1 = 256.0 + side * (115.0 + 42.0 * variant_hash(4001, b, 0));
        let by1 = by - 48.0 - 25.0 * variant_hash(4001, b, 1);
        draw_stem(256.0, by, bx1, by1, 2.8, [56, 40, 30], &mut set_px);
    }
    for li in 0..64u32 {
        let h0 = variant_hash(4109, li, 0);
        let h1 = variant_hash(4109, li, 1);
        let h2 = variant_hash(4109, li, 2);
        let h3 = variant_hash(4109, li, 3);
        let ang = (li as f32) * 2.39996 + (h0 - 0.5) * 0.4;
        let dist = 28.0 + 188.0 * h1.powf(0.62);
        let cx = 256.0 + ang.cos() * dist;
        let cy = 262.0 + ang.sin() * dist * 0.96;
        let leaf_len = 28.0 + 20.0 * h2;
        let leaf_wid = leaf_len * 0.62;
        let (sa, ca) = (ang + (h3 - 0.5) * 0.6).sin_cos();
        let shade = 0.72 + 0.28 * (dist / 220.0);
        let ri = (leaf_len * 1.35) as i32;
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                let lx = dx as f32 * ca + dy as f32 * sa;
                let ly = -dx as f32 * sa + dy as f32 * ca;
                let nx = lx / leaf_len;
                let ny = ly / leaf_wid;
                let lobe = 1.0 + 0.26 * (nx * 9.5).sin();
                let d2 = (nx * nx) + (ny * ny) / (lobe * lobe);
                if d2 <= 1.0 {
                    let vein = if ny.abs() < 0.08 { 1.18 } else { 1.0 };
                    let r = ((52.0 + 26.0 * h2) * shade * vein).clamp(0.0, 255.0) as u8;
                    let g = ((102.0 + 38.0 * h3) * shade * vein).clamp(0.0, 255.0) as u8;
                    let b = ((30.0 + 14.0 * h0) * shade * vein).clamp(0.0, 255.0) as u8;
                    set_px(cx as i32 + dx, cy as i32 + dy, r, g, b, 255);
                }
            }
        }
    }

    // Bottom half (y in 512..1024): airy Silver Birch weeping spray (hanging twigs + ~82 serrated leaves)
    for b in 0..5u32 {
        let bx = 100.0 + (b as f32) * 78.0 + (variant_hash(5003, b, 0) - 0.5) * 28.0;
        let by0 = 528.0 + 24.0 * variant_hash(5003, b, 1);
        let bx1 = bx + (variant_hash(5003, b, 2) - 0.5) * 44.0;
        let by1 = 985.0 - 45.0 * variant_hash(5003, b, 3);
        draw_stem(bx, by0, bx1, by1, 1.8, [68, 58, 48], &mut set_px);
    }
    for li in 0..82u32 {
        let h0 = variant_hash(5113, li, 0);
        let h1 = variant_hash(5113, li, 1);
        let h2 = variant_hash(5113, li, 2);
        let h3 = variant_hash(5113, li, 3);
        let twig = li % 5;
        let bx = 100.0 + (twig as f32) * 78.0;
        let t = (li / 5) as f32 / 16.0;
        let side = if li % 2 == 0 { -1.0_f32 } else { 1.0_f32 };
        let cx = bx + side * (16.0 + 36.0 * h0);
        let cy = 548.0 + t * 410.0 + (h1 - 0.5) * 24.0;
        let leaf_len = 22.0 + 14.0 * h2;
        let leaf_wid = leaf_len * 0.66;
        let ang = std::f32::consts::FRAC_PI_2 + side * (0.48 + 0.35 * h3);
        let (sa, ca) = ang.sin_cos();
        let shade = 0.78 + 0.22 * h1;
        let ri = (leaf_len * 1.3) as i32;
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                let lx = dx as f32 * ca + dy as f32 * sa;
                let ly = -dx as f32 * sa + dy as f32 * ca;
                let nx = lx / leaf_len;
                let ny = ly / leaf_wid;
                let serrate = 1.0 + 0.12 * (nx * 24.0).sin();
                let taper = (1.0 - nx.clamp(-1.0, 1.0) * 0.35).max(0.2);
                let d2 = (nx * nx) + (ny * ny) / (taper * taper * serrate * serrate);
                if d2 <= 1.0 {
                    let vein = if ny.abs() < 0.08 { 1.15 } else { 1.0 };
                    let r = ((88.0 + 34.0 * h2) * shade * vein).clamp(0.0, 255.0) as u8;
                    let g = ((146.0 + 42.0 * h3) * shade * vein).clamp(0.0, 255.0) as u8;
                    let b = ((40.0 + 18.0 * h0) * shade * vein).clamp(0.0, 255.0) as u8;
                    set_px(cx as i32 + dx, cy as i32 + dy, r, g, b, 255);
                }
            }
        }
    }

    px
}

#[allow(dead_code)]
fn build_granite_rock_texture() -> Vec<u8> {
    let size = 512usize;
    let mut px = vec![0u8; size * size * 4];

    let hash2 = |ix: i32, iy: i32, seed: u32| -> (f32, f32) {
        let mut h = (ix.wrapping_mul(374761393) ^ iy.wrapping_mul(668265263)) as u32;
        h = h.wrapping_add(seed.wrapping_mul(0x9E37_79B9));
        h = (h ^ (h >> 13)).wrapping_mul(1274126177);
        let hx = ((h ^ (h >> 16)) & 0xFFFF) as f32 / 65535.0;
        let h2 = h.wrapping_mul(0x85EB_CA6B) ^ (h >> 15);
        let hy = (h2 & 0xFFFF) as f32 / 65535.0;
        (hx, hy)
    };

    let worley_edge = |u: f32, v: f32, period: i32, seed: u32| -> f32 {
        let fu = u * period as f32;
        let fv = v * period as f32;
        let cx = fu.floor() as i32;
        let cy = fv.floor() as i32;
        let mut f1 = 1e9_f32;
        let mut f2 = 1e9_f32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let gx = (cx + dx).rem_euclid(period);
                let gy = (cy + dy).rem_euclid(period);
                let (ox, oy) = hash2(gx, gy, seed);
                let px_ = (cx + dx) as f32 + ox;
                let py_ = (cy + dy) as f32 + oy;
                let ddx = fu - px_;
                let ddy = fv - py_;
                let d = (ddx * ddx + ddy * ddy).sqrt();
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
        (f2 - f1).clamp(0.0, 1.0)
    };

    let value_noise_tile = |u: f32, v: f32, period: i32, seed: u32| -> f32 {
        let fu = u * period as f32;
        let fv = v * period as f32;
        let x0 = fu.floor() as i32;
        let y0 = fv.floor() as i32;
        let fx = fu - x0 as f32;
        let fy = fv - y0 as f32;
        let sx = fx * fx * (3.0 - 2.0 * fx);
        let sy = fy * fy * (3.0 - 2.0 * fy);
        let n00 = hash2(x0.rem_euclid(period), y0.rem_euclid(period), seed).0;
        let n10 = hash2((x0 + 1).rem_euclid(period), y0.rem_euclid(period), seed).0;
        let n01 = hash2(x0.rem_euclid(period), (y0 + 1).rem_euclid(period), seed).0;
        let n11 = hash2(
            (x0 + 1).rem_euclid(period),
            (y0 + 1).rem_euclid(period),
            seed,
        )
        .0;
        let nx0 = n00 + (n10 - n00) * sx;
        let nx1 = n01 + (n11 - n01) * sx;
        nx0 + (nx1 - nx0) * sy
    };

    let ridged_fbm = |u: f32, v: f32| -> f32 {
        let r1 = 1.0 - (value_noise_tile(u, v, 16, 17) * 2.0 - 1.0).abs();
        let r2 = 1.0 - (value_noise_tile(u, v, 32, 43) * 2.0 - 1.0).abs();
        let r3 = 1.0 - (value_noise_tile(u, v, 64, 91) * 2.0 - 1.0).abs();
        (r1 * 0.50 + r2 * 0.30 + r3 * 0.20).clamp(0.0, 1.0)
    };

    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    for y in 0..size {
        for x in 0..size {
            let u = x as f32 / size as f32;
            let v = y as f32 / size as f32;

            // Domain warp so strata and hairline fissures flow organically (never a grid).
            let wx = (value_noise_tile(u, v, 4, 13) - 0.5) * 0.14
                + (value_noise_tile(u, v, 8, 29) - 0.5) * 0.06;
            let wy = (value_noise_tile(u, v, 4, 37) - 0.5) * 0.14
                + (value_noise_tile(u, v, 8, 61) - 0.5) * 0.06;
            let wu = (u + wx).rem_euclid(1.0);
            let wv = (v + wy).rem_euclid(1.0);

            // Layered directional Nordic granite / gneiss foliation & cleavage bands.
            let strata_macro = value_noise_tile(wu, wv * 2.0, 6, 71);
            let strata_mid = value_noise_tile(wu, wv * 2.0, 14, 113);
            let strata_fine = value_noise_tile(wu, wv * 2.0, 28, 157);
            let strata =
                (strata_macro * 0.52 + strata_mid * 0.30 + strata_fine * 0.18).clamp(0.0, 1.0);

            // Ridged micro-roughness for chiseled granite surface relief.
            let rfbm = ridged_fbm(wu, wv);

            // Sparse, clustered irregular hairline fissures (not cobblestone Voronoi).
            let frac_mask = smoothstep(0.42, 0.72, value_noise_tile(u, v, 4, 193));
            let w_edge = worley_edge(wu, wv, 5, 101);
            let hairline = smoothstep(0.0, 0.055, w_edge);
            let fissure = 1.0 - (1.0 - hairline) * frac_mask * 0.85;

            // Fine mineral crystal speckle (subtle quartz / biotite grain at 512x512).
            let sp = hash2(x as i32, y as i32, 733).0;
            let quartz = smoothstep(0.82, 0.99, sp) * 0.22;
            let biotite = (1.0 - smoothstep(0.01, 0.18, sp)) * 0.24;

            // High-contrast rock relief alpha for POM & micro-normal perturbation.
            let height = ((strata * 0.44 + rfbm * 0.56) * (0.28 + 0.72 * fissure) + quartz * 0.12
                - biotite * 0.10)
                .clamp(0.0, 1.0);

            // Weathered Nordic granite palette: deep dark slate crevices -> pale granite feldspar.
            let t_mid = (height * 1.12 - 0.08).clamp(0.0, 1.0);
            let mut r = 26.0 + (192.0 - 26.0) * t_mid;
            let mut g = 28.0 + (188.0 - 28.0) * t_mid;
            let mut b = 32.0 + (180.0 - 32.0) * t_mid;

            // Subtle crevice lichen / iron weathering tint.
            let lichen_m = (1.0 - smoothstep(0.15, 0.65, fissure))
                * smoothstep(0.35, 0.75, value_noise_tile(u, v, 10, 311));
            r = r + (74.0 - r) * lichen_m * 0.45;
            g = g + (78.0 - g) * lichen_m * 0.45;
            b = b + (58.0 - b) * lichen_m * 0.45;

            // Subtle mineral grain modulation.
            r += (188.0 - r) * quartz;
            g += (186.0 - g) * quartz;
            b += (182.0 - b) * quartz;
            r *= 1.0 - biotite;
            g *= 1.0 - biotite;
            b *= 1.0 - biotite;

            let i = (y * size + x) * 4;
            px[i] = r.clamp(0.0, 255.0) as u8;
            px[i + 1] = g.clamp(0.0, 255.0) as u8;
            px[i + 2] = b.clamp(0.0, 255.0) as u8;
            px[i + 3] = (height * 255.0).clamp(0.0, 255.0) as u8;
        }
    }
    px
}

fn build_spruce_bark_texture() -> Vec<u8> {
    const W: usize = 512;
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

fn push_spruce_lod(
    verts: &mut Vec<FoliageVertex>,
    indices: &mut Vec<u32>,
    var: &SpruceVariant,
    is_lod1: bool,
) {
    let trunk_top = var.height * 0.94;
    let seed = (var.seed_off * 1000.0) as u32;
    if is_lod1 {
        push_bent_trunk(verts, indices, var.height, var.lean, 5, 5);
    } else {
        push_bent_trunk(verts, indices, var.height, var.lean, 6, 6);
        // Occasional dry/dead lower stub branches for natural age variation.
        for di in 0..4u32 {
            let dh = variant_hash(seed.wrapping_add(131), di, 0);
            if dh < 0.35 {
                continue;
            }
            let dy_base = 0.85 + dh * 1.15;
            let dt = (dy_base / trunk_top).clamp(0.0, 1.0);
            let d_root = Vec3::new(var.lean[0] * dt * dt, dy_base, var.lean[1] * dt * dt);
            let d_az = var.seed_off + (di as f32) * 1.57 + (dh - 0.5) * 0.7;
            let d_len = 0.55 + dh * 0.85;
            push_woody_limb(
                verts,
                indices,
                d_root,
                d_az,
                d_len,
                -d_len * (0.35 + dh * 0.25),
                0.038 + dh * 0.022,
                0.0,
                0.04,
            );
        }
    }

    let y_start = 1.45_f32;
    let y_end = var.height * 0.78;
    let denom = (var.tiers.saturating_sub(1)).max(1) as f32;

    for ti in 0..var.tiers {
        let h_frac = ti as f32 / denom;
        let y_base = y_start + (y_end - y_start) * h_frac;
        let radius = var.base_r * (1.0 - 0.62 * h_frac.powf(0.92));
        let count = if h_frac < 0.35 {
            6u32
        } else if h_frac < 0.72 {
            5u32
        } else {
            4u32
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
            let frond_w = bough_len * (0.50 + 0.12 * h);
            let arch = 0.14 * bough_len;

            if !is_lod1 && h_frac < 0.55 {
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
            let main_cols = if is_lod1 { 1 } else { 2 };
            let main_roll = if bi % 2 == 0 { 0.22 } else { -0.22 };
            push_frond_card(
                verts, indices, root, azimuth, bough_len, frond_w, tip_dy, arch, main_roll,
                sway_root, sway_tip, 2, main_cols,
            );
            // Angled lateral / rolled overlapping frond cards (+-32 deg)
            let lat_angle = 32.0_f32.to_radians();
            let lat_len = bough_len * 0.72;
            let lat_w = frond_w * 0.82;
            let lat_dy = tip_dy * 0.70;
            let lat_root = root
                + Vec3::new(azimuth.cos(), 0.0, azimuth.sin()) * (bough_len * 0.28)
                + Vec3::Y * (tip_dy * 0.22);
            let lat_sway_root = sway_root + (sway_tip - sway_root) * 0.28;
            for sign in [-1.0_f32, 1.0_f32] {
                let lat_jitter = if is_lod1 { 0.0 } else { (h - 0.5) * 0.14 };
                let lat_root_j = if is_lod1 {
                    lat_root
                } else {
                    lat_root + Vec3::Y * ((h2 - 0.5) * 0.10)
                };
                push_frond_card(
                    verts,
                    indices,
                    lat_root_j,
                    azimuth + sign * (lat_angle + lat_jitter),
                    lat_len * (1.0 + if is_lod1 { 0.0 } else { (h2 - 0.5) * 0.12 }),
                    lat_w,
                    lat_dy,
                    arch * 0.8,
                    sign * (0.56 + if is_lod1 { 0.0 } else { (h - 0.5) * 0.18 }),
                    lat_sway_root,
                    sway_tip,
                    2,
                    1,
                );
            }
        }

        // Break up continuous brown trunk stripe (0.22..0.78 * height)
        if y_base >= var.height * 0.22 && y_base <= var.height * 0.78 {
            let hug_count = if is_lod1 { 2u32 } else { 3u32 };
            for hi in 0..hug_count {
                let hh = variant_hash(seed.wrapping_add(89), ti as u32, hi);
                let hug_az = tier_twist
                    + (hi as f32 / hug_count as f32) * std::f32::consts::TAU
                    + (hh - 0.5) * 0.65;
                let hug_off = radius * 0.14;
                let hug_root = Vec3::new(
                    cx + hug_az.cos() * hug_off,
                    y_base,
                    cz + hug_az.sin() * hug_off,
                );
                let hug_len = (radius * 0.56).max(0.48);
                let hug_w = (hug_len * 0.72).max(0.36);
                let hug_dy = -hug_len * 0.85;
                let hug_roll = if hi % 2 == 0 { 0.42 } else { -0.42 };
                push_frond_card(
                    verts,
                    indices,
                    hug_root,
                    hug_az,
                    hug_len,
                    hug_w,
                    hug_dy,
                    0.06 * hug_len,
                    hug_roll,
                    0.08 * h_frac,
                    0.22 + 0.65 * h_frac,
                    2,
                    1,
                );
            }
        }

        // Staggered inter-tier fill fronds (LOD 0 only)
        if !is_lod1 && ti + 1 < var.tiers {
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
                    2,
                    1,
                );
            }
        }
    }

    // Seamless upward-swept upper crown (0.74..0.96 * h) with 3D-rolled whorls
    let apex_whorls: [(f32, f32, u32, f32); 6] = [
        (0.74, 1.28, 5, -0.18),
        (0.80, 1.02, 5, 0.08),
        (0.85, 0.78, 5, 0.26),
        (0.89, 0.58, 4, 0.44),
        (0.93, 0.40, 4, 0.64),
        (0.96, 0.24, 4, 0.86),
    ];
    for (wi, (h_ratio, r_whorl, count, dy_ratio)) in apex_whorls.iter().enumerate() {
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
            let w = (len * 0.74).max(0.24);
            let tip_dy = len * *dy_ratio;
            let roll = if bi % 2 == 0 { 0.50 } else { -0.50 };
            push_frond_card(
                verts,
                indices,
                root,
                az,
                len,
                w,
                tip_dy,
                0.08 * len,
                roll,
                0.24 + (wi as f32) * 0.12,
                0.92,
                2,
                1,
            );
        }
    }

    // Seamless tapered spire apex (0.82..1.00 * height) with 3 crossed tapered vertical frond cards
    let crown_y0 = var.height * 0.82;
    let crown_y1 = var.height * 1.00;
    let t0 = (crown_y0 / trunk_top).clamp(0.0, 1.0);
    let t1 = (crown_y1 / trunk_top).clamp(0.0, 1.0);
    let cx0 = var.lean[0] * t0 * t0;
    let cz0 = var.lean[1] * t0 * t0;
    let cx1 = var.lean[0] * t1 * t1;
    let cz1 = var.lean[1] * t1 * t1;
    for ci in 0..3u32 {
        let az = var.seed_off + (ci as f32 / 3.0) * std::f32::consts::PI;
        let (sa, ca) = az.sin_cos();
        let side_b = Vec3::new(ca * 0.38, 0.0, sa * 0.38);
        let side_t = Vec3::new(ca * 0.03, 0.0, sa * 0.03);
        let n = Vec3::new(-sa, 0.22, ca).normalize().to_array();
        let base = verts.len() as u32;
        let p_bl = Vec3::new(cx0, crown_y0, cz0) - side_b;
        let p_br = Vec3::new(cx0, crown_y0, cz0) + side_b;
        let p_tl = Vec3::new(cx1, crown_y1, cz1) - side_t;
        let p_tr = Vec3::new(cx1, crown_y1, cz1) + side_t;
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
            color_sway: [ao_t, ao_t, ao_t, 1.0],
            uv: [0.0, 1.0],
        });
        verts.push(FoliageVertex {
            pos: p_tr.to_array(),
            normal: n,
            color_sway: [ao_t, ao_t, ao_t, 1.0],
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
    sides: u32,
    v_segs: u32,
) {
    let base = verts.len() as u32;
    let y_min = -0.55_f32;
    let y_max = height * 0.94;
    let r0 = 0.30_f32;
    let r1 = 0.015_f32;
    let c0 = [0.085_f32, 0.058, 0.036];
    let c1 = [0.125_f32, 0.082, 0.050];

    for v in 0..=v_segs {
        let t = v as f32 / v_segs as f32;
        let y = y_min + (y_max - y_min) * t;
        let t_above = (y / y_max).clamp(0.0, 1.0);
        let r_base = r1 + (r0 - r1) * (1.0 - t_above).powf(1.55);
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
        for i in 0..=sides {
            let u = i as f32 / sides as f32;
            let a = u * std::f32::consts::TAU;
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
                uv: [2.0 + u, t * 4.0],
            });
        }
    }

    let stride = sides + 1;
    for v in 0..v_segs {
        for i in 0..sides {
            let b0 = base + v * stride + i;
            let b1 = b0 + 1;
            let t0 = base + (v + 1) * stride + i;
            let t1 = t0 + 1;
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
    let sides = 3u32;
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
    rows: usize,
    cols: usize,
) {
    let (sa, ca) = azimuth.sin_cos();
    let fwd = Vec3::new(ca, 0.0, sa);
    let side_flat = Vec3::new(-sa, 0.0, ca);
    let (sr, cr) = roll.sin_cos();
    let side = side_flat * cr + Vec3::Y * sr;
    let up = (side_flat * (-sr) + Vec3::Y * cr).normalize_or_zero();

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

fn push_spruce_lod2_billboard(verts: &mut Vec<FoliageVertex>, indices: &mut Vec<u32>) {
    // 3 crossed vertical quads at 0, 60, 120 deg (6 triangles total)
    // width 5.9 m (+-2.95 m), height 0.0..10.7 m, uv: [4.0 + u, v] for u_impostor_tex
    let half_w = 2.95_f32;
    let y0 = 0.0_f32;
    let y1 = 10.7_f32;
    for angle_deg in [0.0_f32, 60.0, 120.0] {
        let rad = angle_deg.to_radians();
        let (sa, ca) = rad.sin_cos();
        let right = Vec3::new(ca * half_w, 0.0, sa * half_w);
        let n = Vec3::new(-sa, 0.25, ca).normalize().to_array();
        let base = verts.len() as u32;
        verts.push(FoliageVertex {
            pos: (-right + Vec3::Y * y0).to_array(),
            normal: n,
            color_sway: [0.92, 0.92, 0.92, 0.0],
            uv: [4.0, 0.0],
        });
        verts.push(FoliageVertex {
            pos: (right + Vec3::Y * y0).to_array(),
            normal: n,
            color_sway: [0.92, 0.92, 0.92, 0.0],
            uv: [5.0, 0.0],
        });
        verts.push(FoliageVertex {
            pos: (-right + Vec3::Y * y1).to_array(),
            normal: n,
            color_sway: [1.0, 1.0, 1.0, 0.95],
            uv: [4.0, 1.0],
        });
        verts.push(FoliageVertex {
            pos: (right + Vec3::Y * y1).to_array(),
            normal: n,
            color_sway: [1.0, 1.0, 1.0, 0.95],
            uv: [5.0, 1.0],
        });
        indices.extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    }
}

fn build_spruce_impostor_texture(
    verts: &[FoliageVertex],
    lod0_indices: &[u32],
    branch_pixels: &[u8],
    bark_pixels: &[u8],
) -> Vec<u8> {
    const W: usize = 256;
    const H: usize = 256;
    let mut pixels = vec![0u8; W * H * 4];
    let mut z_buf = vec![f32::NEG_INFINITY; W * H];

    for tri in lod0_indices.as_chunks::<3>().0 {
        let v0 = &verts[tri[0] as usize];
        let v1 = &verts[tri[1] as usize];
        let v2 = &verts[tri[2] as usize];

        let x0 = ((v0.pos[0] + 2.95) / 5.90) * (W - 1) as f32;
        let y0 = (v0.pos[1] / 10.7) * (H - 1) as f32;
        let x1 = ((v1.pos[0] + 2.95) / 5.90) * (W - 1) as f32;
        let y1 = (v1.pos[1] / 10.7) * (H - 1) as f32;
        let x2 = ((v2.pos[0] + 2.95) / 5.90) * (W - 1) as f32;
        let y2 = (v2.pos[1] / 10.7) * (H - 1) as f32;

        let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv_area = 1.0 / area;

        let min_x = x0.min(x1).min(x2).floor().max(0.0) as usize;
        let max_x = x0.max(x1).max(x2).ceil().clamp(0.0, (W - 1) as f32) as usize;
        let min_y = y0.min(y1).min(y2).floor().max(0.0) as usize;
        let max_y = y0.max(y1).max(y2).ceil().clamp(0.0, (H - 1) as f32) as usize;

        for py in min_y..=max_y {
            let p_y = py as f32 + 0.5;
            for px in min_x..=max_x {
                let p_x = px as f32 + 0.5;
                let w0 = ((x1 - p_x) * (y2 - p_y) - (x2 - p_x) * (y1 - p_y)) * inv_area;
                let w1 = ((x2 - p_x) * (y0 - p_y) - (x0 - p_x) * (y2 - p_y)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }

                let z = v0.pos[2] * w0 + v1.pos[2] * w1 + v2.pos[2] * w2;
                let idx = py * W + px;
                if z <= z_buf[idx] {
                    continue;
                }

                let u = v0.uv[0] * w0 + v1.uv[0] * w1 + v2.uv[0] * w2;
                let v = v0.uv[1] * w0 + v1.uv[1] * w1 + v2.uv[1] * w2;
                let ao = [
                    v0.color_sway[0] * w0 + v1.color_sway[0] * w1 + v2.color_sway[0] * w2,
                    v0.color_sway[1] * w0 + v1.color_sway[1] * w1 + v2.color_sway[1] * w2,
                    v0.color_sway[2] * w0 + v1.color_sway[2] * w1 + v2.color_sway[2] * w2,
                ];

                let rgb = if u >= 1.5 {
                    let bu = (u - 2.0).rem_euclid(1.0);
                    let bv = v.rem_euclid(1.0);
                    let tx = (bu * 511.0).round() as usize;
                    let ty = (bv * 511.0).round() as usize;
                    let sidx = (ty.min(511) * 512 + tx.min(511)) * 4;
                    [
                        bark_pixels[sidx] as f32 * 0.78,
                        bark_pixels[sidx + 1] as f32 * 0.78,
                        bark_pixels[sidx + 2] as f32 * 0.78,
                    ]
                } else if u >= 0.0 {
                    let bu = u.clamp(0.0, 1.0);
                    let bv = v.clamp(0.0, 1.0);
                    let tx = (bu * 511.0).round() as usize;
                    let ty = (bv * 511.0).round() as usize;
                    let sidx = (ty.min(511) * 512 + tx.min(511)) * 4;
                    if branch_pixels[sidx + 3] < 107 {
                        continue;
                    }
                    [
                        branch_pixels[sidx] as f32,
                        branch_pixels[sidx + 1] as f32,
                        branch_pixels[sidx + 2] as f32,
                    ]
                } else {
                    [60.0, 100.0, 44.0]
                };

                let oidx = idx * 4;
                pixels[oidx] = (rgb[0] * ao[0].clamp(0.45, 1.05)).clamp(0.0, 255.0) as u8;
                pixels[oidx + 1] = (rgb[1] * ao[1].clamp(0.45, 1.05)).clamp(0.0, 255.0) as u8;
                pixels[oidx + 2] = (rgb[2] * ao[2].clamp(0.45, 1.05)).clamp(0.0, 255.0) as u8;
                pixels[oidx + 3] = 255;
                z_buf[idx] = z;
            }
        }
    }

    // 1-pass color dilation to eliminate dark bilinear fringes on transparent edges
    let prev = pixels.clone();
    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) * 4;
            if prev[idx + 3] != 0 {
                continue;
            }
            let mut sum = [0u32; 3];
            let mut count = 0u32;
            let neighbors = [
                (x > 0).then(|| (y * W + (x - 1)) * 4),
                (x + 1 < W).then(|| (y * W + (x + 1)) * 4),
                (y > 0).then(|| ((y - 1) * W + x) * 4),
                (y + 1 < H).then(|| ((y + 1) * W + x) * 4),
            ];
            for n in neighbors.into_iter().flatten() {
                if prev[n + 3] == 255 {
                    sum[0] += prev[n] as u32;
                    sum[1] += prev[n + 1] as u32;
                    sum[2] += prev[n + 2] as u32;
                    count += 1;
                }
            }
            if let (Some(r), Some(g), Some(b)) = (
                sum[0].checked_div(count),
                sum[1].checked_div(count),
                sum[2].checked_div(count),
            ) {
                pixels[idx] = r as u8;
                pixels[idx + 1] = g as u8;
                pixels[idx + 2] = b as u8;
                pixels[idx + 3] = 0;
            }
        }
    }

    pixels
}

fn icosahedron_base() -> ([Vec3; 12], [[usize; 3]; 20]) {
    let t = (1.0_f32 + 5.0_f32.sqrt()) * 0.5;
    let raw = [
        Vec3::new(-1.0, t, 0.0),
        Vec3::new(1.0, t, 0.0),
        Vec3::new(-1.0, -t, 0.0),
        Vec3::new(1.0, -t, 0.0),
        Vec3::new(0.0, -1.0, t),
        Vec3::new(0.0, 1.0, t),
        Vec3::new(0.0, -1.0, -t),
        Vec3::new(0.0, 1.0, -t),
        Vec3::new(t, 0.0, -1.0),
        Vec3::new(t, 0.0, 1.0),
        Vec3::new(-t, 0.0, -1.0),
        Vec3::new(-t, 0.0, 1.0),
    ];
    let mut verts = [Vec3::ZERO; 12];
    for (i, v) in raw.iter().enumerate() {
        verts[i] = v.normalize();
    }
    let tris = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    (verts, tris)
}

fn push_fractured_granite_boulder(verts: &mut Vec<FoliageVertex>, indices: &mut Vec<u32>) {
    let (base_v, base_t) = icosahedron_base();

    let subdivide = |mut vs: Vec<Vec3>, mut ts: Vec<[usize; 3]>, levels: usize| {
        for _ in 0..levels {
            let mut next_t: Vec<[usize; 3]> = Vec::with_capacity(ts.len() * 4);
            let mut mid_cache: std::collections::HashMap<(usize, usize), usize> =
                std::collections::HashMap::new();
            let mut get_mid = |a: usize, b: usize, vs: &mut Vec<Vec3>| -> usize {
                let key = if a < b { (a, b) } else { (b, a) };
                if let Some(&idx) = mid_cache.get(&key) {
                    return idx;
                }
                let m = (vs[a] + vs[b]).normalize();
                let idx = vs.len();
                vs.push(m);
                mid_cache.insert(key, idx);
                idx
            };
            for tri in ts {
                let a = tri[0];
                let b = tri[1];
                let c = tri[2];
                let ab = get_mid(a, b, &mut vs);
                let bc = get_mid(b, c, &mut vs);
                let ca = get_mid(c, a, &mut vs);
                next_t.push([a, ab, ca]);
                next_t.push([b, bc, ab]);
                next_t.push([c, ca, bc]);
                next_t.push([ab, bc, ca]);
            }
            ts = next_t;
        }
        (vs, ts)
    };

    // Subdivide 3x -> 1280 triangles
    let (mut ico_v, ico_t) = subdivide(base_v.to_vec(), base_t.to_vec(), 3);

    // 22 multi-scale granite fracture planes + sculpted horizontal ledges
    let mut cuts: [(Vec3, f32); 22] = [(Vec3::Y, 1.0); 22];
    for (i, slot) in cuts.iter_mut().enumerate() {
        let u = variant_hash(427, i as u32, 0);
        let v = variant_hash(427, i as u32, 1);
        let w = variant_hash(427, i as u32, 2);
        let z = u * 2.0 - 1.0;
        let phi = v * std::f32::consts::TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let pn = Vec3::new(r * phi.cos(), z, r * phi.sin()).normalize();
        let lim = if i < 14 {
            0.48 + w * 0.22
        } else {
            // Secondary angular bevel planes for crisp cleaved Nordic granite facets
            0.60 + w * 0.18
        };
        *slot = (pn, lim);
    }
    for p in &mut ico_v {
        let dir = *p;
        // Irregular jagged silhouette + deeper stepped strata ledges
        let r1 = 1.0 - (dir.x * 3.7 + dir.y * 5.3 + dir.z * 2.9).sin().abs();
        let r2 = 1.0 - (dir.x * 7.9 - dir.y * 4.1 + dir.z * 6.7).cos().abs();
        let r3 = 1.0 - (dir.x * 13.3 + dir.y * 9.7 - dir.z * 11.1).sin().abs();
        let raw_ledge = dir.y * 6.8 + (dir.x * 2.4 - dir.z * 2.1).sin() * 0.55;
        let ledge = (raw_ledge - raw_ledge.floor() - 0.5) * 0.048;
        let disp = (r1 - 0.5) * 0.095 + (r2 - 0.5) * 0.048 + (r3 - 0.5) * 0.022 + ledge;
        *p = dir * (1.0 + disp);
        for &(pn, lim) in &cuts {
            let d = p.dot(pn);
            if d > lim {
                *p -= pn * (d - lim) * 1.0;
            }
        }
        // Slightly flatten/lower the boulder profile so it embeds naturally in the slope.
        p.y *= 0.78;
        p.y -= 0.10;
        // Base skirt extending to y = -0.50 so rocks never float on slopes
        if p.y < -0.22 {
            p.y = -0.50;
        }
    }

    let emit_faceted = |out_v: &mut Vec<FoliageVertex>,
                        out_i: &mut Vec<u32>,
                        src_v: &[Vec3],
                        src_t: &[[usize; 3]]| {
        let mut smooth_n = vec![Vec3::ZERO; src_v.len()];
        for tri in src_t {
            let p0 = src_v[tri[0]];
            let p1 = src_v[tri[1]];
            let p2 = src_v[tri[2]];
            let wn = (p1 - p0).cross(p2 - p0);
            smooth_n[tri[0]] += wn;
            smooth_n[tri[1]] += wn;
            smooth_n[tri[2]] += wn;
        }
        for n in &mut smooth_n {
            *n = n.normalize_or_zero();
        }
        // Emit unshared triangle vertices with 75% flat-faceted / 25% smooth vertex normals
        // for crisp cleaved Nordic granite planes.
        for tri in src_t {
            let p0 = src_v[tri[0]];
            let p1 = src_v[tri[1]];
            let p2 = src_v[tri[2]];
            let face_n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
            let base = out_v.len() as u32;
            for &vi in tri {
                let p = src_v[vi];
                let n = (face_n * 0.75 + smooth_n[vi] * 0.25).normalize_or_zero();
                let ao = 0.34 + ((p.y + 0.50) / 1.40).clamp(0.0, 1.0) * (1.0 - 0.34);
                out_v.push(FoliageVertex {
                    pos: p.to_array(),
                    normal: n.to_array(),
                    color_sway: [ao, ao, ao, 0.0],
                    uv: [-1.0, -1.0],
                });
            }
            out_i.extend_from_slice(&[base, base + 1, base + 2]);
        }
    };

    emit_faceted(verts, indices, &ico_v, &ico_t);

    // 1 companion rock shard (2x subdivided = 320 tris, multi-plane granite normals)
    let shard_offset = Vec3::new(0.76, -0.20, 0.36);
    let shard_scale = 0.40_f32;
    let shard_cuts: [(Vec3, f32); 5] = [
        (Vec3::new(-0.85, 0.42, -0.32).normalize(), 0.60),
        (Vec3::new(0.32, 0.88, 0.34).normalize(), 0.64),
        (Vec3::new(0.45, -0.40, -0.80).normalize(), 0.66),
        (Vec3::new(-0.20, 0.55, 0.81).normalize(), 0.68),
        (Vec3::new(0.78, 0.18, 0.59).normalize(), 0.70),
    ];
    let (mut shard_v, shard_t) = subdivide(base_v.to_vec(), base_t.to_vec(), 2);
    for p in &mut shard_v {
        let dir = *p;
        let wave = (dir.x * 3.5 + dir.y * 5.2 - dir.z * 2.8).sin() * 0.065;
        *p = dir * (1.0 + wave);
        for &(pn, lim) in &shard_cuts {
            let d = p.dot(pn);
            if d > lim {
                *p -= pn * (d - lim) * 0.65;
            }
        }
        *p = *p * shard_scale + shard_offset;
    }
    emit_faceted(verts, indices, &shard_v, &shard_t);
}

fn push_nordic_shrub_cluster(verts: &mut Vec<FoliageVertex>, indices: &mut Vec<u32>) {
    // 32 overlapping 1x1 quad cards (64 tris) reusing u_branch_tex (uv in [0,1]x[0,1])
    // 12 outer radiating low-arching fronds
    for i in 0..12u32 {
        let h = variant_hash(911, i, 0);
        let h2 = variant_hash(911, i, 1);
        let h3 = variant_hash(911, i, 2);
        let az = (i as f32 / 12.0) * std::f32::consts::TAU + (h - 0.5) * 0.28;
        let len = 1.18 + (1.62 - 1.18) * h2;
        let width = 0.98 + (1.30 - 0.98) * h3;
        let pitch = (6.0 + 18.0 * h).to_radians();
        let tip_dy = len * pitch.sin();
        let roll = (h2 - 0.5) * 0.70; // ±0.35 rad
        let root = Vec3::new(az.cos() * 0.14, 0.02, az.sin() * 0.14);
        push_frond_card(
            verts, indices, root, az, len, width, tip_dy, 0.18, roll, 0.0, 0.45, 1, 1,
        );
    }

    // 11 mid-tier angled fronds
    for i in 0..11u32 {
        let h = variant_hash(977, i, 0);
        let h2 = variant_hash(977, i, 1);
        let h3 = variant_hash(977, i, 2);
        let az = (i as f32 / 11.0) * std::f32::consts::TAU + 0.20 + (h - 0.5) * 0.26;
        let len = 0.88 + (1.20 - 0.88) * h2;
        let width = 0.88 + (1.10 - 0.88) * h3;
        let pitch = (28.0 + 22.0 * h).to_radians();
        let tip_dy = len * pitch.sin();
        let roll = (h2 - 0.5) * 0.90; // ±0.45 rad
        let root = Vec3::new(az.cos() * 0.09, 0.06, az.sin() * 0.09);
        push_frond_card(
            verts, indices, root, az, len, width, tip_dy, 0.14, roll, 0.0, 0.48, 1, 1,
        );
    }

    // 9 dense central crown/core fronds rooted near center (0, 0.05..0.25, 0)
    for i in 0..9u32 {
        let h = variant_hash(1031, i, 0);
        let h2 = variant_hash(1031, i, 1);
        let h3 = variant_hash(1031, i, 2);
        let az = (i as f32 / 9.0) * std::f32::consts::TAU + 0.42 + (h - 0.5) * 0.30;
        let len = 0.48 + (0.78 - 0.48) * h2;
        let width = 0.74 + (0.94 - 0.74) * h3;
        let pitch = (52.0 + 26.0 * h).to_radians();
        let tip_dy = len * pitch.sin();
        let roll = (h2 - 0.5) * 0.60;
        let root_y = 0.05 + 0.20 * h3;
        let root = Vec3::new(az.cos() * 0.04, root_y, az.sin() * 0.04);
        push_frond_card(
            verts, indices, root, az, len, width, tip_dy, 0.10, roll, 0.0, 0.50, 1, 1,
        );
    }
}

fn push_grass_clump(verts: &mut Vec<FoliageVertex>, indices: &mut Vec<u32>) {
    // 14 multi-angle varied-height curved 3D grass/sedge blades (dense basal tuft breakup, 70 tris).
    const BLADE_COUNT: u32 = 14;
    const SEGMENTS: usize = 3;

    for i in 0..BLADE_COUNT {
        let h0 = variant_hash(1301, i, 0);
        let h1 = variant_hash(1301, i, 1);
        let h2 = variant_hash(1301, i, 2);
        let h3 = variant_hash(1301, i, 3);

        // Multi-directional tuft fan with crossing yaw/pitch angles (never unidirectional).
        let az = (i as f32 / BLADE_COUNT as f32) * std::f32::consts::TAU + (h0 - 0.5) * 1.15;
        let twist = az + (h3 - 0.5) * 0.95;
        let outward = Vec3::new(az.cos(), 0.0, az.sin());
        let side = Vec3::new(-twist.sin(), 0.0, twist.cos());

        let radial = if i < 6 {
            // Denser basal core blades near center
            0.03 + 0.18 * h1
        } else {
            0.10 + 0.42 * h1
        };
        let root = outward * radial;
        let height = 0.22 + 0.46 * h2;
        let base_half_w = (0.065 + 0.030 * h3) * 0.5;
        let bend = 0.22 + 0.48 * h0;

        let normal = (outward * 0.45 + Vec3::Y * 0.9).normalize().to_array();
        let base_vert = verts.len() as u32;

        // Segments 0, 1, 2 produce vertex pairs (left, right) at t = 0/3, 1/3, 2/3.
        for s in 0..SEGMENTS {
            let t = s as f32 / SEGMENTS as f32;
            let curve = t * t;
            let center = root + outward * (bend * curve) + Vec3::Y * (height * t);
            let half_w = base_half_w * (1.0 - t);
            let shade = 0.62 + (1.0 - 0.62) * t;
            let color_sway = [shade, shade, shade, t * t];

            let left = center - side * half_w;
            let right = center + side * half_w;

            verts.push(FoliageVertex {
                pos: left.to_array(),
                normal,
                color_sway,
                uv: [-1.0, -1.0],
            });
            verts.push(FoliageVertex {
                pos: right.to_array(),
                normal,
                color_sway,
                uv: [-1.0, -1.0],
            });
        }

        // Tip vertex at t = 1.0
        let tip = root + outward * bend + Vec3::Y * height;
        verts.push(FoliageVertex {
            pos: tip.to_array(),
            normal,
            color_sway: [1.0, 1.0, 1.0, 1.0],
            uv: [-1.0, -1.0],
        });

        // 2 quads (4 tris)
        for s in 0..(SEGMENTS as u32 - 1) {
            let b = base_vert + s * 2;
            indices.extend_from_slice(&[b, b + 1, b + 3, b, b + 3, b + 2]);
        }
        // 1 tip triangle
        let last_pair = base_vert + (SEGMENTS as u32 - 1) * 2;
        let tip_idx = last_pair + 2;
        indices.extend_from_slice(&[last_pair, last_pair + 1, tip_idx]);
    }
}

fn create_foliage_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert_spv: &[u8],
    frag_spv: &[u8],
    color_format: vk::Format,
    depth_format: vk::Format,
    polygon_mode: vk::PolygonMode,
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
        .polygon_mode(polygon_mode)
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

fn create_foliage_shadow_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert_spv: &[u8],
    frag_spv: &[u8],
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
        .depth_bias_enable(true)
        .depth_bias_constant_factor(1.5)
        .depth_bias_slope_factor(1.5)
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&[]);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&[])
        .depth_attachment_format(vk::Format::D32_SFLOAT);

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
    result.map(|p| p[0]).map_err(|(_, e)| {
        EngineError::Vulkan(format!("create foliage shadow pipeline failed: {e}"))
    })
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
