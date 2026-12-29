//! Startup GPU procedural 1024x1024 8-layer PBR material array baker with 11 mipmaps & 8x anisotropy.
//! Layers:
//! - 0: Fractured Nordic granite
//! - 1: Alpine tundra turf
//! - 2: Shoreline shingle & talus scree
//! - 3: Scaly spruce bark
//! - 4: Conifer forest floor (fallen needles & twigs)
//! - 5: Wind-sculpted alpine snow & glacier
//! - 6: Wet coastal slate
//! - 7: Alpine heather & dry sedge

use ash::vk;
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::create_compute_pipeline;
use crate::gfx::vulkan::sync::cmd_image_barrier_range;

pub const PBR_TEX_RES: u32 = 1024;
pub const PBR_LAYERS: u32 = 8;
pub const PBR_MIPS: u32 = 11;

const BAKE_PBR_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/materials/bake_pbr.comp.spv"
));
const BAKE_NORM_ORM_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/materials/bake_normal_orm.comp.spv"
));

pub struct MaterialLibrary {
    pub albedo_height: GpuImage,
    pub normal_orm: GpuImage,
    pub sampler: vk::Sampler,
}

impl MaterialLibrary {
    pub fn new(
        device: &ash::Device,
        queue: vk::Queue,
        command_pool: vk::CommandPool,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        anisotropy_supported: bool,
    ) -> Result<Self, EngineError> {
        let usage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let extent = vk::Extent2D {
            width: PBR_TEX_RES,
            height: PBR_TEX_RES,
        };
        let albedo_height = GpuImage::new_2d_array_mips(
            device,
            allocator,
            budget,
            "pbr_albedo_height_array",
            extent,
            PBR_LAYERS,
            PBR_MIPS,
            vk::Format::R8G8B8A8_UNORM,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Terrain,
        )?;
        let normal_orm = GpuImage::new_2d_array_mips(
            device,
            allocator,
            budget,
            "pbr_normal_orm_array",
            extent,
            PBR_LAYERS,
            PBR_MIPS,
            vk::Format::R8G8B8A8_UNORM,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Terrain,
        )?;

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::REPEAT)
                    .anisotropy_enable(anisotropy_supported)
                    .max_anisotropy(if anisotropy_supported { 8.0 } else { 1.0 })
                    .min_lod(0.0)
                    .max_lod(PBR_MIPS as f32),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create pbr sampler failed: {e}")))?;

        bake_all_layers(device, queue, command_pool, &albedo_height, &normal_orm)?;

        Ok(Self {
            albedo_height,
            normal_orm,
            sampler,
        })
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        unsafe {
            device.destroy_sampler(self.sampler, None);
        }
        self.normal_orm.destroy(device, allocator, budget);
        self.albedo_height.destroy(device, allocator, budget);
    }
}

fn bake_all_layers(
    device: &ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    albedo_height: &GpuImage,
    normal_orm: &GpuImage,
) -> Result<(), EngineError> {
    let pool_sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::STORAGE_IMAGE,
        descriptor_count: 3,
    }];
    let pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(2)
                .pool_sizes(&pool_sizes),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create material bake pool failed: {e}")))?;

    let b0 = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let b1 = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];

    let layout_pbr = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&b0),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create bake_pbr layout failed: {e}")))?;
    let layout_norm = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&b1),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create bake_norm layout failed: {e}")))?;

    let pipe_layout_pbr = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&[layout_pbr]),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create bake_pbr pipe layout failed: {e}")))?;
    let pipe_layout_norm = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&[layout_norm]),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create bake_norm pipe layout failed: {e}")))?;

    let pipe_pbr = create_compute_pipeline(device, pipe_layout_pbr, BAKE_PBR_SPV)?;
    let pipe_norm = create_compute_pipeline(device, pipe_layout_norm, BAKE_NORM_ORM_SPV)?;

    let set_pbr = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&[layout_pbr]),
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("alloc bake_pbr set failed: {e}")))?[0];
    let set_norm = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&[layout_norm]),
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("alloc bake_norm set failed: {e}")))?[0];

    // Mip-0 array view for 2DArray compute storage writes.
    let ah_info = [vk::DescriptorImageInfo::default()
        .image_view(albedo_height.view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let no_info = [vk::DescriptorImageInfo::default()
        .image_view(normal_orm.view)
        .image_layout(vk::ImageLayout::GENERAL)];
    unsafe {
        device.update_descriptor_sets(
            &[
                vk::WriteDescriptorSet::default()
                    .dst_set(set_pbr)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&ah_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_norm)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&ah_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_norm)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&no_info),
            ],
            &[],
        );
    }

    let cmd = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("alloc material bake cmd failed: {e}")))?[0];

    unsafe {
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| EngineError::Vulkan(format!("begin material bake cmd failed: {e}")))?;

        cmd_image_barrier_range(
            device,
            cmd,
            albedo_height.image,
            vk::ImageAspectFlags::COLOR,
            0,
            PBR_MIPS,
            0,
            PBR_LAYERS,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe_pbr);
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipe_layout_pbr,
            0,
            &[set_pbr],
            &[],
        );
        let groups = PBR_TEX_RES.div_ceil(8);
        device.cmd_dispatch(cmd, groups, groups, PBR_LAYERS);

        cmd_image_barrier_range(
            device,
            cmd,
            albedo_height.image,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
            0,
            PBR_LAYERS,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ,
        );
        cmd_image_barrier_range(
            device,
            cmd,
            normal_orm.image,
            vk::ImageAspectFlags::COLOR,
            0,
            PBR_MIPS,
            0,
            PBR_LAYERS,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe_norm);
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipe_layout_norm,
            0,
            &[set_norm],
            &[],
        );
        device.cmd_dispatch(cmd, groups, groups, PBR_LAYERS);

        generate_array_mipmaps(device, cmd, albedo_height.image);
        generate_array_mipmaps(device, cmd, normal_orm.image);

        device
            .end_command_buffer(cmd)
            .map_err(|e| EngineError::Vulkan(format!("end material bake cmd failed: {e}")))?;

        let submit = [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))];
        device
            .queue_submit(queue, &submit, vk::Fence::null())
            .map_err(|e| EngineError::Vulkan(format!("submit material bake failed: {e}")))?;
        device
            .queue_wait_idle(queue)
            .map_err(|e| EngineError::Vulkan(format!("wait material bake failed: {e}")))?;

        device.free_command_buffers(command_pool, &[cmd]);
        device.destroy_pipeline(pipe_norm, None);
        device.destroy_pipeline(pipe_pbr, None);
        device.destroy_pipeline_layout(pipe_layout_norm, None);
        device.destroy_pipeline_layout(pipe_layout_pbr, None);
        device.destroy_descriptor_set_layout(layout_norm, None);
        device.destroy_descriptor_set_layout(layout_pbr, None);
        device.destroy_descriptor_pool(pool, None);
    }
    Ok(())
}

unsafe fn generate_array_mipmaps(device: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image) {
    // Transition mip 0 GENERAL -> TRANSFER_SRC, mips 1..N GENERAL -> TRANSFER_DST.
    cmd_image_barrier_range(
        device,
        cmd,
        image,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
        0,
        PBR_LAYERS,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_STORAGE_READ,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_READ,
    );
    cmd_image_barrier_range(
        device,
        cmd,
        image,
        vk::ImageAspectFlags::COLOR,
        1,
        PBR_MIPS - 1,
        0,
        PBR_LAYERS,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_STORAGE_WRITE,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
    );

    let mut mip_w = PBR_TEX_RES as i32;
    let mut mip_h = PBR_TEX_RES as i32;
    for i in 1..PBR_MIPS {
        let next_w = (mip_w / 2).max(1);
        let next_h = (mip_h / 2).max(1);
        let blit = [vk::ImageBlit::default()
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: i - 1,
                base_array_layer: 0,
                layer_count: PBR_LAYERS,
            })
            .src_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: mip_w,
                    y: mip_h,
                    z: 1,
                },
            ])
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: i,
                base_array_layer: 0,
                layer_count: PBR_LAYERS,
            })
            .dst_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: next_w,
                    y: next_h,
                    z: 1,
                },
            ])];
        unsafe {
            device.cmd_blit_image(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &blit,
                vk::Filter::LINEAR,
            );
        }
        cmd_image_barrier_range(
            device,
            cmd,
            image,
            vk::ImageAspectFlags::COLOR,
            i - 1,
            1,
            0,
            PBR_LAYERS,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        if i + 1 < PBR_MIPS {
            cmd_image_barrier_range(
                device,
                cmd,
                image,
                vk::ImageAspectFlags::COLOR,
                i,
                1,
                0,
                PBR_LAYERS,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
        } else {
            cmd_image_barrier_range(
                device,
                cmd,
                image,
                vk::ImageAspectFlags::COLOR,
                i,
                1,
                0,
                PBR_LAYERS,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }
        mip_w = next_w;
        mip_h = next_h;
    }
}
