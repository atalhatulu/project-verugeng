//! Lightweight single-pass 3D fog ray-marcher for the isolated `--scene fog_lab` studio.

use std::cell::Cell;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::create_shader_module;
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier};
use crate::scene::fog::{FOG_D, FOG_H, FOG_VOXEL_COUNT, FOG_W, FogSim};

const FOG_LAB_VERT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post/fog_lab.vert.spv"));
const FOG_LAB_FRAG_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post/fog_lab.frag.spv"));

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FogLabPush {
    box_min_pad: [f32; 4],
    box_size_density: [f32; 4],
    light_dir_jitter: [f32; 4],
}

pub struct FogLabPass {
    fog_vol: GpuImage,
    staging: [GpuBuffer; FRAMES_IN_FLIGHT],
    scratch_bytes: Vec<u8>,
    sampler: vk::Sampler,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    pipeline: vk::Pipeline,
    first_upload: Cell<bool>,
    frame_counter: Cell<u32>,
}

impl FogLabPass {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        swapchain_format: vk::Format,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        depth_view: vk::ImageView,
    ) -> Result<Self, EngineError> {
        let fog_vol = GpuImage::new_3d(
            device,
            allocator,
            budget,
            "fog_lab_vol",
            vk::Extent3D {
                width: FOG_W as u32,
                height: FOG_H as u32,
                depth: FOG_D as u32,
            },
            vk::Format::R8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Misc,
        )?;

        let staging = [
            GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "fog_lab_staging_0",
                FOG_VOXEL_COUNT as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                VramCategory::Misc,
            )?,
            GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "fog_lab_staging_1",
                FOG_VOXEL_COUNT as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                VramCategory::Misc,
            )?,
        ];

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create fog_lab sampler failed: {e}")))?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create fog_lab set layout failed: {e}")))?;

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(std::mem::size_of::<FogLabPush>() as u32)];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[set_layout])
                    .push_constant_ranges(&push_range),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create fog_lab pipe layout failed: {e}")))?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 4,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 8,
            },
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(FRAMES_IN_FLIGHT as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create fog_lab desc pool failed: {e}")))?;

        let layouts = [set_layout; FRAMES_IN_FLIGHT];
        let sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT] = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("alloc fog_lab sets failed: {e}")))?
        .try_into()
        .map_err(|_| EngineError::Vulkan("fog_lab set count mismatch".into()))?;

        let vert = create_shader_module(device, FOG_LAB_VERT_SPV)?;
        let frag = create_shader_module(device, FOG_LAB_FRAG_SPV)?;
        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(entry),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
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
            .depth_test_enable(false)
            .depth_write_enable(false);
        let cb_att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cb_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let color_fmts = [swapchain_format];
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_fmts);
        let pipe_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dyn_info)
            .layout(pipeline_layout)
            .push_next(&mut rendering)];
        let pipeline = unsafe {
            device.create_graphics_pipelines(vk::PipelineCache::null(), &pipe_info, None)
        }
        .map_err(|(_, e)| EngineError::Vulkan(format!("create fog_lab pipeline failed: {e}")))?[0];
        unsafe {
            device.destroy_shader_module(vert, None);
            device.destroy_shader_module(frag, None);
        }

        let pass = Self {
            fog_vol,
            staging,
            scratch_bytes: vec![0u8; FOG_VOXEL_COUNT],
            sampler,
            pool,
            set_layout,
            pipeline_layout,
            sets,
            pipeline,
            first_upload: Cell::new(true),
            frame_counter: Cell::new(0),
        };
        for i in 0..FRAMES_IN_FLIGHT {
            let ubo_info = [vk::DescriptorBufferInfo::default()
                .buffer(frame_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let vol_info = [vk::DescriptorImageInfo::default()
                .sampler(pass.sampler)
                .image_view(pass.fog_vol.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let depth_info = [vk::DescriptorImageInfo::default()
                .sampler(pass.sampler)
                .image_view(depth_view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(pass.sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&ubo_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(pass.sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&vol_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(pass.sets[i])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&depth_info),
            ];
            unsafe {
                device.update_descriptor_sets(&writes, &[]);
            }
        }
        Ok(pass)
    }

    pub fn update_depth_view(&self, device: &ash::Device, depth_view: vk::ImageView) {
        let depth_info = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
        for &set in &self.sets {
            let writes = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&depth_info)];
            unsafe {
                device.update_descriptor_sets(&writes, &[]);
            }
        }
    }

    pub fn update_and_record(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        sc_view: vk::ImageView,
        extent: vk::Extent2D,
        fog: &FogSim,
    ) {
        fog.write_r8_bytes(&mut self.scratch_bytes);
        if self.staging[frame_idx]
            .write_slice(&self.scratch_bytes)
            .is_err()
        {
            return;
        }
        let old_layout = if self.first_upload.get() {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        self.first_upload.set(false);
        cmd_image_barrier(
            device,
            cmd,
            self.fog_vol.image,
            vk::ImageAspectFlags::COLOR,
            old_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::NONE,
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
                width: FOG_W as u32,
                height: FOG_H as u32,
                depth: FOG_D as u32,
            })];
        unsafe {
            device.cmd_copy_buffer_to_image(
                cmd,
                self.staging[frame_idx].buffer,
                self.fog_vol.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.fog_vol.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        let fc = self.frame_counter.get();
        self.frame_counter.set(fc.wrapping_add(1));
        let jitter = (fc as f32 * 0.618_034).fract();
        let push = FogLabPush {
            box_min_pad: [fog.origin.x, fog.origin.y, fog.origin.z, 0.0],
            box_size_density: [fog.size.x, fog.size.y, fog.size.z, 1.35],
            light_dir_jitter: [0.45, 0.82, 0.35, jitter],
        };

        let color_att = [vk::RenderingAttachmentInfo::default()
            .image_view(sc_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(1)
            .color_attachments(&color_att);
        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        }];
        unsafe {
            device.cmd_begin_rendering(cmd, &rendering);
            device.cmd_set_viewport(cmd, 0, &viewport);
            device.cmd_set_scissor(cmd, 0, &scissor);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[self.sets[frame_idx]],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_rendering(cmd);
        }
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        self.fog_vol.destroy(device, allocator, budget);
        for s in &mut self.staging {
            s.destroy(device, allocator, budget);
        }
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.sampler, None);
        }
    }
}
