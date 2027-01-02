//! Half-resolution temporal volumetric clouds (128^3 shape + 32^3 detail + 512^2 weather).

use ash::vk;
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::{create_compute_pipeline, create_shader_module};
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier};

const CLOUD_NOISE_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/clouds/cloud_noise.comp.spv"
));
const CLOUD_WEATHER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/clouds/cloud_weather.comp.spv"
));
const CLOUDS_COMP_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/clouds/clouds.comp.spv"));
const FULLSCREEN_VERT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/sky/fullscreen.vert.spv"));
const CLOUD_COMP_FRAG_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/clouds/cloud_composite.frag.spv"
));

/// Replacement cloud history built by [`CloudSystem::prepare_resize`]; the live history stays
/// untouched until [`CloudSystem::commit_resize`] swaps it in.
pub struct PreparedCloudResize([GpuImage; 2]);

impl PreparedCloudResize {
    /// Releases a prepared history that will not be installed (a later pass failed to prepare).
    pub fn discard(
        self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        for mut img in self.0 {
            img.destroy(device, allocator, budget);
        }
    }
}

pub struct CloudSystem {
    pub shape_3d: GpuImage,
    pub detail_3d: GpuImage,
    pub weather_2d: GpuImage,
    pub cloud_history: [GpuImage; 2],
    pub repeat_sampler: vk::Sampler,
    clamp_sampler: vk::Sampler,

    pool: vk::DescriptorPool,

    noise_layout: vk::DescriptorSetLayout,
    noise_pipe_layout: vk::PipelineLayout,
    noise_pipe: vk::Pipeline,
    shape_set: vk::DescriptorSet,
    detail_set: vk::DescriptorSet,

    weather_layout: vk::DescriptorSetLayout,
    weather_pipe_layout: vk::PipelineLayout,
    weather_pipe: vk::Pipeline,
    weather_set: vk::DescriptorSet,

    cloud_layout: vk::DescriptorSetLayout,
    cloud_pipe_layout: vk::PipelineLayout,
    cloud_pipe: vk::Pipeline,
    cloud_sets: [[vk::DescriptorSet; 2]; FRAMES_IN_FLIGHT],

    comp_layout: vk::DescriptorSetLayout,
    comp_pipe_layout: vk::PipelineLayout,
    comp_pipe: vk::Pipeline,
    comp_sets: [vk::DescriptorSet; 2],

    hdr_format: vk::Format,
    depth_format: vk::Format,
    write_idx: usize,
    history_valid: bool,
}

impl CloudSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        extent: vk::Extent2D,
        hdr_format: vk::Format,
        depth_format: vk::Format,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        depth_view: vk::ImageView,
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
    ) -> Result<Self, EngineError> {
        let storage_samp = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        let shape_3d = GpuImage::new_3d(
            device,
            allocator,
            budget,
            "cloud_shape_128",
            vk::Extent3D {
                width: 128,
                height: 128,
                depth: 128,
            },
            vk::Format::R8G8B8A8_UNORM,
            storage_samp,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?;
        let detail_3d = GpuImage::new_3d(
            device,
            allocator,
            budget,
            "cloud_detail_32",
            vk::Extent3D {
                width: 32,
                height: 32,
                depth: 32,
            },
            vk::Format::R8G8B8A8_UNORM,
            storage_samp,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?;
        let weather_2d = GpuImage::new(
            device,
            allocator,
            budget,
            "cloud_weather_512",
            vk::Extent2D {
                width: 512,
                height: 512,
            },
            vk::Format::R8G8B8A8_UNORM,
            storage_samp,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?;

        let half = half_extent(extent);
        let cloud_history = create_cloud_history(device, allocator, budget, half)?;

        let repeat_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::REPEAT),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create cloud repeat sampler failed: {e}")))?;

        let clamp_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create cloud clamp sampler failed: {e}")))?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 16,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 40,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 16,
            },
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(16)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create cloud desc pool failed: {e}")))?;

        let noise_layout = create_layout(device, &[b_store(0, vk::ShaderStageFlags::COMPUTE)])?;
        let noise_pipe_layout = create_pipe_layout(
            device,
            noise_layout,
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 4,
            }],
        )?;
        let noise_pipe = create_compute_pipeline(device, noise_pipe_layout, CLOUD_NOISE_SPV)?;

        let weather_layout = create_layout(device, &[b_store(0, vk::ShaderStageFlags::COMPUTE)])?;
        let weather_pipe_layout = create_pipe_layout(device, weather_layout, &[])?;
        let weather_pipe = create_compute_pipeline(device, weather_pipe_layout, CLOUD_WEATHER_SPV)?;

        let cloud_layout = create_layout(
            device,
            &[
                b_ubo(0, vk::ShaderStageFlags::COMPUTE),
                b_ubo(1, vk::ShaderStageFlags::COMPUTE),
                b_samp(2, vk::ShaderStageFlags::COMPUTE),
                b_samp(3, vk::ShaderStageFlags::COMPUTE),
                b_samp(4, vk::ShaderStageFlags::COMPUTE),
                b_samp(5, vk::ShaderStageFlags::COMPUTE),
                b_samp(6, vk::ShaderStageFlags::COMPUTE),
                b_samp(7, vk::ShaderStageFlags::COMPUTE),
                b_samp(8, vk::ShaderStageFlags::COMPUTE),
                b_store(9, vk::ShaderStageFlags::COMPUTE),
            ],
        )?;
        let cloud_pipe_layout = create_pipe_layout(
            device,
            cloud_layout,
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 4,
            }],
        )?;
        let cloud_pipe = create_compute_pipeline(device, cloud_pipe_layout, CLOUDS_COMP_SPV)?;

        let comp_layout = create_layout(device, &[b_samp(0, vk::ShaderStageFlags::FRAGMENT)])?;
        let comp_pipe_layout = create_pipe_layout(device, comp_layout, &[])?;
        let comp_pipe = create_composite_pipeline(
            device,
            comp_pipe_layout,
            FULLSCREEN_VERT_SPV,
            CLOUD_COMP_FRAG_SPV,
            hdr_format,
            depth_format,
        )?;

        let shape_set = alloc_set(device, pool, noise_layout)?;
        let detail_set = alloc_set(device, pool, noise_layout)?;
        let weather_set = alloc_set(device, pool, weather_layout)?;
        let cloud_sets = [
            [
                alloc_set(device, pool, cloud_layout)?,
                alloc_set(device, pool, cloud_layout)?,
            ],
            [
                alloc_set(device, pool, cloud_layout)?,
                alloc_set(device, pool, cloud_layout)?,
            ],
        ];
        let comp_sets = [
            alloc_set(device, pool, comp_layout)?,
            alloc_set(device, pool, comp_layout)?,
        ];

        let sys = Self {
            shape_3d,
            detail_3d,
            weather_2d,
            cloud_history,
            repeat_sampler,
            clamp_sampler,
            pool,
            noise_layout,
            noise_pipe_layout,
            noise_pipe,
            shape_set,
            detail_set,
            weather_layout,
            weather_pipe_layout,
            weather_pipe,
            weather_set,
            cloud_layout,
            cloud_pipe_layout,
            cloud_pipe,
            cloud_sets,
            comp_layout,
            comp_pipe_layout,
            comp_pipe,
            comp_sets,
            hdr_format,
            depth_format,
            write_idx: 0,
            history_valid: false,
        };

        sys.write_static_descriptors(device);
        sys.write_dynamic_descriptors(
            device,
            frame_ubos,
            atmo_ubos,
            depth_view,
            transmittance_view,
            sky_view_view,
            sky_sampler,
        );
        Ok(sys)
    }

    fn write_static_descriptors(&self, device: &ash::Device) {
        let shape_store = [img_store(self.shape_3d.view)];
        let detail_store = [img_store(self.detail_3d.view)];
        let weather_store = [img_store(self.weather_2d.view)];
        unsafe {
            device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.shape_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&shape_store),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.detail_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&detail_store),
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.weather_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&weather_store),
                ],
                &[],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_dynamic_descriptors(
        &self,
        device: &ash::Device,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        depth_view: vk::ImageView,
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
    ) {
        let depth_ro = [vk::DescriptorImageInfo::default()
            .sampler(self.clamp_sampler)
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
        let trans_samp = [img_samp(sky_sampler, transmittance_view)];
        let sky_samp = [img_samp(sky_sampler, sky_view_view)];
        let shape_samp = [img_samp(self.repeat_sampler, self.shape_3d.view)];
        let detail_samp = [img_samp(self.repeat_sampler, self.detail_3d.view)];
        let weather_samp = [img_samp(self.repeat_sampler, self.weather_2d.view)];

        for i in 0..FRAMES_IN_FLIGHT {
            let f_buf = [buf_info(frame_ubos[i].buffer)];
            let a_buf = [buf_info(atmo_ubos[i].buffer)];
            for write_idx in 0..2 {
                let read_idx = 1 - write_idx;
                let hist_samp = [img_samp(
                    self.clamp_sampler,
                    self.cloud_history[read_idx].view,
                )];
                let out_store = [img_store(self.cloud_history[write_idx].view)];
                let writes = [
                    w_ubo(self.cloud_sets[i][write_idx], 0, &f_buf),
                    w_ubo(self.cloud_sets[i][write_idx], 1, &a_buf),
                    w_samp(self.cloud_sets[i][write_idx], 2, &depth_ro),
                    w_samp(self.cloud_sets[i][write_idx], 3, &trans_samp),
                    w_samp(self.cloud_sets[i][write_idx], 4, &sky_samp),
                    w_samp(self.cloud_sets[i][write_idx], 5, &shape_samp),
                    w_samp(self.cloud_sets[i][write_idx], 6, &detail_samp),
                    w_samp(self.cloud_sets[i][write_idx], 7, &weather_samp),
                    w_samp(self.cloud_sets[i][write_idx], 8, &hist_samp),
                    w_store(self.cloud_sets[i][write_idx], 9, &out_store),
                ];
                unsafe { device.update_descriptor_sets(&writes, &[]) };
            }
        }

        for idx in 0..2 {
            let c_samp = [img_samp(self.clamp_sampler, self.cloud_history[idx].view)];
            unsafe {
                device.update_descriptor_sets(&[w_samp(self.comp_sets[idx], 0, &c_samp)], &[]);
            }
        }
    }

    pub fn generate_static_textures(
        &self,
        device: &ash::Device,
        queue: vk::Queue,
        command_pool: vk::CommandPool,
    ) -> Result<(), EngineError> {
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("alloc cloud init cmd failed: {e}")))?[0];

        unsafe {
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| EngineError::Vulkan(format!("begin cloud init cmd failed: {e}")))?;
        }

        for img in [
            self.shape_3d.image,
            self.detail_3d.image,
            self.weather_2d.image,
        ] {
            cmd_image_barrier(
                device,
                cmd,
                img,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
        }

        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.noise_pipe);
            let mode0 = 0u32;
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.noise_pipe_layout,
                0,
                &[self.shape_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.noise_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&mode0),
            );
            device.cmd_dispatch(cmd, 32, 32, 32);

            let mode1 = 1u32;
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.noise_pipe_layout,
                0,
                &[self.detail_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.noise_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&mode1),
            );
            device.cmd_dispatch(cmd, 8, 8, 8);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.weather_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.weather_pipe_layout,
                0,
                &[self.weather_set],
                &[],
            );
            device.cmd_dispatch(cmd, 64, 64, 1);
        }

        for (img, dst_stage) in [
            (self.shape_3d.image, vk::PipelineStageFlags2::COMPUTE_SHADER),
            (
                self.detail_3d.image,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
            ),
            (
                self.weather_2d.image,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            ),
        ] {
            cmd_image_barrier(
                device,
                cmd,
                img,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }

        unsafe {
            device
                .end_command_buffer(cmd)
                .map_err(|e| EngineError::Vulkan(format!("end cloud init cmd failed: {e}")))?;
            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| EngineError::Vulkan(format!("create cloud fence failed: {e}")))?;
            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
            device
                .queue_submit2(queue, &submit, fence)
                .map_err(|e| EngineError::Vulkan(format!("cloud init submit failed: {e}")))?;
            device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| EngineError::Vulkan(format!("cloud init wait failed: {e}")))?;
            device.destroy_fence(fence, None);
            device.free_command_buffers(command_pool, &[cmd]);
        }
        Ok(())
    }

    /// Builds the replacement cloud history for `extent` without touching the live images.
    pub fn prepare_resize(
        &self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        extent: vk::Extent2D,
    ) -> Result<PreparedCloudResize, EngineError> {
        Ok(PreparedCloudResize(create_cloud_history(
            device,
            allocator,
            budget,
            half_extent(extent),
        )?))
    }

    /// Installs a prepared history and releases the images it replaces.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_resize(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        prepared: PreparedCloudResize,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        depth_view: vk::ImageView,
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
    ) {
        let mut old_history = prepared.0;
        std::mem::swap(&mut self.cloud_history, &mut old_history);
        for img in &mut old_history {
            img.destroy(device, allocator, budget);
        }
        self.reset_history();
        self.write_dynamic_descriptors(
            device,
            frame_ubos,
            atmo_ubos,
            depth_view,
            transmittance_view,
            sky_view_view,
            sky_sampler,
        );
    }

    pub fn record_clouds(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
    ) -> usize {
        let write_idx = self.write_idx;
        let read_idx = 1 - write_idx;
        let half = self.cloud_history[write_idx].extent;

        if !self.history_valid {
            cmd_image_barrier(
                device,
                cmd,
                self.cloud_history[read_idx].image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }

        let old_write = if self.history_valid {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };
        cmd_image_barrier(
            device,
            cmd,
            self.cloud_history[write_idx].image,
            vk::ImageAspectFlags::COLOR,
            old_write,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );

        let hist_valid_u32: u32 = if self.history_valid { 1 } else { 0 };
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.cloud_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.cloud_pipe_layout,
                0,
                &[self.cloud_sets[frame_idx][write_idx]],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.cloud_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&hist_valid_u32),
            );
            device.cmd_dispatch(cmd, half.width.div_ceil(8), half.height.div_ceil(8), 1);
        }
        cmd_image_barrier(
            device,
            cmd,
            self.cloud_history[write_idx].image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        self.history_valid = true;
        self.write_idx = read_idx;
        write_idx
    }

    pub fn record_composite(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        cloud_idx: usize,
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
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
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
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.comp_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.comp_pipe_layout,
                0,
                &[self.comp_sets[cloud_idx]],
                &[],
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_rendering(cmd);
        }
    }

    pub fn reload_pipelines(
        &mut self,
        device: &ash::Device,
        clouds_comp_spv: &[u8],
        fullscreen_vert_spv: &[u8],
        comp_frag_spv: &[u8],
    ) -> Result<[vk::Pipeline; 2], EngineError> {
        let new_cloud = create_compute_pipeline(device, self.cloud_pipe_layout, clouds_comp_spv)?;
        let new_comp = match create_composite_pipeline(
            device,
            self.comp_pipe_layout,
            fullscreen_vert_spv,
            comp_frag_spv,
            self.hdr_format,
            self.depth_format,
        ) {
            Ok(p) => p,
            Err(e) => {
                unsafe { device.destroy_pipeline(new_cloud, None) };
                return Err(e);
            }
        };
        let old_cloud = std::mem::replace(&mut self.cloud_pipe, new_cloud);
        let old_comp = std::mem::replace(&mut self.comp_pipe, new_comp);
        Ok([old_cloud, old_comp])
    }

    /// Drops the half-res cloud history: the next `record_clouds` dispatches from scratch.
    /// Callers must pair this with `FrameGraph::invalidate` on both history slots.
    pub fn reset_history(&mut self) {
        self.write_idx = 0;
        self.history_valid = false;
    }

    /// True once a cloud history frame exists to reproject against.
    pub fn history_valid(&self) -> bool {
        self.history_valid
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        unsafe {
            device.destroy_pipeline(self.comp_pipe, None);
            device.destroy_pipeline_layout(self.comp_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.comp_layout, None);

            device.destroy_pipeline(self.cloud_pipe, None);
            device.destroy_pipeline_layout(self.cloud_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.cloud_layout, None);

            device.destroy_pipeline(self.weather_pipe, None);
            device.destroy_pipeline_layout(self.weather_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.weather_layout, None);

            device.destroy_pipeline(self.noise_pipe, None);
            device.destroy_pipeline_layout(self.noise_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.noise_layout, None);

            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.clamp_sampler, None);
            device.destroy_sampler(self.repeat_sampler, None);
        }
        for img in &mut self.cloud_history {
            img.destroy(device, allocator, budget);
        }
        self.weather_2d.destroy(device, allocator, budget);
        self.detail_3d.destroy(device, allocator, budget);
        self.shape_3d.destroy(device, allocator, budget);
    }
}

fn half_extent(e: vk::Extent2D) -> vk::Extent2D {
    vk::Extent2D {
        width: (e.width / 2).max(1),
        height: (e.height / 2).max(1),
    }
}

fn create_cloud_history(
    device: &ash::Device,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    half: vk::Extent2D,
) -> Result<[GpuImage; 2], EngineError> {
    let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
    Ok([
        GpuImage::new(
            device,
            allocator,
            budget,
            "cloud_history_0",
            half,
            vk::Format::R16G16B16A16_SFLOAT,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?,
        GpuImage::new(
            device,
            allocator,
            budget,
            "cloud_history_1",
            half,
            vk::Format::R16G16B16A16_SFLOAT,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?,
    ])
}

fn create_composite_pipeline(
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
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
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
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::EQUAL);
    // Premultiplied blending: final_hdr = cloud.rgb * 1.0 + scene_hdr * cloud.a
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::ONE)
        .dst_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ZERO)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE)
        .alpha_blend_op(vk::BlendOp::ADD)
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
        .map_err(|(_, e)| EngineError::Vulkan(format!("create cloud composite failed: {e}")))
}

fn b_ubo(idx: u32, stage: vk::ShaderStageFlags) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(idx)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .descriptor_count(1)
        .stage_flags(stage)
}
fn b_samp(idx: u32, stage: vk::ShaderStageFlags) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(idx)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .descriptor_count(1)
        .stage_flags(stage)
}
fn b_store(idx: u32, stage: vk::ShaderStageFlags) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(idx)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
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
    .map_err(|e| EngineError::Vulkan(format!("create cloud set layout failed: {e}")))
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
    .map_err(|e| EngineError::Vulkan(format!("create cloud pipe layout failed: {e}")))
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
    .map_err(|e| EngineError::Vulkan(format!("alloc cloud desc set failed: {e}")))
}
fn buf_info(buffer: vk::Buffer) -> vk::DescriptorBufferInfo {
    vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)
}
fn img_store(view: vk::ImageView) -> vk::DescriptorImageInfo {
    vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::GENERAL)
}
fn img_samp(sampler: vk::Sampler, view: vk::ImageView) -> vk::DescriptorImageInfo {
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
fn w_store<'a>(
    dst_set: vk::DescriptorSet,
    binding: u32,
    info: &'a [vk::DescriptorImageInfo],
) -> vk::WriteDescriptorSet<'a> {
    vk::WriteDescriptorSet::default()
        .dst_set(dst_set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .image_info(info)
}
