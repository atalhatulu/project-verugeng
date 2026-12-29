//! Vulkan 1.3 renderer orchestration (`dynamicRendering`, `synchronization2`, `timelineSemaphore`).

pub mod buffer;
pub mod context;
pub mod image;
pub mod pipeline;
pub mod sky;
pub mod swapchain;
pub mod sync;

use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use crate::core::config::EngineConfig;
use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::gpu_types::{AtmosphereUniforms, FrameUniforms};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::context::VulkanContext;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::sky::SkySystem;
use crate::gfx::vulkan::swapchain::SwapchainState;
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, SyncState, cmd_image_barrier};
use crate::scene::world::SceneState;

pub struct VulkanRenderer {
    context: VulkanContext,
    budget: VramBudgetTracker,
    swapchain: SwapchainState,
    sync: SyncState,
    hdr_color: GpuImage,
    depth: GpuImage,
    frame_ubos: [GpuBuffer; FRAMES_IN_FLIGHT],
    atmo_ubos: [GpuBuffer; FRAMES_IN_FLIGHT],
    sky: SkySystem,
    vsync: bool,
    pub needs_resize: bool,
}

impl VulkanRenderer {
    pub fn new(
        window_handle: RawWindowHandle,
        display_handle: RawDisplayHandle,
        config: &EngineConfig,
        width: u32,
        height: u32,
    ) -> Result<Self, EngineError> {
        let mut context = VulkanContext::new(
            window_handle,
            display_handle,
            config.render.enable_validation,
        )?;

        let mut budget = VramBudgetTracker::from_config(&config.vram);
        if let Some((driver_budget, driver_usage)) = context.query_vram_budget_bytes() {
            budget.update_driver_budget(driver_budget);
            log::info!(
                "Driver VRAM budget: {:.0} MiB (currently used: {:.0} MiB)",
                driver_budget as f64 / (1024.0 * 1024.0),
                driver_usage as f64 / (1024.0 * 1024.0)
            );
        }

        let swapchain = SwapchainState::new(
            &context,
            width,
            height,
            config.window.vsync,
            vk::SwapchainKHR::null(),
        )?;
        let sync = SyncState::new(
            &context.device,
            context.graphics_queue_family,
            swapchain.images.len(),
        )?;

        let (hdr_color, depth) =
            create_render_targets(&mut context, &mut budget, swapchain.extent)?;

        let frame_ubos = create_ubos(
            &mut context,
            &mut budget,
            "frame_ubo",
            std::mem::size_of::<FrameUniforms>() as u64,
        )?;
        let atmo_ubos = create_ubos(
            &mut context,
            &mut budget,
            "atmo_ubo",
            std::mem::size_of::<AtmosphereUniforms>() as u64,
        )?;

        let sky = SkySystem::new(
            &context.device,
            &mut context.allocator,
            &mut budget,
            &frame_ubos,
            &atmo_ubos,
            &hdr_color,
            depth.format,
            swapchain.format,
        )?;

        Ok(Self {
            context,
            budget,
            swapchain,
            sync,
            hdr_color,
            depth,
            frame_ubos,
            atmo_ubos,
            sky,
            vsync: config.window.vsync,
            needs_resize: false,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.context.device_name
    }

    pub fn validation_counts(&self) -> (u64, u64) {
        self.context.validation.counts()
    }

    pub fn vram_summary_mib(&self) -> (f64, u64) {
        let used_mib = self.budget.total_used_bytes() as f64 / (1024.0 * 1024.0);
        let budget_mib = self.budget.budget_bytes() / (1024 * 1024);
        (used_mib, budget_mib)
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), EngineError> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        unsafe { self.context.device.device_wait_idle() }
            .map_err(|e| EngineError::Vulkan(format!("device_wait_idle failed: {e}")))?;

        let old_swapchain = self.swapchain.swapchain;
        let new_swapchain =
            SwapchainState::new(&self.context, width, height, self.vsync, old_swapchain)?;
        self.swapchain.destroy(&self.context.device);
        self.swapchain = new_swapchain;
        self.sync
            .recreate_render_finished(&self.context.device, self.swapchain.images.len())?;

        self.hdr_color.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.depth.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );

        let (hdr_color, depth) =
            create_render_targets(&mut self.context, &mut self.budget, self.swapchain.extent)?;
        self.hdr_color = hdr_color;
        self.depth = depth;

        self.sky.update_hdr_target(
            &self.context.device,
            &self.frame_ubos,
            &self.atmo_ubos,
            &self.hdr_color,
        );
        self.needs_resize = false;
        Ok(())
    }

    pub fn render_frame(&mut self, scene: &SceneState) -> Result<(), EngineError> {
        self.sync.wait_for_current_frame(&self.context.device)?;
        let frame_idx = self.sync.current_frame;
        let image_available = self.sync.frames[frame_idx].image_available;
        let cmd = self.sync.frames[frame_idx].command_buffer;

        let acquire = unsafe {
            self.swapchain.loader.acquire_next_image(
                self.swapchain.swapchain,
                u64::MAX,
                image_available,
                vk::Fence::null(),
            )
        };
        let (image_index, suboptimal) = match acquire {
            Ok(pair) => pair,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.needs_resize = true;
                return Ok(());
            }
            Err(e) => {
                return Err(EngineError::Vulkan(format!(
                    "acquire_next_image failed: {e}"
                )));
            }
        };
        let render_finished = self.sync.render_finished[image_index as usize];
        if suboptimal {
            self.needs_resize = true;
        }

        let extent = self.swapchain.extent;
        let frame_uniform = FrameUniforms::from_scene(scene, extent.width, extent.height);
        let atmo_uniform = AtmosphereUniforms::from_scene(scene);
        self.frame_ubos[frame_idx].write_pod(&frame_uniform)?;
        self.atmo_ubos[frame_idx].write_pod(&atmo_uniform)?;

        let device = &self.context.device;
        unsafe {
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| EngineError::Vulkan(format!("reset_command_buffer failed: {e}")))?;
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| EngineError::Vulkan(format!("begin_command_buffer failed: {e}")))?;
        }

        // 1. Compute Hillaire (2020) sky LUTs.
        self.sky.record_luts(device, cmd, frame_idx);

        // 2. Render physical sky + reference ground into HDR color + reversed-Z depth.
        cmd_image_barrier(
            device,
            cmd,
            self.hdr_color.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        cmd_image_barrier(
            device,
            cmd,
            self.depth.image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        );
        self.sky
            .record_hdr_sky(device, cmd, frame_idx, &self.hdr_color, &self.depth);

        // 3. AgX tonemap from HDR into swapchain image.
        cmd_image_barrier(
            device,
            cmd,
            self.hdr_color.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        let sc_image = self.swapchain.images[image_index as usize];
        let sc_view = self.swapchain.views[image_index as usize];
        cmd_image_barrier(
            device,
            cmd,
            sc_image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        self.sky.record_tonemap(
            device,
            cmd,
            frame_idx,
            sc_view,
            extent,
            self.swapchain.is_srgb,
        );

        // 4. Transition swapchain image to present layout.
        cmd_image_barrier(
            device,
            cmd,
            sc_image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
            vk::AccessFlags2::NONE,
        );

        unsafe { device.end_command_buffer(cmd) }
            .map_err(|e| EngineError::Vulkan(format!("end_command_buffer failed: {e}")))?;

        let signal_timeline_value = self.sync.advance_frame();
        let wait_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(image_available)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
        let signal_infos = [
            vk::SemaphoreSubmitInfo::default()
                .semaphore(render_finished)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.sync.timeline_semaphore)
                .value(signal_timeline_value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        ];
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&signal_infos)];

        unsafe {
            device
                .queue_submit2(self.context.graphics_queue, &submit, vk::Fence::null())
                .map_err(|e| EngineError::Vulkan(format!("queue_submit2 failed: {e}")))?;
        }

        let wait_sems = [render_finished];
        let swapchains = [self.swapchain.swapchain];
        let image_indices = [image_index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&image_indices);

        match unsafe {
            self.swapchain
                .loader
                .queue_present(self.context.graphics_queue, &present_info)
        } {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.needs_resize = true;
            }
            Err(e) => return Err(EngineError::Vulkan(format!("queue_present failed: {e}"))),
        }

        Ok(())
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        let _ = unsafe { self.context.device.device_wait_idle() };
        self.sky.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        for buf in &mut self.frame_ubos {
            buf.destroy(
                &self.context.device,
                &mut self.context.allocator,
                &mut self.budget,
            );
        }
        for buf in &mut self.atmo_ubos {
            buf.destroy(
                &self.context.device,
                &mut self.context.allocator,
                &mut self.budget,
            );
        }
        self.hdr_color.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.depth.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.swapchain.destroy(&self.context.device);
        self.sync.destroy(&self.context.device);
        self.context.drop_allocator();
    }
}

fn create_render_targets(
    ctx: &mut VulkanContext,
    budget: &mut VramBudgetTracker,
    extent: vk::Extent2D,
) -> Result<(GpuImage, GpuImage), EngineError> {
    let hdr_color = GpuImage::new(
        &ctx.device,
        &mut ctx.allocator,
        budget,
        "hdr_color",
        extent,
        ctx.hdr_format,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
        VramCategory::HdrTargets,
    )?;
    let depth = GpuImage::new(
        &ctx.device,
        &mut ctx.allocator,
        budget,
        "depth_reversed_z",
        extent,
        vk::Format::D32_SFLOAT,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        vk::ImageAspectFlags::DEPTH,
        VramCategory::HdrTargets,
    )?;
    Ok((hdr_color, depth))
}

fn create_ubos(
    ctx: &mut VulkanContext,
    budget: &mut VramBudgetTracker,
    name: &str,
    size_bytes: u64,
) -> Result<[GpuBuffer; FRAMES_IN_FLIGHT], EngineError> {
    let mut bufs = Vec::with_capacity(FRAMES_IN_FLIGHT);
    for i in 0..FRAMES_IN_FLIGHT {
        bufs.push(GpuBuffer::new_host_visible(
            &ctx.device,
            &mut ctx.allocator,
            budget,
            &format!("{name}_{i}"),
            size_bytes,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            VramCategory::Misc,
        )?);
    }
    bufs.try_into()
        .map_err(|_| EngineError::Vulkan("UBO array size mismatch".into()))
}
