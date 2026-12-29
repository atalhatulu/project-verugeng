//! Vulkan 1.3 renderer orchestration (`dynamicRendering`, `synchronization2`, `timelineSemaphore`).

pub mod buffer;
pub mod context;
pub mod hot_reload;
pub mod hud;
pub mod image;
pub mod pipeline;
pub mod sky;
pub mod swapchain;
pub mod sync;
pub mod terrain;

use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use crate::core::config::EngineConfig;
use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::gpu_types::{AtmosphereUniforms, FrameUniforms, TerrainUniforms};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::context::VulkanContext;
use crate::gfx::vulkan::hot_reload::compile_glsl_to_spv;
use crate::gfx::vulkan::hud::{HudMetrics, HudSystem};
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::sky::SkySystem;
use crate::gfx::vulkan::swapchain::SwapchainState;
use crate::gfx::vulkan::sync::{
    DeferredDeletionQueue, FRAMES_IN_FLIGHT, SyncState, cmd_image_barrier,
};
use crate::gfx::vulkan::terrain::{HEIGHTMAP_RES, TerrainSystem};
use crate::scene::terrain::TerrainHeightField;
use crate::scene::world::SceneState;

pub struct VulkanRenderer {
    context: VulkanContext,
    budget: VramBudgetTracker,
    swapchain: SwapchainState,
    sync: SyncState,
    deferred_deletions: DeferredDeletionQueue,
    hdr_color: GpuImage,
    depth: GpuImage,
    frame_ubos: [GpuBuffer; FRAMES_IN_FLIGHT],
    atmo_ubos: [GpuBuffer; FRAMES_IN_FLIGHT],
    terrain_ubos: [GpuBuffer; FRAMES_IN_FLIGHT],
    sky: SkySystem,
    terrain: TerrainSystem,
    hud: HudSystem,
    vsync: bool,
    pub needs_resize: bool,
    pub shader_status: String,
    initial_heights: Option<TerrainHeightField>,
}

impl VulkanRenderer {
    pub fn new(
        window_handle: RawWindowHandle,
        display_handle: RawDisplayHandle,
        config: &EngineConfig,
        scene: &SceneState,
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
        let mut terrain_ubos = create_ubos(
            &mut context,
            &mut budget,
            "terrain_ubo",
            std::mem::size_of::<TerrainUniforms>() as u64,
        )?;
        let initial_terrain_u = TerrainUniforms::from_scene(scene, HEIGHTMAP_RES);
        for ubo in &mut terrain_ubos {
            ubo.write_pod(&initial_terrain_u)?;
        }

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

        let mut terrain = TerrainSystem::new(
            &context.device,
            &mut context.allocator,
            &mut budget,
            &frame_ubos,
            &atmo_ubos,
            &terrain_ubos,
            sky.transmittance_view(),
            sky.sky_view_view(),
            sky.sampler(),
            hdr_color.format,
            depth.format,
            scene.terrain.clipmap_rings,
            scene.terrain.base_cell_size_m,
            scene.terrain.world_coverage_m(),
        )?;

        let heights = terrain.generate_and_readback_heights(
            &context.device,
            context.graphics_queue,
            sync.frames[0].command_pool,
            &mut context.allocator,
            &mut budget,
            scene.terrain.static_erosion_iterations,
        )?;

        let hud = HudSystem::new(
            &context.device,
            context.graphics_queue,
            sync.frames[0].command_pool,
            &mut context.allocator,
            &mut budget,
            swapchain.format,
        )?;

        Ok(Self {
            context,
            budget,
            swapchain,
            sync,
            deferred_deletions: DeferredDeletionQueue::default(),
            hdr_color,
            depth,
            frame_ubos,
            atmo_ubos,
            terrain_ubos,
            sky,
            terrain,
            hud,
            vsync: config.window.vsync,
            needs_resize: false,
            shader_status: "OK".to_string(),
            initial_heights: Some(heights),
        })
    }

    pub fn take_initial_terrain_heights(&mut self) -> Option<TerrainHeightField> {
        self.initial_heights.take()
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

    /// Manually triggered by F5. Keeps old pipelines alive on compile failure and
    /// retires replaced pipelines via timeline semaphore without `vkDeviceWaitIdle`.
    pub fn reload_shaders(&mut self) -> Result<(), String> {
        let sky_view_spv = compile_glsl_to_spv("sky/sky_view.comp")?;
        let fullscreen_vert_spv = compile_glsl_to_spv("sky/fullscreen.vert")?;
        let sky_hdr_frag_spv = compile_glsl_to_spv("sky/sky_hdr.frag")?;
        let tonemap_frag_spv = compile_glsl_to_spv("post/tonemap_agx.frag")?;
        let terrain_vert_spv = compile_glsl_to_spv("terrain/clipmap.vert")?;
        let terrain_frag_spv = compile_glsl_to_spv("terrain/clipmap.frag")?;

        let new_terrain_pipe = self
            .terrain
            .create_draw_pipeline_from_spv(
                &self.context.device,
                &terrain_vert_spv,
                &terrain_frag_spv,
            )
            .map_err(|e| format!("{e}"))?;

        let old_sky_pipes = match self.sky.reload_pipelines(
            &self.context.device,
            self.hdr_color.format,
            self.depth.format,
            self.swapchain.format,
            &sky_view_spv,
            &fullscreen_vert_spv,
            &sky_hdr_frag_spv,
            &tonemap_frag_spv,
        ) {
            Ok(p) => p,
            Err(e) => {
                unsafe { self.context.device.destroy_pipeline(new_terrain_pipe, None) };
                self.shader_status = "ERR".to_string();
                return Err(format!("{e}"));
            }
        };

        let retire_after = self.sync.latest_submitted_timeline_value();
        let old_terrain_pipe = self.terrain.swap_draw_pipeline(new_terrain_pipe);
        self.deferred_deletions
            .push_pipeline(retire_after, old_terrain_pipe);
        for old_pipe in old_sky_pipes {
            self.deferred_deletions
                .push_pipeline(retire_after, old_pipe);
        }

        self.shader_status = "OK (F5)".to_string();
        log::info!(
            "Shaders hot-reloaded cleanly (retiring old pipelines after timeline {retire_after})"
        );
        Ok(())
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

    pub fn render_frame(
        &mut self,
        scene: &SceneState,
        hud_metrics: HudMetrics<'_>,
    ) -> Result<(), EngineError> {
        let completed = self.sync.completed_timeline_value(&self.context.device)?;
        self.deferred_deletions
            .flush_ready(&self.context.device, completed);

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
        let terrain_uniform = TerrainUniforms::from_scene(scene, HEIGHTMAP_RES);
        self.frame_ubos[frame_idx].write_pod(&frame_uniform)?;
        self.atmo_ubos[frame_idx].write_pod(&atmo_uniform)?;
        self.terrain_ubos[frame_idx].write_pod(&terrain_uniform)?;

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

        // 2. Render procedural PBR Geometry Clipmap terrain (clears HDR + reversed-Z depth).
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
        self.terrain.record_terrain(
            device,
            cmd,
            frame_idx,
            &self.hdr_color,
            &self.depth,
            [scene.camera.position.x, scene.camera.position.z],
            scene.show_terrain,
        );

        // 3. Render physical sky only on uncovered pixels (depth == 0.0, LOAD_OP_LOAD).
        self.sky
            .record_hdr_sky(device, cmd, frame_idx, &self.hdr_color, &self.depth);

        // 4. AgX tonemap from HDR into swapchain image.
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

        // 5. Optional minimal top-left FPS/telemetry HUD overlay (toggle with F3).
        if scene.show_hud {
            self.hud
                .record(device, cmd, frame_idx, sc_view, extent, hud_metrics)?;
        }

        // 6. Transition swapchain image to present layout.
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
        self.deferred_deletions.flush_all(&self.context.device);
        self.hud.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.terrain.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.sky.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        for buf in &mut self.terrain_ubos {
            buf.destroy(
                &self.context.device,
                &mut self.context.allocator,
                &mut self.budget,
            );
        }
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
