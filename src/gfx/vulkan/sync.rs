//! Synchronization2 barriers, timeline semaphore frame sync, and deferred deletion.

use ash::vk;

use crate::core::error::EngineError;

pub const FRAMES_IN_FLIGHT: usize = 2;

pub struct FrameSync {
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub image_available: vk::Semaphore,
    pub timeline_value: u64,
}

pub struct SyncState {
    pub frames: [FrameSync; FRAMES_IN_FLIGHT],
    pub render_finished: Vec<vk::Semaphore>,
    pub current_frame: usize,
    pub timeline_semaphore: vk::Semaphore,
    pub next_timeline_value: u64,
}

impl SyncState {
    pub fn new(
        device: &ash::Device,
        queue_family: u32,
        swapchain_image_count: usize,
    ) -> Result<Self, EngineError> {
        let mut timeline_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let timeline_info = vk::SemaphoreCreateInfo::default().push_next(&mut timeline_type);
        let timeline_semaphore = unsafe { device.create_semaphore(&timeline_info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create timeline semaphore failed: {e}")))?;

        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
                .map_err(|e| EngineError::Vulkan(format!("create_command_pool failed: {e}")))?;

            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let command_buffer =
                unsafe { device.allocate_command_buffers(&alloc_info) }.map_err(|e| {
                    EngineError::Vulkan(format!("allocate_command_buffers failed: {e}"))
                })?[0];

            let sem_info = vk::SemaphoreCreateInfo::default();
            let image_available = unsafe { device.create_semaphore(&sem_info, None) }
                .map_err(|e| EngineError::Vulkan(format!("create image_available failed: {e}")))?;

            frames.push(FrameSync {
                command_pool,
                command_buffer,
                image_available,
                timeline_value: 0,
            });
        }

        let frames: [FrameSync; FRAMES_IN_FLIGHT] = frames
            .try_into()
            .map_err(|_| EngineError::Vulkan("frame sync array size mismatch".into()))?;

        let render_finished = create_render_finished_sems(device, swapchain_image_count)?;

        Ok(Self {
            frames,
            render_finished,
            current_frame: 0,
            timeline_semaphore,
            next_timeline_value: 1,
        })
    }

    pub fn recreate_render_finished(
        &mut self,
        device: &ash::Device,
        swapchain_image_count: usize,
    ) -> Result<(), EngineError> {
        unsafe {
            for sem in self.render_finished.drain(..) {
                device.destroy_semaphore(sem, None);
            }
        }
        self.render_finished = create_render_finished_sems(device, swapchain_image_count)?;
        Ok(())
    }

    pub fn wait_for_current_frame(&self, device: &ash::Device) -> Result<(), EngineError> {
        let target = self.frames[self.current_frame].timeline_value;
        if target == 0 {
            return Ok(());
        }
        let sems = [self.timeline_semaphore];
        let values = [target];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&values);
        unsafe { device.wait_semaphores(&wait_info, u64::MAX) }
            .map_err(|e| EngineError::Vulkan(format!("wait_semaphores failed: {e}")))
    }

    /// Blocks until every submission up to `value` has completed on the timeline semaphore.
    ///
    /// This covers submitted work only, not presentation: a pending present stays a queue operation
    /// that owns the swapchain image and the render-finished semaphore, so this is NOT a substitute
    /// for `device_wait_idle` before destroying swapchain resources.
    pub fn wait_for_timeline(&self, device: &ash::Device, value: u64) -> Result<(), EngineError> {
        if value == 0 {
            return Ok(());
        }
        let sems = [self.timeline_semaphore];
        let values = [value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&values);
        unsafe { device.wait_semaphores(&wait_info, u64::MAX) }
            .map_err(|e| EngineError::Vulkan(format!("wait_semaphores failed: {e}")))
    }

    pub fn completed_timeline_value(&self, device: &ash::Device) -> Result<u64, EngineError> {
        unsafe { device.get_semaphore_counter_value(self.timeline_semaphore) }
            .map_err(|e| EngineError::Vulkan(format!("get_semaphore_counter_value failed: {e}")))
    }

    pub fn latest_submitted_timeline_value(&self) -> u64 {
        self.next_timeline_value.saturating_sub(1)
    }

    pub fn advance_frame(&mut self) -> u64 {
        let value = self.next_timeline_value;
        self.next_timeline_value += 1;
        self.frames[self.current_frame].timeline_value = value;
        self.current_frame = (self.current_frame + 1) % FRAMES_IN_FLIGHT;
        value
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for sem in self.render_finished.drain(..) {
                device.destroy_semaphore(sem, None);
            }
            for frame in &self.frames {
                device.destroy_semaphore(frame.image_available, None);
                device.destroy_command_pool(frame.command_pool, None);
            }
            device.destroy_semaphore(self.timeline_semaphore, None);
        }
    }
}

/// Defers destroying replaced Vulkan pipelines until the GPU passes their timeline value.
/// Allows lock-free F5 shader hot-reload without calling `vkDeviceWaitIdle`.
#[derive(Default)]
pub struct DeferredDeletionQueue {
    pipelines: Vec<(u64, vk::Pipeline)>,
}

impl DeferredDeletionQueue {
    pub fn push_pipeline(&mut self, retire_after_timeline_value: u64, pipeline: vk::Pipeline) {
        self.pipelines.push((retire_after_timeline_value, pipeline));
    }

    pub fn flush_ready(&mut self, device: &ash::Device, completed_timeline_value: u64) {
        let ready = drain_ready(&mut self.pipelines, completed_timeline_value);
        for pipe in ready {
            unsafe { device.destroy_pipeline(pipe, None) };
        }
    }

    pub fn flush_all(&mut self, device: &ash::Device) {
        for (_, pipe) in self.pipelines.drain(..) {
            unsafe { device.destroy_pipeline(pipe, None) };
        }
    }
}

fn drain_ready<T>(entries: &mut Vec<(u64, T)>, completed: u64) -> Vec<T> {
    let mut ready = Vec::new();
    let mut i = 0;
    while i < entries.len() {
        if completed >= entries[i].0 {
            ready.push(entries.swap_remove(i).1);
        } else {
            i += 1;
        }
    }
    ready
}

fn create_render_finished_sems(
    device: &ash::Device,
    count: usize,
) -> Result<Vec<vk::Semaphore>, EngineError> {
    let sem_info = vk::SemaphoreCreateInfo::default();
    let mut sems = Vec::with_capacity(count);
    for _ in 0..count {
        let sem = unsafe { device.create_semaphore(&sem_info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create render_finished failed: {e}")))?;
        sems.push(sem);
    }
    Ok(sems)
}

/// Records a Synchronization2 image layout/memory barrier for a single subresource.
#[allow(clippy::too_many_arguments)]
pub fn cmd_image_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    cmd_image_barrier_range(
        device, cmd, image, aspect, 0, 1, 0, 1, old_layout, new_layout, src_stage, src_access,
        dst_stage, dst_access,
    );
}

/// Records a Synchronization2 image layout/memory barrier for an explicit mip/layer range.
#[allow(clippy::too_many_arguments)]
pub fn cmd_image_barrier_range(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    base_mip_level: u32,
    level_count: u32,
    base_array_layer: u32,
    layer_count: u32,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let barrier = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level,
            level_count,
            base_array_layer,
            layer_count,
        })];
    let dep = vk::DependencyInfo::default().image_memory_barriers(&barrier);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_ready_only_removes_completed_entries() {
        let mut entries = vec![(5, "a"), (2, "b"), (8, "c"), (4, "d")];
        let mut ready = drain_ready(&mut entries, 4);
        ready.sort();
        assert_eq!(ready, vec!["b", "d"]);
        assert_eq!(entries.len(), 2);
    }
}
