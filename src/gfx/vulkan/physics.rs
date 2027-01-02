//! Phase 3 GPU-authoritative physics: shared wind field, SWE water state, and branch fracture.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::create_compute_pipeline;
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier};

const WIND_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/sim/wind_field.comp.spv"));
const SWE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/sim/swe_step.comp.spv"));
const FRACTURE_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/sim/branch_fracture.comp.spv"
));

const WIND_RES: u32 = 128;
const SWE_RES: u32 = 256;
pub const FRACTURE_SLOTS: usize = 4096;
pub const MAX_SWE_IMPULSES: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SweImpulseUbo {
    origin_size_count: [f32; 4],
    impulses: [[f32; 4]; MAX_SWE_IMPULSES],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SimPush {
    time_sec: f32,
    dt_sec: f32,
    gust_boost: f32,
    _pad: f32,
}

/// Per-frame inputs for [`PhysicsSystem::record_step`].
#[derive(Clone, Copy, Debug)]
pub struct StepParams {
    /// Frame slot, selects the descriptor-set pair (and impulse UBO) of this frame.
    pub frame_idx: usize,
    pub time_sec: f32,
    pub dt_sec: f32,
    pub gust_boost: f32,
    /// Whether the SWE shallow-water half-steps run this frame.
    pub water_step: bool,
}

pub struct PhysicsSystem {
    pub wind_field: GpuImage,
    pub swe_state: [GpuImage; 2],
    pub fracture_buf: GpuBuffer,
    swe_impulse_bufs: [GpuBuffer; FRAMES_IN_FLIGHT],
    /// Last payload written per frame slot, so an unchanged frame does not rewrite the buffer
    /// the previous frame may still be sampling.
    last_impulse_ubo: [SweImpulseUbo; FRAMES_IN_FLIGHT],
    pub sampler: vk::Sampler,

    pool: vk::DescriptorPool,
    wind_layout: vk::DescriptorSetLayout,
    wind_pipe_layout: vk::PipelineLayout,
    wind_pipe: vk::Pipeline,
    wind_set: vk::DescriptorSet,

    swe_layout: vk::DescriptorSetLayout,
    swe_pipe_layout: vk::PipelineLayout,
    swe_pipe: vk::Pipeline,
    /// One descriptor-set pair per frame slot: the SWE pass reads the impulse UBO of the frame
    /// slot that is recording, so two frames in flight never share one buffer.
    swe_sets: [[vk::DescriptorSet; 2]; FRAMES_IN_FLIGHT],

    frac_layout: vk::DescriptorSetLayout,
    frac_pipe_layout: vk::PipelineLayout,
    frac_pipe: vk::Pipeline,
    frac_set: vk::DescriptorSet,

    swe_write_idx: usize,
    initialized: bool,
}

impl PhysicsSystem {
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) -> Result<Self, EngineError> {
        let img_usage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST;
        let wind_field = GpuImage::new(
            device,
            allocator,
            budget,
            "sim_wind_field",
            vk::Extent2D {
                width: WIND_RES,
                height: WIND_RES,
            },
            vk::Format::R16G16B16A16_SFLOAT,
            img_usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Misc,
        )?;
        let swe_state = [
            GpuImage::new(
                device,
                allocator,
                budget,
                "sim_swe_0",
                vk::Extent2D {
                    width: SWE_RES,
                    height: SWE_RES,
                },
                vk::Format::R16G16B16A16_SFLOAT,
                img_usage,
                vk::ImageAspectFlags::COLOR,
                VramCategory::Misc,
            )?,
            GpuImage::new(
                device,
                allocator,
                budget,
                "sim_swe_1",
                vk::Extent2D {
                    width: SWE_RES,
                    height: SWE_RES,
                },
                vk::Format::R16G16B16A16_SFLOAT,
                img_usage,
                vk::ImageAspectFlags::COLOR,
                VramCategory::Misc,
            )?,
        ];

        let mut fracture_buf = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "sim_branch_fracture",
            (FRACTURE_SLOTS * 16) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            VramCategory::Misc,
        )?;
        fracture_buf.write_slice(&vec![0.0_f32; FRACTURE_SLOTS * 4])?;

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create sim sampler failed: {e}")))?;

        let zero_imp = SweImpulseUbo {
            origin_size_count: [0.0, 0.0, 128.0, 0.0],
            impulses: [[0.0; 4]; MAX_SWE_IMPULSES],
        };
        let mut impulse_bufs: Vec<GpuBuffer> = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let mut buf = GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "sim_swe_impulses",
                std::mem::size_of::<SweImpulseUbo>() as u64,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                VramCategory::Misc,
            )?;
            buf.write_slice(&[zero_imp])?;
            impulse_bufs.push(buf);
        }
        let swe_impulse_bufs: [GpuBuffer; FRAMES_IN_FLIGHT] = impulse_bufs
            .try_into()
            .unwrap_or_else(|_| panic!("expected {FRAMES_IN_FLIGHT} impulse buffers"));
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 12,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 8,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 4,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 4,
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
        .map_err(|e| EngineError::Vulkan(format!("create sim pool failed: {e}")))?;

        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: std::mem::size_of::<SimPush>() as u32,
        }];

        let wind_layout = create_layout(device, &[b_store(0)])?;
        let wind_pipe_layout = create_pipe_layout(device, wind_layout, &push_ranges)?;
        let wind_pipe = create_compute_pipeline(device, wind_pipe_layout, WIND_SPV)?;

        let swe_layout = create_layout(device, &[b_store(0), b_store(1), b_samp(2), b_ubo(3)])?;
        let swe_pipe_layout = create_pipe_layout(device, swe_layout, &push_ranges)?;
        let swe_pipe = create_compute_pipeline(device, swe_pipe_layout, SWE_SPV)?;

        let frac_layout = create_layout(device, &[b_samp(0), b_ssbo(1)])?;
        let frac_pipe_layout = create_pipe_layout(device, frac_layout, &push_ranges)?;
        let frac_pipe = create_compute_pipeline(device, frac_pipe_layout, FRACTURE_SPV)?;

        let wind_set = alloc_set(device, pool, wind_layout)?;
        let mut swe_sets = [[vk::DescriptorSet::null(); 2]; FRAMES_IN_FLIGHT];
        for sets in swe_sets.iter_mut() {
            for set in sets.iter_mut() {
                *set = alloc_set(device, pool, swe_layout)?;
            }
        }
        let frac_set = alloc_set(device, pool, frac_layout)?;

        let wind_store = [img_store(wind_field.view)];
        let wind_samp = [img_samp(sampler, wind_field.view)];
        let swe0_store = [img_store(swe_state[0].view)];
        let swe1_store = [img_store(swe_state[1].view)];
        let frac_info = [vk::DescriptorBufferInfo::default()
            .buffer(fracture_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        // One UBO per frame slot, so frame N+1's impulse upload cannot race frame N's dispatch.
        let imp_infos: [[vk::DescriptorBufferInfo; 1]; FRAMES_IN_FLIGHT] =
            std::array::from_fn(|slot| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(swe_impulse_bufs[slot].buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)]
            });

        let mut writes: Vec<vk::WriteDescriptorSet> = vec![
            vk::WriteDescriptorSet::default()
                .dst_set(wind_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&wind_store),
            vk::WriteDescriptorSet::default()
                .dst_set(frac_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&wind_samp),
            vk::WriteDescriptorSet::default()
                .dst_set(frac_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&frac_info),
        ];
        for slot in 0..FRAMES_IN_FLIGHT {
            // Half-step 0 writes swe_state[0] from swe_state[1], half-step 1 the reverse.
            let pair = [
                (swe_sets[slot][0], &swe0_store, &swe1_store),
                (swe_sets[slot][1], &swe1_store, &swe0_store),
            ];
            for (set, dst_store, src_store) in pair {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(dst_store),
                );
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(src_store),
                );
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&wind_samp),
                );
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(&imp_infos[slot]),
                );
            }
        }

        unsafe { device.update_descriptor_sets(&writes, &[]) };

        Ok(Self {
            wind_field,
            swe_state,
            fracture_buf,
            swe_impulse_bufs,
            last_impulse_ubo: [zero_imp; FRAMES_IN_FLIGHT],
            sampler,
            pool,
            wind_layout,
            wind_pipe_layout,
            wind_pipe,
            wind_set,
            swe_layout,
            swe_pipe_layout,
            swe_pipe,
            swe_sets,
            frac_layout,
            frac_pipe_layout,
            frac_pipe,
            frac_set,
            swe_write_idx: 1,
            initialized: false,
        })
    }

    pub fn ensure_swe_ready(&mut self, device: &ash::Device, cmd: vk::CommandBuffer) {
        if self.initialized {
            return;
        }
        let clear_val = vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 0.0],
        };
        let range = [vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        }];
        for img in &self.swe_state {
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
            unsafe {
                device.cmd_clear_color_image(
                    cmd,
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear_val,
                    &range,
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                img.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::VERTEX_SHADER
                    | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE
                    | vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.wind_field.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        self.initialized = true;
    }

    pub fn record_step(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, step: StepParams) {
        let StepParams {
            frame_idx,
            time_sec,
            dt_sec,
            gust_boost,
            water_step,
        } = step;
        let push = SimPush {
            time_sec,
            dt_sec,
            gust_boost,
            _pad: 0.0,
        };

        let old_wind = if self.initialized {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };
        cmd_image_barrier(
            device,
            cmd,
            self.wind_field.image,
            vk::ImageAspectFlags::COLOR,
            old_wind,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.wind_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.wind_pipe_layout,
                0,
                &[self.wind_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.wind_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_dispatch(cmd, WIND_RES.div_ceil(8), WIND_RES.div_ceil(8), 1);
        }
        cmd_image_barrier(
            device,
            cmd,
            self.wind_field.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        // SWE shallow-water step only when the scene actually simulates water; the wind field
        // above and the fracture pass below are needed by foliage/clouds/cloth either way.
        if water_step {
            // Two half-steps so swe_state[0] always holds the latest ripple map after this call.
            let half_dt = dt_sec.clamp(0.001, 0.033) * 0.5;
            let push_half0 = SimPush {
                time_sec,
                dt_sec: half_dt,
                gust_boost,
                _pad: 1.0, // apply impulses on first half-step only
            };
            let push_half1 = SimPush {
                time_sec: time_sec + half_dt,
                dt_sec: half_dt,
                gust_boost,
                _pad: 0.0,
            };
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.swe_pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.swe_pipe_layout,
                    0,
                    &[self.swe_sets[frame_idx][0]],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.swe_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&push_half0),
                );
                device.cmd_dispatch(cmd, SWE_RES.div_ceil(8), SWE_RES.div_ceil(8), 1);
            }
            cmd_image_barrier(
                device,
                cmd,
                self.swe_state[1].image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            );
            unsafe {
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.swe_pipe_layout,
                    0,
                    &[self.swe_sets[frame_idx][1]],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.swe_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&push_half1),
                );
                device.cmd_dispatch(cmd, SWE_RES.div_ceil(8), SWE_RES.div_ceil(8), 1);
            }
            cmd_image_barrier(
                device,
                cmd,
                self.swe_state[0].image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::VERTEX_SHADER
                    | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.frac_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.frac_pipe_layout,
                0,
                &[self.frac_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.frac_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_dispatch(cmd, (FRACTURE_SLOTS as u32).div_ceil(64), 1, 1);
        }

        let frac_barrier = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
            .buffer(self.fracture_buf.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&frac_barrier),
            );
        }

        self.swe_write_idx = 1;
        self.initialized = true;
    }

    /// Rebuilds the hot-reloadable simulation compute pipelines atomically. If any pipeline
    /// fails to create, previously built candidates are destroyed and active pipelines stay intact.
    pub fn reload_pipelines(
        &mut self,
        device: &ash::Device,
        wind_spv: &[u8],
        swe_spv: &[u8],
        fracture_spv: &[u8],
    ) -> Result<[vk::Pipeline; 3], EngineError> {
        let mut created: Vec<vk::Pipeline> = Vec::with_capacity(3);
        macro_rules! build {
            ($layout:expr, $spv:expr) => {
                match create_compute_pipeline(device, $layout, $spv) {
                    Ok(p) => {
                        created.push(p);
                        p
                    }
                    Err(e) => {
                        for p in created.drain(..) {
                            unsafe { device.destroy_pipeline(p, None) };
                        }
                        return Err(e);
                    }
                }
            };
        }

        let new_wind = build!(self.wind_pipe_layout, wind_spv);
        let new_swe = build!(self.swe_pipe_layout, swe_spv);
        let new_frac = build!(self.frac_pipe_layout, fracture_spv);

        Ok([
            std::mem::replace(&mut self.wind_pipe, new_wind),
            std::mem::replace(&mut self.swe_pipe, new_swe),
            std::mem::replace(&mut self.frac_pipe, new_frac),
        ])
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        unsafe {
            device.destroy_pipeline(self.frac_pipe, None);
            device.destroy_pipeline_layout(self.frac_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.frac_layout, None);

            device.destroy_pipeline(self.swe_pipe, None);
            device.destroy_pipeline_layout(self.swe_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.swe_layout, None);

            device.destroy_pipeline(self.wind_pipe, None);
            device.destroy_pipeline_layout(self.wind_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.wind_layout, None);

            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.sampler, None);
        }
        for buf in &mut self.swe_impulse_bufs {
            buf.destroy(device, allocator, budget);
        }
        self.fracture_buf.destroy(device, allocator, budget);
        for img in &mut self.swe_state {
            img.destroy(device, allocator, budget);
        }
        self.wind_field.destroy(device, allocator, budget);
    }

    pub fn upload_impulses(
        &mut self,
        frame_idx: usize,
        origin_xz: [f32; 2],
        world_size_m: f32,
        impulses: &[crate::scene::buoyancy::WaterImpulse],
    ) {
        let mut buf = [[0.0_f32; 4]; MAX_SWE_IMPULSES];
        let count = impulses.len().min(MAX_SWE_IMPULSES);
        for (i, imp) in impulses.iter().take(count).enumerate() {
            buf[i] = [
                imp.world_xz[0],
                imp.world_xz[1],
                imp.radius_m.clamp(0.5, 3.0),
                imp.delta_h.clamp(-0.35, 0.35),
            ];
        }
        let ubo = SweImpulseUbo {
            origin_size_count: [
                origin_xz[0],
                origin_xz[1],
                world_size_m.max(1.0),
                count as f32,
            ],
            impulses: buf,
        };
        let slot = frame_idx % FRAMES_IN_FLIGHT;
        if bytemuck::bytes_of(&ubo) == bytemuck::bytes_of(&self.last_impulse_ubo[slot]) {
            return;
        }
        self.last_impulse_ubo[slot] = ubo;
        let _ = self.swe_impulse_bufs[slot].write_slice(&[ubo]);
    }

    pub fn current_swe_view(&self) -> vk::ImageView {
        let read_idx = 1 - self.swe_write_idx;
        self.swe_state[read_idx].view
    }
}

fn b_ubo(idx: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(idx)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
}

fn b_store(idx: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(idx)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
}
fn b_samp(idx: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(idx)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
}
fn b_ssbo(idx: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(idx)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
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
    .map_err(|e| EngineError::Vulkan(format!("create sim set layout failed: {e}")))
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
    .map_err(|e| EngineError::Vulkan(format!("create sim pipe layout failed: {e}")))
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
    .map_err(|e| EngineError::Vulkan(format!("alloc sim desc set failed: {e}")))
}
