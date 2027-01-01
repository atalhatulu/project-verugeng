//! Phase 2a post-processing and screen-space systems:
//! GTAO + bilateral blur, 3D Froxel volumetric fog, TAA, Auto-Exposure, and 5-mip Bloom.

use ash::vk;
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::create_compute_pipeline;
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier, cmd_image_barrier_range};

pub const FROXEL_EXTENT: vk::Extent3D = vk::Extent3D {
    width: 160,
    height: 90,
    depth: 64,
};
pub const BLOOM_MIPS: u32 = 5;

const GTAO_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post/gtao.comp.spv"));
const GTAO_BLUR_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post/gtao_blur.comp.spv"));
const FROXEL_DEPTH_DILATE_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/post/froxel_depth_dilate.comp.spv"
));
const FROXEL_INJECT_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/post/froxel_inject.comp.spv"
));
const FROXEL_TEMPORAL_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/post/froxel_temporal.comp.spv"
));
const FROXEL_INTEGRATE_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/post/froxel_integrate.comp.spv"
));
const FOG_FLUID_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/sim/fog_fluid.comp.spv"));

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FogFluidPush {
    time_sec: f32,
    dt_sec: f32,
    reset: f32,
    _pad: f32,
    domain_origin: [f32; 4],
    domain_size: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FroxelInjectPush {
    domain_origin: [f32; 4],
    domain_size: [f32; 4],
}
const TAA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post/taa.comp.spv"));
const EXP_HIST_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/post/exposure_hist.comp.spv"
));
const EXP_ADAPT_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/post/exposure_adapt.comp.spv"
));
const BLOOM_DOWN_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/post/bloom_down.comp.spv"
));
const BLOOM_UP_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post/bloom_up.comp.spv"));
const DOF_AF_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/post/dof_autofocus.comp.spv"
));
const DOF_BOKEH_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post/dof_bokeh.comp.spv"));

pub struct PostProcessSystem {
    pub linear_sampler: vk::Sampler,
    pub ao_raw: GpuImage,
    pub ao_blur: GpuImage,
    pub froxel_max_depth: GpuImage,
    pub froxel_curr: GpuImage,
    pub froxel_raw: [GpuImage; 2],
    pub froxel_integrated: GpuImage,
    pub fog_fluid: [GpuImage; 2],
    pub taa_history: [GpuImage; 2],
    pub bloom_chain: GpuImage,
    pub dof_bokeh: GpuImage,
    pub histogram_buf: GpuBuffer,
    pub exposure_buf: GpuBuffer,
    pub dof_focus_buf: GpuBuffer,

    pool: vk::DescriptorPool,

    gtao_layout: vk::DescriptorSetLayout,
    gtao_pipe_layout: vk::PipelineLayout,
    gtao_pipe: vk::Pipeline,
    gtao_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    gtao_blur_layout: vk::DescriptorSetLayout,
    gtao_blur_pipe_layout: vk::PipelineLayout,
    gtao_blur_pipe: vk::Pipeline,
    gtao_blur_set: vk::DescriptorSet,

    froxel_depth_layout: vk::DescriptorSetLayout,
    froxel_depth_pipe_layout: vk::PipelineLayout,
    froxel_depth_pipe: vk::Pipeline,
    froxel_depth_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    froxel_inj_layout: vk::DescriptorSetLayout,
    froxel_inj_pipe_layout: vk::PipelineLayout,
    froxel_inj_pipe: vk::Pipeline,
    froxel_inj_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    froxel_temp_layout: vk::DescriptorSetLayout,
    froxel_temp_pipe_layout: vk::PipelineLayout,
    froxel_temp_pipe: vk::Pipeline,
    froxel_temp_sets: [[vk::DescriptorSet; 2]; FRAMES_IN_FLIGHT],

    froxel_int_layout: vk::DescriptorSetLayout,
    froxel_int_pipe_layout: vk::PipelineLayout,
    froxel_int_pipe: vk::Pipeline,
    froxel_int_sets: [vk::DescriptorSet; 2],

    fog_fluid_layout: vk::DescriptorSetLayout,
    fog_fluid_pipe_layout: vk::PipelineLayout,
    fog_fluid_pipe: vk::Pipeline,
    fog_fluid_sets: [[vk::DescriptorSet; 2]; FRAMES_IN_FLIGHT],

    taa_layout: vk::DescriptorSetLayout,
    taa_pipe_layout: vk::PipelineLayout,
    taa_pipe: vk::Pipeline,
    taa_sets: [[vk::DescriptorSet; 2]; FRAMES_IN_FLIGHT],

    exp_hist_layout: vk::DescriptorSetLayout,
    exp_hist_pipe_layout: vk::PipelineLayout,
    exp_hist_pipe: vk::Pipeline,
    exp_hist_sets: [vk::DescriptorSet; 2],

    exp_adapt_layout: vk::DescriptorSetLayout,
    exp_adapt_pipe_layout: vk::PipelineLayout,
    exp_adapt_pipe: vk::Pipeline,
    exp_adapt_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    bloom_layout: vk::DescriptorSetLayout,
    bloom_down_pipe_layout: vk::PipelineLayout,
    bloom_down_pipe: vk::Pipeline,
    bloom_up_pipe_layout: vk::PipelineLayout,
    bloom_up_pipe: vk::Pipeline,
    bloom_down_sets: [[vk::DescriptorSet; BLOOM_MIPS as usize]; 2],
    bloom_up_sets: [vk::DescriptorSet; (BLOOM_MIPS - 1) as usize],

    dof_af_layout: vk::DescriptorSetLayout,
    dof_af_pipe_layout: vk::PipelineLayout,
    dof_af_pipe: vk::Pipeline,
    dof_af_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    dof_bokeh_layout: vk::DescriptorSetLayout,
    dof_bokeh_pipe_layout: vk::PipelineLayout,
    dof_bokeh_pipe: vk::Pipeline,
    dof_bokeh_sets: [[vk::DescriptorSet; 2]; FRAMES_IN_FLIGHT],

    pub taa_write_idx: usize,
    pub taa_history_valid: bool,
    froxel_ping: std::cell::Cell<usize>,
    froxel_history_valid: std::cell::Cell<bool>,
    froxel_depth_initialized: std::cell::Cell<bool>,
    froxel_curr_initialized: std::cell::Cell<bool>,
    froxel_raw_initialized: std::cell::Cell<[bool; 2]>,
    froxel_int_initialized: std::cell::Cell<bool>,
    fog_fluid_ping: std::cell::Cell<usize>,
    fog_fluid_layouts: std::cell::Cell<[vk::ImageLayout; 2]>,
    fog_fluid_initialized: std::cell::Cell<bool>,
    fog_fluid_domain: std::cell::Cell<[[f32; 4]; 2]>,
    dof_bokeh_initialized: bool,
    hdr_format: vk::Format,
}

impl PostProcessSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        extent: vk::Extent2D,
        hdr_format: vk::Format,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        terrain_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        shadow_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        hdr_color_view: vk::ImageView,
        depth_view: vk::ImageView,
        heightmap_view: vk::ImageView,
        terrain_sampler: vk::Sampler,
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
        csm_view: vk::ImageView,
        csm_sampler: vk::Sampler,
    ) -> Result<Self, EngineError> {
        let linear_sampler = unsafe {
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
        .map_err(|e| EngineError::Vulkan(format!("create post sampler failed: {e}")))?;

        let half = half_extent(extent);
        let (ao_raw, ao_blur) = create_ao_images(device, allocator, budget, half)?;
        let (froxel_max_depth, froxel_curr, froxel_raw, froxel_integrated) =
            create_froxel_images(device, allocator, budget)?;
        let fog_fluid = create_fog_fluid_images(device, allocator, budget)?;
        let taa_history = create_taa_images(device, allocator, budget, extent, hdr_format)?;
        let bloom_chain = create_bloom_image(device, allocator, budget, half, hdr_format)?;
        let dof_bokeh = create_dof_bokeh_image(device, allocator, budget, half)?;

        let mut histogram_buf = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "exposure_histogram",
            64 * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            VramCategory::Misc,
        )?;
        histogram_buf.write_slice(&[0u32; 64])?;

        let mut exposure_buf = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "exposure_state",
            16,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            VramCategory::Misc,
        )?;
        exposure_buf.write_slice(&[1.0_f32, 0.18, 0.0, 0.0])?;

        let mut dof_focus_buf = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "dof_focus_state",
            16,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            VramCategory::Misc,
        )?;
        dof_focus_buf.write_slice(&[0.0_f32, 0.0, 0.0, 0.0])?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 48,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 80,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 56,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 24,
            },
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(80)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create post desc pool failed: {e}")))?;

        let gtao_layout = create_layout(device, &[b_ubo(0), b_samp(1), b_store(2)])?;
        let gtao_pipe_layout = create_pipe_layout(device, gtao_layout, &[])?;
        let gtao_pipe = create_compute_pipeline(device, gtao_pipe_layout, GTAO_SPV)?;

        let gtao_blur_layout = create_layout(device, &[b_samp(0), b_samp(1), b_store(2)])?;
        let gtao_blur_pipe_layout = create_pipe_layout(device, gtao_blur_layout, &[])?;
        let gtao_blur_pipe = create_compute_pipeline(device, gtao_blur_pipe_layout, GTAO_BLUR_SPV)?;

        let froxel_depth_layout = create_layout(device, &[b_ubo(0), b_samp(1), b_store(2)])?;
        let froxel_depth_pipe_layout = create_pipe_layout(device, froxel_depth_layout, &[])?;
        let froxel_depth_pipe =
            create_compute_pipeline(device, froxel_depth_pipe_layout, FROXEL_DEPTH_DILATE_SPV)?;

        let froxel_inj_layout = create_layout(
            device,
            &[
                b_ubo(0),
                b_ubo(1),
                b_samp(2),
                b_samp(3),
                b_samp(4),
                b_store(5),
                b_store(6),
                b_ubo(7),
                b_ubo(8),
                b_samp(9),
                b_samp(10),
            ],
        )?;
        let froxel_inj_pipe_layout = create_pipe_layout(
            device,
            froxel_inj_layout,
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: std::mem::size_of::<FroxelInjectPush>() as u32,
            }],
        )?;
        let froxel_inj_pipe =
            create_compute_pipeline(device, froxel_inj_pipe_layout, FROXEL_INJECT_SPV)?;

        let fog_fluid_layout = create_layout(
            device,
            &[b_ubo(0), b_ubo(1), b_ubo(2), b_samp(3), b_samp(4), b_store(5)],
        )?;
        let fog_fluid_pipe_layout = create_pipe_layout(
            device,
            fog_fluid_layout,
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: std::mem::size_of::<FogFluidPush>() as u32,
            }],
        )?;
        let fog_fluid_pipe =
            create_compute_pipeline(device, fog_fluid_pipe_layout, FOG_FLUID_SPV)?;

        let froxel_temp_layout =
            create_layout(device, &[b_ubo(0), b_store(1), b_samp(2), b_store(3)])?;
        let froxel_temp_pipe_layout = create_pipe_layout(
            device,
            froxel_temp_layout,
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 4,
            }],
        )?;
        let froxel_temp_pipe =
            create_compute_pipeline(device, froxel_temp_pipe_layout, FROXEL_TEMPORAL_SPV)?;

        let froxel_int_layout = create_layout(device, &[b_store(0), b_store(1)])?;
        let froxel_int_pipe_layout = create_pipe_layout(device, froxel_int_layout, &[])?;
        let froxel_int_pipe =
            create_compute_pipeline(device, froxel_int_pipe_layout, FROXEL_INTEGRATE_SPV)?;

        let taa_layout = create_layout(
            device,
            &[b_ubo(0), b_samp(1), b_samp(2), b_samp(3), b_store(4)],
        )?;
        let taa_pipe_layout = create_pipe_layout(
            device,
            taa_layout,
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 4,
            }],
        )?;
        let taa_pipe = create_compute_pipeline(device, taa_pipe_layout, TAA_SPV)?;

        let exp_hist_layout = create_layout(device, &[b_samp(0), b_ssbo(1)])?;
        let exp_hist_pipe_layout = create_pipe_layout(device, exp_hist_layout, &[])?;
        let exp_hist_pipe = create_compute_pipeline(device, exp_hist_pipe_layout, EXP_HIST_SPV)?;

        let exp_adapt_layout = create_layout(device, &[b_ubo(0), b_ssbo(1), b_ssbo(2)])?;
        let exp_adapt_pipe_layout = create_pipe_layout(device, exp_adapt_layout, &[])?;
        let exp_adapt_pipe = create_compute_pipeline(device, exp_adapt_pipe_layout, EXP_ADAPT_SPV)?;

        let bloom_layout = create_layout(device, &[b_samp(0), b_store(1)])?;
        let bloom_down_pipe_layout = create_pipe_layout(
            device,
            bloom_layout,
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 4,
            }],
        )?;
        let bloom_down_pipe =
            create_compute_pipeline(device, bloom_down_pipe_layout, BLOOM_DOWN_SPV)?;
        let bloom_up_pipe_layout = create_pipe_layout(device, bloom_layout, &[])?;
        let bloom_up_pipe = create_compute_pipeline(device, bloom_up_pipe_layout, BLOOM_UP_SPV)?;

        let dof_af_layout = create_layout(device, &[b_ubo(0), b_samp(1), b_ssbo(2)])?;
        let dof_af_pipe_layout = create_pipe_layout(device, dof_af_layout, &[])?;
        let dof_af_pipe = create_compute_pipeline(device, dof_af_pipe_layout, DOF_AF_SPV)?;

        let dof_bokeh_layout = create_layout(
            device,
            &[b_ubo(0), b_samp(1), b_samp(2), b_ssbo(3), b_store(4)],
        )?;
        let dof_bokeh_pipe_layout = create_pipe_layout(device, dof_bokeh_layout, &[])?;
        let dof_bokeh_pipe = create_compute_pipeline(device, dof_bokeh_pipe_layout, DOF_BOKEH_SPV)?;

        let gtao_sets = [
            alloc_set(device, pool, gtao_layout)?,
            alloc_set(device, pool, gtao_layout)?,
        ];
        let gtao_blur_set = alloc_set(device, pool, gtao_blur_layout)?;
        let froxel_depth_sets = [
            alloc_set(device, pool, froxel_depth_layout)?,
            alloc_set(device, pool, froxel_depth_layout)?,
        ];
        let froxel_inj_sets = [
            alloc_set(device, pool, froxel_inj_layout)?,
            alloc_set(device, pool, froxel_inj_layout)?,
        ];
        let froxel_temp_sets = [
            [
                alloc_set(device, pool, froxel_temp_layout)?,
                alloc_set(device, pool, froxel_temp_layout)?,
            ],
            [
                alloc_set(device, pool, froxel_temp_layout)?,
                alloc_set(device, pool, froxel_temp_layout)?,
            ],
        ];
        let froxel_int_sets = [
            alloc_set(device, pool, froxel_int_layout)?,
            alloc_set(device, pool, froxel_int_layout)?,
        ];
        let mut fog_fluid_sets = [[vk::DescriptorSet::null(); 2]; FRAMES_IN_FLIGHT];
        for frame_sets in &mut fog_fluid_sets {
            for set in frame_sets.iter_mut() {
                *set = alloc_set(device, pool, fog_fluid_layout)?;
            }
        }
        let taa_sets = [
            [
                alloc_set(device, pool, taa_layout)?,
                alloc_set(device, pool, taa_layout)?,
            ],
            [
                alloc_set(device, pool, taa_layout)?,
                alloc_set(device, pool, taa_layout)?,
            ],
        ];
        let exp_hist_sets = [
            alloc_set(device, pool, exp_hist_layout)?,
            alloc_set(device, pool, exp_hist_layout)?,
        ];
        let exp_adapt_sets = [
            alloc_set(device, pool, exp_adapt_layout)?,
            alloc_set(device, pool, exp_adapt_layout)?,
        ];

        let mut bloom_down_sets = [[vk::DescriptorSet::null(); BLOOM_MIPS as usize]; 2];
        for side in &mut bloom_down_sets {
            for slot in side.iter_mut() {
                *slot = alloc_set(device, pool, bloom_layout)?;
            }
        }
        let mut bloom_up_sets = [vk::DescriptorSet::null(); (BLOOM_MIPS - 1) as usize];
        for slot in &mut bloom_up_sets {
            *slot = alloc_set(device, pool, bloom_layout)?;
        }

        let dof_af_sets = [
            alloc_set(device, pool, dof_af_layout)?,
            alloc_set(device, pool, dof_af_layout)?,
        ];
        let dof_bokeh_sets = [
            [
                alloc_set(device, pool, dof_bokeh_layout)?,
                alloc_set(device, pool, dof_bokeh_layout)?,
            ],
            [
                alloc_set(device, pool, dof_bokeh_layout)?,
                alloc_set(device, pool, dof_bokeh_layout)?,
            ],
        ];

        let sys = Self {
            linear_sampler,
            ao_raw,
            ao_blur,
            froxel_max_depth,
            froxel_curr,
            froxel_raw,
            froxel_integrated,
            fog_fluid,
            taa_history,
            bloom_chain,
            dof_bokeh,
            histogram_buf,
            exposure_buf,
            dof_focus_buf,
            pool,
            gtao_layout,
            gtao_pipe_layout,
            gtao_pipe,
            gtao_sets,
            gtao_blur_layout,
            gtao_blur_pipe_layout,
            gtao_blur_pipe,
            gtao_blur_set,
            froxel_depth_layout,
            froxel_depth_pipe_layout,
            froxel_depth_pipe,
            froxel_depth_sets,
            froxel_inj_layout,
            froxel_inj_pipe_layout,
            froxel_inj_pipe,
            froxel_inj_sets,
            froxel_temp_layout,
            froxel_temp_pipe_layout,
            froxel_temp_pipe,
            froxel_temp_sets,
            froxel_int_layout,
            froxel_int_pipe_layout,
            froxel_int_pipe,
            froxel_int_sets,
            fog_fluid_layout,
            fog_fluid_pipe_layout,
            fog_fluid_pipe,
            fog_fluid_sets,
            taa_layout,
            taa_pipe_layout,
            taa_pipe,
            taa_sets,
            exp_hist_layout,
            exp_hist_pipe_layout,
            exp_hist_pipe,
            exp_hist_sets,
            exp_adapt_layout,
            exp_adapt_pipe_layout,
            exp_adapt_pipe,
            exp_adapt_sets,
            bloom_layout,
            bloom_down_pipe_layout,
            bloom_down_pipe,
            bloom_up_pipe_layout,
            bloom_up_pipe,
            bloom_down_sets,
            bloom_up_sets,
            dof_af_layout,
            dof_af_pipe_layout,
            dof_af_pipe,
            dof_af_sets,
            dof_bokeh_layout,
            dof_bokeh_pipe_layout,
            dof_bokeh_pipe,
            dof_bokeh_sets,
            taa_write_idx: 0,
            taa_history_valid: false,
            froxel_ping: std::cell::Cell::new(0),
            froxel_history_valid: std::cell::Cell::new(false),
            froxel_depth_initialized: std::cell::Cell::new(false),
            froxel_curr_initialized: std::cell::Cell::new(false),
            froxel_raw_initialized: std::cell::Cell::new([false, false]),
            froxel_int_initialized: std::cell::Cell::new(false),
            fog_fluid_ping: std::cell::Cell::new(0),
            fog_fluid_layouts: std::cell::Cell::new([
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::UNDEFINED,
            ]),
            fog_fluid_initialized: std::cell::Cell::new(false),
            fog_fluid_domain: std::cell::Cell::new([[0.0; 4]; 2]),
            dof_bokeh_initialized: false,
            hdr_format,
        };

        sys.write_all_descriptors(
            device,
            frame_ubos,
            atmo_ubos,
            terrain_ubos,
            shadow_ubos,
            hdr_color_view,
            depth_view,
            heightmap_view,
            terrain_sampler,
            transmittance_view,
            sky_view_view,
            sky_sampler,
            csm_view,
            csm_sampler,
        );
        Ok(sys)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resize(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        extent: vk::Extent2D,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        terrain_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        shadow_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        hdr_color_view: vk::ImageView,
        depth_view: vk::ImageView,
        heightmap_view: vk::ImageView,
        terrain_sampler: vk::Sampler,
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
        csm_view: vk::ImageView,
        csm_sampler: vk::Sampler,
    ) -> Result<(), EngineError> {
        self.dof_bokeh.destroy(device, allocator, budget);
        self.bloom_chain.destroy(device, allocator, budget);
        for img in &mut self.taa_history {
            img.destroy(device, allocator, budget);
        }
        self.ao_blur.destroy(device, allocator, budget);
        self.ao_raw.destroy(device, allocator, budget);

        let half = half_extent(extent);
        let (ao_raw, ao_blur) = create_ao_images(device, allocator, budget, half)?;
        self.ao_raw = ao_raw;
        self.ao_blur = ao_blur;
        self.taa_history = create_taa_images(device, allocator, budget, extent, self.hdr_format)?;
        self.bloom_chain = create_bloom_image(device, allocator, budget, half, self.hdr_format)?;
        self.dof_bokeh = create_dof_bokeh_image(device, allocator, budget, half)?;
        self.taa_history_valid = false;
        self.froxel_history_valid.set(false);
        self.dof_bokeh_initialized = false;
        self.taa_write_idx = 0;

        self.write_all_descriptors(
            device,
            frame_ubos,
            atmo_ubos,
            terrain_ubos,
            shadow_ubos,
            hdr_color_view,
            depth_view,
            heightmap_view,
            terrain_sampler,
            transmittance_view,
            sky_view_view,
            sky_sampler,
            csm_view,
            csm_sampler,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_all_descriptors(
        &self,
        device: &ash::Device,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        terrain_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        shadow_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        hdr_color_view: vk::ImageView,
        depth_view: vk::ImageView,
        heightmap_view: vk::ImageView,
        terrain_sampler: vk::Sampler,
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
        csm_view: vk::ImageView,
        csm_sampler: vk::Sampler,
    ) {
        let depth_ro = [vk::DescriptorImageInfo::default()
            .sampler(self.linear_sampler)
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
        let hdr_ro = [vk::DescriptorImageInfo::default()
            .sampler(self.linear_sampler)
            .image_view(hdr_color_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let ao_raw_store = [img_store(self.ao_raw.view)];
        let ao_raw_samp = [img_samp(self.linear_sampler, self.ao_raw.view)];
        let ao_blur_store = [img_store(self.ao_blur.view)];
        let frox_depth_store = [img_store(self.froxel_max_depth.view)];
        let frox_curr_store = [img_store(self.froxel_curr.view)];
        let frox_raw_store_0 = [img_store(self.froxel_raw[0].view)];
        let frox_raw_store_1 = [img_store(self.froxel_raw[1].view)];
        let frox_raw_samp_0 = [img_samp(self.linear_sampler, self.froxel_raw[0].view)];
        let frox_raw_samp_1 = [img_samp(self.linear_sampler, self.froxel_raw[1].view)];
        let frox_int_store = [img_store(self.froxel_integrated.view)];
        let fog_fluid_samp_0 = [img_samp(self.linear_sampler, self.fog_fluid[0].view)];
        let trans_samp = [img_samp(sky_sampler, transmittance_view)];
        let sky_samp = [img_samp(sky_sampler, sky_view_view)];
        let csm_samp = [img_samp(csm_sampler, csm_view)];
        let hmap_samp = [img_samp(terrain_sampler, heightmap_view)];
        let hist_ssbo = [buf_info(self.histogram_buf.buffer)];
        let exp_ssbo = [buf_info(self.exposure_buf.buffer)];
        let dof_ssbo = [buf_info(self.dof_focus_buf.buffer)];
        let dof_store = [img_store(self.dof_bokeh.view)];

        for i in 0..FRAMES_IN_FLIGHT {
            let f_buf = [buf_info(frame_ubos[i].buffer)];
            let a_buf = [buf_info(atmo_ubos[i].buffer)];
            let t_buf = [buf_info(terrain_ubos[i].buffer)];
            let s_buf = [buf_info(shadow_ubos[i].buffer)];
            let writes = [
                w_ubo(self.gtao_sets[i], 0, &f_buf),
                w_samp(self.gtao_sets[i], 1, &depth_ro),
                w_store(self.gtao_sets[i], 2, &ao_raw_store),
                w_ubo(self.froxel_depth_sets[i], 0, &f_buf),
                w_samp(self.froxel_depth_sets[i], 1, &depth_ro),
                w_store(self.froxel_depth_sets[i], 2, &frox_depth_store),
                w_ubo(self.froxel_inj_sets[i], 0, &f_buf),
                w_ubo(self.froxel_inj_sets[i], 1, &a_buf),
                w_samp(self.froxel_inj_sets[i], 2, &trans_samp),
                w_samp(self.froxel_inj_sets[i], 3, &sky_samp),
                w_samp(self.froxel_inj_sets[i], 4, &csm_samp),
                w_store(self.froxel_inj_sets[i], 5, &frox_curr_store),
                w_store(self.froxel_inj_sets[i], 6, &frox_depth_store),
                w_ubo(self.froxel_inj_sets[i], 7, &s_buf),
                w_ubo(self.froxel_inj_sets[i], 8, &t_buf),
                w_samp(self.froxel_inj_sets[i], 9, &hmap_samp),
                w_samp(self.froxel_inj_sets[i], 10, &fog_fluid_samp_0),
                w_ubo(self.exp_adapt_sets[i], 0, &f_buf),
                w_ssbo(self.exp_adapt_sets[i], 1, &hist_ssbo),
                w_ssbo(self.exp_adapt_sets[i], 2, &exp_ssbo),
                w_ubo(self.dof_af_sets[i], 0, &f_buf),
                w_samp(self.dof_af_sets[i], 1, &depth_ro),
                w_ssbo(self.dof_af_sets[i], 2, &dof_ssbo),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };

            for ping in 0..2 {
                let prev_idx = 1 - ping;
                let prev_samp = [img_samp(self.linear_sampler, self.fog_fluid[prev_idx].view)];
                let dst_store = [img_store(self.fog_fluid[ping].view)];
                let sim_writes = [
                    w_ubo(self.fog_fluid_sets[i][ping], 0, &f_buf),
                    w_ubo(self.fog_fluid_sets[i][ping], 1, &a_buf),
                    w_ubo(self.fog_fluid_sets[i][ping], 2, &t_buf),
                    w_samp(self.fog_fluid_sets[i][ping], 3, &hmap_samp),
                    w_samp(self.fog_fluid_sets[i][ping], 4, &prev_samp),
                    w_store(self.fog_fluid_sets[i][ping], 5, &dst_store),
                ];
                unsafe { device.update_descriptor_sets(&sim_writes, &[]) };
            }

            for (ping, &temp_set) in self.froxel_temp_sets[i].iter().enumerate() {
                let (dst_store, hist_samp) = if ping == 0 {
                    (&frox_raw_store_0, &frox_raw_samp_1)
                } else {
                    (&frox_raw_store_1, &frox_raw_samp_0)
                };
                let fw = [
                    w_ubo(temp_set, 0, &f_buf),
                    w_store(temp_set, 1, &frox_curr_store),
                    w_samp(temp_set, 2, hist_samp),
                    w_store(temp_set, 3, dst_store),
                ];
                unsafe { device.update_descriptor_sets(&fw, &[]) };
            }

            for write_idx in 0..2 {
                let read_idx = 1 - write_idx;
                let prev_samp = [img_samp(
                    self.linear_sampler,
                    self.taa_history[read_idx].view,
                )];
                let taa_curr_samp = [img_samp(
                    self.linear_sampler,
                    self.taa_history[write_idx].view,
                )];
                let curr_store = [img_store(self.taa_history[write_idx].view)];
                let tw = [
                    w_ubo(self.taa_sets[i][write_idx], 0, &f_buf),
                    w_samp(self.taa_sets[i][write_idx], 1, &hdr_ro),
                    w_samp(self.taa_sets[i][write_idx], 2, &prev_samp),
                    w_samp(self.taa_sets[i][write_idx], 3, &depth_ro),
                    w_store(self.taa_sets[i][write_idx], 4, &curr_store),
                    w_ubo(self.dof_bokeh_sets[i][write_idx], 0, &f_buf),
                    w_samp(self.dof_bokeh_sets[i][write_idx], 1, &taa_curr_samp),
                    w_samp(self.dof_bokeh_sets[i][write_idx], 2, &depth_ro),
                    w_ssbo(self.dof_bokeh_sets[i][write_idx], 3, &dof_ssbo),
                    w_store(self.dof_bokeh_sets[i][write_idx], 4, &dof_store),
                ];
                unsafe { device.update_descriptor_sets(&tw, &[]) };
            }
        }

        let blur_writes = [
            w_samp(self.gtao_blur_set, 0, &ao_raw_samp),
            w_samp(self.gtao_blur_set, 1, &depth_ro),
            w_store(self.gtao_blur_set, 2, &ao_blur_store),
            w_store(self.froxel_int_sets[0], 0, &frox_raw_store_0),
            w_store(self.froxel_int_sets[0], 1, &frox_int_store),
            w_store(self.froxel_int_sets[1], 0, &frox_raw_store_1),
            w_store(self.froxel_int_sets[1], 1, &frox_int_store),
        ];
        unsafe { device.update_descriptor_sets(&blur_writes, &[]) };

        for taa_idx in 0..2 {
            let taa_samp = [img_samp(
                self.linear_sampler,
                self.taa_history[taa_idx].view,
            )];
            let hw = [
                w_samp(self.exp_hist_sets[taa_idx], 0, &taa_samp),
                w_ssbo(self.exp_hist_sets[taa_idx], 1, &hist_ssbo),
            ];
            unsafe { device.update_descriptor_sets(&hw, &[]) };

            let mip0_store = [img_store(self.bloom_chain.mip_views[0])];
            let bw0 = [
                w_samp(self.bloom_down_sets[taa_idx][0], 0, &taa_samp),
                w_store(self.bloom_down_sets[taa_idx][0], 1, &mip0_store),
            ];
            unsafe { device.update_descriptor_sets(&bw0, &[]) };

            for mip in 1..(BLOOM_MIPS as usize) {
                let src = [img_samp(
                    self.linear_sampler,
                    self.bloom_chain.mip_views[mip - 1],
                )];
                let dst = [img_store(self.bloom_chain.mip_views[mip])];
                let bw = [
                    w_samp(self.bloom_down_sets[taa_idx][mip], 0, &src),
                    w_store(self.bloom_down_sets[taa_idx][mip], 1, &dst),
                ];
                unsafe { device.update_descriptor_sets(&bw, &[]) };
            }
        }

        for mip in 0..((BLOOM_MIPS - 1) as usize) {
            let low = [img_samp(
                self.linear_sampler,
                self.bloom_chain.mip_views[mip + 1],
            )];
            let dst = [img_store(self.bloom_chain.mip_views[mip])];
            let uw = [
                w_samp(self.bloom_up_sets[mip], 0, &low),
                w_store(self.bloom_up_sets[mip], 1, &dst),
            ];
            unsafe { device.update_descriptor_sets(&uw, &[]) };
        }
    }

    pub fn record_gtao_and_froxels(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        time_sec: f32,
        dt_sec: f32,
        fluid_origin: [f32; 4],
        fluid_size: [f32; 4],
    ) {
        let half = self.ao_raw.extent;
        cmd_image_barrier(
            device,
            cmd,
            self.ao_raw.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gtao_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.gtao_pipe_layout,
                0,
                &[self.gtao_sets[frame_idx]],
                &[],
            );
            device.cmd_dispatch(cmd, half.width.div_ceil(8), half.height.div_ceil(8), 1);
        }
        cmd_image_barrier(
            device,
            cmd,
            self.ao_raw.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        cmd_image_barrier(
            device,
            cmd,
            self.ao_blur.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gtao_blur_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.gtao_blur_pipe_layout,
                0,
                &[self.gtao_blur_set],
                &[],
            );
            device.cmd_dispatch(cmd, half.width.div_ceil(8), half.height.div_ceil(8), 1);
        }
        cmd_image_barrier(
            device,
            cmd,
            self.ao_blur.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        // Fluid fog pass: world-space semi-Lagrangian advection into the ping-pong volume.
        let fluid_write = self.fog_fluid_ping.get();
        let fluid_read = 1 - fluid_write;
        let mut fluid_layouts = self.fog_fluid_layouts.get();
        let domain_changed = self.fog_fluid_domain.get() != [fluid_origin, fluid_size];
        let fluid_first = !self.fog_fluid_initialized.get() || domain_changed;
        if fluid_layouts[fluid_read] != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
            let (src_stage, src_access) = if fluid_layouts[fluid_read] == vk::ImageLayout::UNDEFINED
            {
                (
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                )
            } else {
                (
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                )
            };
            cmd_image_barrier(
                device,
                cmd,
                self.fog_fluid[fluid_read].image,
                vk::ImageAspectFlags::COLOR,
                fluid_layouts[fluid_read],
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                src_stage,
                src_access,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            fluid_layouts[fluid_read] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        }
        let write_old = fluid_layouts[fluid_write];
        let (w_src_stage, w_src_access) = match write_old {
            vk::ImageLayout::UNDEFINED => (
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
            ),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            ),
            _ => (
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            ),
        };
        cmd_image_barrier(
            device,
            cmd,
            self.fog_fluid[fluid_write].image,
            vk::ImageAspectFlags::COLOR,
            write_old,
            vk::ImageLayout::GENERAL,
            w_src_stage,
            w_src_access,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        self.fog_fluid_domain.set([fluid_origin, fluid_size]);
        let fluid_push = FogFluidPush {
            time_sec,
            dt_sec,
            reset: if fluid_first { 1.0 } else { 0.0 },
            _pad: 0.0,
            domain_origin: fluid_origin,
            domain_size: fluid_size,
        };
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.fog_fluid_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.fog_fluid_pipe_layout,
                0,
                &[self.fog_fluid_sets[frame_idx][fluid_write]],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.fog_fluid_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&fluid_push),
            );
            device.cmd_dispatch(cmd, 32, 8, 32);
        }
        cmd_image_barrier(
            device,
            cmd,
            self.fog_fluid[fluid_write].image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        fluid_layouts[fluid_write] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        self.fog_fluid_layouts.set(fluid_layouts);
        self.fog_fluid_ping.set(fluid_read);
        self.fog_fluid_initialized.set(true);
        let fluid_samp = [img_samp(
            self.linear_sampler,
            self.fog_fluid[fluid_write].view,
        )];
        let fluid_desc_write = [w_samp(self.froxel_inj_sets[frame_idx], 10, &fluid_samp)];
        unsafe { device.update_descriptor_sets(&fluid_desc_write, &[]) };

        let ping = self.froxel_ping.get();
        let prev = 1 - ping;
        let history_valid: u32 = u32::from(self.froxel_history_valid.get());
        let mut raw_init = self.froxel_raw_initialized.get();

        // Pass 1: Downsample reversed-Z depth to 160x90 max distance + 3x3 max-depth dilation.
        let (depth_old_layout, depth_src_stage, depth_src_access) =
            if self.froxel_depth_initialized.get() {
                (
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_READ,
                )
            } else {
                (
                    vk::ImageLayout::UNDEFINED,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                )
            };
        cmd_image_barrier(
            device,
            cmd,
            self.froxel_max_depth.image,
            vk::ImageAspectFlags::COLOR,
            depth_old_layout,
            vk::ImageLayout::GENERAL,
            depth_src_stage,
            depth_src_access,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.froxel_depth_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.froxel_depth_pipe_layout,
                0,
                &[self.froxel_depth_sets[frame_idx]],
                &[],
            );
            device.cmd_dispatch(
                cmd,
                FROXEL_EXTENT.width.div_ceil(8),
                FROXEL_EXTENT.height.div_ceil(8),
                1,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.froxel_max_depth.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ,
        );
        self.froxel_depth_initialized.set(true);

        // Pass 2: Inject current-frame scattering & extinction into froxel_curr (depth-culled).
        let (curr_old_layout, curr_src_stage, curr_src_access) =
            if self.froxel_curr_initialized.get() {
                (
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_READ,
                )
            } else {
                (
                    vk::ImageLayout::UNDEFINED,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                )
            };
        cmd_image_barrier(
            device,
            cmd,
            self.froxel_curr.image,
            vk::ImageAspectFlags::COLOR,
            curr_old_layout,
            vk::ImageLayout::GENERAL,
            curr_src_stage,
            curr_src_access,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        let inject_push = FroxelInjectPush {
            domain_origin: fluid_origin,
            domain_size: fluid_size,
        };
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.froxel_inj_pipe);
            device.cmd_push_constants(
                cmd,
                self.froxel_inj_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&inject_push),
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.froxel_inj_pipe_layout,
                0,
                &[self.froxel_inj_sets[frame_idx]],
                &[],
            );
            device.cmd_dispatch(
                cmd,
                FROXEL_EXTENT.width.div_ceil(8),
                FROXEL_EXTENT.height.div_ceil(8),
                FROXEL_EXTENT.depth,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.froxel_curr.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ,
        );
        self.froxel_curr_initialized.set(true);

        // Pass 3: 3x3x3 AABB variance-clamped temporal accumulation into froxel_raw[ping].
        if !raw_init[prev] {
            cmd_image_barrier(
                device,
                cmd,
                self.froxel_raw[prev].image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            raw_init[prev] = true;
        }

        let (raw_old_layout, raw_src_stage, raw_src_access) = if raw_init[ping] {
            (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            )
        } else {
            (
                vk::ImageLayout::UNDEFINED,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
            )
        };
        cmd_image_barrier(
            device,
            cmd,
            self.froxel_raw[ping].image,
            vk::ImageAspectFlags::COLOR,
            raw_old_layout,
            vk::ImageLayout::GENERAL,
            raw_src_stage,
            raw_src_access,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.froxel_temp_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.froxel_temp_pipe_layout,
                0,
                &[self.froxel_temp_sets[frame_idx][ping]],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.froxel_temp_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&history_valid),
            );
            device.cmd_dispatch(
                cmd,
                FROXEL_EXTENT.width.div_ceil(8),
                FROXEL_EXTENT.height.div_ceil(8),
                FROXEL_EXTENT.depth,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.froxel_raw[ping].image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ,
        );

        let (int_old_layout, int_src_stage, int_src_access) = if self.froxel_int_initialized.get() {
            (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            )
        } else {
            (
                vk::ImageLayout::UNDEFINED,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
            )
        };
        cmd_image_barrier(
            device,
            cmd,
            self.froxel_integrated.image,
            vk::ImageAspectFlags::COLOR,
            int_old_layout,
            vk::ImageLayout::GENERAL,
            int_src_stage,
            int_src_access,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.froxel_int_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.froxel_int_pipe_layout,
                0,
                &[self.froxel_int_sets[ping]],
                &[],
            );
            device.cmd_dispatch(
                cmd,
                FROXEL_EXTENT.width.div_ceil(8),
                FROXEL_EXTENT.height.div_ceil(8),
                1,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.froxel_raw[ping].image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        cmd_image_barrier(
            device,
            cmd,
            self.froxel_integrated.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        raw_init[ping] = true;
        self.froxel_raw_initialized.set(raw_init);
        self.froxel_int_initialized.set(true);
        self.froxel_history_valid.set(true);
        self.froxel_ping.set(prev);
    }

    /// Runs TAA -> optional Autofocus DoF -> Auto-Exposure -> 5-mip Bloom and returns the resolved TAA image index.
    pub fn record_taa_exposure_bloom(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        full_extent: vk::Extent2D,
        dof_active: bool,
    ) -> usize {
        let write_idx = self.taa_write_idx;
        let read_idx = 1 - write_idx;

        if !self.taa_history_valid {
            cmd_image_barrier(
                device,
                cmd,
                self.taa_history[read_idx].image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }

        let old_write = if self.taa_history_valid {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };
        cmd_image_barrier(
            device,
            cmd,
            self.taa_history[write_idx].image,
            vk::ImageAspectFlags::COLOR,
            old_write,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );

        let hist_valid_u32: u32 = if self.taa_history_valid { 1 } else { 0 };
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.taa_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.taa_pipe_layout,
                0,
                &[self.taa_sets[frame_idx][write_idx]],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.taa_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&hist_valid_u32),
            );
            device.cmd_dispatch(
                cmd,
                full_extent.width.div_ceil(8),
                full_extent.height.div_ceil(8),
                1,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.taa_history[write_idx].image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        // Optional half-res autofocus DoF (zero dispatch cost when off).
        if dof_active {
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.dof_af_pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.dof_af_pipe_layout,
                    0,
                    &[self.dof_af_sets[frame_idx]],
                    &[],
                );
                device.cmd_dispatch(cmd, 1, 1, 1);
            }
            let dof_barrier = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                )
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .buffer(self.dof_focus_buf.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe {
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&dof_barrier),
                );
            }
            let old_dof = if self.dof_bokeh_initialized {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::UNDEFINED
            };
            cmd_image_barrier(
                device,
                cmd,
                self.dof_bokeh.image,
                vk::ImageAspectFlags::COLOR,
                old_dof,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            let half = self.dof_bokeh.extent;
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.dof_bokeh_pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.dof_bokeh_pipe_layout,
                    0,
                    &[self.dof_bokeh_sets[frame_idx][write_idx]],
                    &[],
                );
                device.cmd_dispatch(cmd, half.width.div_ceil(8), half.height.div_ceil(8), 1);
            }
            cmd_image_barrier(
                device,
                cmd,
                self.dof_bokeh.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            self.dof_bokeh_initialized = true;
        } else if !self.dof_bokeh_initialized {
            cmd_image_barrier(
                device,
                cmd,
                self.dof_bokeh.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            self.dof_bokeh_initialized = true;
        }

        // Auto-exposure histogram + adaptation.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.exp_hist_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.exp_hist_pipe_layout,
                0,
                &[self.exp_hist_sets[write_idx]],
                &[],
            );
            device.cmd_dispatch(
                cmd,
                full_extent.width.div_ceil(32),
                full_extent.height.div_ceil(32),
                1,
            );
        }
        let hist_barrier = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
            .buffer(self.histogram_buf.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&hist_barrier),
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.exp_adapt_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.exp_adapt_pipe_layout,
                0,
                &[self.exp_adapt_sets[frame_idx]],
                &[],
            );
            device.cmd_dispatch(cmd, 1, 1, 1);
        }
        let exp_barrier = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)
            .buffer(self.exposure_buf.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&exp_barrier),
            );
        }

        // Bloom downsample chain.
        cmd_image_barrier_range(
            device,
            cmd,
            self.bloom_chain.image,
            vk::ImageAspectFlags::COLOR,
            0,
            BLOOM_MIPS,
            0,
            1,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );

        let mut mw = self.bloom_chain.extent.width;
        let mut mh = self.bloom_chain.extent.height;
        for mip in 0..BLOOM_MIPS {
            let is_first: u32 = if mip == 0 { 1 } else { 0 };
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.bloom_down_pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.bloom_down_pipe_layout,
                    0,
                    &[self.bloom_down_sets[write_idx][mip as usize]],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.bloom_down_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&is_first),
                );
                device.cmd_dispatch(cmd, mw.div_ceil(8), mh.div_ceil(8), 1);
            }
            cmd_image_barrier_range(
                device,
                cmd,
                self.bloom_chain.image,
                vk::ImageAspectFlags::COLOR,
                mip,
                1,
                0,
                1,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }

        // Bloom upsample chain.
        for mip in (0..(BLOOM_MIPS - 1)).rev() {
            let dst_w = (self.bloom_chain.extent.width >> mip).max(1);
            let dst_h = (self.bloom_chain.extent.height >> mip).max(1);
            cmd_image_barrier_range(
                device,
                cmd,
                self.bloom_chain.image,
                vk::ImageAspectFlags::COLOR,
                mip,
                1,
                0,
                1,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.bloom_up_pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.bloom_up_pipe_layout,
                    0,
                    &[self.bloom_up_sets[mip as usize]],
                    &[],
                );
                device.cmd_dispatch(cmd, dst_w.div_ceil(8), dst_h.div_ceil(8), 1);
            }
            cmd_image_barrier_range(
                device,
                cmd,
                self.bloom_chain.image,
                vk::ImageAspectFlags::COLOR,
                mip,
                1,
                0,
                1,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }

        self.taa_history_valid = true;
        self.taa_write_idx = read_idx;
        write_idx
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        unsafe {
            device.destroy_pipeline(self.dof_bokeh_pipe, None);
            device.destroy_pipeline_layout(self.dof_bokeh_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.dof_bokeh_layout, None);

            device.destroy_pipeline(self.dof_af_pipe, None);
            device.destroy_pipeline_layout(self.dof_af_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.dof_af_layout, None);

            device.destroy_pipeline(self.bloom_up_pipe, None);
            device.destroy_pipeline_layout(self.bloom_up_pipe_layout, None);
            device.destroy_pipeline(self.bloom_down_pipe, None);
            device.destroy_pipeline_layout(self.bloom_down_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.bloom_layout, None);

            device.destroy_pipeline(self.exp_adapt_pipe, None);
            device.destroy_pipeline_layout(self.exp_adapt_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.exp_adapt_layout, None);

            device.destroy_pipeline(self.exp_hist_pipe, None);
            device.destroy_pipeline_layout(self.exp_hist_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.exp_hist_layout, None);

            device.destroy_pipeline(self.taa_pipe, None);
            device.destroy_pipeline_layout(self.taa_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.taa_layout, None);

            device.destroy_pipeline(self.froxel_int_pipe, None);
            device.destroy_pipeline_layout(self.froxel_int_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.froxel_int_layout, None);

            device.destroy_pipeline(self.froxel_temp_pipe, None);
            device.destroy_pipeline_layout(self.froxel_temp_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.froxel_temp_layout, None);

            device.destroy_pipeline(self.fog_fluid_pipe, None);
            device.destroy_pipeline_layout(self.fog_fluid_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.fog_fluid_layout, None);

            device.destroy_pipeline(self.froxel_inj_pipe, None);
            device.destroy_pipeline_layout(self.froxel_inj_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.froxel_inj_layout, None);

            device.destroy_pipeline(self.froxel_depth_pipe, None);
            device.destroy_pipeline_layout(self.froxel_depth_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.froxel_depth_layout, None);

            device.destroy_pipeline(self.gtao_blur_pipe, None);
            device.destroy_pipeline_layout(self.gtao_blur_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.gtao_blur_layout, None);

            device.destroy_pipeline(self.gtao_pipe, None);
            device.destroy_pipeline_layout(self.gtao_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.gtao_layout, None);

            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.linear_sampler, None);
        }
        self.dof_focus_buf.destroy(device, allocator, budget);
        self.exposure_buf.destroy(device, allocator, budget);
        self.histogram_buf.destroy(device, allocator, budget);
        self.dof_bokeh.destroy(device, allocator, budget);
        self.bloom_chain.destroy(device, allocator, budget);
        for img in &mut self.taa_history {
            img.destroy(device, allocator, budget);
        }
        self.froxel_integrated.destroy(device, allocator, budget);
        for img in &mut self.fog_fluid {
            img.destroy(device, allocator, budget);
        }
        for img in &mut self.froxel_raw {
            img.destroy(device, allocator, budget);
        }
        self.froxel_curr.destroy(device, allocator, budget);
        self.froxel_max_depth.destroy(device, allocator, budget);
        self.ao_blur.destroy(device, allocator, budget);
        self.ao_raw.destroy(device, allocator, budget);
    }
}

fn half_extent(e: vk::Extent2D) -> vk::Extent2D {
    vk::Extent2D {
        width: (e.width / 2).max(1),
        height: (e.height / 2).max(1),
    }
}

fn create_ao_images(
    device: &ash::Device,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    half: vk::Extent2D,
) -> Result<(GpuImage, GpuImage), EngineError> {
    let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
    let raw = GpuImage::new(
        device,
        allocator,
        budget,
        "gtao_raw",
        half,
        vk::Format::R8G8B8A8_UNORM,
        usage,
        vk::ImageAspectFlags::COLOR,
        VramCategory::HdrTargets,
    )?;
    let blur = GpuImage::new(
        device,
        allocator,
        budget,
        "gtao_blur",
        half,
        vk::Format::R8G8B8A8_UNORM,
        usage,
        vk::ImageAspectFlags::COLOR,
        VramCategory::HdrTargets,
    )?;
    Ok((raw, blur))
}

fn create_froxel_images(
    device: &ash::Device,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
) -> Result<(GpuImage, GpuImage, [GpuImage; 2], GpuImage), EngineError> {
    let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
    let max_depth = GpuImage::new(
        device,
        allocator,
        budget,
        "froxel_max_depth",
        vk::Extent2D {
            width: FROXEL_EXTENT.width,
            height: FROXEL_EXTENT.height,
        },
        vk::Format::R32_SFLOAT,
        vk::ImageUsageFlags::STORAGE,
        vk::ImageAspectFlags::COLOR,
        VramCategory::AtmosphereAndClouds,
    )?;
    let curr = GpuImage::new_3d(
        device,
        allocator,
        budget,
        "froxel_curr",
        FROXEL_EXTENT,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::STORAGE,
        vk::ImageAspectFlags::COLOR,
        VramCategory::AtmosphereAndClouds,
    )?;
    let raw = [
        GpuImage::new_3d(
            device,
            allocator,
            budget,
            "froxel_raw_0",
            FROXEL_EXTENT,
            vk::Format::R16G16B16A16_SFLOAT,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?,
        GpuImage::new_3d(
            device,
            allocator,
            budget,
            "froxel_raw_1",
            FROXEL_EXTENT,
            vk::Format::R16G16B16A16_SFLOAT,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?,
    ];
    let integrated = GpuImage::new_3d(
        device,
        allocator,
        budget,
        "froxel_integrated",
        FROXEL_EXTENT,
        vk::Format::R16G16B16A16_SFLOAT,
        usage,
        vk::ImageAspectFlags::COLOR,
        VramCategory::AtmosphereAndClouds,
    )?;
    Ok((max_depth, curr, raw, integrated))
}

fn create_fog_fluid_images(
    device: &ash::Device,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
) -> Result<[GpuImage; 2], EngineError> {
    let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
    let extent = vk::Extent3D {
        width: 128,
        height: 32,
        depth: 128,
    };
    Ok([
        GpuImage::new_3d(
            device,
            allocator,
            budget,
            "fog_fluid_0",
            extent,
            vk::Format::R16G16B16A16_SFLOAT,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?,
        GpuImage::new_3d(
            device,
            allocator,
            budget,
            "fog_fluid_1",
            extent,
            vk::Format::R16G16B16A16_SFLOAT,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?,
    ])
}

fn create_taa_images(
    device: &ash::Device,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    extent: vk::Extent2D,
    hdr_format: vk::Format,
) -> Result<[GpuImage; 2], EngineError> {
    let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
    Ok([
        GpuImage::new(
            device,
            allocator,
            budget,
            "taa_history_0",
            extent,
            hdr_format,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::HdrTargets,
        )?,
        GpuImage::new(
            device,
            allocator,
            budget,
            "taa_history_1",
            extent,
            hdr_format,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::HdrTargets,
        )?,
    ])
}

fn create_bloom_image(
    device: &ash::Device,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    half: vk::Extent2D,
    hdr_format: vk::Format,
) -> Result<GpuImage, EngineError> {
    GpuImage::new_mip_chain(
        device,
        allocator,
        budget,
        "bloom_chain",
        half,
        BLOOM_MIPS,
        hdr_format,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
        VramCategory::HdrTargets,
    )
}

fn create_dof_bokeh_image(
    device: &ash::Device,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    half: vk::Extent2D,
) -> Result<GpuImage, EngineError> {
    GpuImage::new(
        device,
        allocator,
        budget,
        "dof_bokeh",
        half,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
        VramCategory::HdrTargets,
    )
}

fn b_ubo(idx: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(idx)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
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
fn b_store(idx: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(idx)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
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
    .map_err(|e| EngineError::Vulkan(format!("create post set layout failed: {e}")))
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
    .map_err(|e| EngineError::Vulkan(format!("create post pipe layout failed: {e}")))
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
    .map_err(|e| EngineError::Vulkan(format!("alloc post desc set failed: {e}")))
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
