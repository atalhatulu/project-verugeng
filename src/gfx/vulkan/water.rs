//! Visual alpine lake water system: Gerstner waves, Beer-Lambert absorption, SSR, and foam.

use std::cell::Cell;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::{create_compute_pipeline, create_shader_module};
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier};

const WATER_VERT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/water/water.vert.spv"));
const WATER_FRAG_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/water/water.frag.spv"));
const FFT_INIT_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/water/fft_init_spectrum.comp.spv"
));
const FFT_STEP_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/water/fft_time_step.comp.spv"
));
const FFT_PASS_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/water/fft_pass.comp.spv"));

const WATER_GRID_CELLS: i32 = 256;
const FFT_SIZE: u32 = 128;
const FFT_CASCADES: u32 = 3;
const FFT_LAYER_BYTES: u64 = (FFT_SIZE as u64) * (FFT_SIZE as u64) * 8;
const FFT_READBACK_BYTES: u64 = FFT_LAYER_BYTES * (FFT_CASCADES as u64);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WaterPush {
    water_origin_xz: [f32; 2],
    cell_size: f32,
    water_level_m: f32,
    swe_origin_xz: [f32; 2],
    swe_world_size_m: f32,
    swe_strength: f32,
    debug_mode: u32,
    wave_amplitude: f32,
    clarity: f32,
    foam_intensity: f32,
    deep_color_refl: [f32; 4],
    shallow_color_ext: [f32; 4],
}

/// Replacement scene-colour copy built by [`WaterSystem::prepare_resize`]; the live image stays
/// untouched until [`WaterSystem::commit_resize`] swaps it in.
pub struct PreparedWaterResize(GpuImage);

impl PreparedWaterResize {
    /// Releases a prepared image that will not be installed (a later pass failed to prepare).
    pub fn discard(
        mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        self.0.destroy(device, allocator, budget);
    }
}

pub struct WaterSystem {
    pub scene_color_copy: GpuImage,
    sampler: vk::Sampler,
    fft_sampler: vk::Sampler,
    fft_h0: GpuImage,
    fft_spec: [GpuImage; 4],
    fft_temp: [GpuImage; 4],
    fft_disp: GpuImage,
    fft_grad_foam: GpuImage,
    fft_readback_bufs: [GpuBuffer; FRAMES_IN_FLIGHT],
    fft_readback_ready: [Cell<bool>; FRAMES_IN_FLIGHT],
    fft_initialized: Cell<bool>,
    fft_init_layout: vk::DescriptorSetLayout,
    fft_init_pipe_layout: vk::PipelineLayout,
    fft_init_pipe: vk::Pipeline,
    fft_init_set: vk::DescriptorSet,
    fft_step_layout: vk::DescriptorSetLayout,
    fft_step_pipe_layout: vk::PipelineLayout,
    fft_step_pipe: vk::Pipeline,
    fft_step_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    fft_pass_layout: vk::DescriptorSetLayout,
    fft_pass_pipe_layout: vk::PipelineLayout,
    fft_pass_pipe: vk::Pipeline,
    fft_pass_h_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    fft_pass_v_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    vertex_buffer: GpuBuffer,
    index_buffer: GpuBuffer,
    index_count: u32,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    wireframe_pipeline: Option<vk::Pipeline>,
    sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    hdr_format: vk::Format,
    depth_format: vk::Format,
    world_size_m: f32,
}

impl WaterSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        extent: vk::Extent2D,
        hdr_format: vk::Format,
        depth_format: vk::Format,
        world_size_m: f32,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        terrain_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        shadow_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        depth_view: vk::ImageView,
        heightmap_view: vk::ImageView,
        heightmap_sampler: vk::Sampler,
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
        csm_view: vk::ImageView,
        csm_sampler: vk::Sampler,
        froxel_view: vk::ImageView,
        post_sampler: vk::Sampler,
        weather_view: vk::ImageView,
        weather_sampler: vk::Sampler,
        wireframe_supported: bool,
    ) -> Result<Self, EngineError> {
        let scene_color_copy = create_scene_copy(device, allocator, budget, extent, hdr_format)?;

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create water sampler failed: {e}")))?;

        let fft_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create fft sampler failed: {e}")))?;

        let fft_h0 = create_fft_image(device, allocator, budget, "water_fft_h0", false)?;
        let fft_spec = [
            create_fft_image(device, allocator, budget, "water_fft_spec0", false)?,
            create_fft_image(device, allocator, budget, "water_fft_spec1", false)?,
            create_fft_image(device, allocator, budget, "water_fft_spec2", false)?,
            create_fft_image(device, allocator, budget, "water_fft_spec3", false)?,
        ];
        let fft_temp = [
            create_fft_image(device, allocator, budget, "water_fft_temp0", false)?,
            create_fft_image(device, allocator, budget, "water_fft_temp1", false)?,
            create_fft_image(device, allocator, budget, "water_fft_temp2", false)?,
            create_fft_image(device, allocator, budget, "water_fft_temp3", false)?,
        ];
        let fft_disp = create_fft_image(device, allocator, budget, "water_fft_disp", true)?;
        let fft_grad_foam =
            create_fft_image(device, allocator, budget, "water_fft_grad_foam", true)?;
        let fft_readback_bufs = [
            GpuBuffer::new_readback(
                device,
                allocator,
                budget,
                "water_fft_readback_0",
                FFT_READBACK_BYTES,
                vk::BufferUsageFlags::TRANSFER_DST,
                VramCategory::Misc,
            )?,
            GpuBuffer::new_readback(
                device,
                allocator,
                budget,
                "water_fft_readback_1",
                FFT_READBACK_BYTES,
                vk::BufferUsageFlags::TRANSFER_DST,
                VramCategory::Misc,
            )?,
        ];

        let (verts, indices) = build_water_grid(WATER_GRID_CELLS);
        let mut vertex_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "water_vertices",
            std::mem::size_of_val(verts.as_slice()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            VramCategory::Geometry,
        )?;
        let mut index_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "water_indices",
            std::mem::size_of_val(indices.as_slice()) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            VramCategory::Geometry,
        )?;
        vertex_buffer.write_slice(&verts)?;
        index_buffer.write_slice(&indices)?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 64,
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
        .map_err(|e| EngineError::Vulkan(format!("create water desc pool failed: {e}")))?;

        let vf = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let f = vk::ShaderStageFlags::FRAGMENT;
        let cs = vk::ShaderStageFlags::COMPUTE;
        let bindings = [
            b_desc(0, vk::DescriptorType::UNIFORM_BUFFER, vf),
            b_desc(1, vk::DescriptorType::UNIFORM_BUFFER, vf),
            b_desc(2, vk::DescriptorType::UNIFORM_BUFFER, vf),
            b_desc(3, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
            b_desc(4, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
            b_desc(5, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
            b_desc(6, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
            b_desc(7, vk::DescriptorType::UNIFORM_BUFFER, f),
            b_desc(8, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
            b_desc(9, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
            b_desc(10, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
            b_desc(11, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vf),
            b_desc(12, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vf),
            b_desc(13, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, f),
            b_desc(14, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vf),
        ];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create water set layout failed: {e}")))?;

        let fft_init_bindings = [b_desc(0, vk::DescriptorType::STORAGE_IMAGE, cs)];
        let fft_init_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&fft_init_bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create fft init layout failed: {e}")))?;
        let fft_init_pipe_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[fft_init_layout]),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create fft init pipe layout failed: {e}")))?;
        let fft_init_pipe = create_compute_pipeline(device, fft_init_pipe_layout, FFT_INIT_SPV)?;

        let fft_step_bindings = [
            b_desc(0, vk::DescriptorType::UNIFORM_BUFFER, cs),
            b_desc(1, vk::DescriptorType::UNIFORM_BUFFER, cs),
            b_desc(2, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(3, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(4, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(5, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(6, vk::DescriptorType::STORAGE_IMAGE, cs),
        ];
        let fft_step_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&fft_step_bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create fft step layout failed: {e}")))?;
        let fft_step_pipe_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[fft_step_layout]),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create fft step pipe layout failed: {e}")))?;
        let fft_step_pipe = create_compute_pipeline(device, fft_step_pipe_layout, FFT_STEP_SPV)?;

        let fft_pass_bindings = [
            b_desc(0, vk::DescriptorType::UNIFORM_BUFFER, cs),
            b_desc(1, vk::DescriptorType::UNIFORM_BUFFER, cs),
            b_desc(2, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(3, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(4, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(5, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(6, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(7, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(8, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(9, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(10, vk::DescriptorType::STORAGE_IMAGE, cs),
            b_desc(11, vk::DescriptorType::STORAGE_IMAGE, cs),
        ];
        let fft_pass_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&fft_pass_bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create fft pass layout failed: {e}")))?;
        let fft_pass_push = [vk::PushConstantRange {
            stage_flags: cs,
            offset: 0,
            size: 4,
        }];
        let fft_pass_pipe_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[fft_pass_layout])
                    .push_constant_ranges(&fft_pass_push),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create fft pass pipe layout failed: {e}")))?;
        let fft_pass_pipe = create_compute_pipeline(device, fft_pass_pipe_layout, FFT_PASS_SPV)?;

        let layouts = [set_layout];
        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<WaterPush>() as u32,
        }];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create water pipe layout failed: {e}")))?;

        let pipeline = create_water_pipeline(
            device,
            pipeline_layout,
            WATER_VERT_SPV,
            WATER_FRAG_SPV,
            hdr_format,
            depth_format,
            vk::PolygonMode::FILL,
        )?;
        let wireframe_pipeline = if wireframe_supported {
            Some(create_water_pipeline(
                device,
                pipeline_layout,
                WATER_VERT_SPV,
                WATER_FRAG_SPV,
                hdr_format,
                depth_format,
                vk::PolygonMode::LINE,
            )?)
        } else {
            None
        };

        let alloc_layouts = [set_layout; FRAMES_IN_FLIGHT];
        let sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT] = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&alloc_layouts),
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("alloc water desc sets failed: {e}")))?
        .try_into()
        .map_err(|_| EngineError::Vulkan("water set count mismatch".into()))?;

        let fft_init_set = alloc_single_set(device, pool, fft_init_layout)?;
        let fft_step_sets = [
            alloc_single_set(device, pool, fft_step_layout)?,
            alloc_single_set(device, pool, fft_step_layout)?,
        ];
        let fft_pass_h_sets = [
            alloc_single_set(device, pool, fft_pass_layout)?,
            alloc_single_set(device, pool, fft_pass_layout)?,
        ];
        let fft_pass_v_sets = [
            alloc_single_set(device, pool, fft_pass_layout)?,
            alloc_single_set(device, pool, fft_pass_layout)?,
        ];

        let sys = Self {
            scene_color_copy,
            sampler,
            fft_sampler,
            fft_h0,
            fft_spec,
            fft_temp,
            fft_disp,
            fft_grad_foam,
            fft_readback_bufs,
            fft_readback_ready: [Cell::new(false), Cell::new(false)],
            fft_initialized: Cell::new(false),
            fft_init_layout,
            fft_init_pipe_layout,
            fft_init_pipe,
            fft_init_set,
            fft_step_layout,
            fft_step_pipe_layout,
            fft_step_pipe,
            fft_step_sets,
            fft_pass_layout,
            fft_pass_pipe_layout,
            fft_pass_pipe,
            fft_pass_h_sets,
            fft_pass_v_sets,
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            pool,
            set_layout,
            pipeline_layout,
            pipeline,
            wireframe_pipeline,
            sets,
            hdr_format,
            depth_format,
            world_size_m,
        };

        sys.write_descriptors(
            device,
            frame_ubos,
            atmo_ubos,
            terrain_ubos,
            shadow_ubos,
            depth_view,
            heightmap_view,
            heightmap_sampler,
            transmittance_view,
            sky_view_view,
            sky_sampler,
            csm_view,
            csm_sampler,
            froxel_view,
            post_sampler,
            weather_view,
            weather_sampler,
        );
        Ok(sys)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_descriptors(
        &self,
        device: &ash::Device,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        terrain_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        shadow_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        depth_view: vk::ImageView,
        heightmap_view: vk::ImageView,
        heightmap_sampler: vk::Sampler,
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
        csm_view: vk::ImageView,
        csm_sampler: vk::Sampler,
        froxel_view: vk::ImageView,
        post_sampler: vk::Sampler,
        weather_view: vk::ImageView,
        weather_sampler: vk::Sampler,
    ) {
        let scene_info = [img_info(self.sampler, self.scene_color_copy.view)];
        let depth_info = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
        let trans_info = [img_info(sky_sampler, transmittance_view)];
        let sky_info = [img_info(sky_sampler, sky_view_view)];
        let csm_info = [img_info(csm_sampler, csm_view)];
        let frox_info = [img_info(post_sampler, froxel_view)];
        let weather_info = [img_info(weather_sampler, weather_view)];
        let hm_info = [img_info(heightmap_sampler, heightmap_view)];
        let fft_disp_info = [img_info(self.fft_sampler, self.fft_disp.view)];
        let fft_gf_info = [img_info(self.fft_sampler, self.fft_grad_foam.view)];

        let h0_store = [img_store(self.fft_h0.view)];
        let spec0_store = [img_store(self.fft_spec[0].view)];
        let spec1_store = [img_store(self.fft_spec[1].view)];
        let spec2_store = [img_store(self.fft_spec[2].view)];
        let spec3_store = [img_store(self.fft_spec[3].view)];
        let temp0_store = [img_store(self.fft_temp[0].view)];
        let temp1_store = [img_store(self.fft_temp[1].view)];
        let temp2_store = [img_store(self.fft_temp[2].view)];
        let temp3_store = [img_store(self.fft_temp[3].view)];
        let disp_store = [img_store(self.fft_disp.view)];
        let gf_store = [img_store(self.fft_grad_foam.view)];

        let init_writes = [w_store(self.fft_init_set, 0, &h0_store)];
        unsafe { device.update_descriptor_sets(&init_writes, &[]) };

        for i in 0..FRAMES_IN_FLIGHT {
            let f_buf = [buf_info(frame_ubos[i].buffer)];
            let a_buf = [buf_info(atmo_ubos[i].buffer)];
            let t_buf = [buf_info(terrain_ubos[i].buffer)];
            let s_buf = [buf_info(shadow_ubos[i].buffer)];
            let writes = [
                w_ubo(self.sets[i], 0, &f_buf),
                w_ubo(self.sets[i], 1, &a_buf),
                w_ubo(self.sets[i], 2, &t_buf),
                w_samp(self.sets[i], 3, &scene_info),
                w_samp(self.sets[i], 4, &depth_info),
                w_samp(self.sets[i], 5, &trans_info),
                w_samp(self.sets[i], 6, &sky_info),
                w_ubo(self.sets[i], 7, &s_buf),
                w_samp(self.sets[i], 8, &csm_info),
                w_samp(self.sets[i], 9, &frox_info),
                w_samp(self.sets[i], 10, &weather_info),
                w_samp(self.sets[i], 11, &hm_info),
                w_samp(self.sets[i], 12, &fft_disp_info),
                w_samp(self.sets[i], 13, &fft_gf_info),
                w_ubo(self.fft_step_sets[i], 0, &f_buf),
                w_ubo(self.fft_step_sets[i], 1, &a_buf),
                w_store(self.fft_step_sets[i], 2, &h0_store),
                w_store(self.fft_step_sets[i], 3, &spec0_store),
                w_store(self.fft_step_sets[i], 4, &spec1_store),
                w_store(self.fft_step_sets[i], 5, &spec2_store),
                w_store(self.fft_step_sets[i], 6, &spec3_store),
                w_ubo(self.fft_pass_h_sets[i], 0, &f_buf),
                w_ubo(self.fft_pass_h_sets[i], 1, &a_buf),
                w_store(self.fft_pass_h_sets[i], 2, &spec0_store),
                w_store(self.fft_pass_h_sets[i], 3, &spec1_store),
                w_store(self.fft_pass_h_sets[i], 4, &spec2_store),
                w_store(self.fft_pass_h_sets[i], 5, &spec3_store),
                w_store(self.fft_pass_h_sets[i], 6, &temp0_store),
                w_store(self.fft_pass_h_sets[i], 7, &temp1_store),
                w_store(self.fft_pass_h_sets[i], 8, &temp2_store),
                w_store(self.fft_pass_h_sets[i], 9, &temp3_store),
                w_store(self.fft_pass_h_sets[i], 10, &disp_store),
                w_store(self.fft_pass_h_sets[i], 11, &gf_store),
                w_ubo(self.fft_pass_v_sets[i], 0, &f_buf),
                w_ubo(self.fft_pass_v_sets[i], 1, &a_buf),
                w_store(self.fft_pass_v_sets[i], 2, &temp0_store),
                w_store(self.fft_pass_v_sets[i], 3, &temp1_store),
                w_store(self.fft_pass_v_sets[i], 4, &temp2_store),
                w_store(self.fft_pass_v_sets[i], 5, &temp3_store),
                w_store(self.fft_pass_v_sets[i], 6, &spec0_store),
                w_store(self.fft_pass_v_sets[i], 7, &spec1_store),
                w_store(self.fft_pass_v_sets[i], 8, &spec2_store),
                w_store(self.fft_pass_v_sets[i], 9, &spec3_store),
                w_store(self.fft_pass_v_sets[i], 10, &disp_store),
                w_store(self.fft_pass_v_sets[i], 11, &gf_store),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
    }

    /// Builds the replacement scene-colour copy for `extent` without touching the live image.
    pub fn prepare_resize(
        &self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        extent: vk::Extent2D,
    ) -> Result<PreparedWaterResize, EngineError> {
        Ok(PreparedWaterResize(create_scene_copy(
            device,
            allocator,
            budget,
            extent,
            self.hdr_format,
        )?))
    }

    /// Installs a prepared scene-colour copy and releases the image it replaces.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_resize(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        prepared: PreparedWaterResize,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        terrain_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        shadow_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        depth_view: vk::ImageView,
        heightmap_view: vk::ImageView,
        heightmap_sampler: vk::Sampler,
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
        csm_view: vk::ImageView,
        csm_sampler: vk::Sampler,
        froxel_view: vk::ImageView,
        post_sampler: vk::Sampler,
        weather_view: vk::ImageView,
        weather_sampler: vk::Sampler,
    ) {
        let mut old_copy = prepared.0;
        std::mem::swap(&mut self.scene_color_copy, &mut old_copy);
        old_copy.destroy(device, allocator, budget);
        self.write_descriptors(
            device,
            frame_ubos,
            atmo_ubos,
            terrain_ubos,
            shadow_ubos,
            depth_view,
            heightmap_view,
            heightmap_sampler,
            transmittance_view,
            sky_view_view,
            sky_sampler,
            csm_view,
            csm_sampler,
            froxel_view,
            post_sampler,
            weather_view,
            weather_sampler,
        );
    }

    pub fn attach_swe_state(
        &self,
        device: &ash::Device,
        swe_view: vk::ImageView,
        swe_sampler: vk::Sampler,
    ) {
        let info = [vk::DescriptorImageInfo::default()
            .sampler(swe_sampler)
            .image_view(swe_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        unsafe {
            device.update_descriptor_sets(
                &[
                    w_samp(self.sets[0], 14, &info),
                    w_samp(self.sets[1], 14, &info),
                ],
                &[],
            );
        }
    }

    pub fn try_read_cascade_bytes(&self, frame_idx: usize) -> Option<&[u8]> {
        if !self.fft_readback_ready[frame_idx].get() {
            return None;
        }
        let n = FFT_READBACK_BYTES as usize;
        self.fft_readback_bufs[frame_idx]
            .mapped_bytes()
            .filter(|m| m.len() >= n)
            .map(|m| &m[..n])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_water(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        hdr_image: &GpuImage,
        depth_image: &GpuImage,
        water_level_m: f32,
        wireframe: bool,
        readback_enabled: bool,
        swe_origin_xz: [f32; 2],
        swe_world_size_m: f32,
        swe_strength: f32,
        debug_mode: u32,
        water_origin_xz: [f32; 2],
        settings: crate::scene::world::WaterSettings,
    ) {
        // 3-cascade 128x128 GPU FFT spectrum init (first frame) + time step + 2D IFFT.
        let first_frame = !self.fft_initialized.get();
        if first_frame {
            cmd_fft_barrier(
                device,
                cmd,
                self.fft_h0.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.fft_init_pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.fft_init_pipe_layout,
                    0,
                    &[self.fft_init_set],
                    &[],
                );
                device.cmd_dispatch(cmd, FFT_SIZE / 8, FFT_SIZE / 8, FFT_CASCADES);
            }
            cmd_fft_barrier(
                device,
                cmd,
                self.fft_h0.image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            );
            self.fft_initialized.set(true);
        }

        for img in &self.fft_spec {
            cmd_fft_barrier(
                device,
                cmd,
                img.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
        }
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.fft_step_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.fft_step_pipe_layout,
                0,
                &[self.fft_step_sets[frame_idx]],
                &[],
            );
            device.cmd_dispatch(cmd, FFT_SIZE / 8, FFT_SIZE / 8, FFT_CASCADES);
        }
        for img in &self.fft_spec {
            cmd_fft_barrier(
                device,
                cmd,
                img.image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            );
        }
        for img in &self.fft_temp {
            cmd_fft_barrier(
                device,
                cmd,
                img.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
        }
        // FFT outputs are written by BOTH FFT passes (register 0 of the pass shader), so their
        // GENERAL transition must precede the horizontal pass, not sit between the two passes.
        cmd_fft_barrier(
            device,
            cmd,
            self.fft_disp.image,
            if first_frame {
                vk::ImageLayout::UNDEFINED
            } else {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            },
            vk::ImageLayout::GENERAL,
            if first_frame {
                vk::PipelineStageFlags2::TOP_OF_PIPE
            } else {
                vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER
            },
            if first_frame {
                vk::AccessFlags2::NONE
            } else {
                vk::AccessFlags2::SHADER_SAMPLED_READ
            },
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        cmd_fft_barrier(
            device,
            cmd,
            self.fft_grad_foam.image,
            if first_frame {
                vk::ImageLayout::UNDEFINED
            } else {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            },
            vk::ImageLayout::GENERAL,
            if first_frame {
                vk::PipelineStageFlags2::TOP_OF_PIPE
            } else {
                vk::PipelineStageFlags2::FRAGMENT_SHADER
            },
            if first_frame {
                vk::AccessFlags2::NONE
            } else {
                vk::AccessFlags2::SHADER_SAMPLED_READ
            },
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        let axis_h: u32 = 0;
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.fft_pass_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.fft_pass_pipe_layout,
                0,
                &[self.fft_pass_h_sets[frame_idx]],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.fft_pass_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&axis_h),
            );
            device.cmd_dispatch(cmd, FFT_SIZE, FFT_CASCADES, 1);
        }
        for img in &self.fft_temp {
            cmd_fft_barrier(
                device,
                cmd,
                img.image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            );
        }
        let axis_v: u32 = 1;
        unsafe {
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.fft_pass_pipe_layout,
                0,
                &[self.fft_pass_v_sets[frame_idx]],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.fft_pass_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&axis_v),
            );
            device.cmd_dispatch(cmd, FFT_SIZE, FFT_CASCADES, 1);
        }
        cmd_fft_barrier(
            device,
            cmd,
            self.fft_disp.image,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        // Zero-stall async GPU->CPU copy of cascade 0 (128x128 RGBA16F) into per-frame staging buffer.
        if readback_enabled {
            cmd_fft_barrier(
                device,
                cmd,
                self.fft_disp.image,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: FFT_CASCADES,
                })
                .image_extent(vk::Extent3D {
                    width: FFT_SIZE,
                    height: FFT_SIZE,
                    depth: 1,
                })];
            unsafe {
                device.cmd_copy_image_to_buffer(
                    cmd,
                    self.fft_disp.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.fft_readback_bufs[frame_idx].buffer,
                    &region,
                );
            }
            cmd_fft_barrier(
                device,
                cmd,
                self.fft_disp.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            self.fft_readback_ready[frame_idx].set(true);
        }
        cmd_fft_barrier(
            device,
            cmd,
            self.fft_grad_foam.image,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        // Copy pre-water HDR scene color for refraction & SSR.
        cmd_image_barrier(
            device,
            cmd,
            hdr_image.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        cmd_image_barrier(
            device,
            cmd,
            self.scene_color_copy.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let region = [vk::ImageCopy::default()
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .extent(vk::Extent3D {
                width: hdr_image.extent.width,
                height: hdr_image.extent.height,
                depth: 1,
            })];
        unsafe {
            device.cmd_copy_image(
                cmd,
                hdr_image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.scene_color_copy.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.scene_color_copy.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        cmd_image_barrier(
            device,
            cmd,
            hdr_image.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );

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
        let cell_size = (self.world_size_m * 4.5) / WATER_GRID_CELLS as f32;
        let push = WaterPush {
            water_origin_xz,
            cell_size,
            water_level_m,
            swe_origin_xz,
            swe_world_size_m,
            swe_strength,
            debug_mode,
            wave_amplitude: settings.wave_amplitude.clamp(0.0, 3.0),
            clarity: settings.clarity.clamp(0.1, 5.0),
            foam_intensity: settings.foam_intensity.clamp(0.0, 3.5),
            deep_color_refl: [
                settings.deep_color[0].clamp(0.0, 1.0),
                settings.deep_color[1].clamp(0.0, 1.0),
                settings.deep_color[2].clamp(0.0, 1.0),
                settings.reflection_strength.clamp(0.0, 2.5),
            ],
            shallow_color_ext: [
                settings.shallow_color[0].clamp(0.0, 1.0),
                settings.shallow_color[1].clamp(0.0, 1.0),
                settings.shallow_color[2].clamp(0.0, 1.0),
                if settings.infinite_ocean {
                    0.0
                } else {
                    settings.extent_m.clamp(8.0, 4000.0)
                },
            ],
        };

        unsafe {
            device.cmd_begin_rendering(cmd, &rendering);
            device.cmd_set_viewport(cmd, 0, &viewport);
            device.cmd_set_scissor(cmd, 0, &scissor);
            let pipeline = if wireframe {
                self.wireframe_pipeline.unwrap_or(self.pipeline)
            } else {
                self.pipeline
            };
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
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
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer.buffer], &[0]);
            device.cmd_bind_index_buffer(cmd, self.index_buffer.buffer, 0, vk::IndexType::UINT32);
            device.cmd_draw_indexed(cmd, self.index_count, 1, 0, 0, 0);
            device.cmd_end_rendering(cmd);
        }
    }

    /// Re-runs the 3-cascade FFT spectrum init on the next `record_water` (scene / preset
    /// switch). Callers must pair this with `FrameGraph::invalidate(IMG_WATER_FFT_H0)`.
    pub fn reset_history(&mut self) {
        self.fft_initialized.set(false);
    }

    /// True once the FFT H0 spectrum has been initialised on the GPU.
    pub fn fft_initialized(&self) -> bool {
        self.fft_initialized.get()
    }

    /// The retained FFT H0 spectrum image the graph tracks for the water pass.
    pub fn fft_h0_image(&self) -> &GpuImage {
        &self.fft_h0
    }

    pub fn reload_pipeline(
        &mut self,
        device: &ash::Device,
        vert_spv: &[u8],
        frag_spv: &[u8],
    ) -> Result<(vk::Pipeline, Option<vk::Pipeline>), EngineError> {
        let new_pipe = create_water_pipeline(
            device,
            self.pipeline_layout,
            vert_spv,
            frag_spv,
            self.hdr_format,
            self.depth_format,
            vk::PolygonMode::FILL,
        )?;
        let old_wf = if self.wireframe_pipeline.is_some() {
            let new_wf = create_water_pipeline(
                device,
                self.pipeline_layout,
                vert_spv,
                frag_spv,
                self.hdr_format,
                self.depth_format,
                vk::PolygonMode::LINE,
            )?;
            self.wireframe_pipeline.replace(new_wf)
        } else {
            None
        };
        Ok((std::mem::replace(&mut self.pipeline, new_pipe), old_wf))
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        unsafe {
            if let Some(wf) = self.wireframe_pipeline.take() {
                device.destroy_pipeline(wf, None);
            }
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_pipeline(self.fft_pass_pipe, None);
            device.destroy_pipeline_layout(self.fft_pass_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.fft_pass_layout, None);
            device.destroy_pipeline(self.fft_step_pipe, None);
            device.destroy_pipeline_layout(self.fft_step_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.fft_step_layout, None);
            device.destroy_pipeline(self.fft_init_pipe, None);
            device.destroy_pipeline_layout(self.fft_init_pipe_layout, None);
            device.destroy_descriptor_set_layout(self.fft_init_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.fft_sampler, None);
            device.destroy_sampler(self.sampler, None);
        }
        for rb in &mut self.fft_readback_bufs {
            rb.destroy(device, allocator, budget);
        }
        self.fft_grad_foam.destroy(device, allocator, budget);
        self.fft_disp.destroy(device, allocator, budget);
        for img in &mut self.fft_temp {
            img.destroy(device, allocator, budget);
        }
        for img in &mut self.fft_spec {
            img.destroy(device, allocator, budget);
        }
        self.fft_h0.destroy(device, allocator, budget);
        self.index_buffer.destroy(device, allocator, budget);
        self.vertex_buffer.destroy(device, allocator, budget);
        self.scene_color_copy.destroy(device, allocator, budget);
    }
}

fn create_scene_copy(
    device: &ash::Device,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    extent: vk::Extent2D,
    hdr_format: vk::Format,
) -> Result<GpuImage, EngineError> {
    GpuImage::new(
        device,
        allocator,
        budget,
        "water_scene_copy",
        extent,
        hdr_format,
        vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
        VramCategory::HdrTargets,
    )
}

fn build_water_grid(cells: i32) -> (Vec<[f32; 2]>, Vec<u32>) {
    let half = cells / 2;
    let side = (cells + 1) as usize;
    let mut verts = Vec::with_capacity(side * side);
    for z in -half..=half {
        for x in -half..=half {
            verts.push([x as f32, z as f32]);
        }
    }
    let mut indices = Vec::with_capacity((cells * cells * 6) as usize);
    for z in 0..(cells as usize) {
        for x in 0..(cells as usize) {
            let i00 = (z * side + x) as u32;
            let i10 = i00 + 1;
            let i01 = i00 + side as u32;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
    (verts, indices)
}

fn create_water_pipeline(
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
    let binding_desc = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: std::mem::size_of::<[f32; 2]>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attr_desc = [vk::VertexInputAttributeDescription {
        location: 0,
        binding: 0,
        format: vk::Format::R32G32_SFLOAT,
        offset: 0,
    }];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_desc);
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
        .depth_write_enable(false)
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
        .map_err(|(_, e)| EngineError::Vulkan(format!("create water pipeline failed: {e}")))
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
fn create_fft_image(
    device: &ash::Device,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    name: &str,
    sampled: bool,
) -> Result<GpuImage, EngineError> {
    let mut usage = vk::ImageUsageFlags::STORAGE;
    if sampled {
        usage |= vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC;
    }
    GpuImage::new_2d_array(
        device,
        allocator,
        budget,
        name,
        vk::Extent2D {
            width: FFT_SIZE,
            height: FFT_SIZE,
        },
        FFT_CASCADES,
        vk::Format::R16G16B16A16_SFLOAT,
        usage,
        vk::ImageAspectFlags::COLOR,
        VramCategory::HdrTargets,
    )
}

fn alloc_single_set(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
) -> Result<vk::DescriptorSet, EngineError> {
    let layouts = [layout];
    let sets = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts),
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("alloc fft desc set failed: {e}")))?;
    Ok(sets[0])
}

#[allow(clippy::too_many_arguments)]
fn cmd_fft_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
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
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: FFT_CASCADES,
        })];
    let dep = vk::DependencyInfo::default().image_memory_barriers(&barrier);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
}

fn img_store(view: vk::ImageView) -> vk::DescriptorImageInfo {
    vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::GENERAL)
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
