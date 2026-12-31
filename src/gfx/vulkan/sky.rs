//! Hillaire (2020) 3-LUT physical sky system + AgX tonemap pass.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::{create_compute_pipeline, create_fullscreen_graphics_pipeline};
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier};

const TRANSMITTANCE_EXTENT: vk::Extent2D = vk::Extent2D {
    width: 256,
    height: 64,
};
const MULTISCATTER_EXTENT: vk::Extent2D = vk::Extent2D {
    width: 32,
    height: 32,
};
const SKY_VIEW_EXTENT: vk::Extent2D = vk::Extent2D {
    width: 192,
    height: 108,
};

const TRANSMITTANCE_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/sky/transmittance.comp.spv"
));
const MULTISCATTER_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/sky/multiscatter.comp.spv"
));
const SKY_VIEW_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/sky/sky_view.comp.spv"));
const SKY_SH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/sky/sky_sh.comp.spv"));
const FULLSCREEN_VERT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/sky/fullscreen.vert.spv"));
const SKY_HDR_FRAG_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/sky/sky_hdr.frag.spv"));
const TONEMAP_AGX_FRAG_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/post/tonemap_agx.frag.spv"
));

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TonemapPush {
    encode_srgb: u32,
    exposure_override: f32,
    inspect_dof_strength: f32,
    _pad: f32,
}

pub struct SkySystem {
    transmittance: GpuImage,
    multiscatter: GpuImage,
    sky_view: GpuImage,
    sky_sh_buf: GpuBuffer,
    sampler: vk::Sampler,

    pool: vk::DescriptorPool,

    transmittance_set_layout: vk::DescriptorSetLayout,
    transmittance_pipeline_layout: vk::PipelineLayout,
    transmittance_pipeline: vk::Pipeline,
    transmittance_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    multiscatter_set_layout: vk::DescriptorSetLayout,
    multiscatter_pipeline_layout: vk::PipelineLayout,
    multiscatter_pipeline: vk::Pipeline,
    multiscatter_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    sky_view_set_layout: vk::DescriptorSetLayout,
    sky_view_pipeline_layout: vk::PipelineLayout,
    sky_view_pipeline: vk::Pipeline,
    sky_view_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    sky_sh_set_layout: vk::DescriptorSetLayout,
    sky_sh_pipeline_layout: vk::PipelineLayout,
    sky_sh_pipeline: vk::Pipeline,
    sky_sh_set: vk::DescriptorSet,

    sky_hdr_set_layout: vk::DescriptorSetLayout,
    sky_hdr_pipeline_layout: vk::PipelineLayout,
    sky_hdr_pipeline: vk::Pipeline,
    sky_hdr_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    tonemap_set_layout: vk::DescriptorSetLayout,
    tonemap_pipeline_layout: vk::PipelineLayout,
    tonemap_pipeline: vk::Pipeline,
    tonemap_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],

    static_luts_dirty: bool,
    sky_view_initialized: bool,
}

impl SkySystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        hdr_image: &GpuImage,
        depth_format: vk::Format,
        swapchain_format: vk::Format,
    ) -> Result<Self, EngineError> {
        let lut_usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        let transmittance = GpuImage::new(
            device,
            allocator,
            budget,
            "sky_transmittance_lut",
            TRANSMITTANCE_EXTENT,
            vk::Format::R16G16B16A16_SFLOAT,
            lut_usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?;
        let multiscatter = GpuImage::new(
            device,
            allocator,
            budget,
            "sky_multiscatter_lut",
            MULTISCATTER_EXTENT,
            vk::Format::R16G16B16A16_SFLOAT,
            lut_usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?;
        let sky_view = GpuImage::new(
            device,
            allocator,
            budget,
            "sky_view_lut",
            SKY_VIEW_EXTENT,
            vk::Format::R16G16B16A16_SFLOAT,
            lut_usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::AtmosphereAndClouds,
        )?;

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        let sampler = unsafe { device.create_sampler(&sampler_info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create_sampler failed: {e}")))?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: (FRAMES_IN_FLIGHT * 10) as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: (FRAMES_IN_FLIGHT * 4) as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: (FRAMES_IN_FLIGHT * 12) as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: (FRAMES_IN_FLIGHT * 4) as u32,
            },
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets((FRAMES_IN_FLIGHT * 6) as u32)
            .pool_sizes(&pool_sizes);
        let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create_descriptor_pool failed: {e}")))?;

        let transmittance_set_layout = create_set_layout(
            device,
            &[
                ubo_binding(0, vk::ShaderStageFlags::COMPUTE),
                ubo_binding(1, vk::ShaderStageFlags::COMPUTE),
                storage_img_binding(2, vk::ShaderStageFlags::COMPUTE),
            ],
        )?;
        let transmittance_pipeline_layout =
            create_pipeline_layout(device, transmittance_set_layout, &[])?;
        let transmittance_pipeline =
            create_compute_pipeline(device, transmittance_pipeline_layout, TRANSMITTANCE_SPV)?;

        let multiscatter_set_layout = create_set_layout(
            device,
            &[
                ubo_binding(0, vk::ShaderStageFlags::COMPUTE),
                ubo_binding(1, vk::ShaderStageFlags::COMPUTE),
                sampler_binding(2, vk::ShaderStageFlags::COMPUTE),
                storage_img_binding(3, vk::ShaderStageFlags::COMPUTE),
            ],
        )?;
        let multiscatter_pipeline_layout =
            create_pipeline_layout(device, multiscatter_set_layout, &[])?;
        let multiscatter_pipeline =
            create_compute_pipeline(device, multiscatter_pipeline_layout, MULTISCATTER_SPV)?;

        let sky_view_set_layout = create_set_layout(
            device,
            &[
                ubo_binding(0, vk::ShaderStageFlags::COMPUTE),
                ubo_binding(1, vk::ShaderStageFlags::COMPUTE),
                sampler_binding(2, vk::ShaderStageFlags::COMPUTE),
                sampler_binding(3, vk::ShaderStageFlags::COMPUTE),
                storage_img_binding(4, vk::ShaderStageFlags::COMPUTE),
            ],
        )?;
        let sky_view_pipeline_layout = create_pipeline_layout(device, sky_view_set_layout, &[])?;
        let sky_view_pipeline =
            create_compute_pipeline(device, sky_view_pipeline_layout, SKY_VIEW_SPV)?;

        let sky_hdr_set_layout = create_set_layout(
            device,
            &[
                ubo_binding(0, vk::ShaderStageFlags::FRAGMENT),
                ubo_binding(1, vk::ShaderStageFlags::FRAGMENT),
                sampler_binding(2, vk::ShaderStageFlags::FRAGMENT),
                sampler_binding(3, vk::ShaderStageFlags::FRAGMENT),
            ],
        )?;
        let sky_hdr_pipeline_layout = create_pipeline_layout(device, sky_hdr_set_layout, &[])?;
        let sky_hdr_pipeline = create_fullscreen_graphics_pipeline(
            device,
            sky_hdr_pipeline_layout,
            FULLSCREEN_VERT_SPV,
            SKY_HDR_FRAG_SPV,
            hdr_image.format,
            Some(depth_format),
        )?;

        let tonemap_push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<TonemapPush>() as u32,
        }];
        let tonemap_set_layout = create_set_layout(
            device,
            &[
                ubo_binding(0, vk::ShaderStageFlags::FRAGMENT),
                ubo_binding(1, vk::ShaderStageFlags::FRAGMENT),
                sampler_binding(2, vk::ShaderStageFlags::FRAGMENT),
                sampler_binding(3, vk::ShaderStageFlags::FRAGMENT),
                ssbo_binding(4, vk::ShaderStageFlags::FRAGMENT),
                sampler_binding(5, vk::ShaderStageFlags::FRAGMENT),
                sampler_binding(6, vk::ShaderStageFlags::FRAGMENT),
                ssbo_binding(7, vk::ShaderStageFlags::FRAGMENT),
                sampler_binding(8, vk::ShaderStageFlags::FRAGMENT),
            ],
        )?;
        let tonemap_pipeline_layout =
            create_pipeline_layout(device, tonemap_set_layout, &tonemap_push)?;
        let tonemap_pipeline = create_fullscreen_graphics_pipeline(
            device,
            tonemap_pipeline_layout,
            FULLSCREEN_VERT_SPV,
            TONEMAP_AGX_FRAG_SPV,
            swapchain_format,
            None,
        )?;

        let transmittance_sets = alloc_sets(device, pool, transmittance_set_layout)?;
        let multiscatter_sets = alloc_sets(device, pool, multiscatter_set_layout)?;
        let sky_view_sets = alloc_sets(device, pool, sky_view_set_layout)?;
        let sky_hdr_sets = alloc_sets(device, pool, sky_hdr_set_layout)?;
        let tonemap_sets = alloc_sets(device, pool, tonemap_set_layout)?;

        let sky_sh_buf = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "sky_sh_l2_coeffs",
            (9 * 16) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            VramCategory::Misc,
        )?;
        let sky_sh_set_layout = create_set_layout(
            device,
            &[
                sampler_binding(0, vk::ShaderStageFlags::COMPUTE),
                ssbo_binding(1, vk::ShaderStageFlags::COMPUTE),
            ],
        )?;
        let sky_sh_pipeline_layout = create_pipeline_layout(device, sky_sh_set_layout, &[])?;
        let sky_sh_pipeline = create_compute_pipeline(device, sky_sh_pipeline_layout, SKY_SH_SPV)?;
        let sky_sh_set = alloc_sets(device, pool, sky_sh_set_layout)?[0];
        let sh_sky_info = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(sky_view.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let sh_buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(sky_sh_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let sh_writes = [
            write_sampler(sky_sh_set, 0, &sh_sky_info),
            vk::WriteDescriptorSet::default()
                .dst_set(sky_sh_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&sh_buf_info),
        ];
        unsafe { device.update_descriptor_sets(&sh_writes, &[]) };

        let sys = Self {
            transmittance,
            multiscatter,
            sky_view,
            sky_sh_buf,
            sampler,
            pool,
            transmittance_set_layout,
            transmittance_pipeline_layout,
            transmittance_pipeline,
            transmittance_sets,
            multiscatter_set_layout,
            multiscatter_pipeline_layout,
            multiscatter_pipeline,
            multiscatter_sets,
            sky_view_set_layout,
            sky_view_pipeline_layout,
            sky_view_pipeline,
            sky_view_sets,
            sky_sh_set_layout,
            sky_sh_pipeline_layout,
            sky_sh_pipeline,
            sky_sh_set,
            sky_hdr_set_layout,
            sky_hdr_pipeline_layout,
            sky_hdr_pipeline,
            sky_hdr_sets,
            tonemap_set_layout,
            tonemap_pipeline_layout,
            tonemap_pipeline,
            tonemap_sets,
            static_luts_dirty: true,
            sky_view_initialized: false,
        };

        sys.write_all_descriptors(device, frame_ubos, atmo_ubos, hdr_image);
        Ok(sys)
    }

    pub fn transmittance_view(&self) -> vk::ImageView {
        self.transmittance.view
    }

    pub fn sky_view_view(&self) -> vk::ImageView {
        self.sky_view.view
    }

    pub fn sky_sh_buffer(&self) -> vk::Buffer {
        self.sky_sh_buf.buffer
    }

    pub fn sampler(&self) -> vk::Sampler {
        self.sampler
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reload_pipelines(
        &mut self,
        device: &ash::Device,
        hdr_format: vk::Format,
        depth_format: vk::Format,
        swapchain_format: vk::Format,
        sky_view_spv: &[u8],
        fullscreen_vert_spv: &[u8],
        sky_hdr_frag_spv: &[u8],
        tonemap_frag_spv: &[u8],
    ) -> Result<[vk::Pipeline; 3], EngineError> {
        let new_sky_view =
            create_compute_pipeline(device, self.sky_view_pipeline_layout, sky_view_spv)?;
        let new_sky_hdr = match create_fullscreen_graphics_pipeline(
            device,
            self.sky_hdr_pipeline_layout,
            fullscreen_vert_spv,
            sky_hdr_frag_spv,
            hdr_format,
            Some(depth_format),
        ) {
            Ok(p) => p,
            Err(e) => {
                unsafe { device.destroy_pipeline(new_sky_view, None) };
                return Err(e);
            }
        };
        let new_tonemap = match create_fullscreen_graphics_pipeline(
            device,
            self.tonemap_pipeline_layout,
            fullscreen_vert_spv,
            tonemap_frag_spv,
            swapchain_format,
            None,
        ) {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    device.destroy_pipeline(new_sky_view, None);
                    device.destroy_pipeline(new_sky_hdr, None);
                }
                return Err(e);
            }
        };

        let old_sky_view = std::mem::replace(&mut self.sky_view_pipeline, new_sky_view);
        let old_sky_hdr = std::mem::replace(&mut self.sky_hdr_pipeline, new_sky_hdr);
        let old_tonemap = std::mem::replace(&mut self.tonemap_pipeline, new_tonemap);
        Ok([old_sky_view, old_sky_hdr, old_tonemap])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_post_outputs(
        &self,
        device: &ash::Device,
        taa_view_0: vk::ImageView,
        taa_view_1: vk::ImageView,
        bloom_view: vk::ImageView,
        exposure_buf: vk::Buffer,
        depth_view: vk::ImageView,
        dof_bokeh_view: vk::ImageView,
        dof_focus_buf: vk::Buffer,
        froxel_fog_view: vk::ImageView,
        post_sampler: vk::Sampler,
    ) {
        let bloom_info = [vk::DescriptorImageInfo::default()
            .sampler(post_sampler)
            .image_view(bloom_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let depth_info = [vk::DescriptorImageInfo::default()
            .sampler(post_sampler)
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
        let dof_bokeh_info = [vk::DescriptorImageInfo::default()
            .sampler(post_sampler)
            .image_view(dof_bokeh_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let froxel_fog_info = [vk::DescriptorImageInfo::default()
            .sampler(post_sampler)
            .image_view(froxel_fog_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let exp_info = [vk::DescriptorBufferInfo::default()
            .buffer(exposure_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let dof_focus_info = [vk::DescriptorBufferInfo::default()
            .buffer(dof_focus_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let taa_views = [taa_view_0, taa_view_1];
        for (i, &view) in taa_views.iter().enumerate() {
            let hdr_info = [vk::DescriptorImageInfo::default()
                .sampler(post_sampler)
                .image_view(view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let writes = [
                write_sampler(self.tonemap_sets[i], 2, &hdr_info),
                write_sampler(self.tonemap_sets[i], 3, &bloom_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.tonemap_sets[i])
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&exp_info),
                write_sampler(self.tonemap_sets[i], 5, &depth_info),
                write_sampler(self.tonemap_sets[i], 6, &dof_bokeh_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.tonemap_sets[i])
                    .dst_binding(7)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&dof_focus_info),
                write_sampler(self.tonemap_sets[i], 8, &froxel_fog_info),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
    }

    pub fn update_hdr_target(
        &self,
        device: &ash::Device,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        hdr_image: &GpuImage,
    ) {
        self.write_all_descriptors(device, frame_ubos, atmo_ubos, hdr_image);
    }

    fn write_all_descriptors(
        &self,
        device: &ash::Device,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        hdr_image: &GpuImage,
    ) {
        for i in 0..FRAMES_IN_FLIGHT {
            let f_buf = [vk::DescriptorBufferInfo::default()
                .buffer(frame_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let a_buf = [vk::DescriptorBufferInfo::default()
                .buffer(atmo_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let t_store = [vk::DescriptorImageInfo::default()
                .image_view(self.transmittance.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let t_sample = [vk::DescriptorImageInfo::default()
                .sampler(self.sampler)
                .image_view(self.transmittance.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let m_store = [vk::DescriptorImageInfo::default()
                .image_view(self.multiscatter.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let m_sample = [vk::DescriptorImageInfo::default()
                .sampler(self.sampler)
                .image_view(self.multiscatter.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let s_store = [vk::DescriptorImageInfo::default()
                .image_view(self.sky_view.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let s_sample = [vk::DescriptorImageInfo::default()
                .sampler(self.sampler)
                .image_view(self.sky_view.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let hdr_sample = [vk::DescriptorImageInfo::default()
                .sampler(self.sampler)
                .image_view(hdr_image.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];

            let writes = [
                write_ubo(self.transmittance_sets[i], 0, &f_buf),
                write_ubo(self.transmittance_sets[i], 1, &a_buf),
                write_storage(self.transmittance_sets[i], 2, &t_store),
                write_ubo(self.multiscatter_sets[i], 0, &f_buf),
                write_ubo(self.multiscatter_sets[i], 1, &a_buf),
                write_sampler(self.multiscatter_sets[i], 2, &t_sample),
                write_storage(self.multiscatter_sets[i], 3, &m_store),
                write_ubo(self.sky_view_sets[i], 0, &f_buf),
                write_ubo(self.sky_view_sets[i], 1, &a_buf),
                write_sampler(self.sky_view_sets[i], 2, &t_sample),
                write_sampler(self.sky_view_sets[i], 3, &m_sample),
                write_storage(self.sky_view_sets[i], 4, &s_store),
                write_ubo(self.sky_hdr_sets[i], 0, &f_buf),
                write_ubo(self.sky_hdr_sets[i], 1, &a_buf),
                write_sampler(self.sky_hdr_sets[i], 2, &t_sample),
                write_sampler(self.sky_hdr_sets[i], 3, &s_sample),
                write_ubo(self.tonemap_sets[i], 0, &f_buf),
                write_ubo(self.tonemap_sets[i], 1, &a_buf),
                write_sampler(self.tonemap_sets[i], 2, &hdr_sample),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
    }

    pub fn record_luts(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, frame_idx: usize) {
        if self.static_luts_dirty {
            cmd_image_barrier(
                device,
                cmd,
                self.transmittance.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            unsafe {
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.transmittance_pipeline,
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.transmittance_pipeline_layout,
                    0,
                    &[self.transmittance_sets[frame_idx]],
                    &[],
                );
                device.cmd_dispatch(
                    cmd,
                    TRANSMITTANCE_EXTENT.width.div_ceil(8),
                    TRANSMITTANCE_EXTENT.height.div_ceil(8),
                    1,
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                self.transmittance.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );

            cmd_image_barrier(
                device,
                cmd,
                self.multiscatter.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            unsafe {
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.multiscatter_pipeline,
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.multiscatter_pipeline_layout,
                    0,
                    &[self.multiscatter_sets[frame_idx]],
                    &[],
                );
                device.cmd_dispatch(
                    cmd,
                    MULTISCATTER_EXTENT.width.div_ceil(8),
                    MULTISCATTER_EXTENT.height.div_ceil(8),
                    1,
                );
            }
            cmd_image_barrier(
                device,
                cmd,
                self.multiscatter.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );

            self.static_luts_dirty = false;
        }

        let old_layout = if self.sky_view_initialized {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };
        cmd_image_barrier(
            device,
            cmd,
            self.sky_view.image,
            vk::ImageAspectFlags::COLOR,
            old_layout,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.sky_view_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.sky_view_pipeline_layout,
                0,
                &[self.sky_view_sets[frame_idx]],
                &[],
            );
            device.cmd_dispatch(
                cmd,
                SKY_VIEW_EXTENT.width.div_ceil(8),
                SKY_VIEW_EXTENT.height.div_ceil(8),
                1,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.sky_view.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.sky_sh_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.sky_sh_pipeline_layout,
                0,
                &[self.sky_sh_set],
                &[],
            );
            device.cmd_dispatch(cmd, 1, 1, 1);
        }
        let sh_mem = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&sh_mem),
            );
        }
        self.sky_view_initialized = true;
    }

    pub fn record_hdr_sky(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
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
            .store_op(vk::AttachmentStoreOp::DONT_CARE);
        let rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: hdr_image.extent,
            })
            .layer_count(1)
            .color_attachments(&color_att)
            .depth_attachment(&depth_att);

        unsafe {
            device.cmd_begin_rendering(cmd, &rendering);
            set_viewport_scissor(device, cmd, hdr_image.extent);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.sky_hdr_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.sky_hdr_pipeline_layout,
                0,
                &[self.sky_hdr_sets[frame_idx]],
                &[],
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_rendering(cmd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_tonemap(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        swapchain_view: vk::ImageView,
        swapchain_extent: vk::Extent2D,
        swapchain_is_srgb: bool,
        inspect_dof_strength: f32,
    ) {
        let color_att = [vk::RenderingAttachmentInfo::default()
            .image_view(swapchain_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: swapchain_extent,
            })
            .layer_count(1)
            .color_attachments(&color_att);

        let push = TonemapPush {
            encode_srgb: if swapchain_is_srgb { 0 } else { 1 },
            exposure_override: 0.0,
            inspect_dof_strength,
            _pad: 0.0,
        };

        unsafe {
            device.cmd_begin_rendering(cmd, &rendering);
            set_viewport_scissor(device, cmd, swapchain_extent);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.tonemap_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.tonemap_pipeline_layout,
                0,
                &[self.tonemap_sets[frame_idx]],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.tonemap_pipeline_layout,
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
        unsafe {
            device.destroy_pipeline(self.tonemap_pipeline, None);
            device.destroy_pipeline_layout(self.tonemap_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.tonemap_set_layout, None);

            device.destroy_pipeline(self.sky_hdr_pipeline, None);
            device.destroy_pipeline_layout(self.sky_hdr_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.sky_hdr_set_layout, None);

            device.destroy_pipeline(self.sky_sh_pipeline, None);
            device.destroy_pipeline_layout(self.sky_sh_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.sky_sh_set_layout, None);

            device.destroy_pipeline(self.sky_view_pipeline, None);
            device.destroy_pipeline_layout(self.sky_view_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.sky_view_set_layout, None);

            device.destroy_pipeline(self.multiscatter_pipeline, None);
            device.destroy_pipeline_layout(self.multiscatter_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.multiscatter_set_layout, None);

            device.destroy_pipeline(self.transmittance_pipeline, None);
            device.destroy_pipeline_layout(self.transmittance_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.transmittance_set_layout, None);

            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.sampler, None);
        }
        self.sky_sh_buf.destroy(device, allocator, budget);
        self.sky_view.destroy(device, allocator, budget);
        self.multiscatter.destroy(device, allocator, budget);
        self.transmittance.destroy(device, allocator, budget);
    }
}

fn ubo_binding(
    binding: u32,
    stage_flags: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .descriptor_count(1)
        .stage_flags(stage_flags)
}

fn sampler_binding(
    binding: u32,
    stage_flags: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .descriptor_count(1)
        .stage_flags(stage_flags)
}

fn storage_img_binding(
    binding: u32,
    stage_flags: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .descriptor_count(1)
        .stage_flags(stage_flags)
}

fn ssbo_binding(
    binding: u32,
    stage_flags: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(stage_flags)
}

fn create_set_layout(
    device: &ash::Device,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
) -> Result<vk::DescriptorSetLayout, EngineError> {
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
    unsafe { device.create_descriptor_set_layout(&info, None) }
        .map_err(|e| EngineError::Vulkan(format!("create_descriptor_set_layout failed: {e}")))
}

fn create_pipeline_layout(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
    push_ranges: &[vk::PushConstantRange],
) -> Result<vk::PipelineLayout, EngineError> {
    let layouts = [set_layout];
    let info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&layouts)
        .push_constant_ranges(push_ranges);
    unsafe { device.create_pipeline_layout(&info, None) }
        .map_err(|e| EngineError::Vulkan(format!("create_pipeline_layout failed: {e}")))
}

fn alloc_sets(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
) -> Result<[vk::DescriptorSet; FRAMES_IN_FLIGHT], EngineError> {
    let layouts = [layout; FRAMES_IN_FLIGHT];
    let info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    let sets = unsafe { device.allocate_descriptor_sets(&info) }
        .map_err(|e| EngineError::Vulkan(format!("allocate_descriptor_sets failed: {e}")))?;
    sets.try_into()
        .map_err(|_| EngineError::Vulkan("descriptor set count mismatch".into()))
}

fn write_ubo<'a>(
    dst_set: vk::DescriptorSet,
    binding: u32,
    buf_info: &'a [vk::DescriptorBufferInfo],
) -> vk::WriteDescriptorSet<'a> {
    vk::WriteDescriptorSet::default()
        .dst_set(dst_set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .buffer_info(buf_info)
}

fn write_sampler<'a>(
    dst_set: vk::DescriptorSet,
    binding: u32,
    img_info: &'a [vk::DescriptorImageInfo],
) -> vk::WriteDescriptorSet<'a> {
    vk::WriteDescriptorSet::default()
        .dst_set(dst_set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .image_info(img_info)
}

fn write_storage<'a>(
    dst_set: vk::DescriptorSet,
    binding: u32,
    img_info: &'a [vk::DescriptorImageInfo],
) -> vk::WriteDescriptorSet<'a> {
    vk::WriteDescriptorSet::default()
        .dst_set(dst_set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .image_info(img_info)
}

fn set_viewport_scissor(device: &ash::Device, cmd: vk::CommandBuffer, extent: vk::Extent2D) {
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
        device.cmd_set_viewport(cmd, 0, &viewport);
        device.cmd_set_scissor(cmd, 0, &scissor);
    }
}
