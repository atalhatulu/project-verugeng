//! Visual alpine lake water system: Gerstner waves, Beer-Lambert absorption, SSR, and foam.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::create_shader_module;
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier};

const WATER_VERT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/water/water.vert.spv"));
const WATER_FRAG_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/water/water.frag.spv"));

const WATER_GRID_CELLS: i32 = 192;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WaterPush {
    water_origin_xz: [f32; 2],
    cell_size: f32,
    water_level_m: f32,
}

pub struct WaterSystem {
    pub scene_color_copy: GpuImage,
    sampler: vk::Sampler,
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
                descriptor_count: 16,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 24,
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
        .map_err(|e| EngineError::Vulkan(format!("create water desc pool failed: {e}")))?;

        let vf = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let f = vk::ShaderStageFlags::FRAGMENT;
        let bindings = [
            b_desc(0, vk::DescriptorType::UNIFORM_BUFFER, vf),
            b_desc(1, vk::DescriptorType::UNIFORM_BUFFER, f),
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
        ];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create water set layout failed: {e}")))?;

        let layouts = [set_layout];
        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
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

        let sys = Self {
            scene_color_copy,
            sampler,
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
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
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
    ) -> Result<(), EngineError> {
        self.scene_color_copy.destroy(device, allocator, budget);
        self.scene_color_copy =
            create_scene_copy(device, allocator, budget, extent, self.hdr_format)?;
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
        Ok(())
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
    ) {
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
            water_origin_xz: [0.0, 0.0],
            cell_size,
            water_level_m,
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
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer.buffer], &[0]);
            device.cmd_bind_index_buffer(cmd, self.index_buffer.buffer, 0, vk::IndexType::UINT32);
            device.cmd_draw_indexed(cmd, self.index_count, 1, 0, 0, 0);
            device.cmd_end_rendering(cmd);
        }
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
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.sampler, None);
        }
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
