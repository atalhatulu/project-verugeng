//! 3-cascade texel-snapped directional shadow map (CSM) for terrain.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::gpu_types::{CSM_CASCADE_COUNT, CSM_MAP_SIZE};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::create_shader_module;
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier_range};

const CSM_VERT_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/shadow/csm_terrain.vert.spv"
));

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShadowPush {
    ring_origin_xz: [f32; 2],
    cell_size: f32,
    cascade_index: u32,
    ring_half_extent: f32,
    morph_start: f32,
    _pad: [f32; 2],
}

pub struct ShadowSystem {
    pub csm_map: GpuImage,
    pub sampler: vk::Sampler,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    initialized: bool,
}

impl ShadowSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        terrain_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        shadow_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        heightmap_view: vk::ImageView,
        heightmap_sampler: vk::Sampler,
    ) -> Result<Self, EngineError> {
        let csm_map = GpuImage::new_2d_array(
            device,
            allocator,
            budget,
            "csm_shadow_array",
            vk::Extent2D {
                width: CSM_MAP_SIZE,
                height: CSM_MAP_SIZE,
            },
            CSM_CASCADE_COUNT as u32,
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::DEPTH,
            VramCategory::ShadowMaps,
        )?;

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create csm sampler failed: {e}")))?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 8,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 4,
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
        .map_err(|e| EngineError::Vulkan(format!("create csm pool failed: {e}")))?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            vk::DescriptorSetLayoutBinding::default()
                .binding(7)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
        ];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create csm set layout failed: {e}")))?;

        let layouts = [set_layout];
        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: std::mem::size_of::<ShadowPush>() as u32,
        }];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create csm pipe layout failed: {e}")))?;

        let pipeline = create_csm_pipeline(device, pipeline_layout)?;

        let alloc_layouts = [set_layout; FRAMES_IN_FLIGHT];
        let allocated = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&alloc_layouts),
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("alloc csm sets failed: {e}")))?;
        let sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT] = allocated
            .try_into()
            .map_err(|_| EngineError::Vulkan("csm set count mismatch".into()))?;

        let hm_info = [vk::DescriptorImageInfo::default()
            .sampler(heightmap_sampler)
            .image_view(heightmap_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];

        for i in 0..FRAMES_IN_FLIGHT {
            let t_buf = [vk::DescriptorBufferInfo::default()
                .buffer(terrain_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let s_buf = [vk::DescriptorBufferInfo::default()
                .buffer(shadow_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[i])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&t_buf),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[i])
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&hm_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[i])
                    .dst_binding(7)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&s_buf),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }

        Ok(Self {
            csm_map,
            sampler,
            pool,
            set_layout,
            pipeline_layout,
            pipeline,
            sets,
            initialized: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_csm(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        vertex_buffer: vk::Buffer,
        solid_index_buffer: vk::Buffer,
        solid_index_count: u32,
        ring_index_buffer: vk::Buffer,
        ring_index_count: u32,
        ring_count: u32,
        base_cell_size_m: f32,
        ring_grid_half: i32,
        camera_xz: [f32; 2],
        draw_enabled: bool,
    ) -> [bool; CSM_CASCADE_COUNT] {
        // Every cascade is redrawn each frame. Skipping a cascade would need the pass to know that
        // no shadow caster moved, and that is not true: foliage wind, cloth and glTF casters animate
        // every frame, so a cached cascade would go visibly stale. The whole pass measures ~0.4 ms
        // at 1280x720, so there is nothing to buy with a dirty mask.
        let update = [true; CSM_CASCADE_COUNT];
        let was_initialized = self.initialized;
        self.initialized = true;

        let extent = vk::Extent2D {
            width: CSM_MAP_SIZE,
            height: CSM_MAP_SIZE,
        };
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

        let old_layout = if !was_initialized {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };

        for cascade in 0..CSM_CASCADE_COUNT {
            if !update[cascade] {
                continue;
            }

            cmd_image_barrier_range(
                device,
                cmd,
                self.csm_map.image,
                vk::ImageAspectFlags::DEPTH,
                0,
                1,
                cascade as u32,
                1,
                old_layout,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );

            let depth_att = vk::RenderingAttachmentInfo::default()
                .image_view(self.csm_map.layer_views[cascade])
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                });
            let rendering = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .layer_count(1)
                .depth_attachment(&depth_att);

            unsafe {
                device.cmd_begin_rendering(cmd, &rendering);
                device.cmd_set_viewport(cmd, 0, &viewport);
                device.cmd_set_scissor(cmd, 0, &scissor);

                if draw_enabled {
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        0,
                        &[self.sets[frame_idx]],
                        &[],
                    );
                    device.cmd_bind_vertex_buffers(cmd, 0, &[vertex_buffer], &[0]);

                    let max_ring = match cascade {
                        0 => 3,
                        1 => 4,
                        _ => ring_count,
                    }
                    .min(ring_count);
                    for ring in 0..max_ring {
                        let cell_size = base_cell_size_m * (1u32 << ring) as f32;
                        let snap = cell_size * 2.0;
                        let origin_x = (camera_xz[0] / snap).floor() * snap;
                        let origin_z = (camera_xz[1] / snap).floor() * snap;
                        let half_ext = ring_grid_half as f32 * cell_size;
                        let morph_start = if ring + 1 == ring_count {
                            half_ext * 2.0
                        } else {
                            half_ext * 0.80
                        };
                        let push = ShadowPush {
                            ring_origin_xz: [origin_x, origin_z],
                            cell_size,
                            cascade_index: cascade as u32,
                            ring_half_extent: half_ext,
                            morph_start,
                            _pad: [0.0; 2],
                        };
                        device.cmd_push_constants(
                            cmd,
                            self.pipeline_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            bytemuck::bytes_of(&push),
                        );
                        if ring == 0 {
                            device.cmd_bind_index_buffer(
                                cmd,
                                solid_index_buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            device.cmd_draw_indexed(cmd, solid_index_count, 1, 0, 0, 0);
                        } else {
                            device.cmd_bind_index_buffer(
                                cmd,
                                ring_index_buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            device.cmd_draw_indexed(cmd, ring_index_count, 1, 0, 0, 0);
                        }
                    }
                }
                device.cmd_end_rendering(cmd);
            }

            cmd_image_barrier_range(
                device,
                cmd,
                self.csm_map.image,
                vk::ImageAspectFlags::DEPTH,
                0,
                1,
                cascade as u32,
                1,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }

        update
    }

    /// Leaves every cascade in SHADER_READ_ONLY_OPTIMAL cleared to 1.0 (no occluders).
    /// The studio path draws meshes straight to the swapchain without `record_csm`, yet the
    /// mesh pipeline still samples the CSM; without this clear the image is sampled while
    /// UNDEFINED (validation error, garbage shadow lookups).
    pub fn record_clear_cascades(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        let extent = vk::Extent2D {
            width: CSM_MAP_SIZE,
            height: CSM_MAP_SIZE,
        };
        for cascade in 0..CSM_CASCADE_COUNT {
            cmd_image_barrier_range(
                device,
                cmd,
                self.csm_map.image,
                vk::ImageAspectFlags::DEPTH,
                0,
                1,
                cascade as u32,
                1,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );
            let depth_att = vk::RenderingAttachmentInfo::default()
                .image_view(self.csm_map.layer_views[cascade])
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                });
            let rendering = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .layer_count(1)
                .depth_attachment(&depth_att);
            unsafe {
                device.cmd_begin_rendering(cmd, &rendering);
                device.cmd_end_rendering(cmd);
            }
            cmd_image_barrier_range(
                device,
                cmd,
                self.csm_map.image,
                vk::ImageAspectFlags::DEPTH,
                0,
                1,
                cascade as u32,
                1,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }
    }

    /// True once `record_csm` has run at least once (the next call may transition from
    /// SHADER_READ_ONLY_OPTIMAL instead of discarding from UNDEFINED).
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Makes the next `record_csm` discard the cascades from UNDEFINED (scene / preset
    /// switch). Callers must pair this with `FrameGraph::invalidate(IMG_CSM_MAP)`.
    pub fn reset_history(&mut self) {
        self.initialized = false;
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.sampler, None);
        }
        self.csm_map.destroy(device, allocator, budget);
    }
}

fn create_csm_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, EngineError> {
    let vert = create_shader_module(device, CSM_VERT_SPV)?;
    let stages = [vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(vert)
        .name(c"main")];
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
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(true)
        .depth_bias_constant_factor(1.25)
        .depth_bias_slope_factor(1.75)
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default();
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().depth_attachment_format(vk::Format::D32_SFLOAT);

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
    unsafe { device.destroy_shader_module(vert, None) };
    result
        .map(|p| p[0])
        .map_err(|(_, e)| EngineError::Vulkan(format!("create csm pipeline failed: {e}")))
}
