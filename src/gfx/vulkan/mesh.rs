//! Vulkan primitive mesh renderer (`Cube`, `Sphere`, `Plane`) with shared depth, lighting, and CSM shadows.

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
use crate::scene::asset::PrimitiveKind;
use crate::scene::cloth::{ClothSim, MAX_CLOTH_DIM};
use crate::scene::runtime::RuntimeScene;

const PRIMITIVE_VERT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/mesh/primitive.vert.spv"));
const PRIMITIVE_FRAG_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/mesh/primitive.frag.spv"));
const PRIMITIVE_SHADOW_VERT_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/mesh/primitive_shadow.vert.spv"
));

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshVertex {
    pos: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshPush {
    model: [[f32; 4]; 4],
    normal_col0: [f32; 4],      // xyz: col0, w: flags
    normal_col1: [f32; 4],      // xyz: col1, w: metallic
    normal_col2: [f32; 4],      // xyz: col2, w: reserved
    albedo_roughness: [f32; 4], // xyz: albedo RGB, w: roughness
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShadowMeshPush {
    model: [[f32; 4]; 4],
    cascade_index: u32,
    _pad: [u32; 3],
}

struct PrimitiveBuffers {
    vb: GpuBuffer,
    ib: GpuBuffer,
    index_count: u32,
}

impl PrimitiveBuffers {
    fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        label: &str,
        verts: &[MeshVertex],
        indices: &[u32],
    ) -> Result<Self, EngineError> {
        let mut vb = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            &format!("{label}_vb"),
            std::mem::size_of_val(verts) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            VramCategory::Misc,
        )?;
        vb.write_slice(verts)?;
        let mut ib = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            &format!("{label}_ib"),
            std::mem::size_of_val(indices) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            VramCategory::Misc,
        )?;
        ib.write_slice(indices)?;
        Ok(Self {
            vb,
            ib,
            index_count: indices.len() as u32,
        })
    }

    fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        self.vb.destroy(device, allocator, budget);
        self.ib.destroy(device, allocator, budget);
    }
}

pub struct PrimitiveMeshSystem {
    cube: PrimitiveBuffers,
    sphere: PrimitiveBuffers,
    plane: PrimitiveBuffers,
    cloth_vb: [GpuBuffer; FRAMES_IN_FLIGHT],
    cloth_ib: [GpuBuffer; FRAMES_IN_FLIGHT],
    cloth_index_count: u32,
    cloth_frame_index_count: [u32; FRAMES_IN_FLIGHT],
    cloth_last_torn: [usize; FRAMES_IN_FLIGHT],
    cloth_last_dims: [(usize, usize); FRAMES_IN_FLIGHT],
    cloth_max_index_count: u32,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    hdr_solid: vk::Pipeline,
    hdr_wire: vk::Pipeline,
    swapchain_solid: vk::Pipeline,
    swapchain_wire: vk::Pipeline,
    shadow_set_layout: vk::DescriptorSetLayout,
    shadow_pipeline_layout: vk::PipelineLayout,
    shadow_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    shadow_pipeline: vk::Pipeline,
}

impl PrimitiveMeshSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        hdr_format: vk::Format,
        swapchain_format: vk::Format,
        depth_format: vk::Format,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        shadow_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        csm_view: vk::ImageView,
        csm_sampler: vk::Sampler,
        froxel_view: vk::ImageView,
        post_sampler: vk::Sampler,
        wireframe_supported: bool,
    ) -> Result<Self, EngineError> {
        let (cv, ci) = build_cube();
        let cube = PrimitiveBuffers::new(device, allocator, budget, "mesh_cube", &cv, &ci)?;
        let (sv, si) = build_sphere(24, 16);
        let sphere = PrimitiveBuffers::new(device, allocator, budget, "mesh_sphere", &sv, &si)?;
        let (pv, pi) = build_plane();
        let plane = PrimitiveBuffers::new(device, allocator, budget, "mesh_plane", &pv, &pi)?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 12,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 8,
            },
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets((FRAMES_IN_FLIGHT * 2) as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create mesh desc pool failed: {e}")))?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(7)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(8)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(9)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create mesh set layout failed: {e}")))?;

        let push_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<MeshPush>() as u32,
        }];
        let set_layouts = [set_layout];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_range),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create mesh pipe layout failed: {e}")))?;

        let shadow_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(7)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX)];
        let shadow_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&shadow_bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create mesh shadow set layout failed: {e}")))?;

        let shadow_push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: std::mem::size_of::<ShadowMeshPush>() as u32,
        }];
        let shadow_layouts = [shadow_set_layout];
        let shadow_pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&shadow_layouts)
                    .push_constant_ranges(&shadow_push),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create mesh shadow pipe layout failed: {e}")))?;

        let alloc_layouts = [set_layout; FRAMES_IN_FLIGHT];
        let sets_vec = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&alloc_layouts),
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("alloc mesh desc sets failed: {e}")))?;
        let sets = [sets_vec[0], sets_vec[1]];

        let shadow_alloc = [shadow_set_layout; FRAMES_IN_FLIGHT];
        let shadow_sets_vec = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&shadow_alloc),
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("alloc mesh shadow desc sets failed: {e}")))?;
        let shadow_sets = [shadow_sets_vec[0], shadow_sets_vec[1]];

        let csm_info = [vk::DescriptorImageInfo::default()
            .sampler(csm_sampler)
            .image_view(csm_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let froxel_info = [vk::DescriptorImageInfo::default()
            .sampler(post_sampler)
            .image_view(froxel_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        for i in 0..FRAMES_IN_FLIGHT {
            let f_info = [vk::DescriptorBufferInfo::default()
                .buffer(frame_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let s_info = [vk::DescriptorBufferInfo::default()
                .buffer(shadow_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&f_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[i])
                    .dst_binding(7)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&s_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[i])
                    .dst_binding(8)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&csm_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[i])
                    .dst_binding(9)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&froxel_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(shadow_sets[i])
                    .dst_binding(7)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&s_info),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }

        let hdr_solid = create_mesh_pipeline(
            device,
            pipeline_layout,
            hdr_format,
            depth_format,
            vk::PolygonMode::FILL,
        )?;
        let hdr_wire = if wireframe_supported {
            create_mesh_pipeline(
                device,
                pipeline_layout,
                hdr_format,
                depth_format,
                vk::PolygonMode::LINE,
            )?
        } else {
            hdr_solid
        };
        let swapchain_solid = create_mesh_pipeline(
            device,
            pipeline_layout,
            swapchain_format,
            depth_format,
            vk::PolygonMode::FILL,
        )?;
        let swapchain_wire = if wireframe_supported {
            create_mesh_pipeline(
                device,
                pipeline_layout,
                swapchain_format,
                depth_format,
                vk::PolygonMode::LINE,
            )?
        } else {
            swapchain_solid
        };
        let shadow_pipeline =
            create_shadow_mesh_pipeline(device, shadow_pipeline_layout, depth_format)?;

        let max_cloth_verts = (2 * MAX_CLOTH_DIM * MAX_CLOTH_DIM) as u64;
        let cloth_vb = [
            GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "cloth_vb_0",
                max_cloth_verts * std::mem::size_of::<MeshVertex>() as u64,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                VramCategory::Misc,
            )?,
            GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "cloth_vb_1",
                max_cloth_verts * std::mem::size_of::<MeshVertex>() as u64,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                VramCategory::Misc,
            )?,
        ];
        let cloth_indices = ClothSim::build_double_sided_indices(MAX_CLOTH_DIM, MAX_CLOTH_DIM);
        let mut cloth_ib_0 = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "cloth_ib_0",
            std::mem::size_of_val(cloth_indices.as_slice()) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            VramCategory::Misc,
        )?;
        cloth_ib_0.write_slice(&cloth_indices)?;
        let mut cloth_ib_1 = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "cloth_ib_1",
            std::mem::size_of_val(cloth_indices.as_slice()) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            VramCategory::Misc,
        )?;
        cloth_ib_1.write_slice(&cloth_indices)?;
        let cloth_max_index_count = cloth_indices.len() as u32;

        Ok(Self {
            cube,
            sphere,
            plane,
            cloth_vb,
            cloth_ib: [cloth_ib_0, cloth_ib_1],
            cloth_index_count: 0,
            cloth_frame_index_count: [cloth_max_index_count; FRAMES_IN_FLIGHT],
            cloth_last_torn: [usize::MAX; FRAMES_IN_FLIGHT],
            cloth_last_dims: [(0, 0); FRAMES_IN_FLIGHT],
            cloth_max_index_count,
            pool,
            set_layout,
            pipeline_layout,
            sets,
            hdr_solid,
            hdr_wire,
            swapchain_solid,
            swapchain_wire,
            shadow_set_layout,
            shadow_pipeline_layout,
            shadow_sets,
            shadow_pipeline,
        })
    }

    pub fn update_cloth(&mut self, frame_idx: usize, cloth: Option<&ClothSim>) {
        let Some(sim) = cloth else {
            self.cloth_index_count = 0;
            return;
        };
        if sim.width > MAX_CLOTH_DIM || sim.height > MAX_CLOTH_DIM {
            self.cloth_index_count = 0;
            return;
        }
        let raw = sim.write_double_sided_vertices();
        let verts: Vec<MeshVertex> = raw
            .into_iter()
            .map(|(pos, normal)| MeshVertex { pos, normal })
            .collect();
        if self.cloth_vb[frame_idx].write_slice(&verts).is_ok() {
            if self.cloth_last_torn[frame_idx] != sim.torn_count
                || self.cloth_last_dims[frame_idx] != (sim.width, sim.height)
            {
                let active = sim.build_active_double_sided_indices();
                if active.is_empty() {
                    self.cloth_frame_index_count[frame_idx] = 0;
                } else if self.cloth_ib[frame_idx].write_slice(&active).is_ok() {
                    self.cloth_frame_index_count[frame_idx] = active.len() as u32;
                }
                self.cloth_last_torn[frame_idx] = sim.torn_count;
                self.cloth_last_dims[frame_idx] = (sim.width, sim.height);
            }
            self.cloth_index_count = self.cloth_frame_index_count[frame_idx]
                .min(self.cloth_max_index_count);
        }
    }

    fn buffers_for(&self, kind: PrimitiveKind) -> &PrimitiveBuffers {
        match kind {
            PrimitiveKind::Cube => &self.cube,
            PrimitiveKind::Sphere => &self.sphere,
            PrimitiveKind::Plane => &self.plane,
        }
    }

    pub fn record_shadows(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        csm_map: &GpuImage,
        runtime: &RuntimeScene,
        updated_csm: [bool; CSM_CASCADE_COUNT],
    ) {
        if runtime.iter_meshes().next().is_none() && self.cloth_index_count == 0 {
            return;
        }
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
        for (cascade, &updated) in updated_csm.iter().enumerate() {
            if !updated {
                continue;
            }
            cmd_image_barrier_range(
                device,
                cmd,
                csm_map.image,
                vk::ImageAspectFlags::DEPTH,
                0,
                1,
                cascade as u32,
                1,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );
            let depth_att = vk::RenderingAttachmentInfo::default()
                .image_view(csm_map.layer_views[cascade])
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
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
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.shadow_pipeline,
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.shadow_pipeline_layout,
                    0,
                    &[self.shadow_sets[frame_idx]],
                    &[],
                );
                for (_h, kind, world) in runtime.iter_meshes() {
                    let bufs = self.buffers_for(kind);
                    let push = ShadowMeshPush {
                        model: world.to_cols_array_2d(),
                        cascade_index: cascade as u32,
                        _pad: [0; 3],
                    };
                    device.cmd_push_constants(
                        cmd,
                        self.shadow_pipeline_layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    device.cmd_bind_vertex_buffers(cmd, 0, &[bufs.vb.buffer], &[0]);
                    device.cmd_bind_index_buffer(cmd, bufs.ib.buffer, 0, vk::IndexType::UINT32);
                    device.cmd_draw_indexed(cmd, bufs.index_count, 1, 0, 0, 0);
                }
                if self.cloth_index_count > 0 {
                    let push = ShadowMeshPush {
                        model: glam::Mat4::IDENTITY.to_cols_array_2d(),
                        cascade_index: cascade as u32,
                        _pad: [0; 3],
                    };
                    device.cmd_push_constants(
                        cmd,
                        self.shadow_pipeline_layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    device.cmd_bind_vertex_buffers(
                        cmd,
                        0,
                        &[self.cloth_vb[frame_idx].buffer],
                        &[0],
                    );
                    device.cmd_bind_index_buffer(
                        cmd,
                        self.cloth_ib[frame_idx].buffer,
                        0,
                        vk::IndexType::UINT32,
                    );
                    device.cmd_draw_indexed(cmd, self.cloth_index_count, 1, 0, 0, 0);
                }
                device.cmd_end_rendering(cmd);
            }
            cmd_image_barrier_range(
                device,
                cmd,
                csm_map.image,
                vk::ImageAspectFlags::DEPTH,
                0,
                1,
                cascade as u32,
                1,
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_hdr_meshes(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        color_target: &GpuImage,
        depth_target: &GpuImage,
        runtime: &RuntimeScene,
        splash_pool: &crate::scene::buoyancy::SplashPool,
        use_editor_light: bool,
        wireframe: bool,
    ) {
        if runtime.iter_meshes().next().is_none()
            && self.cloth_index_count == 0
            && splash_pool.active_splash_count() == 0
        {
            return;
        }
        let extent = color_target.extent;
        let color_att = [vk::RenderingAttachmentInfo::default()
            .image_view(color_target.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(depth_target.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let pipe = if wireframe {
            self.hdr_wire
        } else {
            self.hdr_solid
        };
        let flags = (use_editor_light as u32) | ((wireframe as u32) << 2);
        self.draw_meshes(
            device,
            cmd,
            frame_idx,
            extent,
            &color_att,
            &depth_att,
            pipe,
            runtime,
            Some(splash_pool),
            flags,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_swapchain_meshes(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        sc_view: vk::ImageView,
        extent: vk::Extent2D,
        depth_target: &GpuImage,
        runtime: &RuntimeScene,
        white_bg: bool,
        wireframe: bool,
    ) {
        if runtime.iter_meshes().next().is_none() && self.cloth_index_count == 0 {
            return;
        }
        let color_att = [vk::RenderingAttachmentInfo::default()
            .image_view(sc_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(depth_target.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            });
        let pipe = if wireframe {
            self.swapchain_wire
        } else {
            self.swapchain_solid
        };
        let flags = 1u32 | ((white_bg as u32) << 1) | ((wireframe as u32) << 2) | (1u32 << 3);
        self.draw_meshes(
            device, cmd, frame_idx, extent, &color_att, &depth_att, pipe, runtime, None, flags,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_meshes(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        extent: vk::Extent2D,
        color_att: &[vk::RenderingAttachmentInfo<'_>],
        depth_att: &vk::RenderingAttachmentInfo<'_>,
        pipeline: vk::Pipeline,
        runtime: &RuntimeScene,
        splash_pool: Option<&crate::scene::buoyancy::SplashPool>,
        flags: u32,
    ) {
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
        let rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(1)
            .color_attachments(color_att)
            .depth_attachment(depth_att);
        unsafe {
            device.cmd_begin_rendering(cmd, &rendering);
            device.cmd_set_viewport(cmd, 0, &viewport);
            device.cmd_set_scissor(cmd, 0, &scissor);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[self.sets[frame_idx]],
                &[],
            );
            for (_h, kind, mat, world) in runtime.iter_meshes_with_materials() {
                let inv_t = if world.determinant().abs() > 1e-8 {
                    world.inverse().transpose()
                } else {
                    glam::Mat4::IDENTITY
                };
                let c0 = inv_t.x_axis.truncate();
                let c1 = inv_t.y_axis.truncate();
                let c2 = inv_t.z_axis.truncate();
                let albedo = [
                    mat.albedo[0].clamp(0.0, 1.0),
                    mat.albedo[1].clamp(0.0, 1.0),
                    mat.albedo[2].clamp(0.0, 1.0),
                ];
                let rough = mat.roughness.clamp(0.05, 1.0);
                let metallic = mat.metallic.clamp(0.0, 1.0);
                let push = MeshPush {
                    model: world.to_cols_array_2d(),
                    normal_col0: [c0.x, c0.y, c0.z, flags as f32],
                    normal_col1: [c1.x, c1.y, c1.z, metallic],
                    normal_col2: [c2.x, c2.y, c2.z, 0.0],
                    albedo_roughness: [albedo[0], albedo[1], albedo[2], rough],
                };
                let bufs = self.buffers_for(kind);
                device.cmd_push_constants(
                    cmd,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_bind_vertex_buffers(cmd, 0, &[bufs.vb.buffer], &[0]);
                device.cmd_bind_index_buffer(cmd, bufs.ib.buffer, 0, vk::IndexType::UINT32);
                device.cmd_draw_indexed(cmd, bufs.index_count, 1, 0, 0, 0);
            }
            if let Some(pool) = splash_pool
                && pool.active_splash_count() > 0
            {
                let sphere_bufs = self.buffers_for(PrimitiveKind::Sphere);
                device.cmd_bind_vertex_buffers(cmd, 0, &[sphere_bufs.vb.buffer], &[0]);
                device.cmd_bind_index_buffer(cmd, sphere_bufs.ib.buffer, 0, vk::IndexType::UINT32);
                for p in &pool.particles {
                    if p.age >= p.max_age {
                        continue;
                    }
                    let life = (1.0 - p.age / p.max_age.max(0.01)).clamp(0.25, 1.0);
                    let d = (p.radius * 2.0 * life).clamp(0.04, 0.45);
                    let world = glam::Mat4::from_scale_rotation_translation(
                        glam::Vec3::splat(d),
                        glam::Quat::IDENTITY,
                        p.pos,
                    );
                    let push = MeshPush {
                        model: world.to_cols_array_2d(),
                        normal_col0: [1.0, 0.0, 0.0, flags as f32],
                        normal_col1: [0.0, 1.0, 0.0, 0.0],
                        normal_col2: [0.0, 0.0, 1.0, 0.0],
                        albedo_roughness: [0.92, 0.96, 1.0, 0.25],
                    };
                    device.cmd_push_constants(
                        cmd,
                        self.pipeline_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    device.cmd_draw_indexed(cmd, sphere_bufs.index_count, 1, 0, 0, 0);
                }
            }
            if self.cloth_index_count > 0 {
                let cloth_flags = flags | 16u32;
                let push = MeshPush {
                    model: glam::Mat4::IDENTITY.to_cols_array_2d(),
                    normal_col0: [1.0, 0.0, 0.0, cloth_flags as f32],
                    normal_col1: [0.0, 1.0, 0.0, 0.0],
                    normal_col2: [0.0, 0.0, 1.0, 0.0],
                    albedo_roughness: [0.76, 0.28, 0.20, 0.85],
                };
                device.cmd_push_constants(
                    cmd,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_bind_vertex_buffers(
                    cmd,
                    0,
                    &[self.cloth_vb[frame_idx].buffer],
                    &[0],
                );
                device.cmd_bind_index_buffer(
                    cmd,
                    self.cloth_ib[frame_idx].buffer,
                    0,
                    vk::IndexType::UINT32,
                );
                device.cmd_draw_indexed(cmd, self.cloth_index_count, 1, 0, 0, 0);
            }
            device.cmd_end_rendering(cmd);
        }
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        self.cube.destroy(device, allocator, budget);
        self.sphere.destroy(device, allocator, budget);
        self.plane.destroy(device, allocator, budget);
        for vb in &mut self.cloth_vb {
            vb.destroy(device, allocator, budget);
        }
        for ib in &mut self.cloth_ib {
            ib.destroy(device, allocator, budget);
        }
        unsafe {
            if self.hdr_wire != self.hdr_solid {
                device.destroy_pipeline(self.hdr_wire, None);
            }
            device.destroy_pipeline(self.hdr_solid, None);
            if self.swapchain_wire != self.swapchain_solid {
                device.destroy_pipeline(self.swapchain_wire, None);
            }
            device.destroy_pipeline(self.swapchain_solid, None);
            device.destroy_pipeline(self.shadow_pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_descriptor_set_layout(self.shadow_set_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
        }
    }
}

fn create_mesh_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    color_format: vk::Format,
    depth_format: vk::Format,
    polygon_mode: vk::PolygonMode,
) -> Result<vk::Pipeline, EngineError> {
    let vert = create_shader_module(device, PRIMITIVE_VERT_SPV)?;
    let frag = create_shader_module(device, PRIMITIVE_FRAG_SPV)?;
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
        stride: std::mem::size_of::<MeshVertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attr_desc = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 12,
        },
    ];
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
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let color_formats = [color_format];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(depth_format);
    let create_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info)];
    let pipe =
        unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &create_info, None) }
            .map_err(|(_, e)| EngineError::Vulkan(format!("create mesh pipeline failed: {e}")))?[0];
    unsafe {
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
    }
    Ok(pipe)
}

fn create_shadow_mesh_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    depth_format: vk::Format,
) -> Result<vk::Pipeline, EngineError> {
    let vert = create_shader_module(device, PRIMITIVE_SHADOW_VERT_SPV)?;
    let stages = [vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(vert)
        .name(c"main")];
    let binding_desc = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: std::mem::size_of::<MeshVertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attr_desc = [vk::VertexInputAttributeDescription {
        location: 0,
        binding: 0,
        format: vk::Format::R32G32B32_SFLOAT,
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
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(true)
        .depth_bias_constant_factor(1.5)
        .depth_bias_slope_factor(2.0)
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default();
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().depth_attachment_format(depth_format);
    let create_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info)];
    let pipe =
        unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &create_info, None) }
            .map_err(|(_, e)| {
                EngineError::Vulkan(format!("create mesh shadow pipeline failed: {e}"))
            })?[0];
    unsafe {
        device.destroy_shader_module(vert, None);
    }
    Ok(pipe)
}

fn build_cube() -> (Vec<MeshVertex>, Vec<u32>) {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [0.5, -0.5, -0.5],
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [0.5, -0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [-0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
    ];
    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (i, (n, pts)) in faces.iter().enumerate() {
        let base = (i * 4) as u32;
        for &p in pts {
            verts.push(MeshVertex { pos: p, normal: *n });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (verts, indices)
}

fn build_sphere(slices: u32, stacks: u32) -> (Vec<MeshVertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    for st in 0..=stacks {
        let phi = std::f32::consts::PI * (st as f32 / stacks as f32);
        let (sp, cp) = phi.sin_cos();
        for sl in 0..=slices {
            let theta = std::f32::consts::TAU * (sl as f32 / slices as f32);
            let (st_a, ct_a) = theta.sin_cos();
            let n = [sp * ct_a, cp, sp * st_a];
            verts.push(MeshVertex {
                pos: [n[0] * 0.5, n[1] * 0.5, n[2] * 0.5],
                normal: n,
            });
        }
    }
    let stride = slices + 1;
    for st in 0..stacks {
        for sl in 0..slices {
            let a = st * stride + sl;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    (verts, indices)
}

fn build_plane() -> (Vec<MeshVertex>, Vec<u32>) {
    let n = [0.0, 1.0, 0.0];
    let verts = vec![
        MeshVertex {
            pos: [-1.0, 0.0, -1.0],
            normal: n,
        },
        MeshVertex {
            pos: [1.0, 0.0, -1.0],
            normal: n,
        },
        MeshVertex {
            pos: [1.0, 0.0, 1.0],
            normal: n,
        },
        MeshVertex {
            pos: [-1.0, 0.0, 1.0],
            normal: n,
        },
    ];
    let indices = vec![0, 2, 1, 0, 3, 2];
    (verts, indices)
}
