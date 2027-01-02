//! Procedural eroded heightmap + 6-ring Geometry Clipmap terrain system.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::terrain_variant_table::TerrainVariant;
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::materials::PBR_MIPS;
use crate::gfx::vulkan::pipeline::{create_compute_pipeline, create_shader_module};
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier};
use crate::scene::terrain::TerrainHeightField;

pub const HEIGHTMAP_RES: u32 = 2048;
const NOISE_LUT_RES: u32 = 512;
const RING_GRID_HALF: i32 = 64; // 128 x 128 cells per ring.
const INNER_HOLE_HALF: i32 = 30; // 2-cell overlap prevents ring snap cracks.

const HEIGHTMAP_COMP_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/heightmap.comp.spv"
));
const DROPLET_SYNC_COMP_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/droplet_sync.comp.spv"
));
const DROPLET_ERODE_COMP_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/droplet_erode.comp.spv"
));
const ERODE_COMP_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/terrain/erode.comp.spv"));
const NORMAL_WEAR_COMP_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/normal_wear.comp.spv"
));
const CLIPMAP_VERT_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/clipmap.vert.spv"
));
const CLIPMAP_FRAG_SPV_DEFAULT: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/clipmap.frag.default.spv"
));
const CLIPMAP_FRAG_SPV_BALANCED: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/clipmap.frag.balanced.spv"
));
const CLIPMAP_FRAG_SPV_LOW: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/clipmap.frag.low.spv"
));
const CLIPMAP_FRAG_SPV_COMPAT: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/terrain/clipmap.frag.compat.spv"
));

fn clipmap_frag_spv(variant: TerrainVariant) -> &'static [u8] {
    match variant {
        TerrainVariant::Default => CLIPMAP_FRAG_SPV_DEFAULT,
        TerrainVariant::Balanced => CLIPMAP_FRAG_SPV_BALANCED,
        TerrainVariant::Low => CLIPMAP_FRAG_SPV_LOW,
        TerrainVariant::Compat => CLIPMAP_FRAG_SPV_COMPAT,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DropletPush {
    batch_seed: u32,
    droplet_count: u32,
    map_size: u32,
    water_level_m: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TerrainPush {
    ring_origin_xz: [f32; 2],
    cell_size: f32,
    ring_index: u32,
    ring_half_extent: f32,
    morph_start: f32,
    _pad: [f32; 2],
}

pub struct TerrainSystem {
    heightmap_a: GpuImage,
    heightmap_b: GpuImage,
    normal_wear: GpuImage,
    noise_lut: GpuImage,
    sampler: vk::Sampler,
    repeat_sampler: vk::Sampler,
    /// Variant-selected sampler for bindings 16/17 (aniso 2 for balanced) or 13/14 (aniso 1
    /// for low). Unused in default/compat.
    alt_sampler: vk::Sampler,
    variant: TerrainVariant,

    pub ring_count: u32,
    pub base_cell_size_m: f32,
    world_size_m: f32,
    pub vertex_buffer: GpuBuffer,
    pub solid_index_buffer: GpuBuffer,
    pub solid_index_count: u32,
    pub ring_index_buffer: GpuBuffer,
    pub ring_index_count: u32,
    depth_prepass_pipeline: vk::Pipeline,

    pool: vk::DescriptorPool,
    heightmap_set_layout: vk::DescriptorSetLayout,
    heightmap_pipeline_layout: vk::PipelineLayout,
    heightmap_pipeline: vk::Pipeline,
    heightmap_set: vk::DescriptorSet,

    erode_set_layout: vk::DescriptorSetLayout,
    erode_pipeline_layout: vk::PipelineLayout,
    erode_pipeline: vk::Pipeline,
    erode_sets: [vk::DescriptorSet; 2],

    normal_set_layout: vk::DescriptorSetLayout,
    normal_pipeline_layout: vk::PipelineLayout,
    normal_pipeline: vk::Pipeline,
    normal_set: vk::DescriptorSet,

    draw_set_layout: vk::DescriptorSetLayout,
    draw_pipeline_layout: vk::PipelineLayout,
    pub draw_pipeline: vk::Pipeline,
    pub wireframe_pipeline: Option<vk::Pipeline>,
    draw_sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    hdr_format: vk::Format,
    depth_format: vk::Format,

    final_height_is_b: bool,
}

impl TerrainSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        frame_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        atmo_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        terrain_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
        hdr_format: vk::Format,
        depth_format: vk::Format,
        ring_count: u32,
        base_cell_size_m: f32,
        world_size_m: f32,
        pbr_albedo_view: vk::ImageView,
        pbr_norm_orm_view: vk::ImageView,
        pbr_sampler: vk::Sampler,
        variant: TerrainVariant,
        anisotropy_supported: bool,
        wireframe_supported: bool,
    ) -> Result<Self, EngineError> {
        let hm_extent = vk::Extent2D {
            width: HEIGHTMAP_RES,
            height: HEIGHTMAP_RES,
        };
        let hm_usage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC;

        let heightmap_a = GpuImage::new(
            device,
            allocator,
            budget,
            "terrain_heightmap_a",
            hm_extent,
            vk::Format::R32_SFLOAT,
            hm_usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Terrain,
        )?;
        let heightmap_b = GpuImage::new(
            device,
            allocator,
            budget,
            "terrain_heightmap_b",
            hm_extent,
            vk::Format::R32_SFLOAT,
            hm_usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Terrain,
        )?;
        let normal_wear = GpuImage::new(
            device,
            allocator,
            budget,
            "terrain_normal_wear",
            hm_extent,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Terrain,
        )?;
        let noise_lut = GpuImage::new(
            device,
            allocator,
            budget,
            "terrain_noise_lut",
            vk::Extent2D {
                width: NOISE_LUT_RES,
                height: NOISE_LUT_RES,
            },
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Terrain,
        )?;

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        let sampler = unsafe { device.create_sampler(&sampler_info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create terrain sampler failed: {e}")))?;

        let repeat_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT);
        let repeat_sampler =
            unsafe { device.create_sampler(&repeat_sampler_info, None) }.map_err(|e| {
                EngineError::Vulkan(format!("create terrain repeat sampler failed: {e}"))
            })?;

        // Variant sampler: aniso 2 for balanced (bindings 16/17), aniso 1 for low (bound on
        // 13/14 so both PBR arrays sample without anisotropy). Default/compat bind the main
        // aniso-8 sampler everywhere.
        let alt_aniso = match variant {
            TerrainVariant::Balanced => 2.0,
            _ => 1.0,
        };
        let alt_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .anisotropy_enable(anisotropy_supported && alt_aniso > 1.0)
            .max_anisotropy(if anisotropy_supported { alt_aniso } else { 1.0 })
            .min_lod(0.0)
            .max_lod(PBR_MIPS as f32);
        let alt_sampler = unsafe { device.create_sampler(&alt_sampler_info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create terrain alt sampler failed: {e}")))?;

        let (verts, solid_idx, ring_idx) = build_clipmap_mesh(RING_GRID_HALF, INNER_HOLE_HALF);
        let vertex_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "clipmap_vertices",
            std::mem::size_of_val(verts.as_slice()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            VramCategory::Terrain,
        )?;
        let solid_index_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "clipmap_solid_indices",
            std::mem::size_of_val(solid_idx.as_slice()) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            VramCategory::Terrain,
        )?;
        let ring_index_buffer = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "clipmap_ring_indices",
            std::mem::size_of_val(ring_idx.as_slice()) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            VramCategory::Terrain,
        )?;

        let mut vertex_buffer = vertex_buffer;
        let mut solid_index_buffer = solid_index_buffer;
        let mut ring_index_buffer = ring_index_buffer;
        vertex_buffer.write_slice(&verts)?;
        solid_index_buffer.write_slice(&solid_idx)?;
        ring_index_buffer.write_slice(&ring_idx)?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 20,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 12,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 46,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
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
        .map_err(|e| EngineError::Vulkan(format!("create terrain desc pool failed: {e}")))?;

        let heightmap_set_layout = create_set_layout(
            device,
            &[
                binding(
                    0,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    2,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let heightmap_pipeline_layout = create_pipe_layout(device, heightmap_set_layout, &[])?;
        let heightmap_pipeline =
            create_compute_pipeline(device, heightmap_pipeline_layout, HEIGHTMAP_COMP_SPV)?;

        let erode_set_layout = create_set_layout(
            device,
            &[
                binding(
                    0,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    1,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    2,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let erode_pipeline_layout = create_pipe_layout(device, erode_set_layout, &[])?;
        let erode_pipeline =
            create_compute_pipeline(device, erode_pipeline_layout, ERODE_COMP_SPV)?;

        let normal_set_layout = create_set_layout(
            device,
            &[
                binding(
                    0,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    1,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    2,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let normal_pipeline_layout = create_pipe_layout(device, normal_set_layout, &[])?;
        let normal_pipeline =
            create_compute_pipeline(device, normal_pipeline_layout, NORMAL_WEAR_COMP_SPV)?;

        let draw_set_layout = create_set_layout(
            device,
            &[
                binding(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    1,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    2,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    3,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    4,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    5,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    6,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    7,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    8,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    9,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    10,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    11,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    12,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    13,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    14,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    15,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    16,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    17,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
            ],
        )?;
        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: std::mem::size_of::<TerrainPush>() as u32,
        }];
        let draw_pipeline_layout = create_pipe_layout(device, draw_set_layout, &push_ranges)?;
        let draw_pipeline = create_clipmap_pipeline(
            device,
            draw_pipeline_layout,
            CLIPMAP_VERT_SPV,
            clipmap_frag_spv(variant),
            hdr_format,
            depth_format,
            vk::PolygonMode::FILL,
        )?;
        let wireframe_pipeline = if wireframe_supported {
            Some(create_clipmap_pipeline(
                device,
                draw_pipeline_layout,
                CLIPMAP_VERT_SPV,
                clipmap_frag_spv(variant),
                hdr_format,
                depth_format,
                vk::PolygonMode::LINE,
            )?)
        } else {
            None
        };
        let depth_prepass_pipeline = create_depth_prepass_pipeline(
            device,
            draw_pipeline_layout,
            CLIPMAP_VERT_SPV,
            depth_format,
        )?;

        let heightmap_set = alloc_set(device, pool, heightmap_set_layout)?;
        let erode_sets = [
            alloc_set(device, pool, erode_set_layout)?,
            alloc_set(device, pool, erode_set_layout)?,
        ];
        let normal_set = alloc_set(device, pool, normal_set_layout)?;
        let draw_sets = [
            alloc_set(device, pool, draw_set_layout)?,
            alloc_set(device, pool, draw_set_layout)?,
        ];

        let sys = Self {
            heightmap_a,
            heightmap_b,
            normal_wear,
            noise_lut,
            sampler,
            repeat_sampler,
            alt_sampler,
            variant,
            vertex_buffer,
            solid_index_buffer,
            solid_index_count: solid_idx.len() as u32,
            ring_index_buffer,
            ring_index_count: ring_idx.len() as u32,
            pool,
            heightmap_set_layout,
            heightmap_pipeline_layout,
            heightmap_pipeline,
            heightmap_set,
            erode_set_layout,
            erode_pipeline_layout,
            erode_pipeline,
            erode_sets,
            normal_set_layout,
            normal_pipeline_layout,
            normal_pipeline,
            normal_set,
            draw_set_layout,
            draw_pipeline_layout,
            draw_pipeline,
            wireframe_pipeline,
            depth_prepass_pipeline,
            draw_sets,
            hdr_format,
            depth_format,
            final_height_is_b: false,
            ring_count,
            base_cell_size_m,
            world_size_m,
        };

        sys.write_descriptors(
            device,
            frame_ubos,
            atmo_ubos,
            terrain_ubos,
            transmittance_view,
            sky_view_view,
            sky_sampler,
            pbr_albedo_view,
            pbr_norm_orm_view,
            pbr_sampler,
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
        transmittance_view: vk::ImageView,
        sky_view_view: vk::ImageView,
        sky_sampler: vk::Sampler,
        pbr_albedo_view: vk::ImageView,
        pbr_norm_orm_view: vk::ImageView,
        pbr_sampler: vk::Sampler,
    ) {
        let t_ubo_0 = [vk::DescriptorBufferInfo::default()
            .buffer(terrain_ubos[0].buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let hm_a_store = [vk::DescriptorImageInfo::default()
            .image_view(self.heightmap_a.view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let hm_b_store = [vk::DescriptorImageInfo::default()
            .image_view(self.heightmap_b.view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let nw_store = [vk::DescriptorImageInfo::default()
            .image_view(self.normal_wear.view)
            .image_layout(vk::ImageLayout::GENERAL)];

        let writes_init = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.heightmap_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_a_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.heightmap_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&t_ubo_0),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[0])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_a_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[0])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_b_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[0])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&t_ubo_0),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[1])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_b_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[1])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_a_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.erode_sets[1])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&t_ubo_0),
            vk::WriteDescriptorSet::default()
                .dst_set(self.normal_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&hm_a_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.normal_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&nw_store),
            vk::WriteDescriptorSet::default()
                .dst_set(self.normal_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&t_ubo_0),
        ];
        unsafe { device.update_descriptor_sets(&writes_init, &[]) };

        let hm_sample = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(self.heightmap_a.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let nw_sample = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(self.normal_wear.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let trans_sample = [vk::DescriptorImageInfo::default()
            .sampler(sky_sampler)
            .image_view(transmittance_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let sky_sample = [vk::DescriptorImageInfo::default()
            .sampler(sky_sampler)
            .image_view(sky_view_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let noise_lut_sample = [vk::DescriptorImageInfo::default()
            .sampler(self.repeat_sampler)
            .image_view(self.noise_lut.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let main_pbr_sampler = if self.variant == TerrainVariant::Low {
            self.alt_sampler
        } else {
            pbr_sampler
        };
        let alt_bind_sampler = match self.variant {
            TerrainVariant::Balanced | TerrainVariant::Low => self.alt_sampler,
            _ => pbr_sampler,
        };
        let pbr_albedo_sample = [vk::DescriptorImageInfo::default()
            .sampler(main_pbr_sampler)
            .image_view(pbr_albedo_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let pbr_norm_orm_sample = [vk::DescriptorImageInfo::default()
            .sampler(main_pbr_sampler)
            .image_view(pbr_norm_orm_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let pbr_albedo_lo_sample = [vk::DescriptorImageInfo::default()
            .sampler(alt_bind_sampler)
            .image_view(pbr_albedo_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let pbr_norm_orm_lo_sample = [vk::DescriptorImageInfo::default()
            .sampler(alt_bind_sampler)
            .image_view(pbr_norm_orm_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];

        for i in 0..FRAMES_IN_FLIGHT {
            let f_buf = [vk::DescriptorBufferInfo::default()
                .buffer(frame_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let a_buf = [vk::DescriptorBufferInfo::default()
                .buffer(atmo_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let t_buf = [vk::DescriptorBufferInfo::default()
                .buffer(terrain_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];

            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&f_buf),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&a_buf),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&t_buf),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&hm_sample),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&nw_sample),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(5)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&trans_sample),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(6)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&sky_sample),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(12)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&noise_lut_sample),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(13)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&pbr_albedo_sample),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(14)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&pbr_norm_orm_sample),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(16)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&pbr_albedo_lo_sample),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(17)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&pbr_norm_orm_lo_sample),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
    }

    /// Runs one-time GPU heightmap generation, hybrid GPU hydraulic droplet erosion (Beyer 2015),
    /// thermal talus erosion, normal/wear bake, and a single startup readback.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_and_readback_heights(
        &mut self,
        device: &ash::Device,
        queue: vk::Queue,
        command_pool: vk::CommandPool,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        erosion_iterations: u32,
        world_seed: u64,
        water_level_m: f32,
    ) -> Result<TerrainHeightField, EngineError> {
        let byte_count = (HEIGHTMAP_RES as u64) * (HEIGHTMAP_RES as u64) * 4;
        let mut readback = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "terrain_height_readback_staging",
            byte_count,
            vk::BufferUsageFlags::TRANSFER_DST,
            VramCategory::Misc,
        )?;
        let mut pre_readback = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "terrain_height_pre_erosion_staging",
            byte_count,
            vk::BufferUsageFlags::TRANSFER_DST,
            VramCategory::Misc,
        )?;
        // Temporary 16 MiB fixed-point height + delta buffers for deterministic atomic hydraulic
        // droplet erosion (destroyed after bake).
        let mut droplet_buf = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "terrain_droplet_fixed_tmp",
            byte_count,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            VramCategory::Misc,
        )?;
        let mut droplet_delta_buf = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "terrain_droplet_delta_tmp",
            byte_count,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            VramCategory::Misc,
        )?;

        let sync_set_layout = create_set_layout(
            device,
            &[
                binding(
                    0,
                    vk::DescriptorType::STORAGE_IMAGE,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    1,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    2,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let sync_pipe_layout = create_pipe_layout(
            device,
            sync_set_layout,
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 4,
            }],
        )?;
        let sync_pipe = create_compute_pipeline(device, sync_pipe_layout, DROPLET_SYNC_COMP_SPV)?;

        let drop_set_layout = create_set_layout(
            device,
            &[
                binding(
                    0,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                binding(
                    1,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )?;
        let drop_pipe_layout = create_pipe_layout(
            device,
            drop_set_layout,
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: std::mem::size_of::<DropletPush>() as u32,
            }],
        )?;
        let drop_pipe = create_compute_pipeline(device, drop_pipe_layout, DROPLET_ERODE_COMP_SPV)?;

        let tmp_pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 2,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 6,
            },
        ];
        let tmp_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(4)
                    .pool_sizes(&tmp_pool_sizes),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create droplet desc pool failed: {e}")))?;
        let sync_set = alloc_set(device, tmp_pool, sync_set_layout)?;
        let drop_set = alloc_set(device, tmp_pool, drop_set_layout)?;
        let sync_img_info = [vk::DescriptorImageInfo::default()
            .image_view(self.heightmap_a.view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let drop_buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(droplet_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let delta_buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(droplet_delta_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let tmp_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(sync_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&sync_img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(sync_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&drop_buf_info),
            vk::WriteDescriptorSet::default()
                .dst_set(sync_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&delta_buf_info),
            vk::WriteDescriptorSet::default()
                .dst_set(drop_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&drop_buf_info),
            vk::WriteDescriptorSet::default()
                .dst_set(drop_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&delta_buf_info),
        ];
        unsafe { device.update_descriptor_sets(&tmp_writes, &[]) };
        let noise_bytes = build_terrain_noise_lut();
        let mut noise_staging = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "terrain_noise_lut_staging",
            noise_bytes.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            VramCategory::Misc,
        )?;
        noise_staging.write_slice(&noise_bytes)?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| EngineError::Vulkan(format!("alloc init cmd failed: {e}")))?[0];

        unsafe {
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| EngineError::Vulkan(format!("begin init cmd failed: {e}")))?;
        }

        let groups = HEIGHTMAP_RES.div_ceil(8);
        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_a.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_b.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        cmd_image_barrier(
            device,
            cmd,
            self.normal_wear.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        cmd_image_barrier(
            device,
            cmd,
            self.noise_lut.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let noise_region = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: NOISE_LUT_RES,
                height: NOISE_LUT_RES,
                depth: 1,
            })];
        unsafe {
            device.cmd_copy_buffer_to_image(
                cmd,
                noise_staging.buffer,
                self.noise_lut.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &noise_region,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.noise_lut.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.heightmap_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.heightmap_pipeline_layout,
                0,
                &[self.heightmap_set],
                &[],
            );
            device.cmd_dispatch(cmd, groups, groups, 1);
        }

        // Capture pre-erosion heightmap snapshot for stats logging.
        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_a.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        let pre_region = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: HEIGHTMAP_RES,
                height: HEIGHTMAP_RES,
                depth: 1,
            })];
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd,
                self.heightmap_a.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                pre_readback.buffer,
                &pre_region,
            );
        }
        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_a.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ,
        );
        let dir_to_buf: u32 = 0;
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, sync_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                sync_pipe_layout,
                0,
                &[sync_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                sync_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&dir_to_buf),
            );
            device.cmd_dispatch(cmd, groups, groups, 1);
        }

        let buf_barrier = |src_access: vk::AccessFlags2, dst_access: vk::AccessFlags2| {
            let mem = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(src_access)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(dst_access)];
            unsafe {
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&mem),
                );
            }
        };
        buf_barrier(
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );

        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, drop_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                drop_pipe_layout,
                0,
                &[drop_set],
                &[],
            );
        }
        let init_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| EngineError::Vulkan(format!("create init fence failed: {e}")))?;

        const DROPLET_BATCHES: u32 = 100;
        const DROPLETS_PER_BATCH: u32 = 4_000;
        // One submit with all 100 batches can run long enough on a low water level (every
        // droplet completes its full path instead of exiting below the water line) to trip the
        // driver watchdog and lose the device. Chunked submits keep each one far below it.
        const BATCHES_PER_SUBMIT: u32 = 5;
        let base_seed = (world_seed as u32) ^ ((world_seed >> 32) as u32).wrapping_mul(0x9E37_79B9);
        let dir_apply_delta: u32 = 2;
        for batch in 0..DROPLET_BATCHES {
            let batch_seed =
                base_seed.wrapping_add(batch.wrapping_add(1).wrapping_mul(0x85EB_CA6B));
            let push = DropletPush {
                batch_seed,
                droplet_count: DROPLETS_PER_BATCH,
                map_size: HEIGHTMAP_RES,
                water_level_m,
            };
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, drop_pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    drop_pipe_layout,
                    0,
                    &[drop_set],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    drop_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_dispatch(cmd, DROPLETS_PER_BATCH.div_ceil(64), 1, 1);
            }
            buf_barrier(
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            // Apply accumulated batch deltas deterministically and zero delta buffer.
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, sync_pipe);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    sync_pipe_layout,
                    0,
                    &[sync_set],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    sync_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&dir_apply_delta),
                );
                device.cmd_dispatch(cmd, groups, groups, 1);
            }
            buf_barrier(
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            if (batch + 1) % BATCHES_PER_SUBMIT == 0 || batch + 1 == DROPLET_BATCHES {
                unsafe {
                    device.end_command_buffer(cmd).map_err(|e| {
                        EngineError::Vulkan(format!("end erosion chunk failed: {e}"))
                    })?;
                    let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                    let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
                    device
                        .queue_submit2(queue, &submit, init_fence)
                        .map_err(|e| {
                            EngineError::Vulkan(format!("erosion chunk submit failed: {e}"))
                        })?;
                    device
                        .wait_for_fences(&[init_fence], true, u64::MAX)
                        .map_err(|e| {
                            EngineError::Vulkan(format!("erosion chunk fence failed: {e}"))
                        })?;
                    device.reset_fences(&[init_fence]).map_err(|e| {
                        EngineError::Vulkan(format!("erosion chunk reset fence failed: {e}"))
                    })?;
                    device
                        .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                        .map_err(|e| {
                            EngineError::Vulkan(format!("erosion chunk reset cmd failed: {e}"))
                        })?;
                    device
                        .begin_command_buffer(
                            cmd,
                            &vk::CommandBufferBeginInfo::default()
                                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                        )
                        .map_err(|e| {
                            EngineError::Vulkan(format!("erosion chunk begin cmd failed: {e}"))
                        })?;
                }
            }
        }

        let dir_to_img: u32 = 1;
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, sync_pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                sync_pipe_layout,
                0,
                &[sync_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                sync_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&dir_to_img),
            );
            device.cmd_dispatch(cmd, groups, groups, 1);
        }

        let mut src_is_a = true;
        // Run 28 thermal talus iterations so hydraulic gullies stay crisp.
        let thermal_iters = erosion_iterations.min(28);
        let iters = if thermal_iters.is_multiple_of(2) {
            thermal_iters
        } else {
            thermal_iters + 1
        };

        for _ in 0..iters {
            let (src_img, dst_img, set_idx) = if src_is_a {
                (self.heightmap_a.image, self.heightmap_b.image, 0)
            } else {
                (self.heightmap_b.image, self.heightmap_a.image, 1)
            };
            cmd_image_barrier(
                device,
                cmd,
                src_img,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            );
            cmd_image_barrier(
                device,
                cmd,
                dst_img,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.erode_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.erode_pipeline_layout,
                    0,
                    &[self.erode_sets[set_idx]],
                    &[],
                );
                device.cmd_dispatch(cmd, groups, groups, 1);
            }
            src_is_a = !src_is_a;
        }
        self.final_height_is_b = !src_is_a;

        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_a.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ,
        );
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.normal_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.normal_pipeline_layout,
                0,
                &[self.normal_set],
                &[],
            );
            device.cmd_dispatch(cmd, groups, groups, 1);
        }

        // Copy heightmap_a to staging buffer for one-time CPU readback.
        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_a.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        let region = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: HEIGHTMAP_RES,
                height: HEIGHTMAP_RES,
                depth: 1,
            })];
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd,
                self.heightmap_a.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                &region,
            );
        }

        cmd_image_barrier(
            device,
            cmd,
            self.heightmap_a.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
            vk::PipelineStageFlags2::VERTEX_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        cmd_image_barrier(
            device,
            cmd,
            self.normal_wear.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );

        unsafe {
            device
                .end_command_buffer(cmd)
                .map_err(|e| EngineError::Vulkan(format!("end init cmd failed: {e}")))?;
            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
            device
                .queue_submit2(queue, &submit, init_fence)
                .map_err(|e| EngineError::Vulkan(format!("init queue_submit2 failed: {e}")))?;
            device
                .wait_for_fences(&[init_fence], true, u64::MAX)
                .map_err(|e| EngineError::Vulkan(format!("wait init fence failed: {e}")))?;
            device.destroy_fence(init_fence, None);
            device.free_command_buffers(command_pool, &[cmd]);
        }

        let pre_samples: Vec<f32> =
            pre_readback.read_slice_f32((HEIGHTMAP_RES * HEIGHTMAP_RES) as usize)?;
        let samples: Vec<f32> =
            readback.read_slice_f32((HEIGHTMAP_RES * HEIGHTMAP_RES) as usize)?;
        let (pre_max_h, pre_max_diff) =
            compute_heightmap_stats(&pre_samples, HEIGHTMAP_RES as usize);
        let (post_max_h, post_max_diff) = compute_heightmap_stats(&samples, HEIGHTMAP_RES as usize);
        log::info!(
            "Terrain heightmap stats — pre-erosion: max_h={pre_max_h:.2} m, max_neighbor_diff={pre_max_diff:.2} m | post-erosion: max_h={post_max_h:.2} m, max_neighbor_diff={post_max_diff:.2} m"
        );
        unsafe {
            device.destroy_pipeline(drop_pipe, None);
            device.destroy_pipeline_layout(drop_pipe_layout, None);
            device.destroy_descriptor_set_layout(drop_set_layout, None);
            device.destroy_pipeline(sync_pipe, None);
            device.destroy_pipeline_layout(sync_pipe_layout, None);
            device.destroy_descriptor_set_layout(sync_set_layout, None);
            device.destroy_descriptor_pool(tmp_pool, None);
        }
        droplet_delta_buf.destroy(device, allocator, budget);
        droplet_buf.destroy(device, allocator, budget);
        noise_staging.destroy(device, allocator, budget);
        pre_readback.destroy(device, allocator, budget);
        readback.destroy(device, allocator, budget);

        Ok(TerrainHeightField::from_samples(
            HEIGHTMAP_RES,
            self.world_size_m,
            samples,
        ))
    }

    pub fn heightmap_view(&self) -> vk::ImageView {
        self.heightmap_a.view
    }

    pub fn normal_wear_view(&self) -> vk::ImageView {
        self.normal_wear.view
    }

    pub fn sampler(&self) -> vk::Sampler {
        self.sampler
    }

    pub fn variant(&self) -> TerrainVariant {
        self.variant
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_phase2a_resources(
        &self,
        device: &ash::Device,
        shadow_ubos: &[GpuBuffer; FRAMES_IN_FLIGHT],
        csm_view: vk::ImageView,
        csm_sampler: vk::Sampler,
        ao_view: vk::ImageView,
        froxel_view: vk::ImageView,
        post_sampler: vk::Sampler,
        sky_sh_buffer: vk::Buffer,
    ) {
        let csm_info = [vk::DescriptorImageInfo::default()
            .sampler(csm_sampler)
            .image_view(csm_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let ao_info = [vk::DescriptorImageInfo::default()
            .sampler(post_sampler)
            .image_view(ao_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let frox_info = [vk::DescriptorImageInfo::default()
            .sampler(post_sampler)
            .image_view(froxel_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let sh_buf = [vk::DescriptorBufferInfo::default()
            .buffer(sky_sh_buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        for i in 0..FRAMES_IN_FLIGHT {
            let s_buf = [vk::DescriptorBufferInfo::default()
                .buffer(shadow_ubos[i].buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(7)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&s_buf),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(8)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&csm_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(9)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&ao_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(10)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&frox_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.draw_sets[i])
                    .dst_binding(15)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&sh_buf),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
    }

    pub fn attach_cloud_weather(
        &self,
        device: &ash::Device,
        weather_view: vk::ImageView,
        weather_sampler: vk::Sampler,
    ) {
        let info = [vk::DescriptorImageInfo::default()
            .sampler(weather_sampler)
            .image_view(weather_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        for &set in &self.draw_sets {
            let writes = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(11)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&info)];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
    }

    pub fn update_ao_view(
        &self,
        device: &ash::Device,
        ao_view: vk::ImageView,
        post_sampler: vk::Sampler,
    ) {
        let ao_info = [vk::DescriptorImageInfo::default()
            .sampler(post_sampler)
            .image_view(ao_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        for &set in &self.draw_sets {
            let writes = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(9)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ao_info)];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_depth_prepass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        depth_image: &GpuImage,
        camera_xz: [f32; 2],
        draw_enabled: bool,
    ) {
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(depth_image.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            });
        let rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: depth_image.extent,
            })
            .layer_count(1)
            .depth_attachment(&depth_att);
        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: depth_image.extent.width as f32,
            height: depth_image.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: depth_image.extent,
        }];

        unsafe {
            device.cmd_begin_rendering(cmd, &rendering);
            device.cmd_set_viewport(cmd, 0, &viewport);
            device.cmd_set_scissor(cmd, 0, &scissor);
            if draw_enabled {
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.depth_prepass_pipeline,
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.draw_pipeline_layout,
                    0,
                    &[self.draw_sets[frame_idx]],
                    &[],
                );
                self.draw_clipmap_rings(device, cmd, camera_xz);
            }
            device.cmd_end_rendering(cmd);
        }
    }

    fn draw_clipmap_rings(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        camera_xz: [f32; 2],
    ) {
        unsafe {
            device.cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer.buffer], &[0]);
            for ring in 0..self.ring_count {
                let cell_size = self.base_cell_size_m * (1u32 << ring) as f32;
                let snap = cell_size * 2.0;
                let origin_x = (camera_xz[0] / snap).floor() * snap;
                let origin_z = (camera_xz[1] / snap).floor() * snap;
                let half_ext = RING_GRID_HALF as f32 * cell_size;
                let morph_start = if ring + 1 == self.ring_count {
                    half_ext * 2.0
                } else {
                    half_ext * 0.80
                };
                let push = TerrainPush {
                    ring_origin_xz: [origin_x, origin_z],
                    cell_size,
                    ring_index: ring,
                    ring_half_extent: half_ext,
                    morph_start,
                    _pad: [0.0; 2],
                };
                device.cmd_push_constants(
                    cmd,
                    self.draw_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&push),
                );
                if ring == 0 {
                    device.cmd_bind_index_buffer(
                        cmd,
                        self.solid_index_buffer.buffer,
                        0,
                        vk::IndexType::UINT32,
                    );
                    device.cmd_draw_indexed(cmd, self.solid_index_count, 1, 0, 0, 0);
                } else {
                    device.cmd_bind_index_buffer(
                        cmd,
                        self.ring_index_buffer.buffer,
                        0,
                        vk::IndexType::UINT32,
                    );
                    device.cmd_draw_indexed(cmd, self.ring_index_count, 1, 0, 0, 0);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_terrain(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        hdr_image: &GpuImage,
        depth_image: &GpuImage,
        camera_xz: [f32; 2],
        draw_enabled: bool,
        wireframe: bool,
    ) {
        let color_att = [vk::RenderingAttachmentInfo::default()
            .image_view(hdr_image.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            })];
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

        unsafe {
            device.cmd_begin_rendering(cmd, &rendering);
            device.cmd_set_viewport(cmd, 0, &viewport);
            device.cmd_set_scissor(cmd, 0, &scissor);

            if draw_enabled {
                let pipeline = if wireframe {
                    self.wireframe_pipeline.unwrap_or(self.draw_pipeline)
                } else {
                    self.draw_pipeline
                };
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.draw_pipeline_layout,
                    0,
                    &[self.draw_sets[frame_idx]],
                    &[],
                );
                device.cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer.buffer], &[0]);

                for ring in 0..self.ring_count {
                    let cell_size = self.base_cell_size_m * (1u32 << ring) as f32;
                    let snap = cell_size * 2.0;
                    let origin_x = (camera_xz[0] / snap).floor() * snap;
                    let origin_z = (camera_xz[1] / snap).floor() * snap;
                    let half_ext = RING_GRID_HALF as f32 * cell_size;
                    let morph_start = if ring + 1 == self.ring_count {
                        half_ext * 2.0
                    } else {
                        half_ext * 0.80
                    };
                    let push = TerrainPush {
                        ring_origin_xz: [origin_x, origin_z],
                        cell_size,
                        ring_index: ring,
                        ring_half_extent: half_ext,
                        morph_start,
                        _pad: [0.0; 2],
                    };
                    device.cmd_push_constants(
                        cmd,
                        self.draw_pipeline_layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    if ring == 0 {
                        device.cmd_bind_index_buffer(
                            cmd,
                            self.solid_index_buffer.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        device.cmd_draw_indexed(cmd, self.solid_index_count, 1, 0, 0, 0);
                    } else {
                        device.cmd_bind_index_buffer(
                            cmd,
                            self.ring_index_buffer.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        device.cmd_draw_indexed(cmd, self.ring_index_count, 1, 0, 0, 0);
                    }
                }
            }

            device.cmd_end_rendering(cmd);
        }
    }

    pub fn create_draw_pipeline_from_spv(
        &self,
        device: &ash::Device,
        vert_spv: &[u8],
        frag_spv: &[u8],
    ) -> Result<vk::Pipeline, EngineError> {
        create_clipmap_pipeline(
            device,
            self.draw_pipeline_layout,
            vert_spv,
            frag_spv,
            self.hdr_format,
            self.depth_format,
            vk::PolygonMode::FILL,
        )
    }

    pub fn swap_draw_pipeline(&mut self, new_pipeline: vk::Pipeline) -> vk::Pipeline {
        std::mem::replace(&mut self.draw_pipeline, new_pipeline)
    }

    pub fn create_wireframe_pipeline_from_spv(
        &self,
        device: &ash::Device,
        vert_spv: &[u8],
        frag_spv: &[u8],
    ) -> Result<vk::Pipeline, EngineError> {
        create_clipmap_pipeline(
            device,
            self.draw_pipeline_layout,
            vert_spv,
            frag_spv,
            self.hdr_format,
            self.depth_format,
            vk::PolygonMode::LINE,
        )
    }

    pub fn swap_wireframe_pipeline(&mut self, new_pipeline: vk::Pipeline) -> Option<vk::Pipeline> {
        self.wireframe_pipeline.replace(new_pipeline)
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        unsafe {
            device.destroy_pipeline(self.depth_prepass_pipeline, None);
            if let Some(wf) = self.wireframe_pipeline.take() {
                device.destroy_pipeline(wf, None);
            }
            device.destroy_pipeline(self.draw_pipeline, None);
            device.destroy_pipeline_layout(self.draw_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.draw_set_layout, None);

            device.destroy_pipeline(self.normal_pipeline, None);
            device.destroy_pipeline_layout(self.normal_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.normal_set_layout, None);

            device.destroy_pipeline(self.erode_pipeline, None);
            device.destroy_pipeline_layout(self.erode_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.erode_set_layout, None);

            device.destroy_pipeline(self.heightmap_pipeline, None);
            device.destroy_pipeline_layout(self.heightmap_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.heightmap_set_layout, None);

            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.alt_sampler, None);
            device.destroy_sampler(self.repeat_sampler, None);
            device.destroy_sampler(self.sampler, None);
        }
        self.ring_index_buffer.destroy(device, allocator, budget);
        self.solid_index_buffer.destroy(device, allocator, budget);
        self.vertex_buffer.destroy(device, allocator, budget);
        self.noise_lut.destroy(device, allocator, budget);
        self.normal_wear.destroy(device, allocator, budget);
        self.heightmap_b.destroy(device, allocator, budget);
        self.heightmap_a.destroy(device, allocator, budget);
    }
}

fn tile_hash21(ix: i32, iy: i32, period: i32, seed: u32) -> f32 {
    let px = ix.rem_euclid(period) as u32;
    let py = iy.rem_euclid(period) as u32;
    let mut h = px.wrapping_mul(374_761_393)
        ^ py.wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn tile_noise2d(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let x = u * period as f32;
    let y = v * period as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let n00 = tile_hash21(ix, iy, period, seed);
    let n10 = tile_hash21(ix + 1, iy, period, seed);
    let n01 = tile_hash21(ix, iy + 1, period, seed);
    let n11 = tile_hash21(ix + 1, iy + 1, period, seed);
    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    nx0 + (nx1 - nx0) * sy
}

fn build_terrain_noise_lut() -> Vec<u8> {
    let res = NOISE_LUT_RES as usize;
    let mut data = Vec::with_capacity(res * res * 4);
    for y in 0..res {
        let v = y as f32 / res as f32;
        for x in 0..res {
            let u = x as f32 / res as f32;

            // R: 3-octave tileable fbm3 (base freq 8).
            let mut r = 0.0_f32;
            let mut amp = 0.5_f32;
            let mut freq = 8;
            for oct in 0..3 {
                r += amp * tile_noise2d(u, v, freq, 17 + oct * 31);
                freq *= 2;
                amp *= 0.5;
            }
            r = (r / 0.875).clamp(0.0, 1.0);

            // G: 3-octave tileable ridged_fbm3 (base freq 8).
            let mut g = 0.0_f32;
            let mut r_amp = 0.55_f32;
            let mut r_freq = 8;
            let mut r_norm = 0.0_f32;
            for oct in 0..3 {
                let n = 1.0 - (tile_noise2d(u, v, r_freq, 101 + oct * 47) * 2.0 - 1.0).abs();
                g += n * n * r_amp;
                r_norm += r_amp;
                r_freq *= 2;
                r_amp *= 0.48;
            }
            g = (g / r_norm).clamp(0.0, 1.0);

            // B: tileable high-freq mineral grain (freq 32 + 64).
            let b = (tile_noise2d(u, v, 32, 211) * 0.6 + tile_noise2d(u, v, 64, 307) * 0.4)
                .clamp(0.0, 1.0);

            // A: 2-octave smooth macro fbm (base freq 4).
            let a = (tile_noise2d(u, v, 4, 409) * 0.667 + tile_noise2d(u, v, 8, 521) * 0.333)
                .clamp(0.0, 1.0);

            data.push((r * 255.0) as u8);
            data.push((g * 255.0) as u8);
            data.push((b * 255.0) as u8);
            data.push((a * 255.0) as u8);
        }
    }
    data
}

fn build_clipmap_mesh(half: i32, hole_half: i32) -> (Vec<[f32; 2]>, Vec<u32>, Vec<u32>) {
    let side = (half * 2 + 1) as usize;
    let mut verts = Vec::with_capacity(side * side);
    for z in -half..=half {
        for x in -half..=half {
            verts.push([x as f32, z as f32]);
        }
    }

    let cells = (half * 2) as usize;
    let mut solid = Vec::with_capacity(cells * cells * 6);
    let mut ring = Vec::with_capacity(cells * cells * 6);
    for z in -half..half {
        for x in -half..half {
            let i00 = ((z + half) as usize * side + (x + half) as usize) as u32;
            let i10 = i00 + 1;
            let i01 = i00 + side as u32;
            let i11 = i01 + 1;
            let tris = if (x + z) & 1 == 0 {
                [i00, i01, i10, i10, i01, i11]
            } else {
                [i00, i01, i11, i00, i11, i10]
            };
            solid.extend_from_slice(&tris);

            let inside_hole = x >= -hole_half && x < hole_half && z >= -hole_half && z < hole_half;
            if !inside_hole {
                ring.extend_from_slice(&tris);
            }
        }
    }
    (verts, solid, ring)
}

fn create_clipmap_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert_spv: &[u8],
    frag_spv: &[u8],
    color_format: vk::Format,
    depth_format: vk::Format,
    polygon_mode: vk::PolygonMode,
) -> Result<vk::Pipeline, EngineError> {
    let vert_module = create_shader_module(device, vert_spv)?;
    let frag_module = create_shader_module(device, frag_spv)?;

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_module)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_module)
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
    let is_wire = polygon_mode == vk::PolygonMode::LINE;
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(polygon_mode)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0)
        .depth_bias_enable(is_wire)
        .depth_bias_constant_factor(if is_wire { 2.0 } else { 0.0 })
        .depth_bias_slope_factor(if is_wire { 1.0 } else { 0.0 });
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(if is_wire {
            vk::CompareOp::GREATER_OR_EQUAL
        } else {
            vk::CompareOp::EQUAL
        });
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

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
        device.destroy_shader_module(vert_module, None);
        device.destroy_shader_module(frag_module, None);
    }
    result
        .map(|p| p[0])
        .map_err(|(_, e)| EngineError::Vulkan(format!("create clipmap pipeline failed: {e}")))
}

fn create_depth_prepass_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert_spv: &[u8],
    depth_format: vk::Format,
) -> Result<vk::Pipeline, EngineError> {
    let vert_module = create_shader_module(device, vert_spv)?;
    let stages = [vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(vert_module)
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
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default();
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().depth_attachment_format(depth_format);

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
    unsafe { device.destroy_shader_module(vert_module, None) };
    result
        .map(|p| p[0])
        .map_err(|(_, e)| EngineError::Vulkan(format!("create depth prepass pipeline failed: {e}")))
}

fn binding(
    idx: u32,
    ty: vk::DescriptorType,
    stage_flags: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(idx)
        .descriptor_type(ty)
        .descriptor_count(1)
        .stage_flags(stage_flags)
}

fn create_set_layout(
    device: &ash::Device,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
) -> Result<vk::DescriptorSetLayout, EngineError> {
    unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create terrain set layout failed: {e}")))
}

fn create_pipe_layout(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
    push_ranges: &[vk::PushConstantRange],
) -> Result<vk::PipelineLayout, EngineError> {
    let layouts = [set_layout];
    unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts)
                .push_constant_ranges(push_ranges),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create terrain pipe layout failed: {e}")))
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
    .map_err(|e| EngineError::Vulkan(format!("alloc terrain desc set failed: {e}")))
}

fn compute_heightmap_stats(samples: &[f32], res: usize) -> (f32, f32) {
    let mut max_h = f32::NEG_INFINITY;
    let mut max_diff = 0.0_f32;
    for y in 0..res {
        let row = y * res;
        for x in 0..res {
            let h = samples[row + x];
            if h > max_h {
                max_h = h;
            }
            if x + 1 < res {
                let d = (samples[row + x + 1] - h).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
            if y + 1 < res {
                let d = (samples[row + res + x] - h).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
        }
    }
    (max_h, max_diff)
}
