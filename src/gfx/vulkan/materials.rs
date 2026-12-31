//! Startup GPU procedural 1024x1024 8-layer PBR material array baker with 11 mipmaps & 8x anisotropy.
//! Layers:
//! - 0: Fractured Nordic granite
//! - 1: Alpine tundra turf
//! - 2: Shoreline shingle & talus scree
//! - 3: Scaly spruce bark
//! - 4: Conifer forest floor (fallen needles & twigs)
//! - 5: Wind-sculpted alpine snow & glacier
//! - 6: Wet coastal slate
//! - 7: Alpine heather & dry sedge

use std::path::{Path, PathBuf};

use ash::vk;
use gpu_allocator::vulkan::Allocator;
use image::imageops::FilterType;
use image::{GrayImage, RgbImage};

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::create_compute_pipeline;
use crate::gfx::vulkan::sync::cmd_image_barrier_range;

pub const PBR_TEX_RES: u32 = 2048;
pub const PBR_LAYERS: u32 = 8;
pub const PBR_MIPS: u32 = 12;
pub const CUSTOM_MATERIALS_DIR: &str = "assets/materials";

pub const LAYER_NAMES: [&str; PBR_LAYERS as usize] = [
    "0_granite",
    "1_tundra",
    "2_scree",
    "3_bark",
    "4_forest_floor",
    "5_snow",
    "6_slate",
    "7_heather",
];

const BAKE_PBR_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/materials/bake_pbr.comp.spv"
));
const BAKE_NORM_ORM_SPV: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/shaders/materials/bake_normal_orm.comp.spv"
));

pub struct MaterialLibrary {
    pub albedo_height: GpuImage,
    pub normal_orm: GpuImage,
    pub sampler: vk::Sampler,
}

impl MaterialLibrary {
    pub fn new(
        device: &ash::Device,
        queue: vk::Queue,
        command_pool: vk::CommandPool,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        anisotropy_supported: bool,
    ) -> Result<Self, EngineError> {
        let usage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let extent = vk::Extent2D {
            width: PBR_TEX_RES,
            height: PBR_TEX_RES,
        };
        let albedo_height = GpuImage::new_2d_array_mips(
            device,
            allocator,
            budget,
            "pbr_albedo_height_array",
            extent,
            PBR_LAYERS,
            PBR_MIPS,
            vk::Format::R8G8B8A8_UNORM,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Terrain,
        )?;
        let normal_orm = GpuImage::new_2d_array_mips(
            device,
            allocator,
            budget,
            "pbr_normal_orm_array",
            extent,
            PBR_LAYERS,
            PBR_MIPS,
            vk::Format::R8G8B8A8_UNORM,
            usage,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Terrain,
        )?;

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::REPEAT)
                    .anisotropy_enable(anisotropy_supported)
                    .max_anisotropy(if anisotropy_supported { 8.0 } else { 1.0 })
                    .min_lod(0.0)
                    .max_lod(PBR_MIPS as f32),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create pbr sampler failed: {e}")))?;

        bake_all_layers(
            device,
            queue,
            command_pool,
            allocator,
            budget,
            &albedo_height,
            &normal_orm,
        )?;

        Ok(Self {
            albedo_height,
            normal_orm,
            sampler,
        })
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        unsafe {
            device.destroy_sampler(self.sampler, None);
        }
        self.normal_orm.destroy(device, allocator, budget);
        self.albedo_height.destroy(device, allocator, budget);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextureSlot {
    Albedo,
    Height,
    Normal { flip_y: bool },
    Ao,
    Roughness,
}

fn classify_material_filename(path: &Path) -> Option<TextureSlot> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if !matches!(ext.as_str(), "png" | "jpg" | "jpeg") {
        return None;
    }
    let stem = path.file_stem()?.to_str()?.to_ascii_lowercase();
    let flip_y = stem.contains("dx") || stem.contains("directx");

    if stem.contains("normal_gl")
        || stem.contains("nor_gl")
        || stem.contains("normalmap")
        || stem.contains("normal_dx")
        || stem.contains("nor_dx")
        || stem.contains("normal")
    {
        return Some(TextureSlot::Normal { flip_y });
    }
    if stem.contains("ambient_occlusion")
        || stem.contains("ambientocclusion")
        || stem.contains("occlusion")
        || stem == "ao"
        || stem.ends_with("_ao")
        || stem.contains("_ao_")
    {
        return Some(TextureSlot::Ao);
    }
    if stem.contains("roughness") || stem.contains("rough") {
        return Some(TextureSlot::Roughness);
    }
    if stem.contains("height")
        || stem.contains("displacement")
        || stem.contains("disp")
        || stem.contains("bump")
    {
        return Some(TextureSlot::Height);
    }
    if stem.contains("albedo")
        || stem.contains("basecolor")
        || stem.contains("base_color")
        || stem.contains("color")
        || stem.contains("diffuse")
        || stem.contains("diff")
    {
        return Some(TextureSlot::Albedo);
    }
    None
}

struct DiskLayerMaps {
    layer: u32,
    albedo_height_rgba: Option<Vec<u8>>,
    normal_orm_rgba: Option<Vec<u8>>,
}

fn load_rgb_resized(path: &Path, res: u32) -> Result<RgbImage, EngineError> {
    let img = image::open(path)
        .map_err(|e| EngineError::Vulkan(format!("load material {}: {e}", path.display())))?;
    let rgb = img.to_rgb8();
    if rgb.width() == res && rgb.height() == res {
        Ok(rgb)
    } else {
        Ok(image::imageops::resize(
            &rgb,
            res,
            res,
            FilterType::Triangle,
        ))
    }
}

fn load_gray_resized(path: &Path, res: u32) -> Result<GrayImage, EngineError> {
    let img = image::open(path)
        .map_err(|e| EngineError::Vulkan(format!("load material {}: {e}", path.display())))?;
    let luma = img.to_luma8();
    if luma.width() == res && luma.height() == res {
        Ok(luma)
    } else {
        Ok(image::imageops::resize(
            &luma,
            res,
            res,
            FilterType::Triangle,
        ))
    }
}

fn pack_albedo_height(albedo: Option<&RgbImage>, height: Option<&GrayImage>, res: u32) -> Vec<u8> {
    let mut out = vec![0u8; (res * res * 4) as usize];
    for y in 0..res {
        for x in 0..res {
            let idx = ((y * res + x) * 4) as usize;
            if let Some(a) = albedo {
                let p = a.get_pixel(x, y);
                out[idx] = p[0];
                out[idx + 1] = p[1];
                out[idx + 2] = p[2];
            } else {
                out[idx] = 128;
                out[idx + 1] = 128;
                out[idx + 2] = 128;
            }
            out[idx + 3] = height.map_or(128, |h| h.get_pixel(x, y)[0]);
        }
    }
    out
}

fn pack_normal_orm(
    normal: Option<&RgbImage>,
    flip_y: bool,
    ao: Option<&GrayImage>,
    roughness: Option<&GrayImage>,
    res: u32,
) -> Vec<u8> {
    let mut out = vec![0u8; (res * res * 4) as usize];
    for y in 0..res {
        for x in 0..res {
            let idx = ((y * res + x) * 4) as usize;
            if let Some(n) = normal {
                let p = n.get_pixel(x, y);
                out[idx] = p[0];
                out[idx + 1] = if flip_y { 255 - p[1] } else { p[1] };
            } else {
                out[idx] = 128;
                out[idx + 1] = 128;
            }
            out[idx + 2] = ao.map_or(255, |o| o.get_pixel(x, y)[0]);
            out[idx + 3] = roughness.map_or(204, |r| r.get_pixel(x, y)[0]);
        }
    }
    out
}

fn discover_disk_layers(root: &Path, res: u32) -> Vec<DiskLayerMaps> {
    let mut found = Vec::new();
    for (layer_idx, name) in LAYER_NAMES.iter().enumerate() {
        let dir = root.join(name);
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut albedo_path: Option<PathBuf> = None;
        let mut height_path: Option<PathBuf> = None;
        let mut normal_path: Option<(PathBuf, bool)> = None;
        let mut ao_path: Option<PathBuf> = None;
        let mut rough_path: Option<PathBuf> = None;

        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            match classify_material_filename(&path) {
                Some(TextureSlot::Albedo) if albedo_path.is_none() => albedo_path = Some(path),
                Some(TextureSlot::Height) if height_path.is_none() => height_path = Some(path),
                Some(TextureSlot::Normal { flip_y }) if normal_path.is_none() => {
                    normal_path = Some((path, flip_y))
                }
                Some(TextureSlot::Ao) if ao_path.is_none() => ao_path = Some(path),
                Some(TextureSlot::Roughness) if rough_path.is_none() => rough_path = Some(path),
                _ => {}
            }
        }

        if albedo_path.is_none()
            && height_path.is_none()
            && normal_path.is_none()
            && ao_path.is_none()
            && rough_path.is_none()
        {
            continue;
        }

        let albedo = albedo_path
            .as_deref()
            .and_then(|p| load_rgb_resized(p, res).ok());
        let height = height_path
            .as_deref()
            .and_then(|p| load_gray_resized(p, res).ok());
        let (normal, flip_y) = if let Some((ref p, fy)) = normal_path {
            (load_rgb_resized(p, res).ok(), fy)
        } else {
            (None, false)
        };
        let ao = ao_path
            .as_deref()
            .and_then(|p| load_gray_resized(p, res).ok());
        let rough = rough_path
            .as_deref()
            .and_then(|p| load_gray_resized(p, res).ok());

        let albedo_height_rgba = (albedo.is_some() || height.is_some())
            .then(|| pack_albedo_height(albedo.as_ref(), height.as_ref(), res));
        let normal_orm_rgba = (normal.is_some() || ao.is_some() || rough.is_some())
            .then(|| pack_normal_orm(normal.as_ref(), flip_y, ao.as_ref(), rough.as_ref(), res));

        if albedo_height_rgba.is_some() || normal_orm_rgba.is_some() {
            log::info!(
                "Loaded custom PBR material layer {layer_idx} ({name}): albedo_height={}, normal_orm={}",
                albedo_height_rgba.is_some(),
                normal_orm_rgba.is_some()
            );
            found.push(DiskLayerMaps {
                layer: layer_idx as u32,
                albedo_height_rgba,
                normal_orm_rgba,
            });
        }
    }
    found
}

fn bake_all_layers(
    device: &ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    allocator: &mut Allocator,
    budget: &mut VramBudgetTracker,
    albedo_height: &GpuImage,
    normal_orm: &GpuImage,
) -> Result<(), EngineError> {
    let disk_layers = discover_disk_layers(Path::new(CUSTOM_MATERIALS_DIR), PBR_TEX_RES);
    let mut staging_buffers: Vec<GpuBuffer> = Vec::new();
    let mut ah_uploads: Vec<(u32, vk::Buffer)> = Vec::new();
    let mut no_uploads: Vec<(u32, vk::Buffer)> = Vec::new();

    for dl in disk_layers {
        if let Some(bytes) = dl.albedo_height_rgba {
            let mut buf = GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "pbr_disk_ah_staging",
                bytes.len() as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                VramCategory::Terrain,
            )?;
            buf.write_slice(&bytes)?;
            ah_uploads.push((dl.layer, buf.buffer));
            staging_buffers.push(buf);
        }
        if let Some(bytes) = dl.normal_orm_rgba {
            let mut buf = GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "pbr_disk_no_staging",
                bytes.len() as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                VramCategory::Terrain,
            )?;
            buf.write_slice(&bytes)?;
            no_uploads.push((dl.layer, buf.buffer));
            staging_buffers.push(buf);
        }
    }
    let pool_sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::STORAGE_IMAGE,
        descriptor_count: 3,
    }];
    let pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(2)
                .pool_sizes(&pool_sizes),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create material bake pool failed: {e}")))?;

    let b0 = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let b1 = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];

    let layout_pbr = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&b0),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create bake_pbr layout failed: {e}")))?;
    let layout_norm = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&b1),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create bake_norm layout failed: {e}")))?;

    let pipe_layout_pbr = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&[layout_pbr]),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create bake_pbr pipe layout failed: {e}")))?;
    let pipe_layout_norm = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&[layout_norm]),
            None,
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("create bake_norm pipe layout failed: {e}")))?;

    let pipe_pbr = create_compute_pipeline(device, pipe_layout_pbr, BAKE_PBR_SPV)?;
    let pipe_norm = create_compute_pipeline(device, pipe_layout_norm, BAKE_NORM_ORM_SPV)?;

    let set_pbr = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&[layout_pbr]),
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("alloc bake_pbr set failed: {e}")))?[0];
    let set_norm = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&[layout_norm]),
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("alloc bake_norm set failed: {e}")))?[0];

    // Mip-0 array view for 2DArray compute storage writes.
    let ah_info = [vk::DescriptorImageInfo::default()
        .image_view(albedo_height.view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let no_info = [vk::DescriptorImageInfo::default()
        .image_view(normal_orm.view)
        .image_layout(vk::ImageLayout::GENERAL)];
    unsafe {
        device.update_descriptor_sets(
            &[
                vk::WriteDescriptorSet::default()
                    .dst_set(set_pbr)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&ah_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_norm)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&ah_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_norm)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&no_info),
            ],
            &[],
        );
    }

    let cmd = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("alloc material bake cmd failed: {e}")))?[0];

    unsafe {
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| EngineError::Vulkan(format!("begin material bake cmd failed: {e}")))?;

        cmd_image_barrier_range(
            device,
            cmd,
            albedo_height.image,
            vk::ImageAspectFlags::COLOR,
            0,
            PBR_MIPS,
            0,
            PBR_LAYERS,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe_pbr);
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipe_layout_pbr,
            0,
            &[set_pbr],
            &[],
        );
        let groups = PBR_TEX_RES.div_ceil(8);
        device.cmd_dispatch(cmd, groups, groups, PBR_LAYERS);

        if !ah_uploads.is_empty() {
            cmd_image_barrier_range(
                device,
                cmd,
                albedo_height.image,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                0,
                PBR_LAYERS,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            for &(layer, buffer) in &ah_uploads {
                copy_staging_to_layer(device, cmd, buffer, albedo_height.image, layer);
            }
            cmd_image_barrier_range(
                device,
                cmd,
                albedo_height.image,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                0,
                PBR_LAYERS,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            );
        } else {
            cmd_image_barrier_range(
                device,
                cmd,
                albedo_height.image,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                0,
                PBR_LAYERS,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            );
        }
        cmd_image_barrier_range(
            device,
            cmd,
            normal_orm.image,
            vk::ImageAspectFlags::COLOR,
            0,
            PBR_MIPS,
            0,
            PBR_LAYERS,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe_norm);
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipe_layout_norm,
            0,
            &[set_norm],
            &[],
        );
        device.cmd_dispatch(cmd, groups, groups, PBR_LAYERS);

        if !no_uploads.is_empty() {
            cmd_image_barrier_range(
                device,
                cmd,
                normal_orm.image,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                0,
                PBR_LAYERS,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            for &(layer, buffer) in &no_uploads {
                copy_staging_to_layer(device, cmd, buffer, normal_orm.image, layer);
            }
            cmd_image_barrier_range(
                device,
                cmd,
                normal_orm.image,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                0,
                PBR_LAYERS,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            );
        }

        generate_array_mipmaps(device, cmd, albedo_height.image);
        generate_array_mipmaps(device, cmd, normal_orm.image);

        device
            .end_command_buffer(cmd)
            .map_err(|e| EngineError::Vulkan(format!("end material bake cmd failed: {e}")))?;

        let submit = [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))];
        device
            .queue_submit(queue, &submit, vk::Fence::null())
            .map_err(|e| EngineError::Vulkan(format!("submit material bake failed: {e}")))?;
        device
            .queue_wait_idle(queue)
            .map_err(|e| EngineError::Vulkan(format!("wait material bake failed: {e}")))?;

        for mut buf in staging_buffers {
            buf.destroy(device, allocator, budget);
        }

        device.free_command_buffers(command_pool, &[cmd]);
        device.destroy_pipeline(pipe_norm, None);
        device.destroy_pipeline(pipe_pbr, None);
        device.destroy_pipeline_layout(pipe_layout_norm, None);
        device.destroy_pipeline_layout(pipe_layout_pbr, None);
        device.destroy_descriptor_set_layout(layout_norm, None);
        device.destroy_descriptor_set_layout(layout_pbr, None);
        device.destroy_descriptor_pool(pool, None);
    }
    Ok(())
}

unsafe fn generate_array_mipmaps(device: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image) {
    // Transition mip 0 GENERAL -> TRANSFER_SRC, mips 1..N GENERAL -> TRANSFER_DST.
    cmd_image_barrier_range(
        device,
        cmd,
        image,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
        0,
        PBR_LAYERS,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_STORAGE_READ,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_READ,
    );
    cmd_image_barrier_range(
        device,
        cmd,
        image,
        vk::ImageAspectFlags::COLOR,
        1,
        PBR_MIPS - 1,
        0,
        PBR_LAYERS,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_STORAGE_WRITE,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
    );

    let mut mip_w = PBR_TEX_RES as i32;
    let mut mip_h = PBR_TEX_RES as i32;
    for i in 1..PBR_MIPS {
        let next_w = (mip_w / 2).max(1);
        let next_h = (mip_h / 2).max(1);
        let blit = [vk::ImageBlit::default()
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: i - 1,
                base_array_layer: 0,
                layer_count: PBR_LAYERS,
            })
            .src_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: mip_w,
                    y: mip_h,
                    z: 1,
                },
            ])
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: i,
                base_array_layer: 0,
                layer_count: PBR_LAYERS,
            })
            .dst_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: next_w,
                    y: next_h,
                    z: 1,
                },
            ])];
        unsafe {
            device.cmd_blit_image(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &blit,
                vk::Filter::LINEAR,
            );
        }
        cmd_image_barrier_range(
            device,
            cmd,
            image,
            vk::ImageAspectFlags::COLOR,
            i - 1,
            1,
            0,
            PBR_LAYERS,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        );
        if i + 1 < PBR_MIPS {
            cmd_image_barrier_range(
                device,
                cmd,
                image,
                vk::ImageAspectFlags::COLOR,
                i,
                1,
                0,
                PBR_LAYERS,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
        } else {
            cmd_image_barrier_range(
                device,
                cmd,
                image,
                vk::ImageAspectFlags::COLOR,
                i,
                1,
                0,
                PBR_LAYERS,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }
        mip_w = next_w;
        mip_h = next_h;
    }
}

unsafe fn copy_staging_to_layer(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    image: vk::Image,
    layer: u32,
) {
    let region = [vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: layer,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D {
            width: PBR_TEX_RES,
            height: PBR_TEX_RES,
            depth: 1,
        })];
    unsafe {
        device.cmd_copy_buffer_to_image(
            cmd,
            buffer,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    #[test]
    fn classifies_material_filenames_case_insensitively() {
        assert_eq!(
            classify_material_filename(Path::new("Granite_Nor_DX.PNG")),
            Some(TextureSlot::Normal { flip_y: true })
        );
        assert_eq!(
            classify_material_filename(Path::new("granite_nor_gl.jpg")),
            Some(TextureSlot::Normal { flip_y: false })
        );
        assert_eq!(
            classify_material_filename(Path::new("BaseColor.jpeg")),
            Some(TextureSlot::Albedo)
        );
        assert_eq!(
            classify_material_filename(Path::new("rock_Roughness.png")),
            Some(TextureSlot::Roughness)
        );
        assert_eq!(
            classify_material_filename(Path::new("rock_AO.png")),
            Some(TextureSlot::Ao)
        );
        assert_eq!(
            classify_material_filename(Path::new("rock_disp.jpg")),
            Some(TextureSlot::Height)
        );
        assert_eq!(classify_material_filename(Path::new("notes.txt")), None);
    }

    #[test]
    fn packs_albedo_height_and_normal_orm_with_dx_flip() {
        let mut albedo = RgbImage::new(2, 2);
        albedo.put_pixel(0, 0, Rgb([10, 20, 30]));
        let mut height = GrayImage::new(2, 2);
        height.put_pixel(0, 0, Luma([200]));
        let ah = pack_albedo_height(Some(&albedo), Some(&height), 2);
        assert_eq!(&ah[0..4], &[10, 20, 30, 200]);

        let mut normal = RgbImage::new(2, 2);
        normal.put_pixel(0, 0, Rgb([120, 50, 255]));
        let mut ao = GrayImage::new(2, 2);
        ao.put_pixel(0, 0, Luma([180]));
        let mut rough = GrayImage::new(2, 2);
        rough.put_pixel(0, 0, Luma([90]));
        let no = pack_normal_orm(Some(&normal), true, Some(&ao), Some(&rough), 2);
        assert_eq!(&no[0..4], &[120, 205, 180, 90]);
    }
}
