//! Vulkan 1.3 renderer orchestration (`dynamicRendering`, `synchronization2`, `timelineSemaphore`).

pub mod buffer;
pub mod clouds;
pub mod context;
pub mod fog_lab;
pub mod foliage;
pub mod gltf_mesh;
pub mod graph;
pub mod hot_reload;
pub mod hud;
pub mod image;
pub mod materials;
pub mod mesh;
pub mod physics;
pub mod pipeline;
pub mod post;
pub mod shadows;
pub mod sky;
pub mod swapchain;
pub mod sync;
pub mod terrain;
pub mod water;

use std::path::Path;

use ash::vk;
use glam::Mat4;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use crate::core::config::EngineConfig;
use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::gpu_types::{
    AtmosphereUniforms, FrameUniforms, ShadowUniforms, TerrainUniforms, halton_jitter_ndc,
};
use crate::gfx::png_writer::{copy_png_to_clipboard, encode_rgba_png, write_rgba_png};

pub enum ScreenshotTarget<'a> {
    File(&'a Path),
    Clipboard,
}
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::clouds::CloudSystem;
use crate::gfx::vulkan::context::VulkanContext;
use crate::gfx::vulkan::fog_lab::FogLabPass;
use crate::gfx::vulkan::foliage::FoliageSystem;
use crate::gfx::vulkan::gltf_mesh::{GltfBenchConfig, GltfMeshSystem};
use crate::gfx::vulkan::graph::{
    Access, FrameGraph, GraphRegistry, IMG_CLOUD_HISTORY, IMG_CSM_MAP, IMG_DEPTH,
    IMG_FROXEL_INTEGRATED, IMG_HDR_COLOR, IMG_SWAPCHAIN, IMG_SWE, IMG_TAA_HISTORY,
    IMG_WATER_FFT_H0, IMG_WIND, ImageId, ImageIo, Lifetime, PassDesc, PassId, Timestamps,
};
use crate::gfx::vulkan::hot_reload::compile_glsl_to_spv;
use crate::gfx::vulkan::hud::{GpuPassTimings, HudMetrics, HudSystem};
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::materials::MaterialLibrary;
use crate::gfx::vulkan::mesh::PrimitiveMeshSystem;
use crate::gfx::vulkan::physics::PhysicsSystem;
use crate::gfx::vulkan::post::PostProcessSystem;
use crate::gfx::vulkan::shadows::ShadowSystem;
use crate::gfx::vulkan::sky::SkySystem;
use crate::gfx::vulkan::swapchain::SwapchainState;
use crate::gfx::vulkan::sync::{
    DeferredDeletionQueue, FRAMES_IN_FLIGHT, SyncState, cmd_image_barrier,
};
use crate::gfx::vulkan::terrain::{HEIGHTMAP_RES, TerrainSystem};
use crate::gfx::vulkan::water::WaterSystem;
use crate::scene::terrain::TerrainHeightField;
use crate::scene::world::SceneState;

pub struct EguiFrameData {
    pub primitives: Vec<egui::ClippedPrimitive>,
    pub textures_delta: egui::TexturesDelta,
    pub pixels_per_point: f32,
}

// ---- Render graph pass declarations (see docs/RENDER_GRAPH_PLAN.md) ----
const PHYSICS_WRITES: &[ImageIo] = &[
    ImageIo {
        id: IMG_WIND,
        access: Access::Manual(vk::ImageLayout::GENERAL),
    },
    ImageIo {
        id: IMG_SWE,
        access: Access::Manual(vk::ImageLayout::GENERAL),
    },
];
const CSM_MAP_WRITE: &[ImageIo] = &[ImageIo {
    id: IMG_CSM_MAP,
    access: Access::Manual(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
}];
const DEPTH_WRITE: &[ImageIo] = &[ImageIo {
    id: IMG_DEPTH,
    access: Access::DepthWrite,
}];

const PASS_SKY_LUTS: PassDesc = PassDesc {
    id: PassId::SkyLuts,
    reads: &[],
    writes: &[],
    timestamps: Timestamps::both(0, 1),
};
const PASS_PHYSICS: PassDesc = PassDesc {
    id: PassId::PhysicsStep,
    reads: &[],
    writes: PHYSICS_WRITES,
    timestamps: Timestamps::NONE,
};
const PASS_SHADOW_CSM: PassDesc = PassDesc {
    id: PassId::ShadowCsm,
    reads: &[],
    writes: CSM_MAP_WRITE,
    timestamps: Timestamps::both(2, 3),
};
const PASS_TERRAIN_DEPTH: PassDesc = PassDesc {
    id: PassId::TerrainDepthPrepass,
    reads: &[],
    writes: DEPTH_WRITE,
    timestamps: Timestamps::both(4, 5),
};
const DEPTH_READ_IO: &[ImageIo] = &[ImageIo {
    id: IMG_DEPTH,
    access: Access::DepthRead,
}];
const CSM_READ_IO: &[ImageIo] = &[ImageIo {
    id: IMG_CSM_MAP,
    access: Access::SampledRead,
}];
const HDR_WRITE_IO: &[ImageIo] = &[ImageIo {
    id: IMG_HDR_COLOR,
    access: Access::ColorWrite,
}];
const SWAPCHAIN_WRITE_IO: &[ImageIo] = &[ImageIo {
    id: IMG_SWAPCHAIN,
    access: Access::ColorWrite,
}];
const SWAPCHAIN_PRESENT_IO: &[ImageIo] = &[ImageIo {
    id: IMG_SWAPCHAIN,
    access: Access::Present,
}];
const SWAPCHAIN_TRANSFER_READ_IO: &[ImageIo] = &[ImageIo {
    id: IMG_SWAPCHAIN,
    access: Access::TransferSrc,
}];
const FOLIAGE_SCATTER_READS: &[ImageIo] = &[
    ImageIo {
        id: IMG_CSM_MAP,
        access: Access::SampledRead,
    },
    ImageIo {
        id: IMG_DEPTH,
        access: Access::DepthRead,
    },
];
const TERRAIN_FORWARD_READS: &[ImageIo] = &[
    ImageIo {
        id: IMG_DEPTH,
        access: Access::DepthRead,
    },
    ImageIo {
        id: IMG_CSM_MAP,
        access: Access::SampledRead,
    },
];
const FOLIAGE_DRAW_WRITES: &[ImageIo] = &[
    ImageIo {
        id: IMG_DEPTH,
        access: Access::DepthWrite,
    },
    ImageIo {
        id: IMG_HDR_COLOR,
        access: Access::ColorWrite,
    },
];
const WATER_READS: &[ImageIo] = &[
    ImageIo {
        id: IMG_DEPTH,
        access: Access::DepthRead,
    },
    ImageIo {
        id: IMG_CSM_MAP,
        access: Access::SampledRead,
    },
];
const POST_TAA_READS: &[ImageIo] = &[
    ImageIo {
        id: IMG_HDR_COLOR,
        access: Access::SampledRead,
    },
    ImageIo {
        id: IMG_DEPTH,
        access: Access::DepthRead,
    },
];

// ---- Retained subsystem history (opaque to the planner) ----
// The passes barrier these images internally; declaring the layout they leave behind in a
// `Manual` write lets the registry track it so a subsystem flag reset and the planner state
// cannot drift (checked in debug builds by `FrameGraph::debug_assert_flag_agrees`).
const TAA_HISTORY_WRITES: &[ImageIo] = &[
    ImageIo {
        id: IMG_TAA_HISTORY[0],
        access: Access::Manual(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
    },
    ImageIo {
        id: IMG_TAA_HISTORY[1],
        access: Access::Manual(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
    },
];
const CLOUD_HISTORY_WRITES: &[ImageIo] = &[
    ImageIo {
        id: IMG_CLOUD_HISTORY[0],
        access: Access::Manual(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
    },
    ImageIo {
        id: IMG_CLOUD_HISTORY[1],
        access: Access::Manual(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
    },
];
const FROXEL_INTEGRATED_WRITE: &[ImageIo] = &[ImageIo {
    id: IMG_FROXEL_INTEGRATED,
    access: Access::Manual(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
}];
const WATER_WRITES: &[ImageIo] = &[
    ImageIo {
        id: IMG_HDR_COLOR,
        access: Access::ColorWrite,
    },
    ImageIo {
        id: IMG_WATER_FFT_H0,
        access: Access::Manual(vk::ImageLayout::GENERAL),
    },
];

const PASS_GTAO: PassDesc = PassDesc {
    id: PassId::GtaoFroxels,
    reads: DEPTH_READ_IO,
    writes: FROXEL_INTEGRATED_WRITE,
    timestamps: Timestamps::both(6, 7),
};
const PASS_CLOUDS_COMPUTE: PassDesc = PassDesc {
    id: PassId::CloudsCompute,
    reads: DEPTH_READ_IO,
    writes: CLOUD_HISTORY_WRITES,
    timestamps: Timestamps::both(8, 9),
};
/// Clouds compute when `record_clouds` is skipped (tree lab / no Clouds feature): the pass
/// must not claim the history write, or the planner would believe a history exists while
/// `clouds.history_valid` is still false.
const PASS_CLOUDS_IDLE: PassDesc = PassDesc {
    id: PassId::CloudsCompute,
    reads: DEPTH_READ_IO,
    writes: &[],
    timestamps: Timestamps::both(8, 9),
};
const PASS_FOLIAGE_SCATTER: PassDesc = PassDesc {
    id: PassId::FoliageScatter,
    reads: FOLIAGE_SCATTER_READS,
    writes: CSM_MAP_WRITE,
    timestamps: Timestamps::both(10, 11),
};
const PASS_TERRAIN_FORWARD: PassDesc = PassDesc {
    id: PassId::TerrainForward,
    reads: TERRAIN_FORWARD_READS,
    writes: HDR_WRITE_IO,
    timestamps: Timestamps::both(12, 13),
};
const PASS_SKY_HDR: PassDesc = PassDesc {
    id: PassId::SkyHdr,
    reads: DEPTH_READ_IO,
    writes: HDR_WRITE_IO,
    timestamps: Timestamps::both(14, 15),
};
const PASS_FOLIAGE_DRAW: PassDesc = PassDesc {
    id: PassId::FoliageDraw,
    reads: CSM_READ_IO,
    writes: FOLIAGE_DRAW_WRITES,
    timestamps: Timestamps::both(16, 17),
};
const PASS_CLOUDS_COMPOSITE: PassDesc = PassDesc {
    id: PassId::CloudsComposite,
    reads: DEPTH_READ_IO,
    writes: HDR_WRITE_IO,
    timestamps: Timestamps::both(18, 19),
};
const PASS_WATER: PassDesc = PassDesc {
    id: PassId::Water,
    reads: WATER_READS,
    writes: WATER_WRITES,
    timestamps: Timestamps::both(20, 21),
};
/// Water when `record_water` is skipped (tree lab / no Water feature): no FFT init runs, so
/// the pass must not claim the H0 spectrum.
const PASS_WATER_IDLE: PassDesc = PassDesc {
    id: PassId::Water,
    reads: WATER_READS,
    writes: HDR_WRITE_IO,
    timestamps: Timestamps::both(20, 21),
};
const PASS_POST_TAA: PassDesc = PassDesc {
    id: PassId::PostTaa,
    reads: POST_TAA_READS,
    writes: TAA_HISTORY_WRITES,
    timestamps: Timestamps::begin(22),
};
const PASS_TONEMAP: PassDesc = PassDesc {
    id: PassId::Tonemap,
    reads: &[],
    writes: SWAPCHAIN_WRITE_IO,
    timestamps: Timestamps::NONE,
};
const PASS_SCREENSHOT_COPY: PassDesc = PassDesc {
    id: PassId::ScreenshotCopy,
    reads: SWAPCHAIN_TRANSFER_READ_IO,
    writes: &[],
    timestamps: Timestamps::NONE,
};
// The frame closes on `Present`: it emits the swapchain -> PRESENT_SRC_KHR transition and
// writes the frame's final timestamp, exactly where the hand-written path wrote ts 23
// (after HUD/egui, before the present transition).
const PASS_PRESENT: PassDesc = PassDesc {
    id: PassId::Present,
    reads: &[],
    writes: SWAPCHAIN_PRESENT_IO,
    timestamps: Timestamps::end(23),
};

// ---- Studio (non-procedural) path: swapchain preview, cleared depth / CSM ----
// The pass owns the swapchain clear, the depth clear and `record_clear_cascades`'s
// UNDEFINED -> DEPTH_ATTACHMENT -> SHADER_READ_ONLY dance per cascade, so csm_map is
// declared Manual with the layout the pass leaves it in.
const STUDIO_WRITES: &[ImageIo] = &[
    ImageIo {
        id: IMG_SWAPCHAIN,
        access: Access::ColorWrite,
    },
    ImageIo {
        id: IMG_DEPTH,
        access: Access::DepthWrite,
    },
    ImageIo {
        id: IMG_CSM_MAP,
        access: Access::Manual(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
    },
];
const PASS_STUDIO: PassDesc = PassDesc {
    id: PassId::StudioMeshes,
    reads: &[],
    writes: STUDIO_WRITES,
    // The studio path has no per-pass buckets: it writes slots 2..=22 at one instant, the
    // same burst the hand-written path emitted (a partially written query pool makes
    // `get_query_pool_results` return VK_NOT_READY for the whole frame).
    timestamps: Timestamps::burst(2, 22),
};
// Same pass when FogLab follows: FogLab owns the burst so it lands after both passes,
// exactly like the old burst after the fog draw.
const PASS_STUDIO_FOG: PassDesc = PassDesc {
    id: PassId::StudioMeshes,
    reads: &[],
    writes: STUDIO_WRITES,
    timestamps: Timestamps::NONE,
};
const PASS_FOG_LAB: PassDesc = PassDesc {
    id: PassId::FogLab,
    reads: DEPTH_READ_IO,
    writes: SWAPCHAIN_WRITE_IO,
    timestamps: Timestamps::burst(2, 22),
};
// HUD and egui draw with LOAD onto the frame's colour: both declare a swapchain
// ColorWrite so the planner tracks the layout into `Present`.
const PASS_HUD: PassDesc = PassDesc {
    id: PassId::Hud,
    reads: &[],
    writes: SWAPCHAIN_WRITE_IO,
    timestamps: Timestamps::NONE,
};
const PASS_EGUI: PassDesc = PassDesc {
    id: PassId::Egui,
    reads: &[],
    writes: SWAPCHAIN_WRITE_IO,
    timestamps: Timestamps::NONE,
};

pub struct VulkanRenderer {
    context: VulkanContext,
    budget: VramBudgetTracker,
    swapchain: SwapchainState,
    sync: SyncState,
    deferred_deletions: DeferredDeletionQueue,
    hdr_color: GpuImage,
    depth: GpuImage,
    frame_ubos: [GpuBuffer; FRAMES_IN_FLIGHT],
    atmo_ubos: [GpuBuffer; FRAMES_IN_FLIGHT],
    terrain_ubos: [GpuBuffer; FRAMES_IN_FLIGHT],
    shadow_ubos: [GpuBuffer; FRAMES_IN_FLIGHT],
    sky: SkySystem,
    terrain: TerrainSystem,
    materials: MaterialLibrary,
    shadows: ShadowSystem,
    clouds: CloudSystem,
    water: WaterSystem,
    foliage: FoliageSystem,
    gltf_mesh: GltfMeshSystem,
    meshes: PrimitiveMeshSystem,
    fog_lab: FogLabPass,
    physics: PhysicsSystem,
    post: PostProcessSystem,
    hud: HudSystem,
    egui_renderer:
        Option<egui_ash_renderer::Renderer<egui_ash_renderer::allocator::DefaultAllocator>>,
    pending_egui_free: [Vec<egui::TextureId>; FRAMES_IN_FLIGHT],
    query_pools: [vk::QueryPool; FRAMES_IN_FLIGHT],
    timestamp_period_ms: f64,
    query_written: [bool; FRAMES_IN_FLIGHT],
    gpu_timings: GpuPassTimings,
    graph: FrameGraph,
    render_graph: bool,
    prev_view_proj: Mat4,
    frame_counter: u64,
    /// Scene identity the temporal histories were last validated for. A change (editor
    /// preset switch, environment mode change) drops every history through
    /// `invalidate_scene_history`.
    last_preset: Option<crate::scene::presets::ScenePreset>,
    last_env: crate::scene::asset::EnvironmentMode,
    vsync: bool,
    pub needs_resize: bool,
    pub shader_status: String,
    initial_heights: Option<TerrainHeightField>,
}

impl VulkanRenderer {
    pub fn new(
        window_handle: RawWindowHandle,
        display_handle: RawDisplayHandle,
        config: &EngineConfig,
        scene: &SceneState,
        width: u32,
        height: u32,
    ) -> Result<Self, EngineError> {
        let mut context = VulkanContext::new(
            window_handle,
            display_handle,
            config.render.enable_validation,
        )?;

        let mut budget = VramBudgetTracker::from_config(&config.vram);
        if let Some((driver_budget, driver_usage)) = context.query_vram_budget_bytes() {
            budget.update_driver_budget(driver_budget);
            log::info!(
                "Driver VRAM budget: {:.0} MiB (currently used: {:.0} MiB)",
                driver_budget as f64 / (1024.0 * 1024.0),
                driver_usage as f64 / (1024.0 * 1024.0)
            );
        }

        let swapchain = SwapchainState::new(
            &context,
            width,
            height,
            config.window.vsync,
            vk::SwapchainKHR::null(),
        )?;
        let sync = SyncState::new(
            &context.device,
            context.graphics_queue_family,
            swapchain.images.len(),
        )?;

        let (hdr_color, depth) =
            create_render_targets(&mut context, &mut budget, swapchain.extent)?;

        let frame_ubos = create_ubos(
            &mut context,
            &mut budget,
            "frame_ubo",
            std::mem::size_of::<FrameUniforms>() as u64,
        )?;
        let atmo_ubos = create_ubos(
            &mut context,
            &mut budget,
            "atmo_ubo",
            std::mem::size_of::<AtmosphereUniforms>() as u64,
        )?;
        let mut terrain_ubos = create_ubos(
            &mut context,
            &mut budget,
            "terrain_ubo",
            std::mem::size_of::<TerrainUniforms>() as u64,
        )?;
        let shadow_ubos = create_ubos(
            &mut context,
            &mut budget,
            "shadow_ubo",
            std::mem::size_of::<ShadowUniforms>() as u64,
        )?;

        let initial_terrain_u = TerrainUniforms::from_scene(scene, HEIGHTMAP_RES);
        for ubo in &mut terrain_ubos {
            ubo.write_pod(&initial_terrain_u)?;
        }

        let sky = SkySystem::new(
            &context.device,
            &mut context.allocator,
            &mut budget,
            &frame_ubos,
            &atmo_ubos,
            &hdr_color,
            depth.format,
            swapchain.format,
        )?;

        let materials = MaterialLibrary::new(
            &context.device,
            context.graphics_queue,
            sync.frames[0].command_pool,
            &mut context.allocator,
            &mut budget,
            context.anisotropy_supported,
        )?;
        let mut terrain = TerrainSystem::new(
            &context.device,
            &mut context.allocator,
            &mut budget,
            &frame_ubos,
            &atmo_ubos,
            &terrain_ubos,
            sky.transmittance_view(),
            sky.sky_view_view(),
            sky.sampler(),
            hdr_color.format,
            depth.format,
            scene.terrain.clipmap_rings,
            scene.terrain.base_cell_size_m,
            scene.terrain.world_coverage_m(),
            materials.albedo_height.view,
            materials.normal_orm.view,
            materials.sampler,
            context.wireframe_supported,
        )?;

        let heights = terrain.generate_and_readback_heights(
            &context.device,
            context.graphics_queue,
            sync.frames[0].command_pool,
            &mut context.allocator,
            &mut budget,
            scene.terrain.static_erosion_iterations,
            scene.terrain.seed,
            scene.terrain.water_level_m,
        )?;

        let shadows = ShadowSystem::new(
            &context.device,
            &mut context.allocator,
            &mut budget,
            &terrain_ubos,
            &shadow_ubos,
            terrain.heightmap_view(),
            terrain.sampler(),
        )?;

        let clouds = CloudSystem::new(
            &context.device,
            &mut context.allocator,
            &mut budget,
            swapchain.extent,
            hdr_color.format,
            depth.format,
            &frame_ubos,
            &atmo_ubos,
            depth.view,
            sky.transmittance_view(),
            sky.sky_view_view(),
            sky.sampler(),
        )?;
        clouds.generate_static_textures(
            &context.device,
            context.graphics_queue,
            sync.frames[0].command_pool,
        )?;

        let post = PostProcessSystem::new(
            &context.device,
            &mut context.allocator,
            &mut budget,
            swapchain.extent,
            hdr_color.format,
            &frame_ubos,
            &atmo_ubos,
            &terrain_ubos,
            &shadow_ubos,
            hdr_color.view,
            depth.view,
            terrain.heightmap_view(),
            terrain.sampler(),
            sky.transmittance_view(),
            sky.sky_view_view(),
            sky.sampler(),
            shadows.csm_map.view,
            shadows.sampler,
        )?;

        terrain.attach_phase2a_resources(
            &context.device,
            &shadow_ubos,
            shadows.csm_map.view,
            shadows.sampler,
            post.ao_blur.view,
            post.froxel_integrated.view,
            post.linear_sampler,
            sky.sky_sh_buffer(),
        );
        terrain.attach_cloud_weather(
            &context.device,
            clouds.weather_2d.view,
            clouds.repeat_sampler,
        );

        let water = WaterSystem::new(
            &context.device,
            &mut context.allocator,
            &mut budget,
            swapchain.extent,
            hdr_color.format,
            depth.format,
            scene.terrain.world_coverage_m(),
            &frame_ubos,
            &atmo_ubos,
            &terrain_ubos,
            &shadow_ubos,
            depth.view,
            terrain.heightmap_view(),
            terrain.sampler(),
            sky.transmittance_view(),
            sky.sky_view_view(),
            sky.sampler(),
            shadows.csm_map.view,
            shadows.sampler,
            post.froxel_integrated.view,
            post.linear_sampler,
            clouds.weather_2d.view,
            clouds.repeat_sampler,
            context.wireframe_supported,
        )?;

        let foliage = FoliageSystem::new(
            &context.device,
            context.graphics_queue,
            sync.frames[0].command_pool,
            &mut context.allocator,
            &mut budget,
            hdr_color.format,
            depth.format,
            &frame_ubos,
            &atmo_ubos,
            &terrain_ubos,
            &shadow_ubos,
            terrain.heightmap_view(),
            terrain.normal_wear_view(),
            terrain.sampler(),
            sky.transmittance_view(),
            sky.sky_view_view(),
            sky.sampler(),
            sky.sky_sh_buffer(),
            shadows.csm_map.view,
            shadows.sampler,
            post.froxel_integrated.view,
            post.linear_sampler,
            clouds.weather_2d.view,
            clouds.repeat_sampler,
            depth.view,
            materials.albedo_height.view,
            materials.normal_orm.view,
            materials.sampler,
            context.wireframe_supported,
        )?;

        let meshes = PrimitiveMeshSystem::new(
            &context.device,
            &mut context.allocator,
            &mut budget,
            hdr_color.format,
            swapchain.format,
            depth.format,
            &frame_ubos,
            &shadow_ubos,
            shadows.csm_map.view,
            shadows.sampler,
            context.wireframe_supported,
        )?;
        let fog_lab = FogLabPass::new(
            &context.device,
            &mut context.allocator,
            &mut budget,
            swapchain.format,
            &frame_ubos,
            depth.view,
        )?;

        let physics = PhysicsSystem::new(&context.device, &mut context.allocator, &mut budget)?;
        water.attach_swe_state(&context.device, physics.swe_state[0].view, physics.sampler);

        let gltf_cfg = parse_gltf_bench_config_from_env();
        let gltf_mesh = GltfMeshSystem::new(
            &context.device,
            context.graphics_queue,
            sync.frames[0].command_pool,
            &mut context.allocator,
            &mut budget,
            context.hdr_format,
            vk::Format::D32_SFLOAT,
            &[frame_ubos[0].buffer, frame_ubos[1].buffer],
            &std::array::from_fn(|i| atmo_ubos[i].buffer),
            &std::array::from_fn(|i| shadow_ubos[i].buffer),
            sky.transmittance_view(),
            sky.sky_view_view(),
            sky.sampler(),
            shadows.csm_map.view,
            shadows.sampler,
            sky.sky_sh_buffer(),
            &gltf_cfg,
        )?;

        sky.attach_post_outputs(
            &context.device,
            post.taa_history[0].view,
            post.taa_history[1].view,
            post.bloom_chain.mip_views[0],
            post.exposure_buf.buffer,
            depth.view,
            post.dof_bokeh.view,
            post.dof_focus_buf.buffer,
            post.froxel_integrated.view,
            post.linear_sampler,
        );

        let hud = HudSystem::new(
            &context.device,
            context.graphics_queue,
            sync.frames[0].command_pool,
            &mut context.allocator,
            &mut budget,
            swapchain.format,
        )?;

        let egui_renderer = egui_ash_renderer::Renderer::with_default_allocator(
            &context.instance,
            context.physical_device,
            context.device.clone(),
            egui_ash_renderer::RenderMode::DynamicRendering(egui_ash_renderer::DynamicRendering {
                color_attachment_format: swapchain.format,
                depth_attachment_format: None,
                stencil_attachment_format: None,
            }),
            egui_ash_renderer::Options {
                in_flight_frames: FRAMES_IN_FLIGHT,
                enable_depth_test: false,
                enable_depth_write: false,
                srgb_framebuffer: matches!(
                    swapchain.format,
                    vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB
                ),
            },
        )
        .map_err(|e| EngineError::Vulkan(format!("create egui renderer failed: {e}")))?;

        let timestamp_period_ms = unsafe {
            context
                .instance
                .get_physical_device_properties(context.physical_device)
                .limits
                .timestamp_period
        } as f64
            * 1e-6;
        let query_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(24);
        let query_pools = [
            unsafe { context.device.create_query_pool(&query_info, None) }
                .map_err(|e| EngineError::Vulkan(format!("create_query_pool[0] failed: {e}")))?,
            unsafe { context.device.create_query_pool(&query_info, None) }
                .map_err(|e| EngineError::Vulkan(format!("create_query_pool[1] failed: {e}")))?,
        ];

        let prev_view_proj = FrameUniforms::unjittered_view_proj(
            scene,
            swapchain.extent.width,
            swapchain.extent.height,
        );

        // Render graph registry: ids are assigned in the fixed order of graph::IMG_*.
        let mut registry = GraphRegistry::new();
        import_graph_image(
            &mut registry,
            &hdr_color,
            vk::ImageAspectFlags::COLOR,
            Lifetime::PerFrameWrite,
            IMG_HDR_COLOR,
        );
        import_graph_image(
            &mut registry,
            &depth,
            vk::ImageAspectFlags::DEPTH,
            Lifetime::PerFrameWrite,
            IMG_DEPTH,
        );
        import_graph_image(
            &mut registry,
            &shadows.csm_map,
            vk::ImageAspectFlags::DEPTH,
            Lifetime::PerFrameWrite,
            IMG_CSM_MAP,
        );
        let sc_id = registry.import(
            swapchain.images[0],
            swapchain.views[0],
            swapchain.extent,
            swapchain.format,
            vk::ImageAspectFlags::COLOR,
            Lifetime::PerFrameWrite,
        );
        assert_eq!(
            sc_id, IMG_SWAPCHAIN,
            "render graph image import order changed"
        );
        import_graph_image(
            &mut registry,
            &physics.wind_field,
            vk::ImageAspectFlags::COLOR,
            Lifetime::Retained,
            IMG_WIND,
        );
        import_graph_image(
            &mut registry,
            &physics.swe_state[0],
            vk::ImageAspectFlags::COLOR,
            Lifetime::Retained,
            IMG_SWE,
        );
        // Retained subsystem history: tracked as opaque Manual slots so the flag/slot
        // agreement assertion has something real to check (commit 5 hooks).
        for (i, want) in IMG_TAA_HISTORY.iter().enumerate() {
            import_graph_image(
                &mut registry,
                &post.taa_history[i],
                vk::ImageAspectFlags::COLOR,
                Lifetime::Retained,
                *want,
            );
        }
        for (i, want) in IMG_CLOUD_HISTORY.iter().enumerate() {
            import_graph_image(
                &mut registry,
                &clouds.cloud_history[i],
                vk::ImageAspectFlags::COLOR,
                Lifetime::Retained,
                *want,
            );
        }
        import_graph_image(
            &mut registry,
            &post.froxel_integrated,
            vk::ImageAspectFlags::COLOR,
            Lifetime::Retained,
            IMG_FROXEL_INTEGRATED,
        );
        import_graph_image(
            &mut registry,
            water.fft_h0_image(),
            vk::ImageAspectFlags::COLOR,
            Lifetime::Retained,
            IMG_WATER_FFT_H0,
        );
        let graph = FrameGraph::new(registry);
        let render_graph = match std::env::var("VERUGENG_RENDER_GRAPH") {
            Ok(v) => v != "0",
            Err(_) => true,
        };

        Ok(Self {
            context,
            budget,
            swapchain,
            sync,
            deferred_deletions: DeferredDeletionQueue::default(),
            hdr_color,
            depth,
            frame_ubos,
            atmo_ubos,
            terrain_ubos,
            shadow_ubos,
            sky,
            terrain,
            materials,
            shadows,
            clouds,
            water,
            foliage,
            gltf_mesh,
            meshes,
            fog_lab,
            physics,
            post,
            hud,
            egui_renderer: Some(egui_renderer),
            pending_egui_free: [Vec::new(), Vec::new()],
            query_pools,
            timestamp_period_ms,
            query_written: [false; FRAMES_IN_FLIGHT],
            gpu_timings: GpuPassTimings::default(),
            graph,
            render_graph,
            prev_view_proj,
            frame_counter: 0,
            last_preset: None,
            last_env: crate::scene::asset::EnvironmentMode::default(),
            vsync: config.window.vsync,
            needs_resize: false,
            shader_status: "OK".to_string(),
            initial_heights: Some(heights),
        })
    }

    pub fn take_initial_terrain_heights(&mut self) -> Option<TerrainHeightField> {
        self.initial_heights.take()
    }

    pub fn device_name(&self) -> &str {
        &self.context.device_name
    }

    pub fn gpu_timings(&self) -> GpuPassTimings {
        self.gpu_timings
    }

    pub fn foliage_lod_tris(&self) -> [u32; 3] {
        self.foliage.lod_triangle_counts()
    }

    pub fn foliage_asset_tris(&self) -> [u32; 7] {
        self.foliage.asset_triangle_counts()
    }

    pub fn validation_counts(&self) -> (u64, u64) {
        self.context.validation.counts()
    }

    pub fn vram_summary_mib(&self) -> (f64, u64) {
        let used_mib = self.budget.total_used_bytes() as f64 / (1024.0 * 1024.0);
        let budget_mib = self.budget.budget_bytes() / (1024 * 1024);
        (used_mib, budget_mib)
    }

    pub fn reload_shaders(&mut self) -> Result<(), String> {
        let retire_after = self.sync.latest_submitted_timeline_value();
        // Old pipelines handed back by subsystems that already swapped to the new ones. If a
        // later step fails these are unreferenced but still alive, so they must be retired
        // exactly like on the success path instead of leaking.
        let mut retired: Vec<vk::Pipeline> = Vec::new();
        macro_rules! abort_reload {
            ($err:expr) => {{
                for pipe in retired.drain(..) {
                    self.deferred_deletions.push_pipeline(retire_after, pipe);
                }
                self.shader_status = "ERR".to_string();
                return Err(format!("{}", $err));
            }};
        }

        let sky_view_spv = compile_glsl_to_spv("sky/sky_view.comp")?;
        let fullscreen_vert_spv = compile_glsl_to_spv("sky/fullscreen.vert")?;
        let sky_hdr_frag_spv = compile_glsl_to_spv("sky/sky_hdr.frag")?;
        let tonemap_frag_spv = compile_glsl_to_spv("post/tonemap_agx.frag")?;
        let terrain_vert_spv = compile_glsl_to_spv("terrain/clipmap.vert")?;
        let terrain_frag_spv = compile_glsl_to_spv("terrain/clipmap.frag")?;
        let clouds_comp_spv = compile_glsl_to_spv("clouds/clouds.comp")?;
        let cloud_comp_frag_spv = compile_glsl_to_spv("clouds/cloud_composite.frag")?;
        let water_vert_spv = compile_glsl_to_spv("water/water.vert")?;
        let water_frag_spv = compile_glsl_to_spv("water/water.frag")?;
        let foliage_vert_spv = compile_glsl_to_spv("foliage/foliage.vert")?;
        let foliage_frag_spv = compile_glsl_to_spv("foliage/foliage.frag")?;

        let new_terrain_pipe = match self.terrain.create_draw_pipeline_from_spv(
            &self.context.device,
            &terrain_vert_spv,
            &terrain_frag_spv,
        ) {
            Ok(p) => p,
            Err(e) => abort_reload!(e),
        };

        let old_sky_pipes = match self.sky.reload_pipelines(
            &self.context.device,
            self.hdr_color.format,
            self.depth.format,
            self.swapchain.format,
            &sky_view_spv,
            &fullscreen_vert_spv,
            &sky_hdr_frag_spv,
            &tonemap_frag_spv,
        ) {
            Ok(p) => p,
            Err(e) => {
                unsafe { self.context.device.destroy_pipeline(new_terrain_pipe, None) };
                abort_reload!(e)
            }
        };

        let old_cloud_pipes = match self.clouds.reload_pipelines(
            &self.context.device,
            &clouds_comp_spv,
            &fullscreen_vert_spv,
            &cloud_comp_frag_spv,
        ) {
            Ok(p) => p,
            Err(e) => {
                unsafe { self.context.device.destroy_pipeline(new_terrain_pipe, None) };
                retired.extend(old_sky_pipes);
                abort_reload!(e)
            }
        };

        let (old_water_pipe, old_water_wire) =
            match self
                .water
                .reload_pipeline(&self.context.device, &water_vert_spv, &water_frag_spv)
            {
                Ok(p) => p,
                Err(e) => {
                    unsafe { self.context.device.destroy_pipeline(new_terrain_pipe, None) };
                    retired.extend(old_sky_pipes);
                    retired.extend(old_cloud_pipes);
                    abort_reload!(e)
                }
            };

        let (old_foliage_pipe, old_foliage_wire) = match self.foliage.reload_pipeline(
            &self.context.device,
            &foliage_vert_spv,
            &foliage_frag_spv,
        ) {
            Ok(p) => p,
            Err(e) => {
                unsafe { self.context.device.destroy_pipeline(new_terrain_pipe, None) };
                retired.extend(old_sky_pipes);
                retired.extend(old_cloud_pipes);
                retired.push(old_water_pipe);
                retired.extend(old_water_wire);
                abort_reload!(e)
            }
        };

        let old_terrain_pipe = self.terrain.swap_draw_pipeline(new_terrain_pipe);
        self.deferred_deletions
            .push_pipeline(retire_after, old_terrain_pipe);
        if self.terrain.wireframe_pipeline.is_some()
            && let Ok(new_terrain_wire) = self.terrain.create_wireframe_pipeline_from_spv(
                &self.context.device,
                &terrain_vert_spv,
                &terrain_frag_spv,
            )
            && let Some(old_tw) = self.terrain.swap_wireframe_pipeline(new_terrain_wire)
        {
            self.deferred_deletions.push_pipeline(retire_after, old_tw);
        }
        retired.push(old_foliage_pipe);
        retired.extend(old_foliage_wire);
        retired.push(old_water_pipe);
        retired.extend(old_water_wire);
        retired.extend(old_sky_pipes);
        retired.extend(old_cloud_pipes);

        for old_pipe in retired {
            self.deferred_deletions
                .push_pipeline(retire_after, old_pipe);
        }

        self.shader_status = "OK (F5)".to_string();
        log::info!(
            "Shaders hot-reloaded cleanly (retiring old pipelines after timeline {retire_after})"
        );
        Ok(())
    }

    pub fn extent(&self) -> vk::Extent2D {
        self.swapchain.extent
    }

    /// Drops every subsystem-owned temporal history through the same flag+slot pair a resize
    /// uses: the subsystem flag is cleared, and the graph slot is invalidated so its next
    /// planned access discards from UNDEFINED. Called when the scene's preset or environment
    /// mode changes (editor preset switch): history that is valid for one scene is not valid
    /// for another, and a stale slot would let the planner skip the discard barrier.
    fn invalidate_scene_history(&mut self) {
        self.clouds.reset_history();
        self.post.reset_history();
        self.water.reset_history();
        self.shadows.reset_history();
        for id in IMG_CLOUD_HISTORY {
            self.graph.invalidate(id);
        }
        for id in IMG_TAA_HISTORY {
            self.graph.invalidate(id);
        }
        self.graph.invalidate(IMG_FROXEL_INTEGRATED);
        self.graph.invalidate(IMG_WATER_FFT_H0);
        self.graph.invalidate(IMG_CSM_MAP);
        debug_assert!(!self.clouds.history_valid() && !self.water.fft_initialized());
        debug_assert!(!self.post.taa_history_valid() && !self.post.froxel_history_valid());
        debug_assert!(!self.shadows.is_initialized());
        for id in IMG_CLOUD_HISTORY.into_iter().chain(IMG_TAA_HISTORY).chain([
            IMG_FROXEL_INTEGRATED,
            IMG_WATER_FFT_H0,
            IMG_CSM_MAP,
        ]) {
            debug_assert_eq!(self.graph.layout(id), vk::ImageLayout::UNDEFINED);
        }
    }

    /// Debug-only agreement between every subsystem history flag and the layout the planner
    /// committed for its image. Compiled out of release builds.
    fn debug_assert_history_flags_agree(&self) {
        self.graph.debug_assert_flag_agrees(
            IMG_TAA_HISTORY[0],
            self.post.taa_history_valid(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        self.graph.debug_assert_flag_agrees(
            IMG_TAA_HISTORY[1],
            self.post.taa_history_valid(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        self.graph.debug_assert_flag_agrees(
            IMG_CLOUD_HISTORY[0],
            self.clouds.history_valid(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        self.graph.debug_assert_flag_agrees(
            IMG_CLOUD_HISTORY[1],
            self.clouds.history_valid(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        self.graph.debug_assert_flag_agrees(
            IMG_FROXEL_INTEGRATED,
            self.post.froxel_history_valid(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        self.graph.debug_assert_flag_agrees(
            IMG_WATER_FFT_H0,
            self.water.fft_initialized(),
            vk::ImageLayout::GENERAL,
        );
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), EngineError> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        // A full device idle, not just our timeline: a pending present is a queue operation that
        // still owns the swapchain image and the render-finished semaphore, so waiting for the
        // submission to finish is not enough before destroying them (validation says "currently
        // in use by VkQueue" otherwise).
        unsafe { self.context.device.device_wait_idle() }
            .map_err(|e| EngineError::Vulkan(format!("device_wait_idle failed: {e}")))?;

        let old_swapchain = self.swapchain.swapchain;
        let mut new_swapchain =
            SwapchainState::new(&self.context, width, height, self.vsync, old_swapchain)?;

        let extent = new_swapchain.extent;
        // Phase 1: build every replacement resource. Nothing live is destroyed until every
        // allocation succeeded, so a failure (VRAM budget included) leaves the renderer at its
        // previous size instead of half transitioned.
        let (new_hdr_color, new_depth) =
            match create_render_targets(&mut self.context, &mut self.budget, extent) {
                Ok(targets) => targets,
                Err(err) => {
                    new_swapchain.destroy(&self.context.device);
                    return Err(err);
                }
            };
        let new_clouds = match self.clouds.prepare_resize(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
            extent,
        ) {
            Ok(prepared) => prepared,
            Err(err) => {
                discard_new_resize_targets(
                    &self.context.device,
                    &mut self.context.allocator,
                    &mut self.budget,
                    new_swapchain,
                    new_hdr_color,
                    new_depth,
                );
                return Err(err);
            }
        };
        let new_post = match self.post.prepare_resize(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
            extent,
        ) {
            Ok(prepared) => prepared,
            Err(err) => {
                new_clouds.discard(
                    &self.context.device,
                    &mut self.context.allocator,
                    &mut self.budget,
                );
                discard_new_resize_targets(
                    &self.context.device,
                    &mut self.context.allocator,
                    &mut self.budget,
                    new_swapchain,
                    new_hdr_color,
                    new_depth,
                );
                return Err(err);
            }
        };
        let new_water = match self.water.prepare_resize(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
            extent,
        ) {
            Ok(prepared) => prepared,
            Err(err) => {
                new_post.discard(
                    &self.context.device,
                    &mut self.context.allocator,
                    &mut self.budget,
                );
                new_clouds.discard(
                    &self.context.device,
                    &mut self.context.allocator,
                    &mut self.budget,
                );
                discard_new_resize_targets(
                    &self.context.device,
                    &mut self.context.allocator,
                    &mut self.budget,
                    new_swapchain,
                    new_hdr_color,
                    new_depth,
                );
                return Err(err);
            }
        };

        // Phase 2: commit. Nothing below can fail except semaphore creation, and every target is
        // already built.
        self.swapchain.destroy(&self.context.device);
        self.swapchain = new_swapchain;
        self.sync
            .recreate_render_finished(&self.context.device, self.swapchain.images.len())?;

        self.hdr_color.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.depth.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );

        self.hdr_color = new_hdr_color;
        self.depth = new_depth;
        // Phase-2 commit of the resize: the graph keeps ids, only handles change. Layout and
        // hazard state reset to UNDEFINED because the new images have never been written.
        self.graph.rebind(
            IMG_HDR_COLOR,
            self.hdr_color.image,
            self.hdr_color.view,
            self.hdr_color.extent,
        );
        self.graph.rebind(
            IMG_DEPTH,
            self.depth.image,
            self.depth.view,
            self.depth.extent,
        );

        self.clouds.commit_resize(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
            new_clouds,
            &self.frame_ubos,
            &self.atmo_ubos,
            self.depth.view,
            self.sky.transmittance_view(),
            self.sky.sky_view_view(),
            self.sky.sampler(),
        );
        // clouds.commit_resize swapped in a fresh history pair and cleared history_valid.
        debug_assert!(!self.clouds.history_valid());
        for id in IMG_CLOUD_HISTORY {
            self.graph.invalidate(id);
        }

        self.post.commit_resize(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
            new_post,
            &self.frame_ubos,
            &self.atmo_ubos,
            &self.terrain_ubos,
            &self.shadow_ubos,
            self.hdr_color.view,
            self.depth.view,
            self.terrain.heightmap_view(),
            self.terrain.sampler(),
            self.sky.transmittance_view(),
            self.sky.sky_view_view(),
            self.sky.sampler(),
            self.shadows.csm_map.view,
            self.shadows.sampler,
        );
        // post.commit_resize replaced the TAA history pair and cleared both history flags.
        debug_assert!(!self.post.taa_history_valid() && !self.post.froxel_history_valid());
        for id in IMG_TAA_HISTORY {
            self.graph.invalidate(id);
        }
        self.graph.invalidate(IMG_FROXEL_INTEGRATED);

        self.water.commit_resize(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
            new_water,
            &self.frame_ubos,
            &self.atmo_ubos,
            &self.terrain_ubos,
            &self.shadow_ubos,
            self.depth.view,
            self.terrain.heightmap_view(),
            self.terrain.sampler(),
            self.sky.transmittance_view(),
            self.sky.sky_view_view(),
            self.sky.sampler(),
            self.shadows.csm_map.view,
            self.shadows.sampler,
            self.post.froxel_integrated.view,
            self.post.linear_sampler,
            self.clouds.weather_2d.view,
            self.clouds.repeat_sampler,
        );

        // water.commit_resize only swaps the scene-colour copy; the FFT operands are kept
        // and `water.fft_initialized` stays true, so IMG_WATER_FFT_H0 is not invalidated here.
        self.terrain.update_ao_view(
            &self.context.device,
            self.post.ao_blur.view,
            self.post.linear_sampler,
        );
        self.foliage
            .update_depth_view(&self.context.device, self.depth.view);
        self.fog_lab
            .update_depth_view(&self.context.device, self.depth.view);
        self.sky.update_hdr_target(
            &self.context.device,
            &self.frame_ubos,
            &self.atmo_ubos,
            &self.hdr_color,
        );
        self.sky.attach_post_outputs(
            &self.context.device,
            self.post.taa_history[0].view,
            self.post.taa_history[1].view,
            self.post.bloom_chain.mip_views[0],
            self.post.exposure_buf.buffer,
            self.depth.view,
            self.post.dof_bokeh.view,
            self.post.dof_focus_buf.buffer,
            self.post.froxel_integrated.view,
            self.post.linear_sampler,
        );

        self.needs_resize = false;
        Ok(())
    }

    pub fn render_frame(
        &mut self,
        scene: &mut SceneState,
        hud_metrics: HudMetrics<'_>,
        egui_data: Option<EguiFrameData>,
        screenshot_target: Option<ScreenshotTarget<'_>>,
    ) -> Result<(), EngineError> {
        let completed = self.sync.completed_timeline_value(&self.context.device)?;
        self.deferred_deletions
            .flush_ready(&self.context.device, completed);

        {
            let _wait = crate::core::profile::scope("gpu_wait");
            self.sync.wait_for_current_frame(&self.context.device)?;
        }
        let frame_idx = self.sync.current_frame;
        self.meshes
            .update_cloth(frame_idx, scene.cloth_sim.as_ref());
        if scene.water_sim_enabled
            && let Some(bytes) = self.water.try_read_cascade_bytes(frame_idx)
        {
            let precip = scene
                .rain_intensity
                .max(scene.snow_intensity)
                .clamp(0.0, 1.0);
            scene.fft_water_grid.weather_boost =
                (1.0 + 0.45 * precip) * scene.tuning.water_ripple_scale.clamp(0.2, 2.5);
            scene
                .fft_water_grid
                .update_from_rgba16f_cascades(bytes, 1.0 / 60.0);
        }
        if !self.pending_egui_free[frame_idx].is_empty()
            && let Some(egui_r) = self.egui_renderer.as_mut()
        {
            let ids = std::mem::take(&mut self.pending_egui_free[frame_idx]);
            for id in ids {
                if let Err(e) = egui_r.free_texture(id) {
                    log::error!("egui free_texture failed: {e}");
                }
            }
        }
        if let Some(egui_frame) = egui_data.as_ref()
            && !egui_frame.textures_delta.set.is_empty()
            && let Some(egui_r) = self.egui_renderer.as_mut()
        {
            for (id, deltas) in &egui_frame.textures_delta.set {
                for delta in deltas {
                    if let Err(e) = egui_r.set_texture(
                        self.context.graphics_queue,
                        self.sync.frames[frame_idx].command_pool,
                        *id,
                        delta,
                    ) {
                        log::error!("egui set_texture failed: {e}");
                    }
                }
            }
        }
        let query_pool = self.query_pools[frame_idx];
        if self.query_written[frame_idx] {
            self.graph.collect_timings(
                &self.context.device,
                query_pool,
                self.timestamp_period_ms,
                &mut self.gpu_timings,
            );
        }
        let image_available = self.sync.frames[frame_idx].image_available;
        let cmd = self.sync.frames[frame_idx].command_buffer;

        let acquire_scope = crate::core::profile::scope("acquire");
        let acquire = unsafe {
            self.swapchain.loader.acquire_next_image(
                self.swapchain.swapchain,
                u64::MAX,
                image_available,
                vk::Fence::null(),
            )
        };
        let (image_index, suboptimal) = match acquire {
            Ok(pair) => pair,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.needs_resize = true;
                return Ok(());
            }
            Err(e) => {
                return Err(EngineError::Vulkan(format!(
                    "acquire_next_image failed: {e}"
                )));
            }
        };
        drop(acquire_scope);
        let record_scope = crate::core::profile::scope("record");
        let render_finished = self.sync.render_finished[image_index as usize];
        if suboptimal {
            self.needs_resize = true;
        }

        let extent = self.swapchain.extent;
        let sc_image = self.swapchain.images[image_index as usize];
        let sc_view = self.swapchain.views[image_index as usize];
        let jitter = halton_jitter_ndc(self.frame_counter, extent.width, extent.height);
        let dt_sec = (hud_metrics.frame_ms * 0.001).clamp(0.001, 0.25);
        let frame_uniform = FrameUniforms::from_scene_temporal(
            scene,
            extent.width,
            extent.height,
            self.prev_view_proj,
            jitter,
            dt_sec,
            self.frame_counter,
        );
        self.prev_view_proj =
            FrameUniforms::unjittered_view_proj(scene, extent.width, extent.height);
        self.frame_counter = self.frame_counter.wrapping_add(1);

        let atmo_uniform = AtmosphereUniforms::from_scene(scene);
        let terrain_uniform = TerrainUniforms::from_scene(scene, HEIGHTMAP_RES);
        let shadow_uniform = ShadowUniforms::from_scene(scene, extent.width, extent.height);

        self.frame_ubos[frame_idx].write_pod(&frame_uniform)?;
        self.atmo_ubos[frame_idx].write_pod(&atmo_uniform)?;
        self.terrain_ubos[frame_idx].write_pod(&terrain_uniform)?;
        self.shadow_ubos[frame_idx].write_pod(&shadow_uniform)?;

        // Preset / environment-mode switch (editor): history that is valid for the old scene
        // is not valid for the new one. Resets the subsystem flags and their graph slots
        // together, before this frame is planned.
        if scene.active_preset != self.last_preset || scene.environment_mode != self.last_env {
            self.last_preset = scene.active_preset;
            self.last_env = scene.environment_mode;
            self.invalidate_scene_history();
        }
        // Debug-only: the subsystem history flags and the planner's committed layouts must
        // agree before the next plan is derived from them (compiled out in release).
        self.debug_assert_history_flags_agree();

        let has_procedural = scene.tree_lab_mode || scene.runtime.has_any_procedural_feature();
        let use_graph = self.render_graph;
        let want_screenshot = screenshot_target.is_some() && self.swapchain.supports_transfer_src;
        let studio_fog = !has_procedural && scene.fog_sim.is_some();
        let has_clouds = scene
            .runtime
            .has_feature(crate::scene::runtime::SceneFeature::Clouds);
        let has_water = scene
            .runtime
            .has_feature(crate::scene::runtime::SceneFeature::Water);
        // The clouds compute and water passes are only declared with their retained history
        // slots when the subsystem actually records this frame.
        let clouds_run = has_procedural && !scene.tree_lab_mode && has_clouds;
        let water_run = has_procedural && !scene.tree_lab_mode && has_water;
        let hud_visible = !matches!(
            scene.environment_mode,
            crate::scene::asset::EnvironmentMode::Empty { .. }
        ) && (scene.show_hud || scene.show_crosshair || scene.show_menu);
        let egui_draw = egui_data.as_ref().is_some_and(|f| !f.primitives.is_empty())
            && self.egui_renderer.is_some();

        let device = &self.context.device;
        unsafe {
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| EngineError::Vulkan(format!("reset_command_buffer failed: {e}")))?;
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| EngineError::Vulkan(format!("begin_command_buffer failed: {e}")))?;
            device.cmd_reset_query_pool(cmd, query_pool, 0, 24);
        }
        if use_graph {
            // Every path (procedural and studio/empty/fog) is graph-planned. The planner emits
            // the frame-start ALL_COMMANDS barrier only when a retained image touched last
            // frame is written again this frame.
            let mut passes: Vec<PassDesc> = Vec::with_capacity(20);
            if has_procedural {
                // Per-frame procedural plan: the clouds/water nodes swap to their idle form
                // (no history declaration) when the subsystem skips recording.
                passes.push(PASS_SKY_LUTS);
                passes.push(PASS_PHYSICS);
                passes.push(PASS_SHADOW_CSM);
                passes.push(PASS_TERRAIN_DEPTH);
                passes.push(PASS_GTAO);
                passes.push(if clouds_run {
                    PASS_CLOUDS_COMPUTE
                } else {
                    PASS_CLOUDS_IDLE
                });
                passes.push(PASS_FOLIAGE_SCATTER);
                passes.push(PASS_TERRAIN_FORWARD);
                passes.push(PASS_SKY_HDR);
                passes.push(PASS_FOLIAGE_DRAW);
                passes.push(PASS_CLOUDS_COMPOSITE);
                passes.push(if water_run {
                    PASS_WATER
                } else {
                    PASS_WATER_IDLE
                });
                passes.push(PASS_POST_TAA);
                passes.push(PASS_TONEMAP);
            } else {
                // Studio frames still run the sky LUTs and the GPU physics step (recorded
                // below for every path), so the same two nodes open the studio plan.
                passes.push(PASS_SKY_LUTS);
                passes.push(PASS_PHYSICS);
                if studio_fog {
                    passes.push(PASS_STUDIO_FOG);
                    passes.push(PASS_FOG_LAB);
                } else {
                    passes.push(PASS_STUDIO);
                }
            }
            if hud_visible {
                passes.push(PASS_HUD);
            }
            if egui_draw {
                passes.push(PASS_EGUI);
            }
            if want_screenshot {
                passes.push(PASS_SCREENSHOT_COPY);
            }
            passes.push(PASS_PRESENT);
            self.graph.rebind(IMG_SWAPCHAIN, sc_image, sc_view, extent);
            self.graph.begin_frame(device, cmd, query_pool, &passes);
        } else {
            // Frame-start barrier: single-copy render targets (hdr_color, depth, CSM, TAA/bloom/AO/froxel
            // histories) are rewritten every frame while the previous frame may still be reading them.
            // Submission only waits on the swapchain acquire semaphore, so without this the frame N writes
            // can race frame N-1 reads (WAR). A global all-commands barrier covers every shared target.
            let frame_start = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            let frame_start_dep = vk::DependencyInfo::default().memory_barriers(&frame_start);
            unsafe {
                device.cmd_pipeline_barrier2(cmd, &frame_start_dep);
            }
        }
        let write_ts = |idx: u32| unsafe {
            device.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                query_pool,
                idx,
            );
        };
        // A recording error must end the command buffer before returning; otherwise the next
        // frame's reset_command_buffer fails with "buffer still in recording state" and every
        // later frame cascades.
        macro_rules! record_try {
            ($expr:expr) => {
                match $expr {
                    Ok(value) => value,
                    Err(err) => {
                        if use_graph {
                            self.graph.abort_frame(device, cmd);
                        }
                        unsafe {
                            let _ = device.end_command_buffer(cmd);
                        }
                        return Err(err);
                    }
                }
            };
        }

        // 1. Sky LUTs + optional Phase 3 GPU physics step.
        if use_graph {
            self.graph.begin_pass(device, cmd, PassId::SkyLuts);
        } else {
            write_ts(0);
        }
        self.sky.record_luts(device, cmd, frame_idx);
        if use_graph {
            self.graph.begin_pass(device, cmd, PassId::PhysicsStep);
        }
        self.physics.ensure_swe_ready(device, cmd);
        // Wind (foliage sway, cloud drift, cloth) and branch fracture must step every frame;
        // the SWE shallow-water step is gated by the scene flag inside.
        let gust_boost = if scene.wind_storm_mode { 2.4 } else { 1.0 };
        if scene.water_sim_enabled {
            self.physics.upload_impulses(
                frame_idx,
                scene.swe_origin_xz,
                128.0,
                &scene.pending_water_impulses,
            );
        }
        self.physics.record_step(
            device,
            cmd,
            crate::gfx::vulkan::physics::StepParams {
                frame_idx,
                time_sec: scene.elapsed_sec as f32,
                dt_sec,
                gust_boost,
                water_step: scene.water_sim_enabled,
            },
        );
        if use_graph {
            self.graph.end_pass(device, cmd, PassId::PhysicsStep);
            self.graph.end_pass(device, cmd, PassId::SkyLuts);
        } else {
            write_ts(1);
        }

        if !has_procedural {
            let rgb = match scene.environment_mode {
                crate::scene::asset::EnvironmentMode::Empty { background } => {
                    background.clear_rgb_f32()
                }
                crate::scene::asset::EnvironmentMode::Procedural => [0.0103, 0.0103, 0.0103],
            };
            if use_graph {
                // StudioMeshes owns the swapchain clear, the mesh draw, the depth clear and
                // the CSM legalization (record_clear_cascades). The planner transitions the
                // PerFrameWrite swapchain/depth from UNDEFINED; csm_map is Manual.
                self.graph.begin_pass(device, cmd, PassId::StudioMeshes);
            } else {
                cmd_image_barrier(
                    device,
                    cmd,
                    sc_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                );
            }
            let clear = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [rgb[0], rgb[1], rgb[2], 1.0],
                },
            };
            let color_att = [vk::RenderingAttachmentInfo::default()
                .image_view(sc_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear)];
            let rendering = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .layer_count(1)
                .color_attachments(&color_att);
            unsafe {
                device.cmd_begin_rendering(cmd, &rendering);
                device.cmd_end_rendering(cmd);
            }
            let white_bg = matches!(
                scene.environment_mode,
                crate::scene::asset::EnvironmentMode::Empty { background } if background.is_white()
            );
            if !use_graph {
                cmd_image_barrier(
                    device,
                    cmd,
                    self.depth.image,
                    vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                );
            }
            // Studio preview samples the CSM but never renders it: clear + legalize the layout.
            self.shadows.record_clear_cascades(device, cmd);
            self.meshes.record_swapchain_meshes(
                device,
                cmd,
                frame_idx,
                sc_view,
                extent,
                &self.depth,
                &scene.runtime,
                white_bg,
                scene.wireframe_mode,
            );
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::StudioMeshes);
            }
            if let Some(fog) = scene.fog_sim.as_ref() {
                if use_graph {
                    self.graph.begin_pass(device, cmd, PassId::FogLab);
                } else {
                    cmd_image_barrier(
                        device,
                        cmd,
                        self.depth.image,
                        vk::ImageAspectFlags::DEPTH,
                        vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                        // Everything that may read this depth image later in the frame: the fog
                        // lab samples it in fragment shaders, later passes also use it for depth
                        // tests and computes.
                        vk::PipelineStageFlags2::FRAGMENT_SHADER
                            | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                    );
                }
                self.fog_lab
                    .update_and_record(device, cmd, frame_idx, sc_view, extent, fog);
                if use_graph {
                    self.graph.end_pass(device, cmd, PassId::FogLab);
                }
            }
            if !use_graph {
                for idx in 2..=22 {
                    write_ts(idx);
                }
            }
        } else {
            let has_terrain = scene
                .runtime
                .has_feature(crate::scene::runtime::SceneFeature::Terrain);
            let has_sky = scene.tree_lab_mode
                || scene
                    .runtime
                    .has_feature(crate::scene::runtime::SceneFeature::SunAndSky);
            let has_foliage = scene
                .runtime
                .has_feature(crate::scene::runtime::SceneFeature::Foliage);
            // Full procedural landscape render passes (gated per RuntimeScene node).
            // 2. 3-cascade texel-snapped shadow map (CSM).
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::ShadowCsm);
            } else {
                write_ts(2);
            }
            let updated_csm = self.shadows.record_csm(
                device,
                cmd,
                frame_idx,
                self.terrain.vertex_buffer.buffer,
                self.terrain.solid_index_buffer.buffer,
                self.terrain.solid_index_count,
                self.terrain.ring_index_buffer.buffer,
                self.terrain.ring_index_count,
                self.terrain.ring_count,
                self.terrain.base_cell_size_m,
                64,
                [scene.camera.position.x, scene.camera.position.z],
                has_terrain && scene.show_terrain && !scene.tree_lab_mode,
            );
            self.meshes.record_shadows(
                device,
                cmd,
                frame_idx,
                &self.shadows.csm_map,
                &scene.runtime,
                updated_csm,
            );
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::ShadowCsm);
                // `record_csm` leaves the cascades in SHADER_READ_ONLY_OPTIMAL and the slot
                // declaration must say the same (the "shadows init" agreement hook).
                debug_assert!(self.shadows.is_initialized());
                self.graph.debug_assert_flag_agrees(
                    IMG_CSM_MAP,
                    self.shadows.is_initialized(),
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            } else {
                write_ts(3);
            }

            // 3. Terrain depth pre-pass + GTAO + Froxels.
            if use_graph {
                self.graph
                    .begin_pass(device, cmd, PassId::TerrainDepthPrepass);
            } else {
                write_ts(4);
                cmd_image_barrier(
                    device,
                    cmd,
                    self.depth.image,
                    vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                );
            }
            self.terrain.record_depth_prepass(
                device,
                cmd,
                frame_idx,
                &self.depth,
                [scene.camera.position.x, scene.camera.position.z],
                has_terrain && scene.show_terrain && !scene.tree_lab_mode,
            );
            if use_graph {
                self.graph
                    .end_pass(device, cmd, PassId::TerrainDepthPrepass);
            } else {
                write_ts(5);
            }

            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::GtaoFroxels);
            } else {
                write_ts(6);
                cmd_image_barrier(
                    device,
                    cmd,
                    self.depth.image,
                    vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::SHADER_SAMPLED_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                );
            }
            self.post.record_gtao_and_froxels(device, cmd, frame_idx);
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::GtaoFroxels);
            } else {
                write_ts(7);
            }

            // 4. Half-res clouds compute.
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::CloudsCompute);
            } else {
                write_ts(8);
            }
            let cloud_idx = if !clouds_run {
                0
            } else {
                self.clouds.record_clouds(device, cmd, frame_idx)
            };
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::CloudsCompute);
            } else {
                write_ts(9);
            }

            // 4b. GPU foliage scatter / tree_lab + foliage CSM shadow pass.
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::FoliageScatter);
            } else {
                write_ts(10);
            }
            if scene.tree_lab_mode {
                let sbs = self.gltf_mesh.is_active();
                let lineup = self.gltf_mesh.is_lineup();
                if !lineup {
                    self.foliage
                        .record_tree_lab(device, cmd, scene.lab.item, sbs);
                }
                if sbs {
                    let cp = scene.camera.position;
                    self.gltf_mesh.update_instances([cp.x, cp.y, cp.z]);
                    if !lineup {
                        self.foliage.record_shadows(
                            device,
                            cmd,
                            frame_idx,
                            &self.shadows.csm_map,
                            updated_csm,
                        );
                    }
                    self.gltf_mesh
                        .record_shadows(device, cmd, frame_idx, &self.shadows.csm_map);
                }
            } else if has_terrain && has_foliage && scene.show_terrain && scene.show_foliage {
                let ground_y = scene
                    .terrain_heights
                    .sample_height_m(scene.camera.position.x, scene.camera.position.z);
                let include_grass = (scene.camera.position.y - ground_y) < 220.0;
                self.foliage.record_scatter(
                    device,
                    cmd,
                    frame_idx,
                    [scene.camera.position.x, scene.camera.position.z],
                    include_grass,
                );
                self.foliage.record_shadows(
                    device,
                    cmd,
                    frame_idx,
                    &self.shadows.csm_map,
                    updated_csm,
                );
            }
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::FoliageScatter);
            } else {
                write_ts(11);
            }

            // 5. Forward PBR Terrain (read-only depth EQUAL, zero overdraw).
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::TerrainForward);
            } else {
                write_ts(12);
                cmd_image_barrier(
                    device,
                    cmd,
                    self.hdr_color.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                );
            }
            self.terrain.record_terrain(
                device,
                cmd,
                frame_idx,
                &self.hdr_color,
                &self.depth,
                [scene.camera.position.x, scene.camera.position.z],
                has_terrain && scene.show_terrain && !scene.tree_lab_mode,
                scene.wireframe_mode,
            );
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::TerrainForward);
            } else {
                write_ts(13);
            }

            // 5a. Sky HDR (also draws flat y = 0 reference ground in tree_lab_mode).
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::SkyHdr);
            } else {
                write_ts(14);
            }
            if has_sky {
                self.sky
                    .record_hdr_sky(device, cmd, frame_idx, &self.hdr_color, &self.depth);
            }
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::SkyHdr);
            } else {
                write_ts(15);
            }

            // 5b. Procedural foliage & rocks (optional, toggle with V).
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::FoliageDraw);
            } else {
                write_ts(16);
            }
            if scene.tree_lab_mode
                || (has_terrain && has_foliage && scene.show_terrain && scene.show_foliage)
            {
                if !use_graph {
                    cmd_image_barrier(
                        device,
                        cmd,
                        self.depth.image,
                        vk::ImageAspectFlags::DEPTH,
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                            | vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    );
                }
                if !(scene.tree_lab_mode && self.gltf_mesh.is_lineup()) {
                    self.foliage.record_foliage(
                        device,
                        cmd,
                        frame_idx,
                        &self.hdr_color,
                        &self.depth,
                        scene.wireframe_mode,
                    );
                }
                if scene.tree_lab_mode && self.gltf_mesh.is_active() {
                    self.gltf_mesh.record_draw(
                        device,
                        cmd,
                        frame_idx,
                        &self.hdr_color,
                        &self.depth,
                    );
                }
                if !use_graph {
                    cmd_image_barrier(
                        device,
                        cmd,
                        self.depth.image,
                        vk::ImageAspectFlags::DEPTH,
                        vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER
                            | vk::PipelineStageFlags2::COMPUTE_SHADER
                            | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        vk::AccessFlags2::SHADER_SAMPLED_READ
                            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                    );
                }
            }
            if scene.runtime.iter_meshes().next().is_some()
                || scene.splash_pool.active_splash_count() > 0
            {
                if !use_graph {
                    cmd_image_barrier(
                        device,
                        cmd,
                        self.depth.image,
                        vk::ImageAspectFlags::DEPTH,
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                            | vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    );
                }
                self.meshes.record_hdr_meshes(
                    device,
                    cmd,
                    frame_idx,
                    &self.hdr_color,
                    &self.depth,
                    &scene.runtime,
                    &scene.splash_pool,
                    !has_sky,
                    scene.wireframe_mode,
                );
                if !use_graph {
                    cmd_image_barrier(
                        device,
                        cmd,
                        self.depth.image,
                        vk::ImageAspectFlags::DEPTH,
                        vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER
                            | vk::PipelineStageFlags2::COMPUTE_SHADER
                            | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        vk::AccessFlags2::SHADER_SAMPLED_READ
                            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                    );
                }
            }
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::FoliageDraw);
            } else {
                write_ts(17);
            }

            // 5c. Clouds composite.
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::CloudsComposite);
            } else {
                write_ts(18);
            }
            if clouds_run {
                self.clouds
                    .record_composite(device, cmd, cloud_idx, &self.hdr_color, &self.depth);
            }
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::CloudsComposite);
            } else {
                write_ts(19);
            }

            // 5d. Water.
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::Water);
            } else {
                write_ts(20);
            }
            if water_run {
                let mut water_origin_xz = [0.0_f32, 0.0_f32];
                for i in 0..scene.runtime.ids.len() {
                    if scene.runtime.alive[i]
                        && scene.runtime.features[i]
                            == Some(crate::scene::runtime::SceneFeature::Water)
                    {
                        let wp = scene.runtime.world_transforms[i].w_axis.truncate();
                        water_origin_xz = [wp.x, wp.z];
                        break;
                    }
                }
                self.water.record_water(
                    device,
                    cmd,
                    frame_idx,
                    &self.hdr_color,
                    &self.depth,
                    scene.terrain.water_level_m,
                    scene.wireframe_mode,
                    scene.water_sim_enabled,
                    scene.swe_origin_xz,
                    128.0,
                    if scene.water_sim_enabled { 1.0 } else { 0.0 },
                    scene.water_debug_mode,
                    water_origin_xz,
                    scene.water_settings,
                );
            }
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::Water);
            } else {
                write_ts(21);
            }

            // 6. TAA -> Auto-Exposure -> 5-mip Bloom.
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::PostTaa);
            } else {
                write_ts(22);
                cmd_image_barrier(
                    device,
                    cmd,
                    self.hdr_color.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                );
            }
            let dof_active = scene.is_dof_active();
            let taa_out_idx = self
                .post
                .record_taa_exposure_bloom(device, cmd, frame_idx, extent, dof_active);
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::PostTaa);
            }

            // 7. AgX tonemap from resolved TAA output + Bloom + Auto-Exposure into swapchain.
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::Tonemap);
            } else {
                cmd_image_barrier(
                    device,
                    cmd,
                    sc_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                );
            }
            let inspect_dof = if dof_active { 1.0 } else { 0.0 };
            self.sky.record_tonemap(
                device,
                cmd,
                taa_out_idx,
                sc_view,
                extent,
                self.swapchain.is_srgb,
                inspect_dof,
            );
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::Tonemap);
            }
        }

        // 8. Optional minimal top-left FPS/telemetry HUD overlay (F3), menu (M) & center crosshair dot.
        if hud_visible {
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::Hud);
            }
            record_try!(
                self.hud
                    .record(device, cmd, frame_idx, sc_view, extent, hud_metrics)
            );
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::Hud);
            }
        }

        // 8b. Optional native egui Editor / Play overlay pass.
        if let Some(egui_frame) = egui_data
            && let Some(egui_r) = self.egui_renderer.as_mut()
        {
            if !egui_frame.primitives.is_empty() {
                if use_graph {
                    self.graph.begin_pass(device, cmd, PassId::Egui);
                }
                let color_att = [vk::RenderingAttachmentInfo::default()
                    .image_view(sc_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let rendering = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent,
                    })
                    .layer_count(1)
                    .color_attachments(&color_att);
                unsafe {
                    device.cmd_begin_rendering(cmd, &rendering);
                    if let Err(e) = egui_r.cmd_draw(
                        cmd,
                        extent,
                        egui_frame.pixels_per_point,
                        &egui_frame.primitives,
                    ) {
                        log::error!("egui cmd_draw failed: {e}");
                    }
                    device.cmd_end_rendering(cmd);
                }
                if use_graph {
                    self.graph.end_pass(device, cmd, PassId::Egui);
                }
            }
            if !egui_frame.textures_delta.free.is_empty() {
                self.pending_egui_free[frame_idx]
                    .extend(egui_frame.textures_delta.free.iter().copied());
            }
            let mut td = egui_frame.textures_delta;
            td.clear();
        }
        if !use_graph {
            write_ts(23);
        }
        self.query_written[frame_idx] = true;

        // 9. Optional screenshot copy + present transition.
        let mut screenshot_buf = if want_screenshot {
            let byte_len = (extent.width as u64) * (extent.height as u64) * 4;
            let buf = record_try!(GpuBuffer::new_host_visible(
                device,
                &mut self.context.allocator,
                &mut self.budget,
                "screenshot_readback",
                byte_len,
                vk::BufferUsageFlags::TRANSFER_DST,
                VramCategory::Misc,
            ));
            if use_graph {
                self.graph.begin_pass(device, cmd, PassId::ScreenshotCopy);
            } else {
                cmd_image_barrier(
                    device,
                    cmd,
                    sc_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                );
            }
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                })];
            unsafe {
                device.cmd_copy_image_to_buffer(
                    cmd,
                    sc_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buf.buffer,
                    &region,
                );
            }
            if use_graph {
                self.graph.end_pass(device, cmd, PassId::ScreenshotCopy);
            } else {
                cmd_image_barrier(
                    device,
                    cmd,
                    sc_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                );
            }
            Some(buf)
        } else {
            if !use_graph {
                cmd_image_barrier(
                    device,
                    cmd,
                    sc_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                );
            }
            None
        };

        if use_graph {
            // Emits the swapchain transition to PRESENT_SRC_KHR (from TRANSFER_SRC after a
            // screenshot copy, otherwise from the tonemap color attachment).
            self.graph.begin_pass(device, cmd, PassId::Present);
            self.graph.end_pass(device, cmd, PassId::Present);
        }

        drop(record_scope);
        let submit_scope = crate::core::profile::scope("submit");
        unsafe { device.end_command_buffer(cmd) }
            .map_err(|e| EngineError::Vulkan(format!("end_command_buffer failed: {e}")))?;

        let signal_timeline_value = self.sync.advance_frame();
        let wait_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(image_available)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
        let signal_infos = [
            vk::SemaphoreSubmitInfo::default()
                .semaphore(render_finished)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.sync.timeline_semaphore)
                .value(signal_timeline_value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        ];
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&signal_infos)];

        unsafe {
            device
                .queue_submit2(self.context.graphics_queue, &submit, vk::Fence::null())
                .map_err(|e| EngineError::Vulkan(format!("queue_submit2 failed: {e}")))?;
        }
        drop(submit_scope);

        if let (Some(target), Some(mut buf)) = (screenshot_target, screenshot_buf.take()) {
            let sems = [self.sync.timeline_semaphore];
            let vals = [signal_timeline_value];
            let wait_info = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            unsafe { device.wait_semaphores(&wait_info, u64::MAX) }
                .map_err(|e| EngineError::Vulkan(format!("wait screenshot failed: {e}")))?;
            let px_count = (extent.width as usize) * (extent.height as usize);
            let raw_words = buf.read_slice_f32(px_count)?;
            let mut bytes = bytemuck::cast_slice::<f32, u8>(&raw_words).to_vec();
            let is_bgra = matches!(
                self.swapchain.format,
                vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM
            );
            if is_bgra {
                for px in bytes.as_chunks_mut::<4>().0 {
                    px.swap(0, 2);
                }
            }
            for px in bytes.as_chunks_mut::<4>().0 {
                px[3] = 255;
            }
            match target {
                ScreenshotTarget::File(path) => {
                    write_rgba_png(path, extent.width, extent.height, &bytes)?;
                    log::info!(
                        "Screenshot saved: {} ({}x{})",
                        path.display(),
                        extent.width,
                        extent.height
                    );
                }
                ScreenshotTarget::Clipboard => {
                    let png = encode_rgba_png(extent.width, extent.height, &bytes)?;
                    copy_png_to_clipboard(png);
                    log::info!(
                        "Screenshot queued for clipboard ({}x{})",
                        extent.width,
                        extent.height
                    );
                }
            }
            buf.destroy(
                &self.context.device,
                &mut self.context.allocator,
                &mut self.budget,
            );
        }

        let wait_sems = [render_finished];
        let swapchains = [self.swapchain.swapchain];
        let image_indices = [image_index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&image_indices);

        match unsafe {
            self.swapchain
                .loader
                .queue_present(self.context.graphics_queue, &present_info)
        } {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.needs_resize = true;
            }
            Err(e) => return Err(EngineError::Vulkan(format!("queue_present failed: {e}"))),
        }

        Ok(())
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        let _ = unsafe { self.context.device.device_wait_idle() };
        self.deferred_deletions.flush_all(&self.context.device);
        for pool in self.query_pools {
            unsafe { self.context.device.destroy_query_pool(pool, None) };
        }
        self.hud.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.post.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.physics.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.meshes.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.fog_lab.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.foliage.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.water.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.clouds.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.shadows.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.terrain.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.sky.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        for buf in &mut self.shadow_ubos {
            buf.destroy(
                &self.context.device,
                &mut self.context.allocator,
                &mut self.budget,
            );
        }
        for buf in &mut self.terrain_ubos {
            buf.destroy(
                &self.context.device,
                &mut self.context.allocator,
                &mut self.budget,
            );
        }
        for buf in &mut self.frame_ubos {
            buf.destroy(
                &self.context.device,
                &mut self.context.allocator,
                &mut self.budget,
            );
        }
        for buf in &mut self.atmo_ubos {
            buf.destroy(
                &self.context.device,
                &mut self.context.allocator,
                &mut self.budget,
            );
        }
        self.hdr_color.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.depth.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.gltf_mesh.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        self.materials.destroy(
            &self.context.device,
            &mut self.context.allocator,
            &mut self.budget,
        );
        drop(self.egui_renderer.take());
        self.swapchain.destroy(&self.context.device);
        self.sync.destroy(&self.context.device);
        self.context.drop_allocator();
    }
}

/// Imports a renderer-owned image into the graph registry and asserts the fixed id order.
fn import_graph_image(
    registry: &mut GraphRegistry,
    image: &GpuImage,
    aspect: vk::ImageAspectFlags,
    lifetime: Lifetime,
    want: ImageId,
) {
    let id = registry.import(
        image.image,
        image.view,
        image.extent,
        image.format,
        aspect,
        lifetime,
    );
    assert_eq!(id, want, "render graph image import order changed");
}

/// Releases the swapchain and render targets built for a resize that cannot be committed because
/// a later pass failed to prepare its own targets.
fn discard_new_resize_targets(
    device: &ash::Device,
    allocator: &mut gpu_allocator::vulkan::Allocator,
    budget: &mut VramBudgetTracker,
    mut swapchain: SwapchainState,
    mut hdr_color: GpuImage,
    mut depth: GpuImage,
) {
    swapchain.destroy(device);
    hdr_color.destroy(device, allocator, budget);
    depth.destroy(device, allocator, budget);
}

fn create_render_targets(
    ctx: &mut VulkanContext,
    budget: &mut VramBudgetTracker,
    extent: vk::Extent2D,
) -> Result<(GpuImage, GpuImage), EngineError> {
    let hdr_color = GpuImage::new(
        &ctx.device,
        &mut ctx.allocator,
        budget,
        "hdr_color",
        extent,
        ctx.hdr_format,
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
        VramCategory::HdrTargets,
    )?;
    let depth = GpuImage::new(
        &ctx.device,
        &mut ctx.allocator,
        budget,
        "depth_reversed_z",
        extent,
        vk::Format::D32_SFLOAT,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::DEPTH,
        VramCategory::HdrTargets,
    )?;
    Ok((hdr_color, depth))
}

fn parse_gltf_bench_config_from_env() -> GltfBenchConfig {
    let mut raw_path = None;
    let mut use_lod = false;
    let mut lineup = false;
    let mut force_lod = None;
    let mut count = 1usize;
    for arg in std::env::args().skip(1) {
        if let Some(v) = arg.strip_prefix("--gltf-test=") {
            raw_path = Some(std::path::PathBuf::from(v));
        } else if arg == "--gltf-lod" {
            use_lod = true;
        } else if arg == "--gltf-lineup" {
            lineup = true;
        } else if let Some(v) = arg.strip_prefix("--gltf-lod-force=") {
            force_lod = v.parse::<u32>().ok();
        } else if let Some(v) = arg.strip_prefix("--gltf-count=")
            && let Ok(n) = v.parse::<usize>()
        {
            count = n.max(1);
        }
    }
    GltfBenchConfig {
        raw_path,
        use_lod,
        lineup,
        force_lod,
        count,
    }
}

fn create_ubos(
    ctx: &mut VulkanContext,
    budget: &mut VramBudgetTracker,
    name: &str,
    size_bytes: u64,
) -> Result<[GpuBuffer; FRAMES_IN_FLIGHT], EngineError> {
    let mut bufs = Vec::with_capacity(FRAMES_IN_FLIGHT);
    for i in 0..FRAMES_IN_FLIGHT {
        bufs.push(GpuBuffer::new_host_visible(
            &ctx.device,
            &mut ctx.allocator,
            budget,
            &format!("{name}_{i}"),
            size_bytes,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            VramCategory::Misc,
        )?);
    }
    bufs.try_into()
        .map_err(|_| EngineError::Vulkan("UBO array size mismatch".into()))
}
