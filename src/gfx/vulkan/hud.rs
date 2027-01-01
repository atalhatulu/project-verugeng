//! Minimal top-left FPS and telemetry HUD overlay (toggle with F3).

use ash::vk;
use bytemuck::{Pod, Zeroable};
use gpu_allocator::vulkan::Allocator;

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};
use crate::gfx::vulkan::buffer::GpuBuffer;
use crate::gfx::vulkan::image::GpuImage;
use crate::gfx::vulkan::pipeline::create_shader_module;
use crate::gfx::vulkan::sync::{FRAMES_IN_FLIGHT, cmd_image_barrier};

const HUD_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/hud/hud.vert.spv"));
const HUD_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/hud/hud.frag.spv"));

const MAX_HUD_VERTS: usize = 6 * 3072;
const ATLAS_COLS: u32 = 16;
const ATLAS_ROWS: u32 = 5;
const CELL_W: u32 = 6;
const CELL_H: u32 = 8;
const ATLAS_W: u32 = ATLAS_COLS * CELL_W;
const ATLAS_H: u32 = ATLAS_ROWS * CELL_H;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HudVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HudPush {
    viewport_size: [f32; 2],
}

#[derive(Clone, Copy, Default, Debug)]
pub struct GpuPassTimings {
    pub sky_ms: f32,
    pub shadow_ms: f32,
    pub terrain_ms: f32,
    pub aof_ms: f32,
    pub clouds_ms: f32,
    pub water_ms: f32,
    pub foliage_ms: f32,
    /// Scatter compute + foliage CSM shadow pass (first half of `foliage_ms`).
    pub foliage_setup_ms: f32,
    /// Main foliage colour pass (second half of `foliage_ms`).
    pub foliage_draw_ms: f32,
    pub post_ms: f32,
    pub total_gpu_ms: f32,
}

#[derive(Clone, Copy)]
pub struct HudLabel<'a> {
    pub x: f32,
    pub y: f32,
    pub text: &'a str,
}

#[derive(Clone, Copy)]
pub struct HudMenuItem<'a> {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub label: &'a str,
    pub value: &'a str,
    pub active: bool,
    pub hovered: bool,
    pub is_header: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum CrosshairMode {
    #[default]
    Normal,
    Interactable,
    Holding,
}

#[derive(Clone, Copy)]
pub struct HudMetrics<'a> {
    pub fps: f32,
    pub frame_ms: f32,
    pub mode_label: &'a str,
    pub is_crouching: bool,
    pub pos: [f32; 3],
    pub sun_el_deg: f32,
    pub sun_az_deg: f32,
    pub time_hours: f64,
    pub time_speed: f64,
    pub vram_used_mib: f64,
    pub vram_budget_mib: u64,
    pub shader_status: &'a str,
    pub wireframe: bool,
    pub show_telemetry: bool,
    pub show_crosshair: bool,
    pub crosshair_mode: CrosshairMode,
    pub dof_active: bool,
    pub menu_open: bool,
    pub menu_panel: [f32; 4],
    pub menu_items: &'a [HudMenuItem<'a>],
    pub gpu_timings: GpuPassTimings,
    pub labels: &'a [HudLabel<'a>],
}

pub struct HudSystem {
    atlas: GpuImage,
    sampler: vk::Sampler,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    invert_pipeline: vk::Pipeline,
    desc_set: vk::DescriptorSet,
    vertex_buffers: [GpuBuffer; FRAMES_IN_FLIGHT],
    /// Reused across frames so the HUD does not allocate ~100 KB of vertices per frame.
    verts_scratch: Vec<HudVertex>,
    invert_scratch: Vec<HudVertex>,
}

impl HudSystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        queue: vk::Queue,
        command_pool: vk::CommandPool,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        swapchain_format: vk::Format,
    ) -> Result<Self, EngineError> {
        let atlas_pixels = build_font_atlas();
        let atlas = GpuImage::new(
            device,
            allocator,
            budget,
            "hud_font_atlas",
            vk::Extent2D {
                width: ATLAS_W,
                height: ATLAS_H,
            },
            vk::Format::R8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            VramCategory::Misc,
        )?;

        let mut staging = GpuBuffer::new_host_visible(
            device,
            allocator,
            budget,
            "hud_atlas_staging",
            atlas_pixels.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            VramCategory::Misc,
        )?;
        staging.write_slice(&atlas_pixels)?;

        upload_atlas(device, queue, command_pool, &staging, &atlas)?;
        staging.destroy(device, allocator, budget);

        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create hud sampler failed: {e}")))?;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
        }];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create hud pool failed: {e}")))?;

        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create hud set layout failed: {e}")))?;

        let layouts = [set_layout];
        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: std::mem::size_of::<HudPush>() as u32,
        }];
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("create hud pipe layout failed: {e}")))?;

        let pipeline = create_hud_pipeline(device, pipeline_layout, swapchain_format, false)?;
        let invert_pipeline = create_hud_pipeline(device, pipeline_layout, swapchain_format, true)?;
        let desc_set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| EngineError::Vulkan(format!("alloc hud desc set failed: {e}")))?[0];

        let img_info = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(atlas.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        unsafe {
            device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_info)],
                &[],
            );
        }

        let vb_size = (MAX_HUD_VERTS * std::mem::size_of::<HudVertex>()) as u64;
        let vertex_buffers = [
            GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "hud_vb_0",
                vb_size,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                VramCategory::Misc,
            )?,
            GpuBuffer::new_host_visible(
                device,
                allocator,
                budget,
                "hud_vb_1",
                vb_size,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                VramCategory::Misc,
            )?,
        ];

        Ok(Self {
            atlas,
            sampler,
            pool,
            set_layout,
            pipeline_layout,
            pipeline,
            invert_pipeline,
            desc_set,
            vertex_buffers,
            verts_scratch: Vec::with_capacity(MAX_HUD_VERTS),
            invert_scratch: Vec::with_capacity(64),
        })
    }

    pub fn record(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        swapchain_view: vk::ImageView,
        extent: vk::Extent2D,
        metrics: HudMetrics<'_>,
    ) -> Result<(), EngineError> {
        let mut verts = std::mem::take(&mut self.verts_scratch);
        verts.clear();
        if verts.capacity() < MAX_HUD_VERTS {
            verts.reserve(MAX_HUD_VERTS - verts.capacity());
        }
        let state_tag = if metrics.is_crouching {
            "CROUCH"
        } else {
            metrics.mode_label
        };
        let total_minutes = (metrics.time_hours.rem_euclid(24.0) * 60.0).floor() as u32;
        let hh = (total_minutes / 60) % 24;
        let mm = total_minutes % 60;
        let lines = [
            format!("FPS  {:.0}  ({:.2} MS)", metrics.fps, metrics.frame_ms),
            format!("MODE {}  [2X SPACE FLY]", state_tag),
            format!(
                "POS  {:.1}  {:.1}  {:.1}",
                metrics.pos[0], metrics.pos[1], metrics.pos[2]
            ),
            format!(
                "TIME {:02}:{:02} ({:.0}X) [T SPD]",
                hh, mm, metrics.time_speed
            ),
            format!(
                "SUN  EL {:.1}  AZ {:.0}",
                metrics.sun_el_deg, metrics.sun_az_deg
            ),
            format!(
                "VRAM {:.1} / {} MIB",
                metrics.vram_used_mib, metrics.vram_budget_mib
            ),
            format!(
                "SHDR {}  [M MENU  F2 {}  F3 HUD  C {}]",
                metrics.shader_status,
                if metrics.wireframe { "WIRE:ON" } else { "WIRE" },
                if metrics.dof_active { "DOF:ON" } else { "DOF" }
            ),
            format!(
                "GPU  TER {:.2} AOF {:.2} CLD {:.2} WTR {:.2}",
                metrics.gpu_timings.terrain_ms,
                metrics.gpu_timings.aof_ms,
                metrics.gpu_timings.clouds_ms,
                metrics.gpu_timings.water_ms,
            ),
            format!(
                "     TRE {:.2} SKY {:.2} SHD {:.2} PST {:.2} TOT {:.2}",
                metrics.gpu_timings.foliage_ms,
                metrics.gpu_timings.sky_ms,
                metrics.gpu_timings.shadow_ms,
                metrics.gpu_timings.post_ms,
                metrics.gpu_timings.total_gpu_ms,
            ),
        ];

        let scale = 2.0_f32;
        let char_adv = 6.0 * scale;
        let line_h = 10.0 * scale;
        let pad_x = 12.0_f32;
        let pad_y = 10.0_f32;
        let origin_x = 12.0_f32;
        let origin_y = 12.0_f32;
        let max_len = lines.iter().map(|l| l.len()).max().unwrap_or(1) as f32;
        let box_w = max_len * char_adv + pad_x * 2.0;
        let box_h = lines.len() as f32 * line_h + pad_y * 2.0 - 2.0 * scale;

        // Solid white pixel at bottom-right cell (row 4, col 15) for background quad & crosshair.
        let white_uv = [
            ((15 * CELL_W + 2) as f32) / ATLAS_W as f32,
            ((4 * CELL_H + 2) as f32) / ATLAS_H as f32,
        ];

        if metrics.show_telemetry {
            push_quad(
                &mut verts,
                origin_x,
                origin_y,
                box_w,
                box_h,
                white_uv,
                white_uv,
                [0.04, 0.05, 0.07, 0.62],
            );

            let text_color = [0.92, 0.96, 1.0, 0.96];
            for (row, line) in lines.iter().enumerate() {
                let y = origin_y + pad_y + row as f32 * line_h;
                for (col, ch) in line.chars().enumerate() {
                    let c = ch.to_ascii_uppercase();
                    let code = c as u32;
                    if !(32..=95).contains(&code) {
                        continue;
                    }
                    let idx = code - 32;
                    let gx = idx % ATLAS_COLS;
                    let gy = idx / ATLAS_COLS;
                    let u0 = (gx * CELL_W) as f32 / ATLAS_W as f32;
                    let v0 = (gy * CELL_H) as f32 / ATLAS_H as f32;
                    let u1 = (gx * CELL_W + 5) as f32 / ATLAS_W as f32;
                    let v1 = (gy * CELL_H + 7) as f32 / ATLAS_H as f32;
                    let x = origin_x + pad_x + col as f32 * char_adv;
                    push_quad(
                        &mut verts,
                        x,
                        y,
                        5.0 * scale,
                        7.0 * scale,
                        [u0, v0],
                        [u1, v1],
                        text_color,
                    );
                }
            }
        }

        let mut invert_verts = std::mem::take(&mut self.invert_scratch);
        invert_verts.clear();
        if metrics.show_crosshair {
            let cx = extent.width as f32 * 0.5;
            let cy = extent.height as f32 * 0.5;
            let white = [1.0, 1.0, 1.0, 1.0];
            match metrics.crosshair_mode {
                CrosshairMode::Normal => {
                    push_quad(
                        &mut invert_verts,
                        cx - 1.5,
                        cy - 1.5,
                        3.0,
                        3.0,
                        white_uv,
                        white_uv,
                        white,
                    );
                }
                CrosshairMode::Interactable | CrosshairMode::Holding => {
                    let (r, len) = if metrics.crosshair_mode == CrosshairMode::Holding {
                        (6.0_f32, 4.0_f32)
                    } else {
                        (9.0_f32, 5.0_f32)
                    };
                    let t = 2.0_f32;
                    let corners = [
                        (cx - r, cy - r, 1.0_f32, 1.0_f32),
                        (cx + r, cy - r, -1.0_f32, 1.0_f32),
                        (cx - r, cy + r, 1.0_f32, -1.0_f32),
                        (cx + r, cy + r, -1.0_f32, -1.0_f32),
                    ];
                    for (kx, ky, sx, sy) in corners {
                        let hx = if sx > 0.0 { kx } else { kx - len };
                        let hy = if sy > 0.0 { ky } else { ky - t };
                        let vx = if sx > 0.0 { kx } else { kx - t };
                        let vy = if sy > 0.0 { ky } else { ky - len };
                        push_quad(&mut invert_verts, hx, hy, len, t, white_uv, white_uv, white);
                        push_quad(&mut invert_verts, vx, vy, t, len, white_uv, white_uv, white);
                    }
                    push_quad(
                        &mut invert_verts,
                        cx - 1.5,
                        cy - 1.5,
                        3.0,
                        3.0,
                        white_uv,
                        white_uv,
                        white,
                    );
                }
            }
        }

        for label in metrics.labels {
            let lscale = 2.5_f32;
            let ladv = 6.0 * lscale;
            let lpad_x = 8.0_f32;
            let lpad_y = 6.0_f32;
            let lw = label.text.len() as f32 * ladv - lscale;
            let lh = 7.0 * lscale;
            let bx = label.x - lw * 0.5 - lpad_x;
            let by = label.y - lh * 0.5 - lpad_y;
            push_quad(
                &mut verts,
                bx,
                by,
                lw + lpad_x * 2.0,
                lh + lpad_y * 2.0,
                white_uv,
                white_uv,
                [0.04, 0.06, 0.10, 0.58],
            );
            let ly = by + lpad_y;
            for (col, ch) in label.text.chars().enumerate() {
                let c = ch.to_ascii_uppercase();
                let code = c as u32;
                if !(32..=95).contains(&code) {
                    continue;
                }
                let idx = code - 32;
                let gx = idx % ATLAS_COLS;
                let gy = idx / ATLAS_COLS;
                let u0 = (gx * CELL_W) as f32 / ATLAS_W as f32;
                let v0 = (gy * CELL_H) as f32 / ATLAS_H as f32;
                let u1 = (gx * CELL_W + 5) as f32 / ATLAS_W as f32;
                let v1 = (gy * CELL_H + 7) as f32 / ATLAS_H as f32;
                let lx = bx + lpad_x + col as f32 * ladv;
                push_quad(
                    &mut verts,
                    lx,
                    ly,
                    5.0 * lscale,
                    7.0 * lscale,
                    [u0, v0],
                    [u1, v1],
                    [1.0, 1.0, 1.0, 1.0],
                );
            }
        }

        if metrics.menu_open && metrics.menu_panel[2] > 0.0 && metrics.menu_panel[3] > 0.0 {
            let [px, py, pw, ph] = metrics.menu_panel;
            // Panel background + subtle border accent.
            push_quad(
                &mut verts,
                px,
                py,
                pw,
                ph,
                white_uv,
                white_uv,
                [0.04, 0.06, 0.09, 0.86],
            );
            let border = [0.24, 0.42, 0.62, 0.72];
            push_quad(&mut verts, px, py, pw, 2.0, white_uv, white_uv, border);
            push_quad(
                &mut verts,
                px,
                py + ph - 1.0,
                pw,
                1.0,
                white_uv,
                white_uv,
                border,
            );
            push_quad(&mut verts, px, py, 1.0, ph, white_uv, white_uv, border);
            push_quad(
                &mut verts,
                px + pw - 1.0,
                py,
                1.0,
                ph,
                white_uv,
                white_uv,
                border,
            );

            let mscale = 2.0_f32;
            let madv = 6.0 * mscale;
            let mtext_h = 7.0 * mscale;

            for item in metrics.menu_items {
                if item.is_header {
                    let ty = item.y + (item.h - mtext_h) * 0.5;
                    push_text(
                        &mut verts,
                        item.x + 6.0,
                        ty,
                        mscale,
                        item.label,
                        [0.58, 0.78, 0.98, 0.95],
                    );
                    push_quad(
                        &mut verts,
                        item.x + 4.0,
                        item.y + item.h - 2.0,
                        item.w - 8.0,
                        1.0,
                        white_uv,
                        white_uv,
                        [0.24, 0.36, 0.50, 0.55],
                    );
                    continue;
                }

                let bg = if item.hovered {
                    [0.18, 0.28, 0.40, 0.94]
                } else if item.active {
                    [0.09, 0.22, 0.19, 0.88]
                } else {
                    [0.08, 0.11, 0.15, 0.78]
                };
                push_quad(
                    &mut verts, item.x, item.y, item.w, item.h, white_uv, white_uv, bg,
                );

                let ty = item.y + (item.h - mtext_h) * 0.5;
                push_text(
                    &mut verts,
                    item.x + 8.0,
                    ty,
                    mscale,
                    item.label,
                    [0.92, 0.96, 1.0, 0.98],
                );
                if !item.value.is_empty() {
                    let vw = item.value.len() as f32 * madv - mscale;
                    let val_col = if item.active {
                        [0.45, 0.95, 0.65, 1.0]
                    } else {
                        [0.78, 0.82, 0.88, 0.88]
                    };
                    push_text(
                        &mut verts,
                        item.x + item.w - vw - 8.0,
                        ty,
                        mscale,
                        item.value,
                        val_col,
                    );
                }
            }
        }

        let normal_count = verts.len().min(MAX_HUD_VERTS);
        verts.truncate(normal_count);
        let remaining = MAX_HUD_VERTS.saturating_sub(normal_count);
        let invert_count = invert_verts.len().min(remaining);
        verts.extend_from_slice(&invert_verts[..invert_count]);
        self.vertex_buffers[frame_idx].write_slice(&verts)?;

        let color_att = [vk::RenderingAttachmentInfo::default()
            .image_view(swapchain_view)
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
        let push = HudPush {
            viewport_size: [extent.width as f32, extent.height as f32],
        };

        unsafe {
            device.cmd_begin_rendering(cmd, &rendering);
            device.cmd_set_viewport(cmd, 0, &viewport);
            device.cmd_set_scissor(cmd, 0, &scissor);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[self.desc_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffers[frame_idx].buffer], &[0]);
            if normal_count > 0 {
                device.cmd_draw(cmd, normal_count as u32, 1, 0, 0);
            }
            if invert_count > 0 {
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.invert_pipeline,
                );
                device.cmd_draw(cmd, invert_count as u32, 1, normal_count as u32, 0);
            }
            device.cmd_end_rendering(cmd);
        }
        self.verts_scratch = verts;
        self.invert_scratch = invert_verts;
        Ok(())
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        for vb in &mut self.vertex_buffers {
            vb.destroy(device, allocator, budget);
        }
        unsafe {
            device.destroy_pipeline(self.invert_pipeline, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.sampler, None);
        }
        self.atlas.destroy(device, allocator, budget);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_quad(
    out: &mut Vec<HudVertex>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    uv0: [f32; 2],
    uv1: [f32; 2],
    color: [f32; 4],
) {
    let v00 = HudVertex {
        pos: [x, y],
        uv: [uv0[0], uv0[1]],
        color,
    };
    let v10 = HudVertex {
        pos: [x + w, y],
        uv: [uv1[0], uv0[1]],
        color,
    };
    let v01 = HudVertex {
        pos: [x, y + h],
        uv: [uv0[0], uv1[1]],
        color,
    };
    let v11 = HudVertex {
        pos: [x + w, y + h],
        uv: [uv1[0], uv1[1]],
        color,
    };
    out.extend_from_slice(&[v00, v01, v10, v10, v01, v11]);
}

fn push_text(out: &mut Vec<HudVertex>, x: f32, y: f32, scale: f32, text: &str, color: [f32; 4]) {
    let char_adv = 6.0 * scale;
    for (col, ch) in text.chars().enumerate() {
        let c = ch.to_ascii_uppercase();
        let code = c as u32;
        if !(32..=95).contains(&code) {
            continue;
        }
        let idx = code - 32;
        let gx = idx % ATLAS_COLS;
        let gy = idx / ATLAS_COLS;
        let u0 = (gx * CELL_W) as f32 / ATLAS_W as f32;
        let v0 = (gy * CELL_H) as f32 / ATLAS_H as f32;
        let u1 = (gx * CELL_W + 5) as f32 / ATLAS_W as f32;
        let v1 = (gy * CELL_H + 7) as f32 / ATLAS_H as f32;
        push_quad(
            out,
            x + col as f32 * char_adv,
            y,
            5.0 * scale,
            7.0 * scale,
            [u0, v0],
            [u1, v1],
            color,
        );
    }
}

fn upload_atlas(
    device: &ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    staging: &GpuBuffer,
    atlas: &GpuImage,
) -> Result<(), EngineError> {
    let cmd = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }
    .map_err(|e| EngineError::Vulkan(format!("alloc hud upload cmd failed: {e}")))?[0];

    unsafe {
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| EngineError::Vulkan(format!("begin hud upload cmd failed: {e}")))?;
    }

    cmd_image_barrier(
        device,
        cmd,
        atlas.image,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::NONE,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
    );
    let region = [vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width: ATLAS_W,
            height: ATLAS_H,
            depth: 1,
        })];
    unsafe {
        device.cmd_copy_buffer_to_image(
            cmd,
            staging.buffer,
            atlas.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
        );
    }
    cmd_image_barrier(
        device,
        cmd,
        atlas.image,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::FRAGMENT_SHADER,
        vk::AccessFlags2::SHADER_SAMPLED_READ,
    );

    unsafe {
        device
            .end_command_buffer(cmd)
            .map_err(|e| EngineError::Vulkan(format!("end hud upload cmd failed: {e}")))?;
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| EngineError::Vulkan(format!("create hud fence failed: {e}")))?;
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
        device
            .queue_submit2(queue, &submit, fence)
            .map_err(|e| EngineError::Vulkan(format!("hud upload submit failed: {e}")))?;
        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .map_err(|e| EngineError::Vulkan(format!("hud upload wait failed: {e}")))?;
        device.destroy_fence(fence, None);
        device.free_command_buffers(command_pool, &[cmd]);
    }
    Ok(())
}

fn create_hud_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    color_format: vk::Format,
    invert: bool,
) -> Result<vk::Pipeline, EngineError> {
    let vert = create_shader_module(device, HUD_VERT_SPV)?;
    let frag = create_shader_module(device, HUD_FRAG_SPV)?;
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
    let bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: std::mem::size_of::<HudVertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attrs = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 8,
        },
        vk::VertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 16,
        },
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
    let blend_att = if invert {
        [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE_MINUS_DST_COLOR)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)]
    } else {
        [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)]
    };
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let color_formats = [color_format];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);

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
        .map_err(|(_, e)| EngineError::Vulkan(format!("create hud pipeline failed: {e}")))
}

/// Builds a 5x7 bitmap ASCII font atlas (codes 32..=95) plus a solid white pixel cell.
fn build_font_atlas() -> Vec<u8> {
    let mut data = vec![0u8; (ATLAS_W * ATLAS_H) as usize];
    for code in 32u8..=95u8 {
        let idx = (code - 32) as u32;
        let gx = idx % ATLAS_COLS;
        let gy = idx / ATLAS_COLS;
        let glyph = glyph_5x7(code);
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5u32 {
                if (bits & (1 << (4 - col))) != 0 {
                    let px = gx * CELL_W + col;
                    let py = gy * CELL_H + row as u32;
                    data[(py * ATLAS_W + px) as usize] = 255;
                }
            }
        }
    }
    // Solid white block at row 4, col 15 for HUD background quads.
    for row in 0..CELL_H {
        for col in 0..CELL_W {
            let px = 15 * CELL_W + col;
            let py = 4 * CELL_H + row;
            data[(py * ATLAS_W + px) as usize] = 255;
        }
    }
    data
}

fn glyph_5x7(code: u8) -> [u8; 7] {
    match code {
        b'(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        b')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        b'-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        b'.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        b'/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        b':' => [
            0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000,
        ],
        b'[' => [
            0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110,
        ],
        b']' => [
            0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110,
        ],
        b'0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        b'1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        b'2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        b'3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        b'4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        b'5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        b'6' => [
            0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        b'7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        b'8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        b'9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b11100,
        ],
        b'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        b'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        b'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        b'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        b'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        b'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        b'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        b'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        b'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        b'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        b'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        b'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        b'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        b'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        b'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        b'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        b'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        b'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        b'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        b'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        b'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        b'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        b'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        b'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        b'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        _ => [0; 7],
    }
}
