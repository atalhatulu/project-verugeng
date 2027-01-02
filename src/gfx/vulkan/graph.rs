//! Minimal render graph: a pure barrier planner plus frame execution.
//!
//! The graph owns *inter-pass* image layout state and hazards. A pass remains an opaque
//! recorder: hand-written barriers that a pass needs internally (FFT ping-pong, cloud
//! history, bloom chain, froxel ping-pong, sky LUT generation) stay inside it.
//!
//! `plan()` is pure: it makes no Vulkan call, only reads/mutates the registry state
//! machine and returns barrier data that the executor records.

use ash::vk;

use crate::gfx::vulkan::hud::GpuPassTimings;

/// Pass index used for the frame-start barrier step (no pass owns it).
pub const FRAME_START: u16 = u16::MAX;

/// Stable handle to an image the graph knows about. Assigned once at renderer init
/// (or lazily on first `import`), never reused. Survives resize and hot-reload.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ImageId(pub u16);

/// Fixed ids for the images imported by `VulkanRenderer` in this order.
/// One `ImageId` = the whole image (aspect/layer range = all of it); see the csm_map
/// note in the plan: every cascade is redrawn each frame, so whole-image granularity
/// is safe. Per-cascade dirtying would need `ImageId + layer range` first.
pub const IMG_HDR_COLOR: ImageId = ImageId(0);
pub const IMG_DEPTH: ImageId = ImageId(1);
pub const IMG_CSM_MAP: ImageId = ImageId(2);
pub const IMG_SWAPCHAIN: ImageId = ImageId(3);
pub const IMG_WIND: ImageId = ImageId(4);
pub const IMG_SWE: ImageId = ImageId(5);
/// Retained history images owned by subsystems. They stay opaque to the planner (`Manual`
/// declarations: each pass already barriers them internally) but the registry tracks the
/// layout the pass leaves behind so a reset flag and the planner state cannot silently drift.
pub const IMG_TAA_HISTORY: [ImageId; 2] = [ImageId(6), ImageId(7)];
pub const IMG_CLOUD_HISTORY: [ImageId; 2] = [ImageId(8), ImageId(9)];
pub const IMG_FROXEL_INTEGRATED: ImageId = ImageId(10);
pub const IMG_WATER_FFT_H0: ImageId = ImageId(11);

/// Stable handle to a pass node. An enum, not an index into a frame-local Vec, so pass
/// order and identity are checked at compile time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PassId {
    SkyLuts,
    PhysicsStep,
    ShadowCsm,
    TerrainDepthPrepass,
    GtaoFroxels,
    CloudsCompute,
    FoliageScatter,
    TerrainForward,
    SkyHdr,
    FoliageDraw,
    CloudsComposite,
    Water,
    PostTaa,
    Tonemap,
    StudioMeshes,
    FogLab,
    Hud,
    Egui,
    /// Screenshot readback hop (`TRANSFER_SRC_OPTIMAL`) appended to the plan.
    ScreenshotCopy,
    /// Present layout transition (`PRESENT_SRC_KHR`) closing the frame.
    Present,
}

/// What a pass does with an image for the whole duration of the pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Access {
    /// COLOR_ATTACHMENT_OPTIMAL / COLOR_ATTACHMENT_OUTPUT / COLOR_ATTACHMENT_WRITE
    ColorWrite,
    /// DEPTH_ATTACHMENT_OPTIMAL / EARLY|LATE_FRAGMENT_TESTS / DEPTH_STENCIL_ATTACHMENT_READ|WRITE
    DepthWrite,
    /// DEPTH_STENCIL_READ_ONLY_OPTIMAL / EARLY|LATE_FRAGMENT_TESTS|COMPUTE / sampled|attachment read
    DepthRead,
    /// SHADER_READ_ONLY_OPTIMAL / FRAGMENT|COMPUTE / SHADER_SAMPLED_READ
    SampledRead,
    /// GENERAL / COMPUTE / SHADER_STORAGE_READ
    StorageRead,
    /// GENERAL / COMPUTE / SHADER_STORAGE_WRITE
    StorageWrite,
    /// GENERAL / COMPUTE / SHADER_STORAGE_READ|WRITE
    StorageReadWrite,
    /// TRANSFER_SRC_OPTIMAL / TRANSFER / TRANSFER_READ
    TransferSrc,
    /// TRANSFER_DST_OPTIMAL / TRANSFER / TRANSFER_WRITE
    TransferDst,
    /// PRESENT_SRC_KHR / BOTTOM_OF_PIPE / NONE
    Present,
    /// The pass owns this image's layout internally and rewrites it; the graph emits nothing
    /// for it at this boundary but records `layout` as the state it will be left in.
    Manual(vk::ImageLayout),
}

impl Access {
    /// The single place where a stage/access/layout triple is spelled out.
    pub fn plan(self) -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
        match self {
            Access::ColorWrite => (
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            ),
            Access::DepthWrite => (
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            // Depth is sampled in compute (GTAO / froxel) and tested in fragment passes, and
            // the existing hand barriers cover both, so the read access carries both stages
            // and both access kinds.
            Access::DepthRead => (
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
            ),
            Access::SampledRead => (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            ),
            Access::StorageRead => (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            ),
            Access::StorageWrite => (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            ),
            Access::StorageReadWrite => (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            ),
            Access::TransferSrc => (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            ),
            Access::TransferDst => (
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
            Access::Present => (
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE,
            ),
            Access::Manual(layout) => (
                layout,
                vk::PipelineStageFlags2::NONE,
                vk::AccessFlags2::NONE,
            ),
        }
    }

    const fn reads_image(self) -> bool {
        matches!(
            self,
            Access::DepthRead
                | Access::SampledRead
                | Access::StorageRead
                | Access::StorageReadWrite
                | Access::TransferSrc
        )
    }

    const fn writes_image(self) -> bool {
        matches!(
            self,
            Access::ColorWrite
                | Access::DepthWrite
                | Access::StorageWrite
                | Access::StorageReadWrite
                | Access::TransferDst
                | Access::Present
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ImageIo {
    pub id: ImageId,
    pub access: Access,
}

/// How an image's layout is tracked across frames.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lifetime {
    /// Contents discarded at frame start: first access plans from UNDEFINED (hdr_color, depth,
    /// csm_map, ao_raw, ao_blur, bloom mips, swapchain image).
    PerFrameWrite,
    /// Contents and layout persist into the next frame (taa_history, cloud_history, froxel,
    /// fft_* operands, water spectra, swe grids, post-exposure buffer).
    Retained,
}

/// Query-pool slots a pass owns. `begin` is written at `begin_pass`, `end` at `end_pass`;
/// `burst` writes every slot in the inclusive range at `end_pass` in one instant, which is
/// how the studio path reproduces the old `for idx in 2..=22 { write_ts(idx) }` burst so
/// all 24 queries of the pool have a value (an unwritten query makes the whole
/// `get_query_pool_results` call return `VK_NOT_READY`).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Timestamps {
    pub begin: Option<u8>,
    pub end: Option<u8>,
    pub burst: Option<(u8, u8)>,
}

impl Timestamps {
    pub const NONE: Self = Self {
        begin: None,
        end: None,
        burst: None,
    };

    pub const fn both(begin: u8, end: u8) -> Self {
        Self {
            begin: Some(begin),
            end: Some(end),
            burst: None,
        }
    }

    pub const fn begin(begin: u8) -> Self {
        Self {
            begin: Some(begin),
            end: None,
            burst: None,
        }
    }

    pub const fn end(end: u8) -> Self {
        Self {
            begin: None,
            end: Some(end),
            burst: None,
        }
    }

    /// Writes `first..=last` at `end_pass`, all at the same instant.
    pub const fn burst(first: u8, last: u8) -> Self {
        Self {
            begin: None,
            end: None,
            burst: Some((first, last)),
        }
    }
}

#[derive(Clone, Copy)]
pub struct PassDesc {
    pub id: PassId,
    pub reads: &'static [ImageIo],
    pub writes: &'static [ImageIo],
    pub timestamps: Timestamps,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TimestampAt {
    Before,
    After,
}

pub enum Op<'a> {
    Image(vk::ImageMemoryBarrier2<'a>),
    Buffer(vk::BufferMemoryBarrier2<'a>),
    Global(vk::MemoryBarrier2<'a>),
}

pub enum Step<'a> {
    BeginPass(PassId),
    /// Emitted immediately before the pass's own recording. `pass == FRAME_START` is the
    /// single frame-start barrier emitted before any pass.
    Barrier {
        pass: u16,
        ops: Vec<Op<'a>>,
    },
    Timestamp {
        slot: u8,
        at: TimestampAt,
    },
}

pub struct ImageSlot {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub extent: vk::Extent2D,
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub lifetime: Lifetime,
    /// Layout the planner last committed to. UNDEFINED for a not-yet-imported slot.
    layout: vk::ImageLayout,
    /// Pass that last wrote it this frame (for RAW/WAW), and every reader since (for WAR).
    last_write: Option<(u16, vk::PipelineStageFlags2, vk::AccessFlags2)>,
    readers: Vec<(u16, vk::PipelineStageFlags2, vk::AccessFlags2)>,
    frame_touched: bool,
    /// Set by `Access::Manual`: the pass owns this image's layout until the frame ends.
    opaque: bool,
}

#[derive(Default)]
pub struct GraphRegistry {
    slots: Vec<ImageSlot>,
}

impl GraphRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn import(
        &mut self,
        image: vk::Image,
        view: vk::ImageView,
        extent: vk::Extent2D,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        lifetime: Lifetime,
    ) -> ImageId {
        let id = ImageId(self.slots.len() as u16);
        self.slots.push(ImageSlot {
            image,
            view,
            extent,
            format,
            aspect,
            lifetime,
            layout: vk::ImageLayout::UNDEFINED,
            last_write: None,
            readers: Vec::new(),
            frame_touched: false,
            opaque: false,
        });
        id
    }

    /// Called from `VulkanRenderer::resize` after phase-2 swaps. Same id, new handles, layout
    /// reset to UNDEFINED because the new image has never been written.
    pub fn rebind(
        &mut self,
        id: ImageId,
        image: vk::Image,
        view: vk::ImageView,
        extent: vk::Extent2D,
    ) {
        if let Some(slot) = self.slots.get_mut(id.0 as usize) {
            slot.image = image;
            slot.view = view;
            slot.extent = extent;
        }
        self.invalidate(id);
    }

    /// Subsystem-internal invalidation hook: the next access must come from UNDEFINED again
    /// or the sampler reads garbage the driver is free to fold away.
    pub fn invalidate(&mut self, id: ImageId) {
        if let Some(slot) = self.slots.get_mut(id.0 as usize) {
            slot.layout = vk::ImageLayout::UNDEFINED;
            slot.last_write = None;
            slot.readers.clear();
            slot.frame_touched = false;
            slot.opaque = false;
        }
    }

    pub fn slot(&self, id: ImageId) -> &ImageSlot {
        &self.slots[id.0 as usize]
    }
}

/// Pure: no Vulkan calls. `reg` is only read/mutated as a state machine; the result is data,
/// not recorded commands.
pub fn plan(passes: &[PassDesc], reg: &mut GraphRegistry) -> Vec<Step<'static>> {
    let mut steps = Vec::new();
    plan_into(passes, reg, &mut steps);
    steps
}

/// Allocation-reusing form of [`plan`] used by `FrameGraph` per frame.
pub fn plan_into(passes: &[PassDesc], reg: &mut GraphRegistry, out: &mut Vec<Step<'static>>) {
    out.clear();

    // Frame-start state: which retained slots were touched last frame decides whether the
    // global barrier (the replacement for the old hand-written ALL_COMMANDS barrier) is
    // needed: a retained slot touched last frame and written again this frame may race.
    let prev_touched: Vec<bool> = reg.slots.iter().map(|s| s.frame_touched).collect();
    let need_global = reg.slots.iter().enumerate().any(|(i, slot)| {
        slot.lifetime == Lifetime::Retained
            && prev_touched[i]
            && passes
                .iter()
                .any(|p| p.writes.iter().any(|io| io.id.0 as usize == i))
    });

    for slot in &mut reg.slots {
        slot.frame_touched = false;
        slot.opaque = false;
        slot.last_write = None;
        slot.readers.clear();
        if slot.lifetime == Lifetime::PerFrameWrite {
            slot.layout = vk::ImageLayout::UNDEFINED;
        }
    }

    if need_global {
        let global = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        out.push(Step::Barrier {
            pass: FRAME_START,
            ops: vec![Op::Global(global)],
        });
    }

    for (pass_idx, pass) in passes.iter().enumerate() {
        let mut ops: Vec<Op<'static>> = Vec::new();
        for io in pass.reads.iter().chain(pass.writes.iter()) {
            let Some(slot) = reg.slots.get_mut(io.id.0 as usize) else {
                continue;
            };
            let access = io.access;

            if let Access::Manual(layout) = access {
                // The pass owns this image's layout internally; record the layout it leaves
                // behind and do not plan a hazard against it.
                slot.layout = layout;
                slot.opaque = true;
                slot.last_write = None;
                slot.readers.clear();
                slot.frame_touched = true;
                continue;
            }

            let (want_layout, dst_stage, dst_access) = access.plan();
            let writes = access.writes_image();
            let reads = access.reads_image();
            let layout_change = slot.layout != want_layout;
            let hazard = if slot.opaque {
                // A previous Manual access this frame owned the layout; any access that needs
                // a different layout has to synchronize against everything conservatively.
                layout_change
            } else {
                let write_hazard =
                    writes && (slot.last_write.is_some() || !slot.readers.is_empty());
                let raw = reads && slot.last_write.is_some();
                write_hazard || raw
            };
            let emit = layout_change || hazard;

            if emit {
                let (src_stage, src_access) = if slot.opaque {
                    (
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    )
                } else if slot.last_write.is_none() && slot.readers.is_empty() {
                    (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE)
                } else if writes {
                    // WAW / WAR: order against the last writer and every reader since.
                    let mut stage = vk::PipelineStageFlags2::NONE;
                    let mut flags = vk::AccessFlags2::NONE;
                    if let Some((_, s, a)) = slot.last_write {
                        stage |= s;
                        flags |= a;
                    }
                    for (_, s, a) in &slot.readers {
                        stage |= *s;
                        flags |= *a;
                    }
                    (stage, flags)
                } else if let Some((_, s, a)) = slot.last_write {
                    (s, a)
                } else {
                    // Read-only access changing layout with only readers on record.
                    let mut stage = vk::PipelineStageFlags2::NONE;
                    let mut flags = vk::AccessFlags2::NONE;
                    for (_, s, a) in &slot.readers {
                        stage |= *s;
                        flags |= *a;
                    }
                    (stage, flags)
                };

                let barrier = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)
                    .old_layout(slot.layout)
                    .new_layout(want_layout)
                    .image(slot.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: slot.aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                ops.push(Op::Image(barrier));
            }

            slot.layout = want_layout;
            slot.frame_touched = true;
            slot.opaque = false;
            if writes {
                slot.last_write = Some((pass_idx as u16, dst_stage, dst_access));
                slot.readers.clear();
            } else {
                slot.readers.push((pass_idx as u16, dst_stage, dst_access));
            }
        }

        if !ops.is_empty() {
            out.push(Step::Barrier {
                pass: pass_idx as u16,
                ops,
            });
        }
        if let Some(slot) = pass.timestamps.begin {
            out.push(Step::Timestamp {
                slot,
                at: TimestampAt::Before,
            });
        }
        out.push(Step::BeginPass(pass.id));
        if let Some(slot) = pass.timestamps.end {
            out.push(Step::Timestamp {
                slot,
                at: TimestampAt::After,
            });
        }
    }
}

/// Turns raw query-pool timestamps into pass timings. Pure, so a unit test can pin every
/// field against the old `dt()` arithmetic in `mod.rs`.
pub fn sample_timings(ts: &[u64; 24], timestamp_period_ms: f64) -> GpuPassTimings {
    let dt = |a: usize, b: usize| -> f32 {
        (ts[b].saturating_sub(ts[a]) as f64 * timestamp_period_ms) as f32
    };
    GpuPassTimings {
        sky_ms: dt(0, 1) + dt(14, 15),
        shadow_ms: dt(2, 3),
        terrain_ms: dt(4, 5) + dt(12, 13),
        aof_ms: dt(6, 7),
        clouds_ms: dt(8, 9) + dt(18, 19),
        foliage_ms: dt(10, 11) + dt(16, 17),
        foliage_setup_ms: dt(10, 11),
        foliage_draw_ms: dt(16, 17),
        water_ms: dt(20, 21),
        post_ms: dt(22, 23),
        total_gpu_ms: dt(0, 23),
    }
}

struct PlannedPass {
    id: PassId,
    begin_ts: Option<u8>,
    end_ts: Option<u8>,
    burst: Option<(u8, u8)>,
    ops: Vec<Op<'static>>,
}

/// A pass whose `begin_pass` ran and whose `end_pass` has not yet been called.
#[derive(Clone, Copy)]
struct ActivePass {
    id: PassId,
    end_ts: Option<u8>,
    burst: Option<(u8, u8)>,
}

/// Executes a planned frame: emits the frame-start barrier at `begin_frame`, each pass's
/// planned barriers and timestamps at `begin_pass`/`end_pass`, and keeps `record_*`
/// signatures untouched (the graph is a separate field, so callers take disjoint borrows).
pub struct FrameGraph {
    reg: GraphRegistry,
    steps: Vec<Step<'static>>,
    planned: Vec<PlannedPass>,
    next_pass: usize,
    active: Vec<ActivePass>,
    query_pool: vk::QueryPool,
}

impl FrameGraph {
    pub fn new(reg: GraphRegistry) -> Self {
        Self {
            reg,
            steps: Vec::new(),
            planned: Vec::new(),
            next_pass: 0,
            active: Vec::new(),
            query_pool: vk::QueryPool::null(),
        }
    }

    /// Re-points a registry slot at a new image handle (resize / per-frame swapchain image).
    pub fn rebind(
        &mut self,
        id: ImageId,
        image: vk::Image,
        view: vk::ImageView,
        extent: vk::Extent2D,
    ) {
        self.reg.rebind(id, image, view, extent);
    }

    /// Subsystem-internal invalidation hook: the slot's layout and hazards reset to UNDEFINED.
    /// Must be called from the same place a subsystem clears its "history valid" flag
    /// (`clouds.history_valid = false`, `water.fft_initialized = false`,
    /// `post.taa_history_valid = false`, `post.froxel_history_valid = false`, preset switch).
    pub fn invalidate(&mut self, id: ImageId) {
        self.reg.invalidate(id);
    }

    /// Layout the planner last committed to `id`.
    pub fn layout(&self, id: ImageId) -> vk::ImageLayout {
        self.reg.slot(id).layout
    }

    /// Agreement check between a subsystem's "history valid" flag and the layout the planner
    /// committed for the backing image: `valid` must equal "the slot is in `valid_layout`".
    /// Debug-only (the `debug_assert_eq!` is compiled out in release, so it can neither spam
    /// nor panic there); a mismatch is a real desync — the subsystem would barrier from
    /// UNDEFINED while the planner believes the image still holds data, or the reverse.
    #[inline]
    pub fn debug_assert_flag_agrees(
        &self,
        id: ImageId,
        valid: bool,
        valid_layout: vk::ImageLayout,
    ) {
        debug_assert_eq!(
            self.layout(id) == valid_layout,
            valid,
            "render graph: slot {id:?} layout {:?} disagrees with subsystem history flag (valid={valid})",
            self.layout(id)
        );
    }

    /// Called once per frame after `begin_command_buffer`. Plans the declared passes and
    /// emits the frame-start barrier (if the plan produced one).
    pub fn begin_frame(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        query_pool: vk::QueryPool,
        passes: &[PassDesc],
    ) {
        self.query_pool = query_pool;
        self.next_pass = 0;
        self.active.clear();
        self.planned.clear();
        plan_into(passes, &mut self.reg, &mut self.steps);

        let mut pending_ops: Vec<Vec<Op<'static>>> =
            (0..passes.len()).map(|_| Vec::new()).collect();
        let mut pending_begin: Vec<Option<u8>> = vec![None; passes.len()];
        let mut next_index = 0usize;
        for step in self.steps.drain(..) {
            match step {
                Step::Barrier { pass, ops } if pass == FRAME_START => {
                    record_ops(device, cmd, &ops);
                }
                Step::Barrier { pass, ops } => {
                    if let Some(dst) = pending_ops.get_mut(pass as usize) {
                        dst.extend(ops);
                    }
                }
                Step::Timestamp {
                    slot,
                    at: TimestampAt::Before,
                } => {
                    if let Some(dst) = pending_begin.get_mut(next_index) {
                        *dst = Some(slot);
                    }
                }
                Step::Timestamp {
                    slot,
                    at: TimestampAt::After,
                } => {
                    if let Some(p) = self.planned.last_mut() {
                        p.end_ts = Some(slot);
                    }
                }
                Step::BeginPass(id) => {
                    let ops = pending_ops
                        .get_mut(next_index)
                        .map(std::mem::take)
                        .unwrap_or_default();
                    let begin_ts = pending_begin.get(next_index).copied().flatten();
                    let burst = passes.get(next_index).and_then(|p| p.timestamps.burst);
                    self.planned.push(PlannedPass {
                        id,
                        begin_ts,
                        end_ts: None,
                        burst,
                        ops,
                    });
                    next_index += 1;
                }
            }
        }
    }

    /// Emits the begin timestamp and planned barriers for `id`, asserts it is the next
    /// planned pass, and returns its start timestamp slot (0 when none).
    pub fn begin_pass(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, id: PassId) -> u8 {
        assert!(
            self.next_pass < self.planned.len(),
            "render graph: pass {id:?} has no plan slot"
        );
        let idx = self.next_pass;
        assert_eq!(
            self.planned[idx].id, id,
            "render graph: pass order mismatch (planned {:?}, got {id:?})",
            self.planned[idx].id
        );
        let begin = self.planned[idx].begin_ts;
        if let Some(b) = begin {
            write_ts(device, cmd, self.query_pool, b);
        }
        let ops = std::mem::take(&mut self.planned[idx].ops);
        if !ops.is_empty() {
            record_ops(device, cmd, &ops);
        }
        let end = self.planned[idx].end_ts;
        let burst = self.planned[idx].burst;
        self.active.push(ActivePass {
            id,
            end_ts: end,
            burst,
        });
        self.next_pass = idx + 1;
        begin.unwrap_or(0)
    }

    /// Emits the end timestamp for `id` (and any folded burst slots it owns).
    pub fn end_pass(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, id: PassId) {
        let Some(pos) = self.active.iter().rposition(|active| active.id == id) else {
            debug_assert!(false, "render graph: end_pass({id:?}) without begin_pass");
            return;
        };
        let ActivePass { end_ts, burst, .. } = self.active.remove(pos);
        if let Some(e) = end_ts {
            write_ts(device, cmd, self.query_pool, e);
        }
        if let Some((first, last)) = burst {
            for slot in first..=last {
                write_ts(device, cmd, self.query_pool, slot);
            }
        }
    }

    /// Abandons an in-progress frame after a recording error. Emits nothing further; the next
    /// `begin_frame` re-derives everything from the pass declarations.
    pub fn abort_frame(&mut self, _device: &ash::Device, _cmd: vk::CommandBuffer) {
        self.active.clear();
        self.next_pass = self.planned.len();
    }

    /// Reads the query pool's timestamps, samples them and folds them into `out` with the
    /// existing 0.85/0.15 blend so the log line stays byte-identical.
    pub fn collect_timings(
        &self,
        device: &ash::Device,
        pool: vk::QueryPool,
        timestamp_period_ms: f64,
        out: &mut GpuPassTimings,
    ) {
        let mut ts = [0u64; 24];
        let res = unsafe {
            device.get_query_pool_results(pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64)
        };
        if res.is_err() {
            return;
        }
        let sample = sample_timings(&ts, timestamp_period_ms);
        if out.total_gpu_ms == 0.0 {
            *out = sample;
        } else {
            let blend = |old: f32, new: f32| old * 0.85 + new * 0.15;
            *out = GpuPassTimings {
                sky_ms: blend(out.sky_ms, sample.sky_ms),
                shadow_ms: blend(out.shadow_ms, sample.shadow_ms),
                terrain_ms: blend(out.terrain_ms, sample.terrain_ms),
                aof_ms: blend(out.aof_ms, sample.aof_ms),
                clouds_ms: blend(out.clouds_ms, sample.clouds_ms),
                foliage_ms: blend(out.foliage_ms, sample.foliage_ms),
                foliage_setup_ms: blend(out.foliage_setup_ms, sample.foliage_setup_ms),
                foliage_draw_ms: blend(out.foliage_draw_ms, sample.foliage_draw_ms),
                water_ms: blend(out.water_ms, sample.water_ms),
                post_ms: blend(out.post_ms, sample.post_ms),
                total_gpu_ms: blend(out.total_gpu_ms, sample.total_gpu_ms),
            };
        }
    }
}

fn write_ts(device: &ash::Device, cmd: vk::CommandBuffer, pool: vk::QueryPool, slot: u8) {
    unsafe {
        device.cmd_write_timestamp2(
            cmd,
            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
            pool,
            slot as u32,
        );
    }
}

fn record_ops(device: &ash::Device, cmd: vk::CommandBuffer, ops: &[Op<'static>]) {
    let mut images: Vec<vk::ImageMemoryBarrier2<'static>> = Vec::new();
    let mut buffers: Vec<vk::BufferMemoryBarrier2<'static>> = Vec::new();
    let mut globals: Vec<vk::MemoryBarrier2<'static>> = Vec::new();
    for op in ops {
        match op {
            Op::Image(b) => images.push(*b),
            Op::Buffer(b) => buffers.push(*b),
            Op::Global(b) => globals.push(*b),
        }
    }
    let dep = vk::DependencyInfo::default()
        .memory_barriers(&globals)
        .buffer_memory_barriers(&buffers)
        .image_memory_barriers(&images);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn reg_one(lifetime: Lifetime) -> (GraphRegistry, ImageId) {
        let mut reg = GraphRegistry::new();
        let id = reg.import(
            vk::Image::from_raw(1),
            vk::ImageView::from_raw(1),
            vk::Extent2D {
                width: 64,
                height: 64,
            },
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageAspectFlags::COLOR,
            lifetime,
        );
        (reg, id)
    }

    fn image_barriers(steps: &[Step<'static>], pass: u16) -> Vec<vk::ImageMemoryBarrier2<'static>> {
        let mut out = Vec::new();
        for step in steps {
            if let Step::Barrier { pass: p, ops } = step
                && *p == pass
            {
                for op in ops {
                    if let Op::Image(b) = op {
                        out.push(*b);
                    }
                }
            }
        }
        out
    }

    fn barrier_steps(steps: &[Step<'static>], pass: u16) -> usize {
        steps
            .iter()
            .filter(|s| matches!(s, Step::Barrier { pass: p, .. } if *p == pass))
            .count()
    }

    #[test]
    fn access_table_is_stable() {
        assert_eq!(
            Access::ColorWrite.plan(),
            (
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
            )
        );
        assert_eq!(
            Access::DepthWrite.plan(),
            (
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
            )
        );
        assert_eq!(
            Access::DepthRead.plan(),
            (
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
            )
        );
        assert_eq!(
            Access::SampledRead.plan(),
            (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ
            )
        );
        assert_eq!(
            Access::StorageRead.plan(),
            (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ
            )
        );
        assert_eq!(
            Access::StorageWrite.plan(),
            (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE
            )
        );
        assert_eq!(
            Access::StorageReadWrite.plan(),
            (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE
            )
        );
        assert_eq!(
            Access::TransferSrc.plan(),
            (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ
            )
        );
        assert_eq!(
            Access::TransferDst.plan(),
            (
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE
            )
        );
        assert_eq!(
            Access::Present.plan(),
            (
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE
            )
        );
        assert_eq!(
            Access::Manual(vk::ImageLayout::GENERAL).plan(),
            (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::NONE,
                vk::AccessFlags2::NONE
            )
        );
    }

    #[test]
    fn raw_hazard_emits_barrier() {
        let (mut reg, _) = reg_one(Lifetime::PerFrameWrite);
        const WRITE: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::ColorWrite,
        }];
        const READ: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::SampledRead,
        }];
        let passes = [
            PassDesc {
                id: PassId::TerrainForward,
                reads: &[],
                writes: WRITE,
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::PostTaa,
                reads: READ,
                writes: &[],
                timestamps: Timestamps::NONE,
            },
        ];
        let steps = plan(&passes, &mut reg);
        let first = image_barriers(&steps, 0);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(
            first[0].new_layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        );
        let second = image_barriers(&steps, 1);
        assert_eq!(second.len(), 1);
        assert_eq!(
            second[0].old_layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            second[0].new_layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            second[0].src_stage_mask,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
        );
        assert_eq!(
            second[0].src_access_mask,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
        );
        assert_eq!(
            second[0].dst_stage_mask,
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER
        );
    }

    #[test]
    fn war_hazard_emits_barrier() {
        let (mut reg, _) = reg_one(Lifetime::Retained);
        const MANUAL: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::Manual(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        }];
        const READ: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::SampledRead,
        }];
        const WRITE: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::StorageWrite,
        }];
        let passes = [
            PassDesc {
                id: PassId::SkyLuts,
                reads: &[],
                writes: MANUAL,
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::TerrainForward,
                reads: READ,
                writes: &[],
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::GtaoFroxels,
                reads: &[],
                writes: WRITE,
                timestamps: Timestamps::NONE,
            },
        ];
        let steps = plan(&passes, &mut reg);
        assert!(image_barriers(&steps, 0).is_empty());
        assert!(image_barriers(&steps, 1).is_empty());
        let war = image_barriers(&steps, 2);
        assert_eq!(war.len(), 1);
        assert_eq!(war[0].old_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(war[0].new_layout, vk::ImageLayout::GENERAL);
        assert_eq!(
            war[0].src_stage_mask,
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER
        );
        assert_eq!(
            war[0].src_access_mask,
            vk::AccessFlags2::SHADER_SAMPLED_READ
        );
        assert_eq!(
            war[0].dst_access_mask,
            vk::AccessFlags2::SHADER_STORAGE_WRITE
        );
    }

    #[test]
    fn same_layout_read_read_is_free() {
        let (mut reg, _) = reg_one(Lifetime::Retained);
        const MANUAL: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::Manual(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        }];
        const READ: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::SampledRead,
        }];
        let passes = [
            PassDesc {
                id: PassId::SkyLuts,
                reads: &[],
                writes: MANUAL,
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::TerrainForward,
                reads: READ,
                writes: &[],
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::Water,
                reads: READ,
                writes: &[],
                timestamps: Timestamps::NONE,
            },
        ];
        let steps = plan(&passes, &mut reg);
        assert_eq!(barrier_steps(&steps, 1), 0);
        assert_eq!(barrier_steps(&steps, 2), 0);
    }

    #[test]
    fn manual_access_is_not_planned_twice() {
        let (mut reg, _) = reg_one(Lifetime::PerFrameWrite);
        const WRITE: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::ColorWrite,
        }];
        const MANUAL: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::Manual(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        }];
        const READ: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::SampledRead,
        }];
        let passes = [
            PassDesc {
                id: PassId::TerrainForward,
                reads: &[],
                writes: WRITE,
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::SkyHdr,
                reads: &[],
                writes: MANUAL,
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::PostTaa,
                reads: READ,
                writes: &[],
                timestamps: Timestamps::NONE,
            },
        ];
        let steps = plan(&passes, &mut reg);
        assert_eq!(image_barriers(&steps, 0).len(), 1);
        assert_eq!(barrier_steps(&steps, 1), 0);
        let after_manual = image_barriers(&steps, 2);
        assert_eq!(after_manual.len(), 1);
        assert_eq!(
            after_manual[0].old_layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            after_manual[0].src_stage_mask,
            vk::PipelineStageFlags2::ALL_COMMANDS
        );
    }

    #[test]
    fn per_frame_write_resets_from_undefined() {
        let (mut reg, _) = reg_one(Lifetime::PerFrameWrite);
        const WRITE: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::ColorWrite,
        }];
        const READ: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::SampledRead,
        }];
        let passes = [
            PassDesc {
                id: PassId::TerrainForward,
                reads: &[],
                writes: WRITE,
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::PostTaa,
                reads: READ,
                writes: &[],
                timestamps: Timestamps::NONE,
            },
        ];
        let first = plan(&passes, &mut reg);
        assert_eq!(image_barriers(&first, 0).len(), 1);
        assert_eq!(
            reg.slot(ImageId(0)).layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        let second = plan(&passes, &mut reg);
        let b = image_barriers(&second, 0);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(b[0].new_layout, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(b[0].src_stage_mask, vk::PipelineStageFlags2::TOP_OF_PIPE);
    }

    #[test]
    fn retained_read_without_write_is_free() {
        let (mut reg, _) = reg_one(Lifetime::Retained);
        const READ: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::StorageRead,
        }];
        let passes = [PassDesc {
            id: PassId::PostTaa,
            reads: READ,
            writes: &[],
            timestamps: Timestamps::NONE,
        }];
        let first = plan(&passes, &mut reg);
        // First frame: layout starts undefined, so one transition happens.
        assert_eq!(image_barriers(&first, 0).len(), 1);
        assert_eq!(reg.slot(ImageId(0)).layout, vk::ImageLayout::GENERAL);
        let second = plan(&passes, &mut reg);
        assert!(
            second.iter().all(|s| matches!(s, Step::BeginPass(_))),
            "second frame retained read must emit no barrier"
        );
    }

    #[test]
    fn timestamps_naive_arithmetic_matches_gpu_pass_timings() {
        let ts: [u64; 24] = std::array::from_fn(|i| ((i as u64 + 1) * 10_000) ^ 3);
        let period = 0.0025_f64;
        let t = sample_timings(&ts, period);
        let dt =
            |a: usize, b: usize| -> f32 { (ts[b].saturating_sub(ts[a]) as f64 * period) as f32 };
        assert_eq!(t.sky_ms, dt(0, 1) + dt(14, 15));
        assert_eq!(t.shadow_ms, dt(2, 3));
        assert_eq!(t.terrain_ms, dt(4, 5) + dt(12, 13));
        assert_eq!(t.aof_ms, dt(6, 7));
        assert_eq!(t.clouds_ms, dt(8, 9) + dt(18, 19));
        assert_eq!(t.foliage_ms, dt(10, 11) + dt(16, 17));
        assert_eq!(t.foliage_setup_ms, dt(10, 11));
        assert_eq!(t.foliage_draw_ms, dt(16, 17));
        assert_eq!(t.water_ms, dt(20, 21));
        assert_eq!(t.post_ms, dt(22, 23));
        assert_eq!(t.total_gpu_ms, dt(0, 23));
    }

    #[test]
    fn procedural_then_studio_then_procedural() {
        // Two slots: id0 is a per-frame target (swapchain / hdr_color stand-in), id1 is a
        // retained history image (TAA / cloud history stand-in).
        let mut reg = GraphRegistry::new();
        let per_frame = reg.import(
            vk::Image::from_raw(1),
            vk::ImageView::from_raw(1),
            vk::Extent2D {
                width: 64,
                height: 64,
            },
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageAspectFlags::COLOR,
            Lifetime::PerFrameWrite,
        );
        let retained = reg.import(
            vk::Image::from_raw(2),
            vk::ImageView::from_raw(2),
            vk::Extent2D {
                width: 64,
                height: 64,
            },
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageAspectFlags::COLOR,
            Lifetime::Retained,
        );
        assert_eq!(per_frame, ImageId(0));
        assert_eq!(retained, ImageId(1));

        let procedural = [
            PassDesc {
                id: PassId::TerrainForward,
                reads: &[],
                writes: &[
                    ImageIo {
                        id: ImageId(0),
                        access: Access::ColorWrite,
                    },
                    ImageIo {
                        id: ImageId(1),
                        access: Access::Manual(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                    },
                ],
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::PostTaa,
                reads: &[
                    ImageIo {
                        id: ImageId(0),
                        access: Access::SampledRead,
                    },
                    ImageIo {
                        id: ImageId(1),
                        access: Access::SampledRead,
                    },
                ],
                writes: &[],
                timestamps: Timestamps::NONE,
            },
        ];
        let studio = [
            PassDesc {
                id: PassId::StudioMeshes,
                reads: &[],
                writes: &[ImageIo {
                    id: ImageId(0),
                    access: Access::ColorWrite,
                }],
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::Present,
                reads: &[],
                writes: &[ImageIo {
                    id: ImageId(0),
                    access: Access::Present,
                }],
                timestamps: Timestamps::NONE,
            },
        ];

        // Frame 1: procedural. Both slots start undefined; the per-frame target is
        // transitioned once, the retained history is left SHADER_READ_ONLY by the Manual write.
        let proc1 = plan(&procedural, &mut reg);
        let b = image_barriers(&proc1, 0);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(b[0].new_layout, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(b[0].image, vk::Image::from_raw(1));
        assert_eq!(
            reg.slot(ImageId(0)).layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            reg.slot(ImageId(1)).layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );

        // Frame 2: studio. The per-frame target restarts from UNDEFINED (PerFrameWrite) so
        // the frame discards last frame's contents; the retained slot is not part of the
        // studio frame and must keep its committed layout.
        let studio_steps = plan(&studio, &mut reg);
        assert_eq!(barrier_steps(&studio_steps, FRAME_START), 0);
        let b = image_barriers(&studio_steps, 0);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(b[0].new_layout, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(
            reg.slot(ImageId(0)).layout,
            vk::ImageLayout::PRESENT_SRC_KHR
        );
        assert_eq!(
            reg.slot(ImageId(1)).layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            "studio frame must not reset a retained slot's layout"
        );

        // Frame 3: procedural again. The per-frame target re-enters at UNDEFINED even though
        // the studio frame left it as PRESENT_SRC_KHR, and the untouched-from-studio
        // retained slot needs no frame-start global barrier and no read barrier.
        let proc2 = plan(&procedural, &mut reg);
        assert_eq!(
            barrier_steps(&proc2, FRAME_START),
            0,
            "retained slot was not touched by the studio frame: no global barrier"
        );
        let b = image_barriers(&proc2, 0);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(b[0].new_layout, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(b[0].src_stage_mask, vk::PipelineStageFlags2::TOP_OF_PIPE);
        // Pass 1 reads the retained slot again with an unchanged layout: the only barrier it
        // gets is the RAW one on the per-frame target it also samples, never one on id1.
        let p1 = image_barriers(&proc2, 1);
        assert_eq!(p1.len(), 1);
        assert_eq!(p1[0].image, vk::Image::from_raw(1));
        assert_eq!(
            reg.slot(ImageId(1)).layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
    }

    const WRITE_STORAGE: &[ImageIo] = &[ImageIo {
        id: ImageId(0),
        access: Access::StorageWrite,
    }];

    #[test]
    fn rebind_resets_layout_and_hazards() {
        let (mut reg, id) = reg_one(Lifetime::Retained);
        let write = [PassDesc {
            id: PassId::GtaoFroxels,
            reads: &[],
            writes: WRITE_STORAGE,
            timestamps: Timestamps::NONE,
        }];
        let first = plan(&write, &mut reg);
        assert_eq!(image_barriers(&first, 0).len(), 1);
        assert_eq!(reg.slot(id).layout, vk::ImageLayout::GENERAL);
        // Second frame on the unchanged image is a retained write with the layout already
        // committed: nothing left to plan.
        let second = plan(&write, &mut reg);
        assert_eq!(barrier_steps(&second, 0), 0);

        // Resize swaps the image under the same id: handles change, state resets.
        reg.rebind(
            id,
            vk::Image::from_raw(2),
            vk::ImageView::from_raw(2),
            vk::Extent2D {
                width: 128,
                height: 64,
            },
        );
        let slot = reg.slot(id);
        assert_eq!(slot.image, vk::Image::from_raw(2));
        assert_eq!(slot.view, vk::ImageView::from_raw(2));
        assert_eq!(slot.extent.width, 128);
        assert_eq!(slot.extent.height, 64);
        assert_eq!(slot.layout, vk::ImageLayout::UNDEFINED);

        // The new image has never been written: the next access discards from UNDEFINED and
        // the barrier refers to the rebound handle.
        let third = plan(&write, &mut reg);
        let b = image_barriers(&third, 0);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(b[0].new_layout, vk::ImageLayout::GENERAL);
        assert_eq!(b[0].image, vk::Image::from_raw(2));
        assert_eq!(b[0].src_stage_mask, vk::PipelineStageFlags2::TOP_OF_PIPE);
    }

    #[test]
    fn invalidate_forces_undefined_on_next_write() {
        let (mut reg, id) = reg_one(Lifetime::Retained);
        let write = [PassDesc {
            id: PassId::CloudsCompute,
            reads: &[],
            writes: WRITE_STORAGE,
            timestamps: Timestamps::NONE,
        }];
        let first = plan(&write, &mut reg);
        assert_eq!(image_barriers(&first, 0).len(), 1);
        // A steady retained write is free once the layout matches.
        let steady = plan(&write, &mut reg);
        assert_eq!(barrier_steps(&steady, 0), 0);

        // A subsystem history reset (clouds.history_valid = false, water.fft_initialized =
        // false, TAA reset, preset switch) invalidates the slot.
        reg.invalidate(id);
        assert_eq!(reg.slot(id).layout, vk::ImageLayout::UNDEFINED);
        let after = plan(&write, &mut reg);
        let b = image_barriers(&after, 0);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(b[0].new_layout, vk::ImageLayout::GENERAL);
        assert_eq!(b[0].src_stage_mask, vk::PipelineStageFlags2::TOP_OF_PIPE);
        assert_eq!(reg.slot(id).layout, vk::ImageLayout::GENERAL);
    }

    #[test]
    fn second_frame_retained_reads_emit_no_barrier() {
        let (mut reg, _) = reg_one(Lifetime::Retained);
        const MANUAL_RO: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::Manual(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        }];
        const READ: &[ImageIo] = &[ImageIo {
            id: ImageId(0),
            access: Access::SampledRead,
        }];
        let write_frame = [
            PassDesc {
                id: PassId::CloudsCompute,
                reads: &[],
                writes: MANUAL_RO,
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::TerrainForward,
                reads: READ,
                writes: &[],
                timestamps: Timestamps::NONE,
            },
        ];
        let read_frame = [
            PassDesc {
                id: PassId::TerrainForward,
                reads: READ,
                writes: &[],
                timestamps: Timestamps::NONE,
            },
            PassDesc {
                id: PassId::Water,
                reads: READ,
                writes: &[],
                timestamps: Timestamps::NONE,
            },
        ];
        let first = plan(&write_frame, &mut reg);
        assert_eq!(
            image_barriers(&first, 0).len(),
            0,
            "Manual write plans nothing"
        );
        assert_eq!(
            image_barriers(&first, 1).len(),
            0,
            "same-layout read plans nothing"
        );
        let second = plan(&read_frame, &mut reg);
        assert!(
            second.iter().all(|s| matches!(s, Step::BeginPass(_))),
            "retained reads on the second frame must emit no barrier"
        );
    }
}
