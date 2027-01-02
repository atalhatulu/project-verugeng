# Minimal Render Graph for Verugeng — Design & Migration Plan

Branch: `feat/editor-core`. Gate: `cargo test` green (164 tests: 157 lib + 2 + 5), `cargo clippy --all-targets`
0 warnings, validation 0 errors on `terrain` / `sea_5x5` / `water_lab` under headless gamescope
(only the known `VK_EXT_swapchain_maintenance1` WSI line), and `GPU pass timings` unchanged within noise.

## 1. Scope

`render_frame` (`src/gfx/vulkan/mod.rs:887-1834`) records every pass into one command buffer and
writes every inter-pass transition by hand: ~25 `cmd_image_barrier` calls in `mod.rs`, 76 more inside
the pass modules. Each one restates three facts — the layout the image is in, the layout the next
consumer needs, and which stage/access must be ordered before it. That has already produced the
documented bugs: `TOP_OF_PIPE/NONE` source masks for WAR hazards, `SHADER_READ_ONLY_OPTIMAL` vs
`GENERAL` mismatches in the water FFT pass, and a whole-frame `ALL_COMMANDS` barrier bolted on at
frame start (`mod.rs:1072-1078`).

**In scope.** A declaration + planning layer that owns *inter-pass* barriers and image layout state.
A pass stays an opaque recorder: the graph never looks inside it, and hand-written barriers inside a
pass (FFT ping-pong, cloud history, bloom chain, froxel ping-pong) stay exactly where they are.

**Out of scope.** Transient/aliased allocation, automatic render-pass splitting, multi-queue,
cross-frame scheduling, buffer barriers beyond today's, shader or descriptor layout changes, any edit
to a `record_*` signature. **Non-goal: performance** — the planner must not make timings worse (it
replaces the frame-start `ALL_COMMANDS` barrier with the exact hazards that barrier covered).

## 2. Core types (`src/gfx/vulkan/graph.rs`, new module)

```rust
use ash::vk;

/// Stable handle to an image the graph knows about. Assigned once at renderer init
/// (or lazily on first `import`), never reused. Survives resize and hot-reload.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ImageId(pub u16);

/// Stable handle to a pass node. Not an index into a frame-local Vec: it is an enum so that
/// pass order and identity are checked at compile time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PassId { SkyLuts, PhysicsStep, ShadowCsm, TerrainDepthPrepass, GtaoFroxels,
                  CloudsCompute, FoliageScatter, TerrainForward, SkyHdr, FoliageDraw,
                  CloudsComposite, Water, PostTaa, Tonemap, StudioMeshes, FogLab, Hud, Egui }

/// What a pass does with an image for the whole duration of the pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Access {
    ColorWrite,        // COLOR_ATTACHMENT_OPTIMAL   COLOR_ATTACHMENT_OUTPUT  COLOR_ATTACHMENT_WRITE
    DepthWrite,        // DEPTH_ATTACHMENT_OPTIMAL   EARLY|LATE_FRAGMENT_TESTS DEPTH_STENCIL_ATTACHMENT_WRITE
    DepthRead,         // DEPTH_STENCIL_READ_ONLY_OPTIMAL  EARLY|LATE_FRAGMENT_TESTS DEPTH_STENCIL_ATTACHMENT_READ
    SampledRead,       // SHADER_READ_ONLY_OPTIMAL   FRAGMENT|COMPUTE            SHADER_SAMPLED_READ
    StorageRead,       // GENERAL                    COMPUTE                     SHADER_STORAGE_READ
    StorageWrite,      // GENERAL                    COMPUTE                     SHADER_STORAGE_WRITE
    StorageReadWrite,  // GENERAL                    COMPUTE                     SHADER_STORAGE_READ|WRITE
    TransferSrc,       // TRANSFER_SRC_OPTIMAL       TRANSFER                    TRANSFER_READ
    TransferDst,       // TRANSFER_DST_OPTIMAL       TRANSFER                    TRANSFER_WRITE
    Present,           // PRESENT_SRC_KHR            BOTTOM_OF_PIPE              NONE
    /// The pass owns this image's layout internally and rewrites it; the graph emits nothing
    /// for it at this boundary but records `layout` as the state it will be left in.
    Manual(vk::ImageLayout),
}

pub struct ImageIo { pub id: ImageId, pub access: Access }

/// How an image's layout is tracked across frames.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Lifetime {
    /// Contents discarded at frame start: first access plans from UNDEFINED (hdr_color, depth,
    /// csm_map, ao_raw, ao_blur, bloom mips, swapchain image).
    PerFrameWrite,
    /// Contents and layout persist into the next frame (taa_history, cloud_history, froxel,
    /// fft_* operands, water spectra, swe grids, post-exposure buffer).
    Retained,
}

pub struct PassDesc {
    pub id: PassId,
    pub reads: &'static [ImageIo],     // SampledRead / DepthRead / StorageRead / Manual
    pub writes: &'static [ImageIo],    // ColorWrite / DepthWrite / StorageWrite / TransferDst
    /// Two slots in the 24-entry query pool, or None for passes folded into an existing span.
    /// Matches the current index map exactly (see §5).
    pub timestamps: Option<(u8, u8)>,
}
```

`Access` is the only place where a stage/access/layout triple is spelled out. The mapping is written
once as `const fn Access::plan(self) -> (vk::ImageLayout, vk::PipelineStageFlags2,
vk::AccessFlags2)`, and a unit test pins that table.

### 2.1 Resource registry

The graph never owns a `vk::Image`. It owns an id → slot table pointing at images owned exactly as
today (by `VulkanRenderer`, `PostProcessSystem`, `CloudsSystem`, …). That is what makes resize a
non-event for the graph: `commit_resize` already swaps the `GpuImage` in place; the registry just
re-points the slot.

```rust
pub struct ImageSlot {
    pub image: vk::Image, pub view: vk::ImageView, pub extent: vk::Extent2D,
    pub format: vk::Format, pub aspect: vk::ImageAspectFlags,
    pub lifetime: Lifetime,
    /// Layout the planner last committed to. `UNDEFINED` for a not-yet-imported slot.
    layout: vk::ImageLayout,
    /// Pass that last wrote it this frame (for RAW/WAW), and every reader since (for WAR).
    last_write: Option<(u16, vk::PipelineStageFlags2, vk::AccessFlags2)>,
    readers: Vec<(u16, vk::PipelineStageFlags2, vk::AccessFlags2)>,
    frame_touched: bool,
    /// Set by `Access::Manual`: the pass owns this image's layout until the frame ends.
    opaque: bool,
}

pub struct GraphRegistry { slots: Vec<ImageSlot> }

impl GraphRegistry {
    pub fn import(&mut self, image: vk::Image, view: vk::ImageView, extent: vk::Extent2D,
                  format: vk::Format, aspect: vk::ImageAspectFlags, lifetime: Lifetime) -> ImageId;
    /// Called from `VulkanRenderer::resize` after phase-2 swaps. Same id, new handles, layout
    /// reset to UNDEFINED because the new image has never been written.
    pub fn rebind(&mut self, id: ImageId, image: vk::Image, view: vk::ImageView,
                  extent: vk::Extent2D);
    /// Subsystem-internal invalidation hooks (cloud history_valid=false, fft_initialized=false,
    /// froxel_history_valid=false, preset switch, TAA history reset): the next access must come
    /// from UNDEFINED again or the sampler reads garbage the driver is free to fold away.
    pub fn invalidate(&mut self, id: ImageId);
}
```

Multi-subresource images: the first version treats one `ImageId` = whole image, aspect/layer range
= whole thing. `csm_map` is 3 array layers all written by one pass and read by many, so
whole-image at `SHADER_READ_ONLY_OPTIMAL` is exactly what the code does today (`shadows.rs:249`).
Per-cascade granularity is not needed while every cascade is redrawn every frame
(`shadows.rs:227-230`).

### 2.2 Frame plan and the planner (pure function, unit-testable)

```rust
pub enum Step {
    BeginPass(PassId),
    Barrier { pass: u16, ops: Vec<Op> },     // emitted immediately before `BeginPass(pass)`
    Timestamp { slot: u8, at: TimestampAt }, // Before | After a pass, same query slot semantics
}

pub enum Op { Image(vk::ImageMemoryBarrier2), Buffer(vk::BufferMemoryBarrier2), Global(vk::MemoryBarrier2) }

/// Pure: no Vulkan calls. `slots` is only read/mutated as a state machine; `barriers` lets the
/// caller translate ids to handles so the result is data, not recorded commands.
pub fn plan(passes: &[PassDesc], reg: &mut GraphRegistry) -> Vec<Step>;
```

Rules, in order, per pass, per declared `ImageIo`:

1. `state = reg.slot(id)`. If `!frame_touched` and `Lifetime::PerFrameWrite` → `state.layout = UNDEFINED,
   last_write = None, readers.clear()`.
2. `(want_layout, dst_stage, dst_access) = access.plan()`.
3. Emit an `Op::Image` iff any of: `state.layout != want_layout`; `last_write.is_some()` and the
   current access is a read/write/transfer (RAW/WAW); `!readers.is_empty()` and the current access
   writes (WAR).
   * `src_stage` = OR of `last_write`'s stage and every reader's stage when the access writes;
     just `last_write`'s stage when it only reads.
   * `src_access` = corresponding access flags; `oldLayout = state.layout`,
     `newLayout = want_layout`; for transfers `srcStage = TRANSFER` only if the previous op was a
     transfer, else the writer's stage.
   * A `Retained` image read before it is written this frame emits nothing when
     `want_layout == state.layout` (this is the TAA / froxel / cloud history read).
4. Update `state`: writes set `last_write = (pass, dst_stage, dst_access)` and clear `readers`;
   reads push `(pass, dst_stage, dst_access)`; `layout = want_layout`; `frame_touched = true`.
5. `Access::Manual(l)` sets `layout = l` and adds no op, and marks the slot `opaque = true` for the
   rest of the frame so a later access re-plans from `l` (never from a stale guess).

All ops belonging to one pass boundary are collected and emitted in **one** `cmd_pipeline_barrier2`
call per boundary, plus at most one `Op::Global` at frame start when any `Retained` slot was written
in the previous frame and is written again in this one (the replacement for `mod.rs:1072-1078`; it
degrades to exactly today's barrier when nothing can be proven disjoint, so it can never be less
correct than what exists now).

`perf`: if `plan()` is called every frame, cost is one allocation (`Vec<Step>` is reused, cleared,
not reallocated) — measured, then a `cargo test --lib graph` timing bound documents it.

### 2.3 Execution API (keeps existing `record_*` signatures)

Passes keep their current signatures. `record_frame` becomes a sequence of declared + recorded
passes; the graph emits barriers and timestamps at each boundary and asserts the order.

```rust
pub struct FrameGraph { reg: GraphRegistry, plan: Vec<Step>, cursor: usize }

impl FrameGraph {
    /// Called once per frame after `begin_command_buffer`. Emits the frame-start barrier (if any)
    /// and resets per-frame state.
    pub fn begin_frame(&mut self, device: &ash::Device, cmd: vk::CommandBuffer,
                       passes: &[PassDesc]);
    /// Emits outstanding barriers + begin timestamp for `id`, asserts `id` is the next planned
    /// pass, returns the pass's start timestamp slot (0 when none). Caller then records.
    pub fn begin_pass(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, id: PassId) -> u8;
    /// Emits the end timestamp for `id`. A pass that returns an error must still call this or
    /// `abort_frame`, which is what `record_try!` becomes.
    pub fn end_pass(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, id: PassId);
    pub fn abort_frame(&mut self, device: &ash::Device, cmd: vk::CommandBuffer);
}
```

Because `FrameGraph` is a field of `VulkanRenderer`, `let graph = &mut self.graph; graph.begin_pass(..)`
followed by `self.terrain.record_depth_prepass(..)` is two disjoint field borrows and compiles in
edition 2024 without closures, without `RefCell`, and without changing any `record_*` signature.
Evaluation order of the LHS borrow ending before the call is what makes the no-closure design work;
if a pass body needs the graph mid-pass (it does not), the escape hatch is `graph.manual_barrier()`.

Error handling: `record_try!` (`mod.rs:1091`) becomes
`record_try!(self.graph, err => { device.end_command_buffer(cmd); ... })` so the "buffer still in
recording state" cascade cannot come back when a `begin_pass` fails mid-sequence; `abort_frame`
records nothing further and leaves the cursor dirty, and `begin_frame` re-derives everything from
`PassDesc` so a crashed frame does not poison the next.

## 3. Pass inventory (18 nodes, all migrated in the same PR series)

| # | `PassId` | Existing record fn | Reads | Writes | TS |
|---|---|---|---|---|---|
| 1 | `SkyLuts` | `sky.record_luts` + `physics.ensure_swe_ready/upload_impulses/record_step` | retained swe/wind | sky LUTs, swe | 0–1 |
| 2 | `ShadowCsm` | `shadows.record_csm` + `meshes.record_shadows` | terrain VB/IB, depth-free | `csm_map` (DepthWrite) | 2–3 |
| 3 | `TerrainDepthPrepass` | `terrain.record_depth_prepass` | heightmap, csm | `depth` DepthWrite | 4–5 |
| 4 | `GtaoFroxels` | `post.record_gtao_and_froxels` | `depth` DepthRead, sky LUTs | `ao_raw`,`ao_blur`,`froxel_integrated` | 6–7 |
| 5 | `CloudsCompute` | `clouds.record_clouds` | weather, `depth` DepthRead | `cloud_history[write]` | 8–9 |
| 6 | `FoliageScatter` | `foliage.record_scatter` + `foliage.record_shadows` (+ gltf shadows) | `csm_map`, heightmap | scatter buffers, `csm_map` (merged) | 10–11 |
| 7 | `TerrainForward` | `terrain.record_terrain` | `depth` DepthRead, csm, ao, froxel | `hdr_color` ColorWrite | 12–13 |
| 8 | `SkyHdr` | `sky.record_hdr_sky` | `depth`, LUTs | `hdr_color` ColorWrite | 14–15 |
| 9 | `FoliageDraw` | `foliage.record_foliage` (+ `gltf_mesh.record_draw`) | `depth`, csm, scatter | `hdr_color` ColorWrite | 16–17 |
| 10 | `CloudsComposite` | `clouds.record_composite` | `depth`, `cloud_history[read]` | `hdr_color` ColorWrite | 18–19 |
| 11 | `Water` | `water.record_water` | `depth`, csm, froxel, clouds | `hdr_color` ColorWrite | 20–21 |
| 12 | `PostTaa` | `post.record_taa_exposure_bloom` | `hdr_color` SampledRead, `depth` | `taa_history`, `bloom_chain`, exposure | 22 |
| 13 | `Tonemap` | `sky.record_tonemap` | `taa_history`, bloom, exposure | swapchain ColorWrite | 22/23 |
| 14 | `StudioMeshes` | `shadows.record_clear_cascades` + `meshes.record_swapchain_meshes` (+`fog_lab.update_and_record`) | swapchain | swapchain, `depth`, `csm_map` | 2–22 |
| 15 | `FogLab` | `fog_lab.update_and_record` | `depth` SampledRead | swapchain | 22 |
| 16 | `Hud` | `hud.record` | swapchain (LOAD) | swapchain | 23 |
| 17 | `Egui` | inline `begin_rendering`/`egui_r.cmd_draw` | swapchain (LOAD) | swapchain | — |
| 18 | `Physics` | `physics.ensure_swe_ready` + `upload_impulses` + `record_step` | `swe_grids`, wind | `swe_grids`, wind | — |

Node 1 and 18 share one boundary today (both inside `write_ts(0..1)`); they are registered as two
`PassDesc`s with `timestamps: None` on `Physics`, so a zero-timestamp pass is exercised. Nodes 14–15:
one `Studio` branch whose `PassDesc` set is chosen per frame, `FogLab` declared only when
`scene.fog_sim.is_some()`. `Egui` is not a `PassDesc` (descriptors live inside `egui_ash_renderer`);
it stays inline but declares `writes: swapchain ColorWrite, timestamps: None` so the planner tracks
the layout.

## 4. What the planner removes from `mod.rs`

* The 11 `cmd_image_barrier` calls that are pure inter-pass transitions (lines 1143-1154,
  1181-1193, 1208-1225, 1279-1291, 1303-1317, 1378-1389, 1415-1431, 1451-1466, 1471-1487,
  1499-1514, 1561-1572, 1581-1592, 1670-1681, 1703-1714, 1717-1728) become `reads`/`writes`.
* The frame-start `ALL_COMMANDS` barrier (`1072-1078`) becomes `plan()`'s `Op::Global` for
  `Lifetime::Retained` slots only; `record_clear_cascades` (`1195`) becomes node 14's declared write.
* The swapchain `UNDEFINED → COLOR_ATTACHMENT_OPTIMAL` and `→ PRESENT_SRC_KHR` pair — becomes
  `PerFrameWrite` + `Present` on the swapchain image; screenshot's `TRANSFER_SRC_OPTIMAL` hop is
  three declared accesses appended to the plan (TransformSrc on the write pass, TransferDst read,
  Present) instead of two hand barriers.

Pass-internal barriers (76 remaining call sites) are untouched in this plan. A follow-up may convert
`post.record_gtao_and_froxels` and `water.record_water`'s FFT chain to multi-pass declarations, but
that is explicitly *not* part of this work.

## 5. Timestamps

`query_pools` stay at 24 entries and `GpuPassTimings` keeps its exact field names and log format.
`PassDesc::timestamps` is `Some((begin, end))` matching the current slot table above; `FrameGraph`
calls `cmd_write_timestamp2(cmd, BOTTOM_OF_PIPE, pool, slot)` exactly where `write_ts(i)` is called
today, so `sky_ms = dt(0,1)+dt(14,15)` etc. resolve to the same instants by construction. The
readback block (`mod.rs:945-998`) moves into `FrameGraph::collect_timings(pool) -> GpuPassTimings`
verbatim (including the 0.85/0.15 blend) so the log line is byte-identical. Unit test: feed a
synthetic `[u64; 24]` and assert every field equals the old `dt()` arithmetic.

## 6. Resize and lifecycle

The two-phase transaction stays exactly as it is. Phase 1 (`prepare_resize`) and
`Prepared*::discard` are untouched. Additions are phase-2 only:

```rust
// inside VulkanRenderer::resize, after self.hdr_color/depth swap and after each commit_resize:
self.graph.rebind(id_hdr_color, self.hdr_color.image, self.hdr_color.view, self.hdr_color.extent);
self.graph.rebind(id_depth,     self.depth.image,     self.depth.view,     self.depth.extent);
self.graph.rebind(id_taa_history[0], ..);  // then invalidate(id_taa_history[0]) and [1]
```

`rebind` sets `layout = UNDEFINED` and clears `last_write`/`readers`; `invalidate` is the same minus
the handle swap and is also called from the places where a subsystem today silently resets a history
flag (`clouds.history_valid = false`, `water.fft_initialized = false`, `froxel_history_valid`,
preset changes). This is the one piece of state that can silently desync, so `invalidate` is called
from the same assignment that flips the flag, and a debug assertion in `record_*` that the
subsystem's own flag agrees with `graph.slot(id).layout` catches the next drift.

Hot-reload's `deferred_deletions` is untouched: it destroys pipelines on a timeline value, and the
graph holds no pipeline handles. `FrameGraph` holds no `vk::Image`/`vk::ImageView` by value, so
`Drop` and `device_wait_idle` in `resize`/`Drop` are unchanged.

## 7. Commit sequence

Seven commits, each independently green. No commit changes a shader, a `record_*` signature, or a
pass in two places at once. Every commit runs, in this order:

```bash
cargo fmt --check && cargo clippy --all-targets && cargo test 2>&1 | grep 'test result'
cargo build && gamescope --backend headless -W 640 -H 360 -r 30 -- \
  ./target/debug/verugeng --scene=terrain --smoke-frames 30 --no-hud 2>&1 | tail -3
VERUGENG_RESIZE_SMOKE=1 gamescope --backend headless -W 640 -H 360 -r 30 -- \
  ./target/debug/verugeng --scene=sea_5x5 --smoke-frames 12 --no-hud 2>&1 | tail -3
```

Expect `Shutting down ... validation 0 error(s), 0 warning(s)` modulo the one known gamescope WSI
line. Before commit 1, capture a reference frame and perf baseline into
`~/Desktop/verugeng_fix_kanit/`:

```bash
cargo build --release && for s in terrain sea_5x5 water_lab; do
  XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-1 ./target/release/verugeng \
    --scene=$s --smoke-frames 45 --no-hud --screenshot /tmp/vg/base_$s.png 2>&1 | grep 'GPU pass timings';
done
```

**Commit 1 — `graph: pure barrier planner + type table`.** New `src/gfx/vulkan/graph.rs` + `pub mod
graph;` in `mod.rs`; nothing calls it yet. Holds `ImageId`, `PassId`, `Access`, `Lifetime`, `ImageIo`,
`PassDesc`, `Op`, `Step`, `ImageSlot` (state fields only), `Access::plan()`, `plan()`,
`GraphRegistry` with test constructors only — no destroy paths, no `vk::Image` ownership. Tests:
`access_table_is_stable` (pins the 10 triples), `raw_hazard_emits_barrier`,
`war_hazard_emits_barrier`, `same_layout_read_read_is_free`, `manual_access_is_not_planned_twice`,
`per_frame_write_resets_from_undefined`, `retained_read_without_write_is_free`,
`timestamps_naive_arithmetic_matches_gpu_pass_timings`. Verify: gates above; validation unchanged
since nothing is wired.

**Commit 2 — `graph: registry + frame graph with timestamps, wired behind a flag`.** Add
`FrameGraph` (`begin_frame`/`begin_pass`/`end_pass`/`abort_frame`/`collect_timings`), the
`RecordCtx`-free no-closure execution described in §2.3, and `VERUGENG_RENDER_GRAPH=0|1` (default
`0`). Wire `SkyLuts`, `ShadowCsm`, `TerrainDepthPrepass` only (nodes 1, 18, 2, 3) in
`render_frame`, reachable only when the flag is `1`; flag `0` keeps today's hand barriers. Both
paths must produce identical screenshots and identical timings.
Gate:
```bash
for f in 0 1; do XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-1 \
  VERUGENG_RENDER_GRAPH=$f ./target/release/verugeng --scene=terrain --smoke-frames 45 \
  --no-hud --screenshot /tmp/vg/c2_$f.png 2>&1 | grep 'GPU pass timings'; done
python3 - <<'PY'   # pixel diff, per the documented PIL histogram method
from PIL import Image, ImageChops; a,b=Image.open('/tmp/vg/c2_0.png'),Image.open('/tmp/vg/c2_1.png')
d=ImageChops.difference(a.convert('RGB'),b.convert('RGB')); print(d.getbbox(), max(d.getextrema()))
PY
```

**Commit 3 — `graph: migrate remaining procedural passes; delete hand barriers`.** Nodes 4–13, then
remove `mod.rs`'s inter-pass `cmd_image_barrier` calls and the frame-start barrier for the
procedural path, flip the default to `1`, keep the `0` escape hatch for one release. Verify: gates +
`terrain`, `sea_5x5`, `water_lab`, `cloth_lab`, `fog_lab` headless, plus the pixel-diff/perf
comparison against the `base_*.png` captured before commit 1 (expect 0 diff, ±0.3 ms per bucket).
`cargo test` count grows by the planner tests from commit 1; "164 + N" is reported from the actual
`grep 'test result'` line, not from this document.

**Commit 4 — `graph: studio / empty / fog / hud paths`.** Nodes 14–17. This path is the one that
alternates with the procedural path inside a session (editor preset switch, `--tree-lab`), so it is
the only commit that proves `Lifetime` transitions across mode changes: add a test that plans
procedural → studio → procedural on a fresh registry and asserts that the second procedural frame
re-enters with `PerFrameWrite` slots at `UNDEFINED` and `Retained` slots unchanged. Verify with
`--scene=cloth_lab` (studio path, 0 validation errors was achieved by `record_clear_cascades`) and
`--scene=terrain`, plus the resize smoke on both.

**Commit 5 — `graph: invalidation hooks at resize / reload / preset switch`.** `rebind`/
`invalidate` calls in `resize()`, `clouds.history_valid`, `water.fft_initialized`, froxel sync,
preset switch, TAA history reset; the debug assertion that subsystem flags and planner layout agree.
Tests (no GPU): `rebind_resets_layout_and_hazards`, `invalidate_forces_undefined_on_next_write`,
`second_frame_retained_reads_emit_no_barrier`, `procedural_then_studio_then_procedural`.
Verify: full gate + `VERUGENG_RESIZE_SMOKE=1` on `terrain` and `sea_5x5` (both directions), and one
manual F5 hot-reload run (validation must stay 0; pipeline retirement is untouched).

**Commit 6 — `graph: remove the VERUGENG_RENDER_GRAPH escape hatch and the superseded helpers`.** Delete
the flag and the dead `write_ts` closure/`record_try!` variant that only the old path used. `grep -n
cmd_image_barrier src/gfx/vulkan/mod.rs` must return only the intra-pass/manual ones (screenshot,
HUD margin, fog lab). Verify: the full gate, the five-scene validation sweep, and a clean-build
worktree check (`git worktree add --force /tmp/vgcheck HEAD && CARGO_TARGET_DIR=/tmp/vgcheck_target
cargo build`) because "it builds in the working tree" does not prove HEAD builds.

**Commit 7 — `docs: invariants in ARCHITECTURE_DECISION.md`.** Four rules for a future pass author:
declare every image you touch or use `Access::Manual`; a `Manual` image must be left in the declared
layout; call `invalidate` wherever a subsystem resets a history flag; never rely on ordering the
graph did not plan. No code change; gate is `cargo fmt --check` + `cargo test`.

## 8. Risks and mitigations

* **Planner correctness is now the single point of failure.** The pure planner is unit-tested
  against a table mirroring real hazards, and `VERUGENG_VALIDATION=1` debug runs plus the `resize`
  smoke are a gate at every commit. A wrong plan shows up as a validation error, a lost image, or a
  diff — never silently.
* **Layout desync with subsystem-owned history flags.** `clouds.history_valid`,
  `water.fft_initialized`, `froxel_history_valid`, TAA history and `shadows.initialized` encode
  "was this written before?" in the subsystem while `ImageSlot` encodes it again. Commit 5 adds the
  agreement assertion and routes every flag flip through `invalidate`. If the assertion fires
  repeatedly, the follow-up is to make the subsystem read the flag from the graph.
* **Coarse `ImageId` granularity for multi-layer images** (`csm_map` 3 layers). Safe because every
  cascade is redrawn each frame; per-cascade dirtying must move the model to `ImageId + layer range`
  first. State this in the code comment.
* **`Access::StorageReadWrite` on images whose real usage alternates within one pass** (water FFT
  ping-pong, cloud history, froxel). The pass keeps its own barriers, so validation stays clean;
  the residual risk is a missed WAR at the boundary, which is why `Access::Manual` exists and why
  node 11 declares its internal FFT targets as `Manual(GENERAL)`, not as graph resources.
* **Over-broad `dstStage` masks cost time.** Batching uses the union of that pass's consumers; no
  worse than today's `ALL_COMMANDS` frame-start barrier, measured in commits 2 and 3. A bucket that
  regresses >0.3 ms means split the boundary, not the model.
* **The 24-entry query pool is full.** Later passes fold into a neighbour (`timestamps: None`) or
  the pool grows — explicitly not this design.
* **Borrow checker fights in `render_frame`.** The no-closure `begin_pass`/`end_pass` shape exists so
  `&mut self.graph` and `&mut self.terrain` are disjoint field borrows. Escape hatch if ever needed:
  `struct PassIo<'a> { graph: &'a mut FrameGraph, device: &'a ash::Device, cmd: vk::CommandBuffer }`,
  not a `RefCell`.
* **`cargo test` baseline drift.** Measured 164 (`157 lib + 2 + 5`) on this branch, not the 154 in
  older notes; every commit reports the measured line.

## 9. Status — implemented (2027-01-02)

| # | Commit | What landed | Gate |
|---|--------|-------------|------|
| 1 | `cb11921` | `graph.rs`: Access table + pure `plan()`/`plan_into()`, `GraphRegistry`, `sample_timings()`, 8 planner unit tests, nothing wired | 172 tests, clippy 0 |
| 2 | `e1177a9` | `FrameGraph` (begin_pass/end_pass/abort_frame/collect_timings, per-pass timestamps, frame-start `Op::Global`) + SkyLuts/Physics/ShadowCsm/TerrainDepthPrepass behind a flag | flag 0 vs 1: identical totals, pixel mean 0.0000, max 2/255 |
| 3 | `a8cd57a` | GtaoFroxels, CloudsCompute, FoliageScatter, TerrainForward, SkyHdr, FoliageDraw, CloudsComposite, Water, PostTaa, Tonemap, ScreenshotCopy, Present; hand inter-pass barriers and the frame-start barrier deleted on the graph path; flag default 1 | 172 tests; terrain 16.36 vs 16.37 legacy; sea_5x5/water_lab pixel max 0; resize smoke 0/0 |
| 4 | `7aae6fb` | StudioMeshes / FogLab / Hud / Egui paths planned; procedural→studio→procedural lifetime transition test | sweep 0 error(s)/0 warning(s) |
| 5 | `f18add9` | `GraphRegistry::invalidate/rebind/layout`, `debug_assert_flag_agrees`; subsystem `reset_history`/`history_valid` hooks (clouds, water FFT, TAA, froxel, shadows); `VulkanRenderer::invalidate_scene_history` on preset / EnvironmentMode change; resize rebind for hdr_color/depth | 176 tests; terrain 16.27; 6-scene sweep + resize smoke 0/0 |
| 6 | `4773a69` | `VERUGENG_RENDER_GRAPH` escape hatch, frame-start barrier fallback, `write_ts` closure and every legacy `else` branch deleted; `tests/architecture_boundaries.rs::render_graph_escape_hatch_is_gone` guards the env name | 177 tests; clean-worktree release build 1m56s; terrain 16.21; sweep + resize smoke 0/0 |
| 7 | this commit | Invariants recorded in `docs/ARCHITECTURE_DECISION.md` §7; status table here | docs only |

Measured on RX 5500 XT (RADV), release, 1920×1080, 90 smoke frames, `--no-hud --no-vsync`:
terrain pass 4.33–4.38 ms, total 16.21–16.27 ms — the graph adds **no measurable cost**
(graph-on vs graph-off A/B was within noise, 0.0000 mean pixel difference).

Still open (deliberately out of this plan): per-swapchain-image resource ids (the swapchain is one
logical slot rebound each frame) and per-cascade `csm_map` granularity (whole-image, safe while
every cascade is redrawn each frame).
