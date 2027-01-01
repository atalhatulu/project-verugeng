# Terrain fragment shader — optimisation & variant plan

Target: `shaders/terrain/clipmap.frag` (1254 lines), built by `build.rs`, bound by
`src/gfx/vulkan/terrain.rs`. Baseline on RX 5500 XT (RADV), release, 1920×1080:
terrain pass **4.61 ms** (`GPU pass timings` line). Measured A/B deltas already known:

| Removed / changed | Δ terrain ms |
| --- | ---: |
| POM block off | −0.02 |
| CSM shadow off | −0.39 |
| Terrain horizon visibility off | −0.21 |
| 55 m macro triplanar block off | −0.33 |
| PBR sampler anisotropy 8 → 1 | −0.50 |
| everything else (base triplanar + material sampling + noise LUT + lighting) | ≈ 3.6 |

Nothing below has been applied; every phase is independently committable with a numeric gate.

---

## 1. What the shader actually does today (findings)

### F1. The default view does **not** run the `fix_triplanar` path

`SceneState::new` sets `fix_triplanar: true, fix_sky_sh: true, raw_materials: false`
(`world.rs:651-654`), but `main.rs:48-50` computes `fix_triplanar = args.contains("--fix-triplanar")`
(false unless passed) and `window_app.rs:96-98` **unconditionally** overwrites
`scene.fix_triplanar / fix_sky_sh / raw_materials` with those CLI values. The three flags are
packed into `u_atmo.radii_km.z` (`gpu_types.rs:171-175`: 256 raw_mat, 512 fix_triplanar, 1024
fix_sky_sh) and decoded at `clipmap.frag:335-338`.

Consequence: the **default** run executes the legacy triplanar branch (`clipmap.frag:697-715`,
`759-777`, `blend_w = pow(|n|, 4)` at `428-429`); the `--fix-triplanar` code (`669-696`,
`730-757`, slope-aware weights `415-426`) is dead. `fix_sky_sh` = true → `sample_sky`-less SH
path (`1124`); `raw_mat` = false → all ~15 `if (raw_mat)` sites are dead. The flags can only be
set at startup (no editor toggle), so they are safe to bake at pipeline creation: specialise on
`FIX_TRIPLANAR = 0, RAW_MAT = 0, FIX_SKY_SH = 1`.

### F2. Flags are runtime branches, not constants

Because the three booleans come from a uniform, glslc cannot fold them. The default binary
carries both triplanar implementations plus both raw-material grading paths in one SPIR-V:
dead code, higher register pressure and extra live ranges inside the hot rock block.
`dbg_flags & 255` (debug views 1-5, `1240-1251`) is the only part that can change at runtime
(`window_app.rs:2338` cycles `debug_view` with a key) — keep that runtime.

### F3. Single-mip samplers are sampled with implicit derivatives

`u_heightmap` (R32_SFLOAT), `u_normal_wear`, `u_noise_lut` (512²), and `u_csm_array`
(`shadows.rs:53` → `new_2d_array`, 1 mip) are all created with **1 mip level** (`image.rs`
`new`/`new_2d_array` default `mip_levels = 1`). Every `texture()` on them still makes the
compiler emit derivatives and per-quad LOD work, and all of them are inside per-fragment
loops: CSM up to 6 + 16 taps, horizon 12 taps, POM up to 10 `sample_terrain_pom_height`
calls, ~24 plain noise fetches. `textureLod(s, uv, 0.0)` is bit-identical on a 1-mip image
and removes that work. Only the two PBR arrays are mip-mapped (12 mips, `materials.rs:26-28`)
and must keep `textureGrad`.

### F4. Fetch guards use raw biome weights at 0.005, not the final blend weight

Layer blocks are gated by `w_* > 0.005` (`503`, `622`, `657`, `816`, `828`), but the layer is
finally applied as `mix(x, layer_x, b_layer)` where `b_layer = height_blend_factor(...)`
(`103-110`, computed at `854`, `861`, `874`, `886`, `895`). `height_blend_factor` subtracts
`depth` (0.025 … 0.12) from the max of `(w + h)`, so a weight of 0.005–0.05 frequently yields
**exactly** `b = 0`. `mix(x, y, 0.0)` is an exact no-op in IEEE, so gating on `b_layer > 0.0`
is quality-exact, strictly tighter, and removes whole blocks (rock triplanar up to 18 fetches,
scree hex 6 fetches, grass ≤ 8 fetches) wherever the height blend already suppressed them.

All five `b_*` values depend only on data available at `clipmap.frag:462`
(`w_*` at `360-487`, `h_*` inputs `n_mid/n_micro/strata/cracks/gravel_tex` at `410-442`,
`couloir/gully_mask/ridge_mask/slope/elev`). `pebble_tex` is only needed for colours, not for
any `h_*`, so there is no circular dependency. The reorder is local (move ~40 lines up).

### F5. Cost inventory per pixel (fetches actually executed in the default view)

PBR array fetches (each call = 1 albedo + 1 normal/ORM `textureGrad`, 8× aniso, 12 mips):

| Block | Conditions (default flags) | Fetches |
| --- | --- | ---: |
| rock micro | `w_rock>0.005 \|\| w_shore>0.005`, per axis `blend_w>0.05` | 6 per hex axis, 2 per plain axis |
| rock macro (55 m) | `dist>45`, per axis `blend_w>0.15` | 2 per axis (max 6) |
| scree (planar, hex) | `has_pbr_s`, `dist<320` | 6 (2 beyond 320 m) |
| snow | `w_snow>0.005` | 2 |
| grass/turf | `w_grass>0.005` → mid 2, near 2 (or 4 with `turf_b`), heather 2, forest floor 2 | 2 – 10 |
| shoreline slate | inside rock block, `elev < water+7.5` | 2 |

Noise-LUT fetches (`fbm3`/`ridged_fbm3`/`noise2d`, 1 fetch each, unconditional unless noted):
`n_macro` 1, `n_mid/n_micro/n_grain` 3, `strata_x/z` 2, `frac_x/y/z` 3, `gravel_tex` 1,
`couloir` 2 (gated), `tuft` 1, `outcrop` 1, grass `flow_n` 2 + `grove_m` 1 + near detail 6,
`scree_macro` 1, `dip_band` 1, `strata_warp` 1, `iron_stain` 1, `melt_n` 1, macro variation
6, `shore_puddle` 1, `rock_hi` 1 (near), POM up to 20 (gated by `pom_fade`). Typical total
**24 – 34 per fragment**.

Order-of-magnitude check: 2.07 M px × (~18 array fetches × up to 8 texels + ~28 noise) ≈
300 M texel samples/frame; RX 5500 XT does ~1.5e11 texel/s → ~2 ms of pure texture
throughput, i.e. texture sampling (not ALU) is the frame limiter. Prioritise removing
*fetch counts*, then *anisotropic texels*, then ALU.

### F6. Hex tiling multiplies array fetches by 3

`sample_hex_pbr_grad` (`149-208`) samples 3 cells × 2 textures for both albedo and
normal/ORM when `dist < 380 && weight > 0.22` (`675`, `679`, `683` / legacy `699-705`).
The scree layer is hex for every pixel closer than 320 m (`625`, no weight condition).
Paying 6 fetches instead of 2 on secondary triplanar axes and on scree is the largest single
reducible fetch count.

### F7. Anisotropy is paid on layers that cannot benefit from it

One sampler (`materials.rs:101-117`, `max_anisotropy 8.0`) is bound to both PBR arrays for
everything, including the 55 m macro layer (minified ≥ 45 m) and planar grass/scree/snow
layers. The measured 0.50 ms for aniso 8→1 is the single largest A/B, and the per-pixel
benefit concentrates in the near rock micro layer.

### F8. ALU hot spots (all inside the hot path)

- `vogel_disk` (`258-262`): `sqrt`, `cos`, `sin` per tap → 22 sin/cos pairs per cascade-0 pixel
  (6 + 16) and 14 on cascade 1/2, though only `rot_rad` varies; angles/radii are constants.
- `gain3(wp, 0.75)` (`140-145`, `196`): the exponent `log(0.25)/log(0.5)` is exactly 2, so it
  is the piecewise quadratic `x<0.5 ? 2x² : 1 − 2(1−x)²`, not a `pow`.
- `fresnel_schlick` (`250-252`) uses `pow(x, 5.0)` (up to 3×/pixel); `srgb_to_linear`
  (`214-218`) `pow(vec3, 2.4)` runs 5× in the default path (`534`, `626`, `788`, `819`, `837`)
  = 15 SFU `pow`; `1047` is `pow(ao, 1.0)` in clear weather; `428`/`424` are `pow(x, 4)`.
- `pbr_rg_to_world_pert` (`112-125`) rebuilds the T/B basis from `macro_n` (normalize + cross)
  on each of its 5 calls (`806`, `856`, `863`, `889`, `900`) with the same `macro_n`.
- `geometry_schlick(n_dot_v, roughness)` recomputed in direct, moon and the 8 point-light
  iterations (`1060`, `1160`, `1189`); `gtao_multi_bounce` (`264-270`) called twice (`1134`,
  `1141`) with the same `albedo`, so its polynomial coefficients are computed twice.
- Unconditional fetches masked to zero: `shore_puddle` noise (`917`, mask `shore_puddle_zone`),
  `melt_n` (`934`, only used in `season_snow`, which is 0 when `is_winter == 0 && snow_p == 0`
  — always true in the default scene: summer, clear, `ground_wetness 0`), and the 6 caustic
  `ridged_fbm3` calls (`1103-1105`) with no `caust_dist` gate even past 75 m.

### F9. Uniform / push-constant surface

- `TerrainPush` (`terrain.rs:58-65`, 32 B) is **vertex-only**: `push_ranges`
  (`terrain.rs:426-430`) declares `stage_flags: VERTEX`, so the fragment shader has no push
  constants at all. A per-fragment scalar needs the range widened to `VERTEX | FRAGMENT`
  (second 32-byte range; the per-ring push at `1629`/`1747` already exists).
- Uniform blocks: `u_frame` (binding 0, 400 B, full), `u_atmo` (1, 128 B), `u_terrain`
  (2, 48 B), `u_shadow` (7, 464 B), `u_sky_sh` (15). Set-0 layout `terrain.rs:270-425`,
  bindings 0-15, pool counts `terrain.rs:247-262`.

### F10. Facts worth recording

- `materials.rs:1` says "1024x1024 … 11 mipmaps"; the code is `PBR_TEX_RES = 2048`, 8 layers,
  12 mips → 128 MiB per array, ≈341 MiB for both (most of the ~599 MiB budget); 16-bit float
  albedo is not an option.
- Pipelines use `vk::PipelineCache::null()` (`terrain.rs:2062`); 4 variant pipelines cost a
  few extra ms once at startup.

---

## 2. Variant matrix and build plumbing

Only one shader source stays (`clipmap.frag`); variants are preprocessor defines. One table,
one source of truth — new file `shaders/terrain/clipmap.variants`:

```
# name      defines
default     TERRAIN_FIX_TRIPLANAR=0 TERRAIN_RAW_MAT=0 TERRAIN_FIX_SKY_SH=1
balanced    TERRAIN_FIX_TRIPLANAR=0 TERRAIN_RAW_MAT=0 TERRAIN_FIX_SKY_SH=1 TERRAIN_HEX_MODE=1 TERRAIN_MACRO_AXES=2 TERRAIN_LOW_ANISO=1
low         TERRAIN_FIX_TRIPLANAR=0 TERRAIN_RAW_MAT=0 TERRAIN_FIX_SKY_SH=1 TERRAIN_HEX_MODE=0 TERRAIN_POM=0 TERRAIN_MACRO_ROCK=0 TERRAIN_PCSS=0 TERRAIN_HORIZON_TAPS=6 TERRAIN_SEASONS=0 TERRAIN_UNDERWATER=0 TERRAIN_POINT_LIGHTS=0 TERRAIN_LOW_ANISO=1
compat      TERRAIN_USE_RUNTIME_FLAGS=1
```

Shader-side constants (`clipmap.frag` top, hand-written per define with `#ifndef` defaults so
a bare `glslc` of the file still compiles = `compat`):

```glsl
#if TERRAIN_USE_RUNTIME_FLAGS
  bool raw_mat = (dbg_flags & 256) != 0;
  bool fix_triplanar = (dbg_flags & 512) != 0;
  bool fix_sky_sh = (dbg_flags & 1024) != 0;
  const int hex_mode = 2;   // 2 = 3-cell hex, 1 = albedo-only hex, 0 = plain
  const int macro_axes = 3;
#else
  const bool raw_mat = TERRAIN_RAW_MAT != 0;
  const bool fix_triplanar = TERRAIN_FIX_TRIPLANAR != 0;
  const bool fix_sky_sh = TERRAIN_FIX_SKY_SH != 0;
  const int hex_mode = TERRAIN_HEX_MODE;      // default 2
  const int macro_axes = TERRAIN_MACRO_AXES;  // default 3
#endif
```

`const bool` with a literal initialiser is a compile-time constant; glslc `-O` folds every
`if (fix_triplanar)` / `if (raw_mat)` / `if (fix_sky_sh)` away. `dbg_flags & 255` stays
runtime.

Why `#define` variants and not SPIR-V specialization constants: Vulkan does not require an
implementation to remove dead code after specialisation (RADV usually folds spec-constant
branches, but that is driver behaviour, not a guarantee). Variants change *which code exists*
→ preprocessor. Specialization constants pay off only for pure loop bounds, and
`create_clipmap_pipeline` would still need a new `VkSpecializationInfo` path plus the same
`TerrainSystem` plumbing while ACO recompiles per pipeline anyway. If runtime loop bounds are
wanted later, `SPEC_POM_STEPS`, `SPEC_HORIZON_TAPS`, `SPEC_CSM_CASCADE0_TAPS` are the three
candidates, each a `const int` used only as a loop bound / const-array size.

Plumbing (no new crates):

1. `build.rs`: for `terrain/clipmap.frag` read `shaders/terrain/clipmap.variants`, and for
   each row run the existing `glslc` invocation with extra `.arg(format!("-D{d}"))` per
   define, writing `OUT_DIR/shaders/terrain/clipmap.frag.<name>.spv` (keep the unsuffixed
   `clipmap.frag.spv` = `default` row for the stale-file logic; the depfile logic is
   per-output, so give each variant its own `-MF`). Parse and validate the table in a
   `#[test]` on the Rust side so a typo fails `cargo test`, not at runtime.
2. `terrain.rs`: `#[derive(Clone, Copy)] enum TerrainVariant { Default, Balanced, Low, Compat }`,
   `include_bytes!` for the four SPVs, and `fn from_scene(scene: &SceneState) -> Self`:
   if `scene.raw_materials || scene.fix_triplanar || !scene.fix_sky_sh` → `Compat`, else the
   requested preset (new `--terrain-variant=` flag, default `default`). `VulkanRenderer::new`
   already receives `scene: &SceneState` (`mod.rs:113-120`), so pass the enum into
   `TerrainSystem::new` (`terrain.rs:114`) and into `create_clipmap_pipeline`.
3. `hot_reload.rs`: `compile_glsl_to_spv` gains a `defines: &[&str]` parameter
   (`mod.rs:559-570`, terrain only) using the same `clipmap.variants` table, and
   `create_draw_pipeline_from_spv` keeps the active variant. Otherwise F5 falls back to the
   compat code path while the baked pipeline is a variant — wrong-looking hot reload.
4. `terrain.rs` descriptors: the low-aniso sampler (item below) adds bindings 16 and 17 to
   the set-0 layout and raises the combined-image-sampler pool count (`terrain.rs:247-262`)
   by 6 (2 per frame-in-flight set).

---

## 3. Phase 1 — quality-exact edits (single binary, no variant yet)

All of these are intended to be pixel-identical (max channel diff 0, or ≤ 1 LSB where a
`pow` is replaced by an algebraically equal polynomial). Measure in the order listed.

| # | Edit | Lines | Expected Δ (est.) | Exactness note |
| --- | --- | --- | --- | --- |
| 1 | `textureLod(..., 0.0)` for `u_heightmap`, `u_normal_wear`, `u_noise_lut`, `u_csm_array` (incl. inside loops) | `58`, `86-95`, `304`, `327`, `344`, `507-835`, `1037-1038`, `1210` | −0.05 … −0.12 | 1-mip images always sample level 0 |
| 2 | Vogel table: `const vec2 VOGEL[16]` = unit vectors of `i*2.3999632`, `const float VOGEL_R[16] = sqrt(i+0.5)`; one `cos/sin(rot_rad)` per pixel, per tap `p = R * v * (r * inversesqrt(count))` | `258-262`, `294-330` | −0.05 … −0.12 | same point set, ≤ 2 ulp |
| 3 | `gain3(wp, 0.75)` → `mix(2x², 1−2(1−x)², step(0.5,x))` (drop the `pow`/`log` form) | `140-145`, `196` | −0.02 … −0.05 | algebraically identical for r = 0.75 |
| 4 | `fresnel_schlick`: `x2=x*x; x2*x2*x` instead of `pow(x,5)` | `250-252` | −0.02 | exact |
| 5 | Share tangent basis: compute `T = normalize(vec3(1,0,0) - macro_n*macro_n.x)`, `B = cross(macro_n, T)` once in `main`, pass into `pbr_rg_to_world_pert` | `112-125`, `806/856/863/889/900` | −0.02 … −0.04 | exact |
| 6 | Hoist `g_v = geometry_schlick(n_dot_v, roughness)` after roughness settles; reuse in direct/moon/point-light terms (recompute in the underwater block after `roughness` changes at `1090`) | `1060`, `1160`, `1189` | −0.01 … −0.03 | exact |
| 7 | Hoist the three `gtao_multi_bounce` coefficients from `albedo`; evaluate twice with `ao` and `gtao` | `1134`, `1141` | −0.01 | exact |
| 8 | `if (precip_lit > 0.001) ao = pow(clamp(ao,0.02,1.0), mix(1.0,1.65,precip_lit)); else ao = clamp(ao,0.02,1.0);` | `1047` | −0.01 | `pow(x,1.0) == x` |
| 9 | `pow(x, 4.0)` → `x2 = x*x; x2*x2` at `428` and `424` | `424-429` | −0.01 | ≤ 1 ulp |
| 10 | `srgb_to_linear`: replace `pow((c+0.055)/1.055, 2.4)` with a degree-5 minimax polynomial on [0,1] (max abs error < 2e-4 ≈ 0.05 LSB of the 8-bit source) | `214-218` | −0.02 … −0.05 | ≤ 1 LSB, verify with diff |
| 11 | **Exact gating reorder** (F4): compute `h_*` and `b_grass/b_scree/b_rock/b_snow/b_shore` right after `462`, then gate the five layer blocks on `b_* > 0.0` and delete the duplicated `height_blend_factor` calls at `854-900` | `462-900` | −0.10 … −0.30 | `mix(x, y, 0) == x`; strict improvement over `w > 0.005` |
| 12 | Gate `melt_n` on `max(is_winter, snow_p*0.62) > 0.001`; gate `shore_puddle` noise on `shore_puddle_zone > 0.001`; gate the 6 caustic fetches + 3 `pow` on `caust_dist > 0.001`; hoist the duplicated `cam_uw`/`caust_dist` (`1097-1098` vs `1112-1113`) | `917`, `934-935`, `1096-1118` | −0.02 … −0.05 | mask is exactly 0 when gated |
| 13 | Horizon early-out: inside the 12-tap loop `if (tan_h >= sun_tan - (-0.018)) return 0.0;` i.e. `if (tan_h >= sun_tan + 0.018) return 0.0;` | `54-62` | −0.03 … −0.08 | `smoothstep(-0.018,0.022,x)` is exactly 0 for `x ≤ -0.018`; remaining taps can only raise `max_tan` |
| 14 | Share `dpdx/dpdy`: compute `dFdx/dFdy(v_world_pos)` once, derive `uv_x/y/z` and `muv_x/y/z` gradients by scalar arrow (0.085 / 0.018) for the `fix_triplanar` path (compat variant) | `670-672`, `731-733`, `987-988` | compat only | linear map commutes with derivatives |

Phase 1 gate: after all 14 items, `GPU pass timings` terrain ≤ 4.35 ms (expected
4.25 – 4.40) and screenshot diff ≤ 1 LSB on ≥ 99.9 % of pixels, 0 pixels differing by > 2/255.
If item 11 shows any pixel > 2/255, stop and bisect the guard (`b_rock` first) — that means a
layer was contributing through a path other than the `mix` at the bottom.

---

## 4. Phase 2 — variants and their per-pixel sample budgets

Sample counts are counted from the source for three reference pixels in the **default** flag
configuration (summer, clear sky, sun up):

- **P1** rock cliff face, 120 m, 2 active triplanar axes, `b_rock > 0`, `b_scree = 0`.
- **P2** near grass slope, 25 m, `b_grass > 0`, `b_rock = 0` after item 11.
- **P3** far ridge, 1500 m, rock, 2 axes, `b_snow = 0`.

| | Phase-1 default | `balanced` | `low` |
| --- | --- | --- | --- |
| P1 array fetches | 14–18 | 10–12 | 4 |
| P2 array fetches | 8–10 (grass) + 0 rock | 6–8 | 4 |
| P3 array fetches | 8–10 | 6 | 2 |
| noise LUT fetches | 20–26 | 20–26 | 12–16 |
| CSM taps (cascade 0 / 1) | 22 / 14 | 22 / 14 | 8 (no PCSS blocker loop) |
| horizon taps | 12 (early-out) | 12 (early-out) | 6 |
| POM taps (max, near) | 20 | 20 | 0 |
| PBR sampler(s) | aniso 8 | aniso 8 micro + aniso 2 macro/planar/secondary | aniso 1 |
| **est. terrain ms** | **4.1 – 4.35** | **3.5 – 3.9** | **2.6 – 3.1** |

How each variant is produced:

- **`balanced`** (`TERRAIN_HEX_MODE=1`): hex-tile **albedo only**, keep the single-tap
  non-hex normal/ORM per axis (per hex axis 6 → 4 fetches: 3 albedo + 1 normal), macro layer
  limited to the two largest `blend_w` axes (`TERRAIN_MACRO_AXES=2`, renormalised), and
  bindings 16/17 with an aniso-2 sampler used by macro, scree, grass, snow, slate and the
  non-dominant micro axes (`TERRAIN_LOW_ANISO`). Expected split of the gains: aniso split
  −0.15 … −0.30 (of the measured 0.50), macro 2-axis −0.05 … −0.10 (of 0.33), hex albedo-only
  −0.10 … −0.20. Quality risk: rocks lose half of the anti-tiled normal detail at <380 m and
  the weakest triplanar axis loses its normal map — needs a side-by-side screenshot, this is
  the one variant where a human must accept the look.
- **`low`** (`TERRAIN_HEX_MODE=0`, `MACRO_ROCK=0`, `POM=0`, `PCSS=0`, `HORIZON_TAPS=6`,
  `SEASONS=0`, `UNDERWATER=0`, `POINT_LIGHTS=0`, aniso-1 sampler for both arrays): plain
  2-fetch triplanar, no hex, no macro block (uses the measured 0.33), no POM (0.02), plain
  8-tap PCF instead of blocker+PCF (most of the measured 0.39), 6 horizon taps (most of 0.21),
  no season/wetness grading, no underwater detail, no point lights, aniso 1 (0.50). Clearly a
  low preset — short grass, no hex, no macro detail, harder shadows; opt-in only.
- **`default`**: Phase-1 code only, dead branches compiled out (raw_mat, fix_triplanar,
  fix_sky_sh ternaries). Expected −0.03 … −0.10 from smaller code / fewer registers; it stays
  even at 0 ms because ~120 lines of dead code leave the hot binary.
- **`compat`** (`TERRAIN_USE_RUNTIME_FLAGS=1`): today's shader with Phase-1 edits, selected
  when `--raw-materials`, `--fix-triplanar` or `--no-fix-sky-sh` is passed, and the reference
  for pixel diffs. No specialization constants in this phase (see §2).

---

## 5. Phase 3 — optional, bigger, only if Phase 1+2 are not enough

1. **sRGB albedo array (removes all 5 `srgb_to_linear` calls exactly).** Create the albedo
   array as `R8G8B8A8_SRGB` (alpha is not decoded, so the height channel survives) and drop
   the decode. Storage images cannot be sRGB, so `bake_pbr.comp` still writes a UNORM image
   and you convert with 12 `vkCmdBlitImage` calls (UNORM→SRGB is a legal pair) or a compute
   pass, then destroy the UNORM image (+128 MiB peak during conversion). Far mips then filter
   in linear space, slightly changing the look; verify with diff. Foliage shares the array.
2. **Precompute frame-constant sky taps.** `sample_sky(vec3(0,0.96,0))` and
   `sample_sky(normalize(vec3(l.x,0.40,l.z)))` (`1122-1123`) are per-frame constants;
   `sky_view_uv` costs `atan+asin+sqrt` each. Append one `vec4` to `AtmosphereUniforms`
   (128 → 144 bytes; update `gpu_types.rs`, its std140 tests and the GLSL struct) with the two
   UVs and drop the two calls.
3. **Fragment push constants.** Widen `push_ranges` (`terrain.rs:426`) to `VERTEX | FRAGMENT`
   with a second 32-byte range if a per-fragment scalar is ever needed; the per-ring push at
   `1629`/`1747` already exists.
4. **Point-light loop prefix.** `MAX_POINT_LIGHTS = 8` iterations with a uniform reload each;
   a count in `u_shadow` would make the bound dynamic (tiny win, changes layout).

---

## 6. Verification protocol

Every commit runs, in this order (from `docs/STRUCTURE.md` and `docs/RENDER_GRAPH_PLAN.md`):

```bash
cargo fmt --check && cargo clippy --all-targets && cargo test 2>&1 | grep 'test result'
cargo build && gamescope --backend headless -W 640 -H 360 -r 30 -- \
  ./target/debug/verugeng --scene=terrain --smoke-frames 30 --no-hud 2>&1 | tail -3
# expect: Exited cleanly ... (validation: 0 error(s), 0 warning(s))
find target/release/build -path '*verugeng*/out/shaders/terrain/clipmap.frag.*.spv' \
  -exec spirv-val --target-env vulkan1.3 {} \; -print     # every variant, after release build
```

Reference frame + timings (fixed camera is baked into `assets/scenes/terrain.scene.ron`):

```bash
mkdir -p /tmp/vg && cargo build --release
XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-1 ./target/release/verugeng \
  --scene=terrain --smoke-frames 45 --no-hud --screenshot /tmp/vg/base.png 2>&1 | grep 'GPU pass timings'
# repeat with: --terrain-variant=default | --terrain-variant=balanced | --terrain-variant=low
# as /tmp/vg/{default,balanced,low}.png
```

Median of three runs per row; measured noise on this machine is ~0.03 ms. Pixel diff (same
method as `docs/RENDER_GRAPH_PLAN.md`):

```bash
python3 - <<'PY'
from PIL import Image, ImageChops
a, b = Image.open('/tmp/vg/base.png').convert('RGB'), Image.open('/tmp/vg/default.png').convert('RGB')
d = ImageChops.difference(a, b); h = d.convert('L').histogram()
print('max', max(d.getextrema()), 'px>2/255', sum(h[3:]), 'total', sum(h))
PY
```

Acceptance: items 1-9, 11-13 `max == 0` (or `max <= 1` with `px>1/255 == 0`); items 10, 14 and
all Phase-2 variants `max <= 3` and `px>2/255 < 0.05 %` plus a human look at the PNG; per
commit terrain median lower by ≥ 0.05 ms and `total` not worse; compat matrix
(`--fix-triplanar`, `--raw-materials`, `--no-fix-sky-sh`, `--debug-view` keys) matches today's
PNGs and proves the compat pipeline is selected.

---

## 7. Risks and mitigations

1. **Default flag assumption (F1) is surprising.** If the team actually intends
   `fix_triplanar = true` in the default view, fixing the wiring (`window_app.rs:97`) silently
   switches to a heavier path. Don't fix the wiring here; bake the *current* behaviour as
   `default` and record F1 in the commit message.
2. **Exact gating (item 11) is only exact if layer data never escapes its own `b_*` mix.**
   Audit `rock_col` (`872` runs before the `b_rock` mix, fine), `pbr_pert/ao/roughness/f0`,
   and `pbr_s` feeding both `scree_col` and `shingle_col` (hence `b_scree || b_shore`). The
   pixel diff catches any escape.
3. **SIMD divergence.** `b_* > 0` helps only where a quad agrees; on biome boundaries both
   sides execute. Savings track region coherence, not the arithmetic.
4. **Variant drift** — one source, `#if` only around whole blocks; `compat` must stay
   pixel-equal to `default` when the flags take their default values.
5. **Hot reload.** Without the define list in `hot_reload.rs` (F5) the visible frame changes
   after hot reload; cover with a test that compiles every row of the table.
6. **Bindings 16/17** change the set-0 layout and pool counts; validation must stay 0/0.
7. **`balanced`/`low` change the picture** — never the default without screenshot review; the
   default preset stays the only path exercised by tests and smoke unless a flag selects one.
8. **`textureLod` on the heightmap** is only valid while `heightmap_a/b` have 1 mip
   (`terrain.rs:142-166`); if mips are added, revert the horizon/CSM loops to `texture()`.

---

## 8. Commit sequence

1. `textureLod` on single-mip samplers + vogel table (items 1-2) — gate: validation 0/0,
   PNG identical, terrain ≤ 4.55.
2. ALU cleanups (items 3-10, 12-14) — gate: PNG within 1 LSB, terrain ≤ 4.45.
3. Gate layers on final height-blend weights (item 11) — gate: PNG identical, terrain ≤ 4.35,
   `--fix-triplanar` still identical via compat path.
4. `clipmap.variants` + per-variant SPIR-V in `build.rs`, `TerrainVariant` + selection +
   hot-reload defines (default = Phase-1 code with dead branches removed, compat = full) —
   gate: validation 0/0 on `--scene=terrain`, `--fix-triplanar`, `--raw-materials`; PNG
   identical to commit 3; terrain ≤ 4.30.
5. Low-aniso sampler bindings 16/17 + macro 2-axis + hex albedo-only behind
   `--terrain-variant=balanced` — gate: default PNG identical, default ms unchanged; `balanced`
   PNG reviewed, ms recorded (target 3.5 – 3.9).
6. `low` variant — gate: default unchanged; `low` PNG reviewed, ms recorded (target 2.6 – 3.1);
   `cargo test` green with the variant-table parser test.

One shader concern or one plumbing concern per commit, so a regression bisects to one item.
