# Roadmap Audit B — Rows 25–48 (Render extras → Shipping)

Branch: `feat/editor-core`. Read-only audit of the user's checklist CSV
(`~/Desktop/Oyun motoru yapılacaklar listesi - Liste.csv`, 47 rows, all `Bitti=FALSE`).
Row numbers are CSV line numbers (line 1 = header), so the first data row is row 2.
Row 24 (`Gökyüzü ve sis`) is included because it was named in the task bracket; rows 25–48 follow.

Verdicts: **DONE** = implemented and exercised by code + tests; **PARTIAL** = works but a named
sub-feature is absent; **MISSING** = no implementation found.

| Row | Kategori | Yapılacak | Verdict | Evidence (file:symbol) | Missing piece / next step |
| ---: | --- | --- | --- | --- | --- |
| 24 | Render | Gökyüzü ve sis | DONE | `src/gfx/vulkan/sky.rs:SkySystem` (Hillaire LUTs), `src/gfx/vulkan/clouds.rs:CloudSystem`, `src/gfx/vulkan/post.rs` froxel fog + `src/scene/fog.rs:FogSim` | Regional fog volumes/height-fog parametric by altitude not exposed as a node; fog is froxel volume + lab. |
| 25 | Render | Post-process | DONE | `src/gfx/vulkan/post.rs:PostProcessSystem` (GTAO, TAA, histogram exposure, bloom, DOF, `static` froxel), `shaders/post/tonemap_agx.frag` | No per-volume (regional) grading; global settings only. |
| 26 | Render | Path tracer (referans) | MISSING | No `raytrace`/`path_trace` symbol in `src/`; no `VK_KHR_ray_tracing` in `src/gfx/vulkan/context.rs` | Add compute-shader offline reference renderer (primary + N bounces, same `GpuGltfMesh`/terrain inputs) to diff against raster. |
| 27 | Render | Global illumination | MISSING | No DDGI/radiance-cascade/SSGI code; only sky SH ambient (`src/gfx/vulkan/sky.rs:sky_sh_buffer`, `shaders/sky/sky_sh.comp`) | Sky SH is IBL, not bounce GI. Start with DDGI probes or screen-space GI pass in `graph.rs` after GTAO. |
| 28 | Render | Sanal geometri | MISSING | No meshlet/cluster code; only discrete LOD: `src/gfx/vulkan/gltf_mesh.rs` (LOD0/1/impostor) and `src/gfx/vulkan/foliage.rs` 11 archetypes + `cmd_draw_indexed_indirect_count` | Add meshlet build in `gltf_loader.rs`, cluster culling compute pass; reuse indirect-count path from foliage. |
| 29 | Fizik | Çarpışma ve rigid body | PARTIAL | `src/scene/collision.rs:BoxCollider`/`resolve_character_motion` (OBB vs capsule-free player), `src/scene/world.rs:1383` gravity+ground+buoyancy for `BodyType::Dynamic` | No rigid-body solver: dynamic bodies don't collide with boxes/each other, no angular motion/friction; `physics.rs` is SWE water, not a physics engine. Adopt Rapier/Jolt or extend box contacts. |
| 30 | Fizik | Karakter kontrolcüsü | DONE | `src/scene/collision.rs:resolve_character_motion` (substep, step-up `STEP_HEIGHT_M`, push-out, no-tunnel landing), `src/app/input.rs:321` play-mode drive + terrain `sample_height_m` ground | Sphere colliders excluded by design; box-only, no slope-limit slide (terrain slope walks freely). Add slope test + capsule if needed. |
| 31 | Fizik | Raycast ve trigger | PARTIAL | `src/scene/world.rs:raycast_point_light` (sphere ray vs point lights, `INTERACT_RANGE_M`); `src/scene/asset.rs:Collider3DData.is_trigger` | Triggers are parsed and only skipped by `collect_box_colliders` — no overlap detection/events; no general mesh/OBB raycast; no layer-mask system. |
| 32 | Fizik | Stres test sahneleri | MISSING | `src/scene/presets.rs:Preset` has only water_lab/sea_5x5/cloth_lab/waterfall_lab/fog_lab/empty_scene | Add 100/1000/5000-box stress presets + a `--bench` frame-time report (graph timings already collectable). |
| 33 | Oyun | Input | PARTIAL | `src/app/input.rs:InputState`, `KeyAction` enum; play-mode W/A/S/D/jump/crouch/sprint hardcoded in `on_key`/`update` | No action map or rebinding data; no gamepad. Introduce `ActionId` table (RON) + device bindings, keep `KeyAction` for editor hotkeys. |
| 34 | Oyun | Script | PARTIAL | `src/scene/camera_script.rs:CameraScript`/`ScriptCommandBuffer` (Rust enum scripts, `LogEvent`, `SetCameraTransform`) | No embedded language (no mlua/rhai in `Cargo.toml`); scripts are compile-time Rust enums, editor can't author them. Add Luau/rhai hook to the existing command buffer. |
| 35 | Oyun | Event / sinyal | DONE | `src/scene/runtime.rs:EventQueue`, `RuntimeConnection`, `dispatch_slot`; test `runtime.rs:1728 button_pressed_event_opens_connected_door` | Signals are string-typed; typed event IDs would be nicer. |
| 36 | Oyun | Ses | MISSING | No audio crate (`Cargo.toml`: ash/bytemuck/egui/glam/gltf/gpu-allocator/image/ron/serde/winit) and no `audio`/`sound` module | Add `kira` or `rodio` with a 3D emitter component; wire to `SceneEvent` signals. |
| 37 | Oyun | Animasyon | MISSING | No `anim`/`skeleton`/`skinning`/`joint` symbols; `src/gfx/gltf_loader.rs` loads static meshes only | Skeletal animation missing entirely. Start with glTF node-animation playback on `gltf_mesh.rs`, then a blend/state machine. |
| 38 | Oyun | Oyun içi UI | PARTIAL | `src/gfx/vulkan/hud.rs:HudSystem` (5x7 bitmap font, labels, crosshair, menu panel/items), `src/app/window_app.rs:1187` builds HUD menu | No node-based UI: no anchors/layout, no scene-graph UI nodes, no text input widgets; only fixed HUD/menu. Editor uses egui separately. |
| 39 | Oyun | Parçacık | PARTIAL | `src/scene/buoyancy.rs:SplashParticle`/`MAX_SPLASH_PARTICLES` ring buffer, drawn as instanced spheres in `src/gfx/vulkan/mesh.rs:789` | Water-splash only: no generic emitter component, no GPU particles, not authored in the editor. Generalise the pool into a particle pass in `graph.rs`. |
| 40 | Oyun | Navigasyon / AI | MISSING | No `navmesh`/`pathfind`/`astar`/`recast` symbols anywhere in `src/` | Wrap `recast`/`detour`-rs over `terrain_heights` heightfield; expose NavMesh generation + A* query. |
| 41 | Dünya | Terrain | DONE | `src/gfx/vulkan/terrain.rs:TerrainSystem` (6-ring geometry clipmap, compute heightmap, erosion), `shaders/terrain/*`, `src/scene/terrain.rs:TerrainConfig` | Layered material painting is procedural (triplanar), not a splatmap authoring UI. |
| 42 | Dünya | Scatter / prosedürel | DONE | `src/gfx/vulkan/foliage.rs:FoliageSystem` (`record_scatter`, compute `shaders/foliage/scatter.comp` with slope/altitude/wear rules, indirect count draw) | Rules are shader constants, not a user-authored PCG graph. |
| 43 | Dünya | Streaming | MISSING | `src/scene/terrain.rs:world_coverage_m` fixed by `clipmap_rings`/`ring_grid_size`; assets loaded at startup in `src/gfx/vulkan/gltf_mesh.rs` | No chunked world/asset streaming or residency manager; terrain is one global clipmap. Add tile streaming keyed on camera. |
| 44 | Araçlar | Profiler | PARTIAL | `src/core/profile.rs:scope`/`take_frame`/`format_spans` CPU spans; `src/gfx/vulkan/graph.rs:collect_timings` GPU per-pass timestamps shown in `hud.rs:GpuPassTimings` | In-house text timings only; no Tracy integration, no timeline UI, no flame graph/history. Add `tracing`/Tracy crate and feed existing scopes. |
| 45 | Araçlar | GPU hata ayıklama | DONE | `src/core/config.rs` `enable_validation` (default on in debug, `VERUGENG_VALIDATION`), `src/gfx/vulkan/context.rs` debug messenger + `ValidationCounters`; documented 0 errors / 0 warnings | No `VK_EXT_debug_utils` object names or RenderDoc markers; add debug labels per pass if capture-based debugging is wanted. |
| 46 | Araçlar | Otomatik testler | DONE | 191 `#[test]`s incl. `src/scene/collision.rs`, `sim_ref/*` reference tests (erosion/water/wind), `src/scene/runtime.rs` fixture scenes, `tests/architecture_boundaries.rs` | No golden-image screenshot CI (validation-only smoke runs); no determinism replay test across full frame. |
| 47 | Yayın | Build / export | MISSING | Only `cargo build` + `build.rs` glslc compile; `scripts/` holds just `fetch_materials.py`; no installer/pak/export CLI in `src/main.rs` | Need asset packing + export templates (Linux/Windows) and a `--export` path; currently the binary requires sources/shaders at build time only. |
| 48 | Yayın | Oyun kayıt sistemi | MISSING | Only editor scene save (`src/app/editor/mod.rs:save_active_scene`, `src/scene/asset.rs:SceneAsset.version`); no save-game slot/serialize of `SceneState` | No runtime save/load of gameplay state (door open, dynamic body transforms, camera). Add versioned save struct over `RuntimeScene` + `SceneState` diffs. |

## Summary

- 25 rows audited (rows 24–48): **8 DONE**, **7 PARTIAL**, **10 MISSING**.
- Render: sky/clouds/fog and post-processing (GTAO/TAA/bloom/DOF/AgX) are production-grade; the
  "advanced render" tier (path tracer, GI, virtual geometry) has no code at all.
- Physics: enough for a playable first-person controller (terrain + OBB boxes + step-up), but no
  general rigid-body solver and no trigger/layer system; `src/gfx/vulkan/physics.rs` is the SWE
  water sim, not a physics engine.
- Gameplay: only signals/slots exist; input, scripting and particles are partial; audio,
  animation, and navigation are absent.
- World: terrain + GPU scatter are done; streaming is absent.
- Tools/shipping: validation, profiler hooks, and 191 tests are in place; export/build and game
  saves are not.
