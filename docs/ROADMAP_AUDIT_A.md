# Roadmap Audit A — Core, Scene, Editor, Asset, Render (rows 2–24)

Branch: `feat/editor-core`. Verdicts come from reading `src/`, `shaders/`, `build.rs`, and `tests/`, not from the CSV text.
Rows follow the checklist (`/home/teha/Desktop/Oyun motoru yapılacaklar listesi - Liste.csv`) 1-based, header = row 1.
Verdicts: **DONE** = exists and is wired; **PARTIAL** = exists but a named piece is missing; **MISSING** = no code found.

| Row | Kategori | Yapılacak | Verdict | Evidence (file:symbol) | Missing piece / next step |
|---|---|---|---|---|---|
| 2 | Çekirdek | Bellek yönetimi (frame arena) | MISSING | `src/core/mod.rs` (6 modules, no allocator); grep `arena`/`bump` finds only shader text | Add a frame-scoped bump/arena allocator (reset per frame, reused across frames); route per-frame temp data through it |
| 3 | Çekirdek | ECS / veri modeli | PARTIAL | `src/scene/runtime.rs:RuntimeScene`, `EntityHandle` (generational), `src/scene/world.rs:SceneState::step_fixed` | Fixed `Vec` columns per component type, no sparse-set storage or generic query; add component stores + queries, keep node view on top |
| 4 | Çekirdek | Job system | MISSING | No worker pool; only ad-hoc `std::thread::spawn` in `src/gfx/png_writer.rs:59` | Add a minimal work-stealing pool (e.g. crossbeam-deque) with a parallel-for API; start with terrain/scatter or asset decode |
| 5 | Çekirdek | Reflection | MISSING | No proc-macro crate; only hand-written `src/scene/asset.rs:ExposedField` used for prefab overrides (`RuntimeScene::exposed_fields_for`) | Add a derive macro (e.g. `#[derive(Reflect)]`) emitting field name/type/value accessors; source for Inspector and serialization |
| 6 | Çekirdek | Sabit timestep | DONE | `src/core/clock.rs:FixedStepClock::advance` (clamped, spiral guard); `src/app/window_app.rs:1084`; `src/scene/world.rs:SceneState::step_fixed` | — (render stays free-running; interpolation alpha exposed via `StepResult`) |
| 7 | Sahne | Node ağacı | DONE | `src/scene/runtime.rs:RuntimeScene.parents`, `children_of`, `compute_world_transforms`; `src/app/editor/left_panel.rs:draw_runtime_node_tree` | — (editor tree is a view over flat runtime tables) |
| 8 | Sahne | Sahne kaydet / yükle | DONE | `src/scene/asset.rs:SceneAsset::from_ron_str`/`to_ron_string`; `src/app/editor/mod.rs:save_active_scene`, `load_scene_from_path`; `tests/fixtures/*.scene.ron` | — (RON with `version` field) |
| 9 | Sahne | Prefab / iç içe sahne | DONE | `src/scene/asset.rs:SubSceneInstance`, `FieldOverride`; `src/scene/runtime.rs:load_root`/`load_recursive`, `SceneError::SceneCycle`; `tests/fixtures/room.scene.ron` (nested + overrides) | — (overrides validated against `exposed`; editor `instantiate_prefab`/`duplicate_prefab_instance`) |
| 10 | Sahne | Kalıcı ID | PARTIAL | `src/scene/runtime.rs:PersistentId` (instance chain + local id), `src/scene/asset.rs:EntityDef.id` | IDs are scene-local strings, not UUIDs, and assets have no ID/`.meta`; add generated UUIDs + sidecar metadata for asset references |
| 11 | Editör | Viewport ve kamera | DONE | `src/app/input.rs:apply_to_scene` (RMB + WASD/QE + wheel, fly/walk); `src/scene/camera.rs:FreeCamera::step_movement_with_water`; `src/app/editor/viewport.rs:draw_runtime_viewport_overlay` | — |
| 12 | Editör | Sahne ağacı ve Inspector | DONE | `src/app/editor/left_panel.rs:draw_left_panel` (filtered tree); `src/app/editor/inspector.rs:draw_entity_inspector` (+ Add Component menu) | Panels are hand-written per component; auto-generation waits on reflection (row 5) |
| 13 | Editör | Seçme ve gizmo | DONE | `src/app/editor/viewport.rs:draw_translation_gizmo` (translate/rotate/scale, axis pick); `src/app/editor/mod.rs:GizmoMode`, `handle_shortcuts` (W/E/R, snap) | — |
| 14 | Editör | Undo / redo | PARTIAL | `src/app/editor/mod.rs:SceneTab.undo_stack`/`redo_stack`, `sync_document` (coalesced), `step_history`, `MAX_UNDO_STEPS = 64` | History stores whole-`SceneAsset` snapshots, not per-change commands; no selection/replay granularity. Move to a command/transaction stack for partial, memory-light undo |
| 15 | Editör | Play / Stop | DONE | `src/scene/world.rs:SceneState::enter_play_mode` (clones snapshot) / `exit_play_mode` (`*self = snapshot`); `src/app/window_app.rs:742` | — (F5 toggles; paused state kept separately) |
| 16 | Editör | Konsol ve loglar | PARTIAL | `src/app/editor/bottom_panel.rs:draw_bottom_drawer` (text filter, level/category); `src/app/editor/mod.rs:LogEntry` | `LogEntry` has no source file/line and rows are not clickable to jump to source; capture caller location (e.g. `file!`/`line!` at log sites) |
| 17 | Asset | Asset tarayıcı | PARTIAL | `src/app/editor/left_panel.rs:scan_dir`, `draw_left_panel` (`fs_filter`, `asset_hint` size/type) | Folder tree + filter only: no preview/thumbnail pane, no tags/metadata, no drag-into-scene; add preview + asset metadata index |
| 18 | Asset | glTF import | PARTIAL | `src/gfx/gltf_loader.rs:load_gltf_node`; `src/gfx/vulkan/gltf_mesh.rs:GltfMeshSystem`; CLI gate `src/app/window_app.rs:114` (`--gltf-test`) | Not wired to the editor: no import action creating a scene entity, and material read is base-color + alpha only; add editor import → `EntityDef`/Mesh3D and full metallic-roughness/normal maps |
| 19 | Asset | Texture ve sıkıştırma | PARTIAL | `src/gfx/vulkan/materials.rs:MaterialLibrary`, `generate_array_mipmaps` (RGBA8 baked PBR arrays, mips + anisotropy) | No BC7/BC5 (or any block compression) and no general image-asset → GPU texture path; mip generation exists only for baked material arrays. Add BC7/BC5 encode + texture import |
| 20 | Asset | Hot reload | PARTIAL | `src/gfx/vulkan/hot_reload.rs:compile_glsl_to_spv`; `src/gfx/vulkan/mod.rs:reload_shaders` (F6 / menu) | Manual shader recompile only: no filesystem watcher (`notify`) and no asset/scene hot reload; add watch → debounce → reload |
| 21 | Render | Render graph | DONE | `src/gfx/vulkan/graph.rs:plan`/`plan_into`, `FrameGraph`, `PassId`, `GraphRegistry`; test `tests/architecture_boundaries.rs:render_graph_escape_hatch_is_gone` | — (passes remain opaque recorders with internal barriers, by design) |
| 22 | Render | PBR materyal | DONE | `src/gfx/vulkan/materials.rs:MaterialLibrary` (albedo+height / normal+ORM, 8 layers); `shaders/mesh/primitive.frag` (metallic/roughness BRDF); `src/app/editor/inspector.rs` edits `MaterialData` | glTF materials still load base color only (see row 18); add metallic/roughness/normal textures there |
| 23 | Render | Gölgeler | DONE | `src/gfx/vulkan/shadows.rs:ShadowSystem::record_csm` (3 cascades, texel-snapped); `shaders/common/shadow_constants.glsl`; `record_shadows` in mesh/foliage/gltf | — (CSM, not VSM; per-cascade update is all-or-nothing) |
| 24 | Render | Gökyüzü ve sis | DONE | `src/gfx/vulkan/sky.rs:SkySystem` (Hillaire 3-LUT + AgX); `shaders/post/froxel_*.comp`; `src/scene/fog.rs:FogSim` | — (sky LUT + froxel fog; height bias via `shaders/common/atmosphere_constants.glsl`) |

## Summary

- 23 rows audited (CSV rows 2–24).
- DONE 12, PARTIAL 8, MISSING 3.
- Core gaps (rows 2, 4, 5) are architectural and block the "auto-generated" goals of rows 12–14: no frame arena, no job pool, no reflection derive.
- Every PARTIAL has an exact missing piece in the table above; no source files were modified.
