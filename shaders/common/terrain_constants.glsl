// Project Verugeng — Shared terrain uniform layout (std140)
// Must match `crate::gfx::gpu_types::TerrainUniforms` byte-for-byte (48 bytes).

#ifndef VERUGENG_TERRAIN_CONSTANTS_GLSL
#define VERUGENG_TERRAIN_CONSTANTS_GLSL

layout(std140, set = 0, binding = 2) uniform TerrainUniforms {
    vec4 world_size_and_elevation; // x: world_size (m), y: max_elev (m), z: res (px), w: seed
    vec4 clipmap_params;           // x: base_cell (m), y: ring_grid, z: rings, w: enabled
    vec4 detail_params;            // x: snow_line (m), y: grass_line (m), z: rock_slope, w: water_level (m)
} u_terrain;

#endif
