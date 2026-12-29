#version 460

#include "frame_constants.glsl"
#include "terrain_constants.glsl"

layout(location = 0) in vec2 i_grid_pos;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec2 v_uv;

layout(set = 0, binding = 3) uniform sampler2D u_heightmap;

layout(push_constant) uniform TerrainPush {
    vec2 ring_origin_xz;
    float cell_size;
    uint ring_index;
    float ring_half_extent;
    float morph_start;
    vec2 _pad;
} pc;

// 9-tap tent pre-filter scaled to effective post-morph cell size to eliminate ridge aliasing.
float sample_filtered_height(vec2 uv, float eff_cell, float world_size) {
    if (eff_cell <= 2.0) {
        return texture(u_heightmap, uv).r;
    }
    float d = (eff_cell * 0.95) / world_size;
    float h = texture(u_heightmap, uv).r * 0.25;
    h += texture(u_heightmap, clamp(uv + vec2(d, 0.0), 0.0, 1.0)).r * 0.125;
    h += texture(u_heightmap, clamp(uv + vec2(-d, 0.0), 0.0, 1.0)).r * 0.125;
    h += texture(u_heightmap, clamp(uv + vec2(0.0, d), 0.0, 1.0)).r * 0.125;
    h += texture(u_heightmap, clamp(uv + vec2(0.0, -d), 0.0, 1.0)).r * 0.125;
    h += texture(u_heightmap, clamp(uv + vec2(d, d), 0.0, 1.0)).r * 0.0625;
    h += texture(u_heightmap, clamp(uv + vec2(-d, d), 0.0, 1.0)).r * 0.0625;
    h += texture(u_heightmap, clamp(uv + vec2(d, -d), 0.0, 1.0)).r * 0.0625;
    h += texture(u_heightmap, clamp(uv + vec2(-d, -d), 0.0, 1.0)).r * 0.0625;
    return h;
}

void main() {
    vec2 local_xz = i_grid_pos * pc.cell_size;
    vec2 world_xz = pc.ring_origin_xz + local_xz;

    // CDLOD edge morph to eliminate T-junction cracks between adjacent clipmap rings.
    float dist_cheb = max(abs(local_xz.x), abs(local_xz.y));
    float morph_range = max(pc.ring_half_extent - pc.morph_start, 1e-4);
    float morph = clamp((dist_cheb - pc.morph_start) / morph_range, 0.0, 1.0);

    float coarse_step = pc.cell_size * 2.0;
    vec2 snapped_xz = floor(world_xz / coarse_step + 0.5) * coarse_step;
    world_xz = mix(world_xz, snapped_xz, morph);

    float eff_cell = mix(pc.cell_size, pc.cell_size * 2.0, morph);
    float world_size = u_terrain.world_size_and_elevation.x;
    vec2 raw_uv = world_xz / world_size + 0.5;
    vec2 uv = clamp(raw_uv, 0.0, 1.0);
    float outside = max(max(-raw_uv.x, raw_uv.x - 1.0), max(-raw_uv.y, raw_uv.y - 1.0));
    float height_m = sample_filtered_height(uv, eff_cell, world_size);
    float ocean_floor = max(u_terrain.detail_params.w - 42.0, 5.0);
    height_m = mix(height_m, ocean_floor, smoothstep(0.0, 0.02, outside));

    vec3 world_pos = vec3(world_xz.x, height_m, world_xz.y);
    v_world_pos = world_pos;
    v_uv = uv;

    gl_Position = u_frame.view_proj * vec4(world_pos, 1.0);
}
