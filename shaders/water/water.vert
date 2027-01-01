#version 460

#include "frame_constants.glsl"
#include "atmosphere_constants.glsl"
#include "terrain_constants.glsl"

layout(location = 0) in vec2 i_grid_pos;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out float v_wave_crest;

layout(set = 0, binding = 11) uniform sampler2D u_heightmap;
layout(set = 0, binding = 12) uniform sampler2DArray u_fft_disp;
layout(set = 0, binding = 14) uniform sampler2D u_swe_state;

layout(push_constant) uniform WaterPush {
    vec2 water_origin_xz;
    float cell_size;
    float water_level_m;
    vec2 swe_origin_xz;
    float swe_world_size_m;
    float swe_strength;
    uint debug_mode;
    float wave_amplitude;
    float clarity;
    float foam_intensity;
    vec4 deep_color_refl;
    vec4 shallow_color_ext;
} pc;

const float L_CASCADE[3] = float[3](240.0, 64.0, 12.0);

void main() {
    // Camera-centered snapped radial warping for infinite ocean, or uniform grid for bounded area.
    vec2 g_norm = i_grid_pos / 128.0; // [-1, +1] for 256x256 grid
    vec2 world_xz;
    if (pc.shallow_color_ext.w > 0.5) {
        world_xz = pc.water_origin_xz + g_norm * (pc.shallow_color_ext.w * 0.5);
    } else {
        vec2 cam_snap = floor(u_frame.camera_pos_and_near.xz / 4.0) * 4.0;
        float r = length(g_norm);
        vec2 dir = (r > 1e-5) ? (g_norm / r) : vec2(0.0);
        float dist_m = mix(r * 180.0, r * r * r * 6800.0, smoothstep(0.0, 1.0, r));
        world_xz = cam_snap + dir * dist_m;
    }

    float world_size = u_terrain.world_size_and_elevation.x;
    vec2 raw_uv = world_xz / world_size + 0.5;
    vec2 uv = clamp(raw_uv, 0.0, 1.0);
    float bed_h = texture(u_heightmap, uv).r;
    bool outside = raw_uv.x < 0.01 || raw_uv.x > 0.99 || raw_uv.y < 0.01 || raw_uv.y > 0.99;
    float depth_hint = outside ? 42.0 : max(pc.water_level_m - bed_h, 0.0);
    float shore_damp = smoothstep(0.0, 5.0, depth_hint);

    float precip = clamp(max(u_atmo.weather_and_season.y, u_atmo.weather_and_season.z), 0.0, 1.0);
    float weather_boost = mix(1.0, 1.45, precip) * clamp(u_atmo.tuning_b.y, 0.2, 2.5);
    float cam_dist = length(world_xz - u_frame.camera_pos_and_near.xz);
    float c2_fade = 1.0 - smoothstep(35.0, 110.0, cam_dist);
    float c1_fade = 1.0 - smoothstep(120.0, 320.0, cam_dist);
    float c0_fade = 1.0 - smoothstep(450.0, 1100.0, cam_dist);

    vec4 d0 = texture(u_fft_disp, vec3(world_xz / L_CASCADE[0], 0.0));
    vec4 d1 = texture(u_fft_disp, vec3(world_xz / L_CASCADE[1], 1.0));
    vec4 d2 = texture(u_fft_disp, vec3(world_xz / L_CASCADE[2], 2.0));

    vec3 disp = (d0.xyz * 1.0 * c0_fade + d1.xyz * 0.85 * c1_fade + d2.xyz * 0.55 * c2_fade) * shore_damp * weather_boost * clamp(pc.wave_amplitude, 0.0, 3.0);
    disp = clamp(disp, vec3(-2.5, -2.5, -2.5), vec3(2.5, 2.5, 2.5));

    if (pc.swe_strength > 0.001) {
        vec2 swe_uv = (world_xz - pc.swe_origin_xz) / max(pc.swe_world_size_m, 1.0) + 0.5;
        if (swe_uv.x > 0.0 && swe_uv.x < 1.0 && swe_uv.y > 0.0 && swe_uv.y < 1.0) {
            float edge = min(min(swe_uv.x, 1.0 - swe_uv.x), min(swe_uv.y, 1.0 - swe_uv.y));
            float sponge = smoothstep(0.0, 0.08, edge);
            float swe_h = clamp(texture(u_swe_state, swe_uv).r, -0.6, 0.6);
            disp.y += swe_h * sponge * pc.swe_strength;
        }
    }

    vec3 world_pos = vec3(world_xz.x, pc.water_level_m, world_xz.y) + disp;
    v_world_pos = world_pos;
    v_normal = vec3(0.0, 1.0, 0.0);

    float j_min = min(d0.w, min(d1.w, mix(1.0, d2.w, c2_fade)));
    float crest = clamp((0.65 - j_min) * 1.6, 0.0, 1.0) + max(disp.y, 0.0) * 0.22;
    v_wave_crest = clamp(crest * shore_damp, 0.0, 1.0);

    gl_Position = u_frame.view_proj * vec4(world_pos, 1.0);
}
