#version 460

#include "frame_constants.glsl"
#include "terrain_constants.glsl"

layout(location = 0) in vec2 i_grid_pos;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out float v_wave_crest;

layout(set = 0, binding = 11) uniform sampler2D u_heightmap;

layout(push_constant) uniform WaterPush {
    vec2 water_origin_xz;
    float cell_size;
    float water_level_m;
} pc;

vec3 gerstner_wave(vec2 dir, float steepness, float wavelength, vec2 p, float t, inout vec3 tangent, inout vec3 binormal) {
    float k = 6.28318530718 / wavelength;
    float c = sqrt(9.8 / k);
    vec2 d = normalize(dir);
    float f = k * (dot(d, p) - c * t);
    float a = steepness / k;

    tangent += vec3(
        -d.x * d.x * (steepness * sin(f)),
        d.x * (steepness * cos(f)),
        -d.x * d.y * (steepness * sin(f))
    );
    binormal += vec3(
        -d.x * d.y * (steepness * sin(f)),
        d.y * (steepness * cos(f)),
        -d.y * d.y * (steepness * sin(f))
    );
    return vec3(d.x * (a * cos(f)), a * sin(f), d.y * (a * cos(f)));
}

void main() {
    vec2 world_xz = pc.water_origin_xz + i_grid_pos * pc.cell_size;
    float world_size = u_terrain.world_size_and_elevation.x;
    vec2 raw_uv = world_xz / world_size + 0.5;
    vec2 uv = clamp(raw_uv, 0.0, 1.0);
    float bed_h = texture(u_heightmap, uv).r;
    bool outside = raw_uv.x < 0.01 || raw_uv.x > 0.99 || raw_uv.y < 0.01 || raw_uv.y > 0.99;
    float depth_hint = outside ? 42.0 : max(pc.water_level_m - bed_h, 0.0);
    float shore_damp = smoothstep(0.0, 5.0, depth_hint);

    float t = u_frame.resolution_and_time.z;
    vec3 tangent = vec3(1.0, 0.0, 0.0);
    vec3 binormal = vec3(0.0, 0.0, 1.0);
    vec3 disp = vec3(0.0);

    disp += gerstner_wave(vec2(1.0, 0.31), 0.010 * shore_damp, 16.0, world_xz, t, tangent, binormal);
    disp += gerstner_wave(vec2(0.41, 0.91), 0.008 * shore_damp, 9.5, world_xz, t, tangent, binormal);
    disp += gerstner_wave(vec2(-0.78, 0.62), 0.006 * shore_damp, 5.2, world_xz, t, tangent, binormal);
    disp += gerstner_wave(vec2(-0.22, -0.97), 0.004 * shore_damp, 2.9, world_xz, t, tangent, binormal);

    vec3 world_pos = vec3(world_xz.x, pc.water_level_m, world_xz.y) + disp;
    v_world_pos = world_pos;
    v_normal = normalize(cross(binormal, tangent));
    float crest = max(disp.y, 0.0) / 0.85;
    v_wave_crest = smoothstep(0.65, 1.0, crest) * shore_damp;

    gl_Position = u_frame.view_proj * vec4(world_pos, 1.0);
}
