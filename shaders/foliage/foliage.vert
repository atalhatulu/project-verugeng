#version 460

#include "frame_constants.glsl"

layout(location = 0) in vec3 i_pos;
layout(location = 1) in vec3 i_normal;
layout(location = 2) in vec4 i_color_sway; // rgb: albedo tint, a: wind sway weight
layout(location = 3) in vec2 i_uv;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec3 v_color;
layout(location = 3) out float v_archetype;
layout(location = 4) out float v_crown_ao;
layout(location = 5) out vec3 v_local_pos;
layout(location = 6) out float v_tip_weight;
layout(location = 7) out vec2 v_uv;

struct FoliageInstance {
    vec4 pos_scale;
    vec4 rot_type_seed;
};

layout(std430, set = 0, binding = 5) readonly buffer InstanceBuf {
    FoliageInstance instances[];
} u_instances;

void main() {
    FoliageInstance inst = u_instances.instances[gl_InstanceIndex];
    vec3 base_pos = inst.pos_scale.xyz;
    float scale = inst.pos_scale.w;
    float yaw = inst.rot_type_seed.x;
    float archetype = inst.rot_type_seed.y;
    float seed = inst.rot_type_seed.z;

    float c = cos(yaw);
    float s = sin(yaw);
    mat3 rot_y = mat3(
        c, 0.0, -s,
        0.0, 1.0, 0.0,
        s, 0.0, c
    );

    float dist_cam = length(base_pos.xz - u_frame.camera_pos_and_near.xz);
    bool is_tree = archetype < 5.5;
    bool is_rock = archetype > 5.5 && archetype < 6.5;
    float fade_start = is_tree ? 1220.0 : (is_rock ? 760.0 : 210.0);
    float fade_end = is_tree ? 1400.0 : (is_rock ? 900.0 : 280.0);
    scale *= 1.0 - smoothstep(fade_start, fade_end, dist_cam);

    vec3 local_pos = i_pos * scale;
    vec3 world_normal = normalize(rot_y * i_normal);

    if (is_tree) {
        float tx = (fract(seed * 17.3) - 0.5) * 0.157;
        float tz = (fract(seed * 29.7) - 0.5) * 0.157;
        float cx = cos(tx); float sx = sin(tx);
        float cz = cos(tz); float sz = sin(tz);
        mat3 tilt = mat3(
            cz, sz, 0.0,
            -sz * cx, cz * cx, sx,
            sz * sx, -cz * sx, cx
        );
        local_pos = tilt * local_pos;
        world_normal = normalize(rot_y * (tilt * i_normal));
    }

    // Multi-frequency wind sway weighted by vertex height/flexibility.
    float t = u_frame.resolution_and_time.z;
    float sway = i_color_sway.a;
    if (sway > 0.001) {
        float phase = t * 1.9 + base_pos.x * 0.08 + base_pos.z * 0.06 + seed * 6.28;
        float gust = sin(phase) * 0.7 + sin(phase * 2.3 + 1.1) * 0.3;
        float flutter = sin(phase * 3.6 + seed * 11.0) * 0.08 * sway * sway * scale;
        local_pos.x += (gust * 0.32 * sway * scale) + flutter;
        local_pos.z += cos(phase * 1.3) * 0.20 * sway * scale;
    }

    vec3 world_pos = base_pos + rot_y * local_pos;
    v_world_pos = world_pos;
    v_normal = world_normal;
    vec3 tint_var = is_tree
        ? mix(vec3(0.86, 0.94, 0.88), vec3(1.10, 1.04, 0.90), seed)
        : vec3(mix(0.84, 1.14, seed));
    v_color = i_color_sway.rgb * tint_var;
    v_archetype = archetype;
    v_crown_ao = is_tree
        ? clamp(0.42 + length(i_pos.xz) * 0.22 + i_pos.y * 0.055, 0.38, 1.0)
        : clamp(0.65 + i_pos.y * 0.35, 0.55, 1.0);
    v_local_pos = i_pos;
    v_tip_weight = is_tree
        ? smoothstep(0.45, 2.4, length(i_pos.xz))
        : (is_rock ? 0.0 : smoothstep(0.2, 0.9, i_pos.y));
    v_uv = i_uv;

    gl_Position = u_frame.view_proj * vec4(world_pos, 1.0);
}
