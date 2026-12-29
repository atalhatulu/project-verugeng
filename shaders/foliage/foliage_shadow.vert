#version 460

#include "frame_constants.glsl"
#include "shadow_constants.glsl"

layout(location = 0) in vec3 i_pos;
layout(location = 1) in vec3 i_normal;
layout(location = 2) in vec4 i_color_sway;
layout(location = 3) in vec2 i_uv;

layout(location = 0) out vec2 v_uv;

struct FoliageInstance {
    vec4 pos_scale;
    vec4 rot_type_seed;
};

layout(std430, set = 0, binding = 5) readonly buffer InstanceBuf {
    FoliageInstance instances[];
} u_instances;

layout(push_constant) uniform FoliageShadowPush {
    uint cascade_index;
} pc;

void main() {
    FoliageInstance inst = u_instances.instances[gl_InstanceIndex];
    vec3 base_pos = inst.pos_scale.xyz;
    float scale = inst.pos_scale.w;
    float yaw = inst.rot_type_seed.x;
    float archetype = inst.rot_type_seed.y;
    float seed = inst.rot_type_seed.z;
    float biome_var = inst.rot_type_seed.w;
    vec3 ground_n = vec3(0.0, 1.0, 0.0);
    if (biome_var >= 2.0) {
        float shifted = biome_var - 2.0;
        uint packed = uint(floor(shifted));
        biome_var = fract(shifted);
        float gnx = (float(packed / 64u) / 63.0 - 0.5) / 0.7;
        float gnz = (float(packed % 64u) / 63.0 - 0.5) / 0.7;
        float gny = sqrt(max(1.0 - gnx * gnx - gnz * gnz, 0.1));
        ground_n = normalize(vec3(gnx, gny, gnz));
    }

    vec4 sc_center = u_shadow.cascade_view_proj[pc.cascade_index] * vec4(base_pos + vec3(0.0, 5.0 * scale, 0.0), 1.0);
    vec2 sc_ndc = sc_center.xy / max(sc_center.w, 1e-5);
    if (abs(sc_ndc.x) > 1.18 || abs(sc_ndc.y) > 1.18) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_uv = vec2(-1.0);
        return;
    }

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
    bool is_shrub = archetype > 6.5;
    float fade_start = is_tree ? 1220.0 : 470.0;
    float fade_end = is_tree ? 1400.0 : 570.0;
    scale *= 1.0 - smoothstep(fade_start, fade_end, dist_cam);

    vec3 local_pos = i_pos * scale;
    if (is_tree) {
        local_pos.xz *= mix(0.84, 1.18, fract(seed * 13.3));
        local_pos.y *= mix(0.88, 1.14, fract(seed * 23.7));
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

        float t = u_frame.resolution_and_time.z;
        float phase = t * 1.9 + base_pos.x * 0.08 + base_pos.z * 0.06 + seed * 6.28;
        float gust = sin(phase) * 0.7 + sin(phase * 2.3 + 1.1) * 0.3;
        float h_norm = clamp(i_pos.y / 10.6, 0.0, 1.0);
        float bend = h_norm * h_norm;
        local_pos.x += gust * 0.28 * bend * scale;
        local_pos.z += cos(phase * 1.3) * 0.18 * bend * scale;
    } else if (is_rock) {
        vec3 p_dir = normalize(i_pos + vec3(1e-4));
        float w1 = sin(p_dir.x * 3.1 + seed * 19.3) * cos(p_dir.z * 2.7 - seed * 11.7) * sin(p_dir.y * 2.9 + seed * 7.1);
        float w2 = cos((p_dir.x - p_dir.z) * 5.2 + seed * 29.1) * sin((p_dir.y + p_dir.x) * 4.7 - seed * 17.3);
        local_pos = (i_pos * (1.0 + w1 * 0.22 + w2 * 0.10)) * scale;
        vec3 aniso = (biome_var < 0.33)
            ? vec3(1.35, 0.58, 1.15)
            : vec3(
                mix(0.95, 1.45, fract(seed * 13.7)),
                mix(0.82, 1.32, fract(seed * 23.1)),
                mix(0.90, 1.30, fract(seed * 37.9))
            );
        local_pos *= aniso;
        float tx = (fract(seed * 19.3) - 0.5) * 0.70;
        float tz = (fract(seed * 31.7) - 0.5) * 0.70;
        float cx = cos(tx); float sx = sin(tx);
        float cz = cos(tz); float sz = sin(tz);
        mat3 tilt = mat3(
            cz, sz, 0.0,
            -sz * cx, cz * cx, sx,
            sz * sx, -cz * sx, cx
        );
        local_pos = tilt * local_pos;
    }

    vec3 world_offset = rot_y * local_pos;
    if (is_rock || is_shrub) {
        vec3 up_a = normalize(mix(vec3(0.0, 1.0, 0.0), ground_n, is_rock ? 0.65 : 0.80));
        vec3 ref_a = (abs(up_a.z) < 0.95) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 right_a = normalize(cross(up_a, ref_a));
        vec3 fwd_a = cross(right_a, up_a);
        mat3 slope_align = mat3(right_a, up_a, fwd_a);
        world_offset = slope_align * world_offset;
    }

    vec3 world_pos = base_pos + world_offset;
    v_uv = i_uv;
    gl_Position = u_shadow.cascade_view_proj[pc.cascade_index] * vec4(world_pos, 1.0);
}
