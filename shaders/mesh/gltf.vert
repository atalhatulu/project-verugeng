#version 460

#include "frame_constants.glsl"

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 3) in vec4 in_inst_pos_scale; // xyz: world pos, w: uniform scale
layout(location = 4) in vec4 in_inst_yaw_pad;   // x: yaw rad

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) out vec2 v_uv;

layout(push_constant) uniform GltfPush {
    vec4 base_color_factor;
    float alpha_cutoff;
    uint flags;
    uint _pad0;
    uint _pad1;
} pc;

void main() {
    float yaw = in_inst_yaw_pad.x;
    float c = cos(yaw);
    float s = sin(yaw);
    vec3 lp = in_pos * in_inst_pos_scale.w;
    vec3 wp = vec3(
        lp.x * c - lp.z * s,
        lp.y,
        lp.x * s + lp.z * c
    ) + in_inst_pos_scale.xyz;

    vec3 wn = vec3(
        in_normal.x * c - in_normal.z * s,
        in_normal.y,
        in_normal.x * s + in_normal.z * c
    );

    v_world_pos = wp;
    v_world_normal = normalize(wn);
    v_uv = in_uv;
    gl_Position = u_frame.view_proj * vec4(wp, 1.0);
}
