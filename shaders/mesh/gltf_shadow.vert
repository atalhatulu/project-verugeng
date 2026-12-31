#version 460

#include "shadow_constants.glsl"

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 3) in vec4 in_inst_pos_scale;
layout(location = 4) in vec4 in_inst_yaw_pad;

layout(location = 0) out vec2 v_uv;

layout(push_constant) uniform GltfShadowPush {
    float alpha_cutoff;
    uint cascade_index;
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

    v_uv = in_uv;
    gl_Position = u_shadow.cascade_view_proj[pc.cascade_index] * vec4(wp, 1.0);
}
