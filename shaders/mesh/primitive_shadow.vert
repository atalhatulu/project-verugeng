#version 460

#include "shadow_constants.glsl"

layout(location = 0) in vec3 i_pos;
layout(location = 1) in vec3 i_normal;

layout(push_constant) uniform ShadowMeshPush {
    mat4 model;
    uint cascade_index;
    uint _p0;
    uint _p1;
    uint _p2;
} pc;

void main() {
    gl_Position = u_shadow.cascade_view_proj[pc.cascade_index] * pc.model * vec4(i_pos, 1.0);
}
