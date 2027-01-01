#version 460

#include "frame_constants.glsl"

layout(location = 0) in vec3 i_pos;
layout(location = 1) in vec3 i_normal;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_normal;

layout(push_constant) uniform MeshPush {
    mat4 model;
    vec4 normal_col0;      // xyz: col0 of inverse(transpose(mat3(model))), w: flags
    vec4 normal_col1;      // xyz: col1, w: metallic
    vec4 normal_col2;      // xyz: col2, w: reserved
    vec4 albedo_roughness; // xyz: albedo RGB, w: roughness
} pc;

void main() {
    vec4 world = pc.model * vec4(i_pos, 1.0);
    mat3 normal_mat = mat3(pc.normal_col0.xyz, pc.normal_col1.xyz, pc.normal_col2.xyz);
    v_world_pos = world.xyz;
    v_world_normal = normalize(normal_mat * i_normal);
    gl_Position = u_frame.view_proj * world;
}
