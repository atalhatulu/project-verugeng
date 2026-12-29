#version 460

layout(location = 0) in vec2 v_uv;

layout(set = 0, binding = 13) uniform sampler2D u_branch_tex;
layout(set = 0, binding = 15) uniform sampler2D u_impostor_tex;

void main() {
    if (v_uv.x >= 3.5) {
        float a = texture(u_impostor_tex, vec2(v_uv.x - 4.0, v_uv.y)).a;
        if (a < 0.42) {
            discard;
        }
    } else if (v_uv.x >= 0.0 && v_uv.x < 1.5) {
        float a = texture(u_branch_tex, v_uv).a;
        if (a < 0.42) {
            discard;
        }
    }
}
