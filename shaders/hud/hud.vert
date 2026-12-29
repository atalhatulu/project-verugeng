#version 460

layout(location = 0) in vec2 i_pos_px;
layout(location = 1) in vec2 i_uv;
layout(location = 2) in vec4 i_color;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color;

layout(push_constant) uniform HudPush {
    vec2 viewport_size;
} pc;

void main() {
    vec2 ndc = (i_pos_px / max(pc.viewport_size, vec2(1.0))) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_uv = i_uv;
    v_color = i_color;
}
