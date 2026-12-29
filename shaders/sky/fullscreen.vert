#version 460

layout(location = 0) out vec2 v_uv;

void main() {
    vec2 positions[3] = vec2[](
        vec2(-1.0, -1.0),
        vec2(3.0, -1.0),
        vec2(-1.0, 3.0)
    );
    vec2 pos = positions[gl_VertexIndex];
    gl_Position = vec4(pos, 1.0, 1.0);
    // Vulkan viewport has origin at top-left.
    v_uv = pos * 0.5 + 0.5;
}
