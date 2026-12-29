#version 460

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_hdr_color;

layout(set = 0, binding = 0) uniform sampler2D u_clouds;

void main() {
    gl_FragDepth = 0.0;
    // Premultiplied output blended with (src=ONE, dst=SRC_ALPHA):
    // final_hdr = cloud.rgb + scene_hdr * cloud.a
    o_hdr_color = texture(u_clouds, v_uv);
}
