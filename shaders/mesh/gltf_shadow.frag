#version 460

layout(location = 0) in vec2 v_uv;

layout(set = 1, binding = 0) uniform sampler2D u_base_color;

layout(push_constant) uniform GltfShadowPush {
    float alpha_cutoff;
    uint cascade_index;
    uint _pad0;
    uint _pad1;
} pc;

void main() {
    if (pc.alpha_cutoff > 0.0 && texture(u_base_color, v_uv).a < pc.alpha_cutoff) {
        discard;
    }
}
