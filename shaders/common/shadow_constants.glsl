// Project Verugeng — Shared cascaded shadow map uniform layout (std140)
// Must match `crate::gfx::gpu_types::ShadowUniforms` byte-for-byte (208 bytes).

#ifndef VERUGENG_SHADOW_CONSTANTS_GLSL
#define VERUGENG_SHADOW_CONSTANTS_GLSL

#define CSM_CASCADE_COUNT 3

layout(std140, set = 0, binding = 7) uniform ShadowUniforms {
    mat4 cascade_view_proj[CSM_CASCADE_COUNT];
    vec4 cascade_splits_m; // xyz: split far distances (m), w: shadow map size (px)
} u_shadow;

#endif
