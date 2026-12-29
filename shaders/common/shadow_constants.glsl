// Project Verugeng — Shared cascaded shadow map & point light uniform layout (std140)
// Must match `crate::gfx::gpu_types::ShadowUniforms` byte-for-byte (464 bytes).

#ifndef VERUGENG_SHADOW_CONSTANTS_GLSL
#define VERUGENG_SHADOW_CONSTANTS_GLSL

#define CSM_CASCADE_COUNT 3
#define MAX_POINT_LIGHTS 8

layout(std140, set = 0, binding = 7) uniform ShadowUniforms {
    mat4 cascade_view_proj[CSM_CASCADE_COUNT];
    vec4 cascade_splits_m; // xyz: split far distances (m), w: shadow map size (px)
    vec4 point_lights_pos_rad[MAX_POINT_LIGHTS]; // xyz: world pos (m), w: radius (m)
    vec4 point_lights_col_int[MAX_POINT_LIGHTS]; // rgb: linear color, w: intensity
} u_shadow;

#endif
