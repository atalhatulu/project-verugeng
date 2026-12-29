// Project Verugeng — Shared frame uniform layout (std140)
// Coordinate convention: right-handed, Y-up, meters, reversed-Z [1.0 near .. 0.0 far].
// Must match `crate::gfx::gpu_types::FrameUniforms` byte-for-byte (304 bytes).

#ifndef VERUGENG_FRAME_CONSTANTS_GLSL
#define VERUGENG_FRAME_CONSTANTS_GLSL

layout(std140, set = 0, binding = 0) uniform FrameUniforms {
    mat4 view;
    mat4 proj;
    mat4 view_proj;
    mat4 inv_view_proj;
    vec4 camera_pos_and_near;     // xyz: world pos (m), w: near plane (m)
    vec4 sun_dir_and_intensity;   // xyz: normalized dir to sun, w: illuminance (lux)
    vec4 resolution_and_time;     // xy: viewport (px), z: elapsed (s), w: unused
} u_frame;

#endif
