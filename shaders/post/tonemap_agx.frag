#version 460

#include "frame_constants.glsl"
#include "atmosphere_constants.glsl"

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 2) uniform sampler2D u_hdr_color;
layout(set = 0, binding = 3) uniform sampler2D u_bloom;
layout(std430, set = 0, binding = 4) readonly buffer ExposureState {
    float current_exposure;
    float avg_luma;
    float _pad0;
    float _pad1;
} u_exp;
layout(set = 0, binding = 5) uniform sampler2D u_depth;
layout(set = 0, binding = 6) uniform sampler2D u_dof_bokeh;
layout(std430, set = 0, binding = 7) readonly buffer DofFocusState {
    float focus_dist;
    float coc_scale;
    float _pad0;
    float _pad1;
} u_dof;

layout(push_constant) uniform TonemapPush {
    uint encode_srgb;
    float exposure_override;
    float inspect_dof_strength; // 0.0 in free-flight, ~0.45 in tree_lab_mode
    float _pad;
} u_push;

// Blender 4.0 / Troy Sobotka AgX approximation with Punchy look.
vec3 agx_default_contrast_approx(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return + 15.5 * x4 * x2
           - 40.14 * x4 * x
           + 31.96 * x4
           - 6.868 * x2 * x
           + 0.4298 * x2
           + 0.1191 * x
           - 0.00232;
}

vec3 agx_inset(vec3 color) {
    const mat3 m = mat3(
        0.842479062253094,  0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772,  0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    return m * color;
}

vec3 agx_outset(vec3 color) {
    const mat3 m = mat3(
         1.19687900512017,   -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368,  1.15190312990417,   -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433,  1.15107367264116
    );
    return m * color;
}

vec3 agx_tonemap(vec3 hdr) {
    const float MIN_EV = -12.47393;
    const float MAX_EV = 4.026069;

    vec3 color = max(agx_inset(hdr), vec3(1e-6));
    color = clamp(log2(color), MIN_EV, MAX_EV);
    color = (color - MIN_EV) / (MAX_EV - MIN_EV);
    color = agx_default_contrast_approx(color);

    // Subtle punchy look (slope/power/saturation).
    color = pow(max(color, vec3(0.0)), vec3(1.32));
    float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
    color = max(mix(vec3(luma), color, 1.28), vec3(0.0));

    color = agx_outset(color);
    return clamp(color, 0.0, 1.0);
}

vec3 linear_to_srgb(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float linear_depth_dof(float d) {
    if (d <= 1e-5) {
        return 800.0;
    }
    float near_m = max(u_frame.camera_pos_and_near.w, 0.05);
    return clamp(near_m / d, 0.5, 800.0);
}

vec3 sample_inspect_dof(vec2 uv, float strength) {
    vec3 sharp_hdr = texture(u_hdr_color, uv).rgb;
    if (strength <= 0.001) {
        return sharp_hdr;
    }

    float focus_dist = max(u_dof.focus_dist, 1.2);
    float coc_scale = max(u_dof.coc_scale, 0.001);
    ivec2 depth_size = textureSize(u_depth, 0);
    ivec2 px = clamp(ivec2(gl_FragCoord.xy), ivec2(0), depth_size - 1);
    float center_dist = linear_depth_dof(texelFetch(u_depth, px, 0).r);
    float raw_coc = clamp(((center_dist - focus_dist) / max(center_dist, 0.5)) * coc_scale, -1.0, 1.0);
    float abs_coc = pow(abs(raw_coc), 1.25);

    vec4 dof = texture(u_dof_bokeh, uv);
    float bg_blend = smoothstep(0.10, 0.58, abs_coc);
    float fg_blend = smoothstep(0.14, 0.68, dof.a);
    float blend = min(max(bg_blend, fg_blend), 0.85);
    return mix(sharp_hdr, dof.rgb, clamp(blend * strength, 0.0, 1.0));
}

void main() {
    vec3 hdr = sample_inspect_dof(v_uv, u_push.inspect_dof_strength);
    vec3 bloom = texture(u_bloom, v_uv).rgb;
    vec3 combined = hdr + bloom * vec3(1.06, 0.98, 0.92) * 0.026;
    float ev = u_atmo.ground_albedo_and_exposure.w + u_push.exposure_override;
    float auto_exp = clamp(u_exp.current_exposure, 0.25, 4.0);
    vec3 exposed = combined * auto_exp * exp2(ev);

    // Smooth luminance-preserving highlight roll-off before AgX inset.
    float lum = dot(exposed, vec3(0.2126, 0.7152, 0.0722));
    const float knee = 1.5;
    if (lum > knee) {
        float new_lum = knee + (lum - knee) / (1.0 + (lum - knee) / 10.5);
        exposed *= new_lum / max(lum, 1e-4);
    }

    // AgX output is encoded in display gamma ~2.2 space.
    vec3 display_rgb = agx_tonemap(exposed);

    // Soft optical vignette (< 8% corner darkening).
    vec2 p = v_uv * 2.0 - 1.0;
    p.x *= u_frame.resolution_and_time.x / max(u_frame.resolution_and_time.y, 1.0) * 0.5625;
    float vig = 1.0 - 0.075 * smoothstep(0.35, 1.35, dot(p, p));
    display_rgb *= vig;

    // Luminance-masked fine animated film grain (breaks sky/water banding).
    float display_luma = dot(display_rgb, vec3(0.2126, 0.7152, 0.0722));
    float frame_seed = fract(u_frame.jitter_and_dt.w * 0.61803399);
    float grain_n = hash12(gl_FragCoord.xy + frame_seed * 173.0)
                  + hash12(gl_FragCoord.xy - frame_seed * 97.0)
                  - 1.0;
    float grain_mask = smoothstep(0.02, 0.14, display_luma)
                     * (1.0 - smoothstep(0.55, 0.92, display_luma));
    float grain = grain_n * grain_mask * 0.0055;

    // Subtle dithering prevents visible 8-bit banding across sky gradients.
    float dither = (hash12(gl_FragCoord.xy) - 0.5) / 255.0;
    display_rgb = clamp(display_rgb + vec3(grain + dither), 0.0, 1.0);

    vec3 out_rgb = (u_push.encode_srgb == 1u)
        ? linear_to_srgb(pow(display_rgb, vec3(2.2)))
        : pow(display_rgb, vec3(2.2));

    o_color = vec4(out_rgb, 1.0);
}
