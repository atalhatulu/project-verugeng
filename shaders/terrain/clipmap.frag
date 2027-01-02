#version 460

// Terrain variant defines (docs/TERRAIN_VARIANTS_PLAN.md §2). Each is passed by build.rs
// from shaders/terrain/clipmap.variants; the #ifndef defaults let a bare `glslc` compile
// the compat path (runtime flags) and keep every key defined for the compiler.
#ifndef TERRAIN_USE_RUNTIME_FLAGS
#define TERRAIN_USE_RUNTIME_FLAGS 1
#endif
#ifndef TERRAIN_FIX_TRIPLANAR
#define TERRAIN_FIX_TRIPLANAR 0
#endif
#ifndef TERRAIN_RAW_MAT
#define TERRAIN_RAW_MAT 0
#endif
#ifndef TERRAIN_FIX_SKY_SH
#define TERRAIN_FIX_SKY_SH 1
#endif
#ifndef TERRAIN_HEX_MODE
#define TERRAIN_HEX_MODE 2
#endif
#ifndef TERRAIN_MACRO_AXES
#define TERRAIN_MACRO_AXES 3
#endif
#ifndef TERRAIN_LOW_ANISO
#define TERRAIN_LOW_ANISO 0
#endif
#ifndef TERRAIN_POM
#define TERRAIN_POM 1
#endif
#ifndef TERRAIN_MACRO_ROCK
#define TERRAIN_MACRO_ROCK 1
#endif
#ifndef TERRAIN_PCSS
#define TERRAIN_PCSS 1
#endif
#ifndef TERRAIN_HORIZON_TAPS
#define TERRAIN_HORIZON_TAPS 12
#endif
#ifndef TERRAIN_SEASONS
#define TERRAIN_SEASONS 1
#endif
#ifndef TERRAIN_UNDERWATER
#define TERRAIN_UNDERWATER 1
#endif
#ifndef TERRAIN_POINT_LIGHTS
#define TERRAIN_POINT_LIGHTS 1
#endif

#include "frame_constants.glsl"
#include "atmosphere_constants.glsl"
#include "terrain_constants.glsl"
#include "shadow_constants.glsl"

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec2 v_uv;

layout(location = 0) out vec4 o_hdr_color;

layout(set = 0, binding = 3) uniform sampler2D u_heightmap;
layout(set = 0, binding = 4) uniform sampler2D u_normal_wear;
layout(set = 0, binding = 5) uniform sampler2D u_transmittance;
layout(set = 0, binding = 6) uniform sampler2D u_sky_view;
layout(set = 0, binding = 8) uniform sampler2DArray u_csm_array;
layout(set = 0, binding = 9) uniform sampler2D u_ao;
layout(set = 0, binding = 10) uniform sampler3D u_froxel_fog;
layout(set = 0, binding = 11) uniform sampler2D u_cloud_weather;
layout(set = 0, binding = 12) uniform sampler2D u_noise_lut;
layout(set = 0, binding = 13) uniform sampler2DArray u_pbr_albedo;
layout(set = 0, binding = 14) uniform sampler2DArray u_pbr_norm_orm;
layout(std430, set = 0, binding = 15) readonly buffer SkySh {
    vec4 c[9];
} u_sky_sh;
// Balanced variant's low-anisotropy (aniso 2) views of the PBR arrays: used for the macro
// layer, planar layers and non-dominant micro axes. Unused by default/low/compat.
#if TERRAIN_LOW_ANISO && (TERRAIN_HEX_MODE >= 1)
layout(set = 0, binding = 16) uniform sampler2DArray u_pbr_albedo_lo;
layout(set = 0, binding = 17) uniform sampler2DArray u_pbr_norm_orm_lo;
#endif

// Compile-time constants shared by helpers outside main (dbg_flags is uniform-based and
// only decoded in main). Compat keeps the runtime branch's fixed hex/macro shape.
#if TERRAIN_USE_RUNTIME_FLAGS
const int hex_mode = 2;
const int macro_axes = 3;
#else
const int hex_mode = TERRAIN_HEX_MODE;
const int macro_axes = TERRAIN_MACRO_AXES;
#endif
const bool terrain_pom = TERRAIN_POM != 0;
const bool terrain_macro_rock = TERRAIN_MACRO_ROCK != 0;
const bool terrain_pcss = TERRAIN_PCSS != 0;
const bool terrain_seasons = TERRAIN_SEASONS != 0;
const bool terrain_underwater = TERRAIN_UNDERWATER != 0;
const bool terrain_point_lights = TERRAIN_POINT_LIGHTS != 0;
// Balanced routes macro/planar/secondary samples through bindings 16/17 (aniso 2).
const bool terrain_split_aniso = (TERRAIN_LOW_ANISO != 0) && (TERRAIN_HEX_MODE >= 1);

vec3 eval_sky_sh(vec3 d) {
    vec3 res = u_sky_sh.c[0].rgb * 0.282095;
    res += u_sky_sh.c[1].rgb * (0.488603 * d.y);
    res += u_sky_sh.c[2].rgb * (0.488603 * d.z);
    res += u_sky_sh.c[3].rgb * (0.488603 * d.x);
    res += u_sky_sh.c[4].rgb * (1.092548 * d.x * d.y);
    res += u_sky_sh.c[5].rgb * (1.092548 * d.y * d.z);
    res += u_sky_sh.c[6].rgb * (0.315392 * (3.0 * d.y * d.y - 1.0));
    res += u_sky_sh.c[7].rgb * (1.092548 * d.x * d.z);
    res += u_sky_sh.c[8].rgb * (0.546274 * (d.x * d.x - d.z * d.z));
    return max(res, vec3(0.0));
}

float sample_terrain_horizon_vis(vec3 world_pos, vec3 sun_dir) {
    float horiz_len = length(sun_dir.xz);
    if (horiz_len < 1e-4 || sun_dir.y < 0.01) {
        return 1.0;
    }
    vec2 dir_xz = sun_dir.xz / horiz_len;
    float sun_tan = sun_dir.y / horiz_len;
    float world_size = u_terrain.world_size_and_elevation.x;
    float max_tan = -1e6;
#if TERRAIN_HORIZON_TAPS <= 6
    const float dists[6] = float[6](18.0, 82.0, 240.0, 560.0, 1100.0, 1820.0);
#else
    const float dists[12] = float[12](
        18.0, 42.0, 82.0, 145.0, 240.0, 380.0,
        560.0, 800.0, 1100.0, 1450.0, 1820.0, 2200.0
    );
#endif
    for (int i = 0; i < TERRAIN_HORIZON_TAPS; i++) {
        float d = dists[i];
        vec2 p = world_pos.xz + dir_xz * d;
        vec2 huv = clamp(p / world_size + 0.5, vec2(0.0), vec2(1.0));
        float h = textureLod(u_heightmap, huv, 0.0).r;
        float tan_h = (h - world_pos.y) / d;
        max_tan = max(max_tan, tan_h);
        // smoothstep(-0.018, 0.022, sun_tan - max_tan) is exactly 0 once max_tan >= sun_tan + 0.018.
        if (tan_h >= sun_tan + 0.018) {
            return 0.0;
        }
    }
    return smoothstep(-0.018, 0.022, sun_tan - max_tan);
}

const vec2 POISSON_16[16] = vec2[16](
    vec2(-0.94201624, -0.39906216), vec2( 0.94558609, -0.76890725),
    vec2(-0.09418410, -0.92938870), vec2( 0.34495938,  0.29387760),
    vec2(-0.91588581,  0.45771432), vec2(-0.81544232, -0.87912464),
    vec2(-0.38277543,  0.27676845), vec2( 0.97484398,  0.75648379),
    vec2( 0.44323325, -0.97511554), vec2( 0.53742981, -0.47373420),
    vec2(-0.26496911, -0.41893023), vec2( 0.79197514,  0.19090188),
    vec2(-0.24188840,  0.99706507), vec2(-0.81409955,  0.91437590),
    vec2( 0.19984126,  0.78641367), vec2( 0.14383161, -0.14100790)
);

const float FROXEL_NEAR = 1.0;
const float FROXEL_FAR = 1200.0;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
}

// Single-mip LUTs (u_noise_lut, u_heightmap, u_normal_wear, u_csm_array): explicit lod 0
// is identical to implicit derivatives and skips per-quad LOD selection inside loops.
float noise2d(vec2 p) {
    return textureLod(u_noise_lut, p * 0.03125, 0.0).b;
}

float fbm3(vec2 p) {
    return textureLod(u_noise_lut, p * 0.125, 0.0).r;
}

// Anisotropic 3-octave ridged noise for natural diagonal granite ledges & fractures.
float ridged_fbm3(vec2 p) {
    return textureLod(u_noise_lut, p * 0.125, 0.0).g;
}

float sample_terrain_pom_height(vec2 xz) {
    return clamp(ridged_fbm3(xz * 0.45) * 0.58 + fbm3(xz * 1.65) * 0.42, 0.0, 1.0);
}

// Sharp natural height-blend between layer A and layer B.
float height_blend_factor(float w_a, float h_a, float w_b, float h_b, float depth) {
    float a = w_a + h_a;
    float b = w_b + h_b;
    float m = max(a, b) - depth;
    float ba = max(a - m, 0.0);
    float bb = max(b - m, 0.0);
    return bb / max(ba + bb, 1e-4);
}

vec3 pbr_rg_to_world_pert(vec2 rg, vec3 macro_n, vec3 T, vec3 B, float strength) {
    // Reoriented Normal Mapping (RNM) in tangent space, transformed into world space.
    vec2 xy = (rg * 2.0 - 1.0) * strength;
    vec3 n1 = vec3(0.0, 0.0, 1.0);
    vec3 n2 = normalize(vec3(xy, 1.0));
    vec3 t_rnm = n1 + vec3(0.0, 0.0, 1.0);
    vec3 u_rnm = n2 * vec3(-1.0, -1.0, 1.0);
    vec3 rnm = normalize(t_rnm * (dot(t_rnm, u_rnm) / max(t_rnm.z, 1e-4)) - u_rnm);

    vec3 world_n = normalize(T * rnm.x + B * rnm.y + macro_n * rnm.z);
    return world_n - macro_n;
}

vec2 hash22_hex(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

mat2 hex_rot2(vec2 vertex, float rot_strength) {
    float angle = (hash22_hex(vertex + vec2(37.1, 91.7)).x * 2.0 - 1.0) * 3.14159265 * rot_strength;
    float cs = cos(angle);
    float si = sin(angle);
    return mat2(cs, si, -si, cs);
}

vec3 gain3(vec3 x, float r) {
    // r is always 0.75: log(1 - r) / log(0.5) == 2 exactly, so this is a piecewise quadratic.
    vec3 xc = clamp(x, 0.0, 1.0);
    vec3 u = 1.0 - xc;
    return mix(2.0 * xc * xc, 1.0 - 2.0 * u * u, step(vec3(0.5), x));
}

// PBR array sampling helpers. `low_tex` selects the aniso-2 views (bindings 16/17) in the
// balanced variant; every other variant folds it away and uses bindings 13/14 directly
// (the low variant binds 13/14 with an aniso-1 sampler at startup).
vec4 pbr_alb_grad(vec3 uvl, vec2 ddx, vec2 ddy, bool low_tex) {
#if TERRAIN_LOW_ANISO && (TERRAIN_HEX_MODE >= 1)
    if (low_tex) {
        return textureGrad(u_pbr_albedo_lo, uvl, ddx, ddy);
    }
#endif
    return textureGrad(u_pbr_albedo, uvl, ddx, ddy);
}

vec4 pbr_no_grad(vec3 uvl, vec2 ddx, vec2 ddy, bool low_tex) {
#if TERRAIN_LOW_ANISO && (TERRAIN_HEX_MODE >= 1)
    if (low_tex) {
        return textureGrad(u_pbr_norm_orm_lo, uvl, ddx, ddy);
    }
#endif
    return textureGrad(u_pbr_norm_orm, uvl, ddx, ddy);
}

vec4 pbr_alb_tex(vec3 uvl, bool low_tex) {
#if TERRAIN_LOW_ANISO && (TERRAIN_HEX_MODE >= 1)
    if (low_tex) {
        return texture(u_pbr_albedo_lo, uvl);
    }
#endif
    return texture(u_pbr_albedo, uvl);
}

vec4 pbr_no_tex(vec3 uvl, bool low_tex) {
#if TERRAIN_LOW_ANISO && (TERRAIN_HEX_MODE >= 1)
    if (low_tex) {
        return texture(u_pbr_norm_orm_lo, uvl);
    }
#endif
    return texture(u_pbr_norm_orm, uvl);
}

// Mikkelsen (JCGT 2022) Practical Real-Time Hex-Tiling with per-hex rotation,
// luminance contrast weighting, Gain3 S-curve blending, and linear normal blending.
// hex_mode: 2 = full hex albedo+normal, 1 = hex albedo only (single-tap normal/ORM),
// 0 = plain single-tap triplanar.
void sample_hex_pbr_grad(vec2 uv, vec2 ddx, vec2 ddy, float layer, bool use_hex, bool low_tex, out vec4 out_alb, out vec4 out_no) {
    int mode = use_hex ? hex_mode : 0;
    if (mode == 0) {
        out_alb = pbr_alb_grad(vec3(uv, layer), ddx, ddy, low_tex);
        out_no = pbr_no_grad(vec3(uv, layer), ddx, ddy, low_tex);
        return;
    }
    const mat2 TO_SKEW = mat2(1.0, 0.0, -0.57735027, 1.15470054);
    const mat2 INV_SKEW = mat2(1.0, 0.0, 0.5, 0.86602540);
    const float ROT_STRENGTH = 0.65;

    vec2 st = uv * 1.15;
    vec2 sk = TO_SKEW * st;
    vec2 base_id = floor(sk);
    vec2 f = fract(sk);
    vec2 v1 = base_id;
    vec2 v2 = (f.x > f.y) ? (base_id + vec2(1.0, 0.0)) : (base_id + vec2(0.0, 1.0));
    vec2 v3 = base_id + vec2(1.0, 1.0);
    vec3 w = (f.x > f.y)
        ? vec3(1.0 - f.x, f.x - f.y, f.y)
        : vec3(1.0 - f.y, f.y - f.x, f.x);

    vec2 cen1 = INV_SKEW * v1 / 1.15;
    vec2 cen2 = INV_SKEW * v2 / 1.15;
    vec2 cen3 = INV_SKEW * v3 / 1.15;

    mat2 r1 = hex_rot2(v1, ROT_STRENGTH);
    mat2 r2 = hex_rot2(v2, ROT_STRENGTH);
    mat2 r3 = hex_rot2(v3, ROT_STRENGTH);

    vec2 uv1 = r1 * (uv - cen1) + cen1 + hash22_hex(v1);
    vec2 uv2 = r2 * (uv - cen2) + cen2 + hash22_hex(v2);
    vec2 uv3 = r3 * (uv - cen3) + cen3 + hash22_hex(v3);

    vec4 a1 = pbr_alb_grad(vec3(uv1, layer), r1 * ddx, r1 * ddy, low_tex);
    vec4 a2 = pbr_alb_grad(vec3(uv2, layer), r2 * ddx, r2 * ddy, low_tex);
    vec4 a3 = pbr_alb_grad(vec3(uv3, layer), r3 * ddx, r3 * ddy, low_tex);

    vec4 no1;
    vec4 no2;
    vec4 no3;
    if (mode >= 2) {
        no1 = pbr_no_grad(vec3(uv1, layer), r1 * ddx, r1 * ddy, low_tex);
        no2 = pbr_no_grad(vec3(uv2, layer), r2 * ddx, r2 * ddy, low_tex);
        no3 = pbr_no_grad(vec3(uv3, layer), r3 * ddx, r3 * ddy, low_tex);
    }

    // Luminance contrast weighting + Gain3 S-curve for albedo/AO/roughness.
    const vec3 Lw = vec3(0.2126, 0.7152, 0.0722);
    vec3 lum = vec3(dot(a1.rgb, Lw), dot(a2.rgb, Lw), dot(a3.rgb, Lw));
    vec3 dw = mix(vec3(1.0), lum, 0.6);
    vec3 wp = dw * pow(max(w, vec3(0.0)), vec3(7.0));
    wp /= max(wp.x + wp.y + wp.z, 1e-5);
    vec3 w_s = gain3(wp, 0.75);
    w_s /= max(w_s.x + w_s.y + w_s.z, 1e-5);

    out_alb = a1 * w_s.x + a2 * w_s.y + a3 * w_s.z;

    if (mode >= 2) {
        // Linear weights (r=0.5) for inverse-rotated tangent normals; S-curve weights for AO/roughness.
        vec2 n1 = transpose(r1) * (no1.rg * 2.0 - 1.0);
        vec2 n2 = transpose(r2) * (no2.rg * 2.0 - 1.0);
        vec2 n3 = transpose(r3) * (no3.rg * 2.0 - 1.0);
        vec2 n_blend = n1 * wp.x + n2 * wp.y + n3 * wp.z;
        vec2 ao_r = no1.ba * w_s.x + no2.ba * w_s.y + no3.ba * w_s.z;
        out_no = vec4(n_blend * 0.5 + 0.5, ao_r);
    } else {
        // Albedo-only hex: normal/ORM stays the single non-hex tap for this axis.
        out_no = pbr_no_grad(vec3(uv, layer), ddx, ddy, low_tex);
    }
}

void sample_hex_pbr(vec2 uv, float layer, bool use_hex, bool low_tex, out vec4 out_alb, out vec4 out_no) {
    sample_hex_pbr_grad(uv, dFdx(uv), dFdy(uv), layer, use_hex, low_tex, out_alb, out_no);
}

vec3 srgb_to_linear(vec3 c) {
    bvec3 lo = lessThanEqual(c, vec3(0.04045));
    // Degree-5 minimax fit of ((c + 0.055) / 1.055)^2.4 on [0.04045, 1] (max error 2.1e-5
    // ≈ 0.005 of an 8-bit LSB), replacing pow(vec3, 2.4) with Horner FMAs.
    vec3 hi = ((((0.05978326 * c - 0.24117972) * c + 0.61139613) * c + 0.53885627) * c + 0.03015450) * c + 0.00101055;
    return mix(hi, c / 12.92, lo);
}

vec2 sky_view_uv(vec3 rd) {
    float azimuth = atan(rd.z, rd.x);
    if (azimuth < 0.0) {
        azimuth += 2.0 * PI;
    }
    float u = azimuth / (2.0 * PI);
    float lat = asin(clamp(rd.y, -1.0, 1.0));
    float v = (lat < 0.0)
        ? 0.5 - 0.5 * sqrt(clamp(-lat / (0.5 * PI), 0.0, 1.0))
        : 0.5 + 0.5 * sqrt(clamp(lat / (0.5 * PI), 0.0, 1.0));
    return vec2(u, v);
}

vec3 sample_sky(vec3 rd) {
    return texture(u_sky_view, sky_view_uv(rd)).rgb;
}

float distribution_ggx(float n_dot_h, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

float geometry_schlick(float n_dot_v, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
}

vec3 fresnel_schlick(float cos_theta, vec3 f0) {
    float x = clamp(1.0 - cos_theta, 0.0, 1.0);
    float x2 = x * x;
    return f0 + (1.0 - f0) * (x2 * x2 * x);
}

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

const vec2 VOGEL[16] = vec2[16](
    vec2(1.000000000, 0.000000000),
    vec2(-0.737368858, 0.675490316),
    vec2(0.087425665, -0.996171046),
    vec2(0.608438932, 0.793600697),
    vec2(-0.984713506, -0.174181833),
    vec2(0.843755215, -0.536728178),
    vec2(-0.259604133, 0.965715121),
    vec2(-0.460907209, -0.887448333),
    vec2(0.939321378, 0.343038407),
    vec2(-0.924345454, 0.381556656),
    vec2(0.423845726, -0.905734399),
    vec2(0.299284176, 0.954164022),
    vec2(-0.865211389, -0.501407273),
    vec2(0.976675691, -0.214719806),
    vec2(-0.575129089, 0.818062670),
    vec2(-0.128511132, -0.991708066)
);
const float VOGEL_R[16] = float[16](
    0.707106781, 1.224744871, 1.581138830, 1.870828693,
    2.121320344, 2.345207880, 2.549509757, 2.738612788,
    2.915475947, 3.082207001, 3.240370349, 3.391164992,
    3.535533906, 3.674234614, 3.807886553, 3.937003937
);

// rot = (cos(rot_rad), sin(rot_rad)) computed once per pixel; per-tap point is
// radius(i, count) * rotate(VOGEL[i], rot).
vec2 vogel_disk(int i, int count, vec2 rot) {
    vec2 v = VOGEL[i];
    vec2 vr = vec2(v.x * rot.x - v.y * rot.y, v.x * rot.y + v.y * rot.x);
    return vr * (VOGEL_R[i] * inversesqrt(float(count)));
}

// Polynomial evaluated with precomputed albedo coefficients (see gtao_multi_bounce setup).
vec3 gtao_poly(float vis, vec3 a, vec3 b, vec3 c) {
    float v = clamp(vis, 0.0, 1.0);
    return max(vec3(v), ((v * a + b) * v + c) * v);
}

// True when `c` holds in any lane of the 2x2 quad (two derivative steps propagate the flag
// across diagonals). Layer fetch blocks are gated with this so a quad only skips them when
// the whole quad skips, keeping texture derivatives well-defined and bit-exact.
bool quad_any(bool c) {
    float f = c ? 1.0 : 0.0;
    float g = max(f, max(abs(dFdx(f)), abs(dFdy(f))));
    g = max(g, max(abs(dFdx(g)), abs(dFdy(g))));
    return g > 0.5;
}

float sample_csm_shadow(vec3 world_pos, vec3 n, vec3 l, float dist) {
    int cascade = 2;
    float bias = 0.0022;
    if (dist < u_shadow.cascade_splits_m.x) {
        cascade = 0;
        bias = 0.0010;
    } else if (dist < u_shadow.cascade_splits_m.y) {
        cascade = 1;
        bias = 0.0016;
    }

    vec3 offset_pos = world_pos + n * (0.35 + float(cascade) * 0.55);
    vec4 sc = u_shadow.cascade_view_proj[cascade] * vec4(offset_pos, 1.0);
    vec3 ndc = sc.xyz / max(sc.w, 1e-5);
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }

    float n_dot_l = clamp(dot(n, l), 0.0, 1.0);
    float slope_bias = bias * (1.0 + (1.0 - n_dot_l) * 2.0);
    float inv_map_size = 1.0 / max(u_shadow.cascade_splits_m.w, 1.0);
    float rot_rad = ign(gl_FragCoord.xy) * 2.0 * PI;
    vec2 rot = vec2(cos(rot_rad), sin(rot_rad));

    // PCSS blocker search on cascades 0 & 1 (standard 0..1 depth: stored < ndc.z - slope_bias is a blocker).
    float pen_px = 1.6;
    if (terrain_pcss && cascade <= 1) {
        float search_r = ((cascade == 0) ? 4.5 : 2.8) * inv_map_size;
        float blocker_sum = 0.0;
        int blockers = 0;
        for (int i = 0; i < 6; i++) {
            vec2 suv = clamp(uv + vogel_disk(i, 6, rot) * search_r, vec2(0.0), vec2(1.0));
            float stored = textureLod(u_csm_array, vec3(suv, float(cascade)), 0.0).r;
            if (stored < ndc.z - slope_bias) {
                blocker_sum += stored;
                blockers++;
            }
        }
        if (blockers == 0) {
            return 1.0;
        }
        float avg_blocker_z = blocker_sum / float(blockers);
        float depth_diff = max(ndc.z - avg_blocker_z, 0.0);
        pen_px = clamp(
            0.65 + depth_diff * ((cascade == 0) ? 950.0 : 420.0),
            0.75,
            (cascade == 0) ? 5.5 : 3.2
        );
    }

    float texel = pen_px * inv_map_size;
    int taps = (cascade == 0) ? 16 : 8;
    float lit = 0.0;
    for (int i = 0; i < taps; i++) {
        vec2 suv = clamp(uv + vogel_disk(i, taps, rot) * texel, vec2(0.0), vec2(1.0));
        float stored = textureLod(u_csm_array, vec3(suv, float(cascade)), 0.0).r;
        lit += (ndc.z - slope_bias <= stored) ? 1.0 : 0.0;
    }
    return lit / float(taps);
}

void main() {
    vec3 ro = u_frame.camera_pos_and_near.xyz;
    int dbg_flags = int(u_atmo.radii_km.z + 0.5);
#if TERRAIN_USE_RUNTIME_FLAGS
    bool raw_mat = (dbg_flags & 256) != 0;
    bool fix_triplanar = (dbg_flags & 512) != 0;
    bool fix_sky_sh = (dbg_flags & 1024) != 0;
#else
    const bool raw_mat = TERRAIN_RAW_MAT != 0;
    const bool fix_triplanar = TERRAIN_FIX_TRIPLANAR != 0;
    const bool fix_sky_sh = TERRAIN_FIX_SKY_SH != 0;
#endif
    vec3 to_cam = ro - v_world_pos;
    float dist = length(to_cam);
    vec3 v = to_cam / max(dist, 1e-4);
    vec3 l = normalize(u_frame.sun_dir_and_intensity.xyz);

    vec4 nw = textureLod(u_normal_wear, v_uv, 0.0);
    vec3 macro_n = normalize(nw.xyz);
    float wear = nw.w;
    // Shared tangent basis for every pbr_rg_to_world_pert call (all use the same macro_n).
    vec3 tbn_t = normalize(vec3(1.0, 0.0, 0.0) - macro_n * macro_n.x);
    vec3 tbn_b = cross(macro_n, tbn_t);

    // Multi-scale procedural micro detail + triplanar natural granite strata.
    float near_fade = 1.0 - smoothstep(80.0, 420.0, dist);
    float mid_fade = 1.0 - smoothstep(350.0, 1450.0, dist);
    float far_cliff_fade = 1.0 - smoothstep(1400.0, 3200.0, dist);
    float n_macro = fbm3(v_world_pos.xz * 0.032);
    float slope = 1.0 - clamp(macro_n.y, 0.0, 1.0);
    float elev = v_world_pos.y;
    float snow_line = u_terrain.detail_params.x;
    float grass_line = u_terrain.detail_params.y;
    float rock_slope = u_terrain.detail_params.z;
    float water_level = u_terrain.detail_params.w;

    float q_grass = (1.0 - smoothstep(grass_line - 55.0, grass_line + 40.0, elev)) * (1.0 - smoothstep(0.18, 0.43, slope));
    float q_snow = smoothstep(snow_line - 12.0, snow_line + 24.0, elev) * (1.0 - smoothstep(0.32, 0.46, slope));
    float q_rock = smoothstep(rock_slope - 0.08, rock_slope + 0.14, slope + (wear - 0.5) * 0.28);
    float q_shore = (1.0 - smoothstep(water_level - 0.5, water_level + 6.5, elev)) * (1.0 - smoothstep(0.16, 0.34, slope));
    float pom_surface_mask = clamp(q_rock + q_shore, 0.0, 1.0) * (1.0 - smoothstep(0.15, 0.55, q_grass)) * (1.0 - smoothstep(0.15, 0.55, q_snow));

    float pom_fade = 1.0 - smoothstep(22.0, 68.0, dist);
    vec2 pom_xz = v_world_pos.xz;
    float pom_shadow = 1.0;
    if (terrain_pom && pom_fade * pom_surface_mask > 0.02) {
        vec2 view_xz = -v.xz / max(abs(v.y), 0.35);
        float v_len = length(view_xz);
        if (v_len > 2.5) { view_xz *= 2.5 / v_len; }
        float pom_graz = pow(max(abs(v.y), 0.0), 1.2);
        float max_off_len = 0.075 * pom_fade * pom_surface_mask * pom_graz;
        vec2 max_off = view_xz * max_off_len;
        const int POM_STEPS = 6;
        float layer_d = 1.0 / float(POM_STEPS);
        vec2 delta_xz = max_off * layer_d;
        vec2 cur_xz = v_world_pos.xz;
        float cur_h = sample_terrain_pom_height(cur_xz);
        float cur_layer = 0.0;
        float prev_diff = cur_layer - cur_h;
        for (int i = 0; i < POM_STEPS; i++) {
            if (cur_layer >= cur_h) break;
            prev_diff = cur_h - cur_layer;
            cur_xz -= delta_xz;
            cur_layer += layer_d;
            cur_h = sample_terrain_pom_height(cur_xz);
        }
        float after_diff = cur_h - cur_layer;
        float denom = max(prev_diff - after_diff, 1e-4);
        float w_interp = clamp(-after_diff / denom, 0.0, 1.0);
        pom_xz = cur_xz + delta_xz * w_interp;

        // 2-step POM self-shadowing toward sun
        float h0 = sample_terrain_pom_height(pom_xz);
        vec2 sun_xz = l.xz / max(l.y, 0.28);
        float s_len = length(sun_xz);
        if (s_len > 2.5) { sun_xz *= 2.5 / s_len; }
        vec2 s_step = sun_xz * (0.14 * pom_fade * pom_surface_mask);
        float max_occ = 0.0;
        for (int si = 1; si <= 2; si++) {
            float sh = sample_terrain_pom_height(pom_xz + s_step * float(si));
            float expected = h0 + float(si) * 0.22;
            max_occ = max(max_occ, (sh - expected) * (1.0 - float(si) * 0.18));
        }
        pom_shadow = mix(1.0, clamp(1.0 - max_occ * 1.4, 0.52, 1.0), pom_fade * pom_surface_mask);
    }

    float n_mid = fbm3(pom_xz * 0.24);
    float n_micro = noise2d(pom_xz * 1.7);
    float n_grain = noise2d(pom_xz * 3.8);

    vec3 blend_w = abs(macro_n);
    if (fix_triplanar) {
        // Slope-aware triplanar: compare |n.y| against combined horizontal length(n.xz)
        // so diagonal 40-55 deg cliffs never keep top-down XZ weight and stretch.
        float w_y_raw = max(abs(macro_n.y) - 0.55, 0.0);
        float w_xz_raw = max(length(macro_n.xz) - 0.20, 0.0);
        float wy3 = w_y_raw * w_y_raw * w_y_raw;
        float wxz3 = w_xz_raw * w_xz_raw * w_xz_raw;
        float top_w = wy3 / max(wy3 + wxz3, 1e-4);
        float side_w = 1.0 - top_w;
        vec2 axz = abs(macro_n.xz);
        vec2 axz2 = axz * axz;
        vec2 xz_pow = axz2 * axz2;
        xz_pow /= max(xz_pow.x + xz_pow.y, 1e-4);
        blend_w = vec3(side_w * xz_pow.x, top_w, side_w * xz_pow.y);
    } else {
        vec3 bw2 = blend_w * blend_w;
        blend_w = bw2 * bw2;
        blend_w /= max(blend_w.x + blend_w.y + blend_w.z, 1e-4);
    }
    float strata_x = fbm3(vec2(v_world_pos.y * 0.14 + n_macro * 1.8, v_world_pos.z * 0.035));
    float strata_z = fbm3(vec2(v_world_pos.y * 0.14 + n_macro * 1.8, v_world_pos.x * 0.035));
    float strata_y = n_mid;
    float strata = strata_x * blend_w.x + strata_y * blend_w.y + strata_z * blend_w.z;

    float frac_x = ridged_fbm3(vec2(v_world_pos.y * 0.18, v_world_pos.z * 0.09) + strata_x * 0.6);
    float frac_z = ridged_fbm3(vec2(v_world_pos.y * 0.18, v_world_pos.x * 0.09) + strata_z * 0.6);
    float frac_y = ridged_fbm3(pom_xz * 0.16 + n_macro * 0.8);
    float fracture = frac_x * blend_w.x + frac_y * blend_w.y + frac_z * blend_w.z;
    float cracks = smoothstep(0.32, 0.72, fracture);
    float micro_grain = mix(0.5, n_grain, near_fade);
    float gravel_tex = fbm3(v_world_pos.xz * 1.35 + n_mid * 0.6) * 0.65 + micro_grain * 0.35;

    // Triplanar vertical granite couloirs/ribs for mid and distant mountain faces.
    float couloir = 0.5;
    if (q_rock > 0.01 || q_snow > 0.01 || slope > 0.14) {
        float couloir_x = ridged_fbm3(vec2(v_world_pos.z * 0.055, v_world_pos.y * 0.014) + strata_x * 0.35);
        float couloir_z = ridged_fbm3(vec2(v_world_pos.x * 0.055, v_world_pos.y * 0.014) + strata_z * 0.35);
        couloir = couloir_x * blend_w.x + frac_y * blend_w.y + couloir_z * blend_w.z;
    }
    float tuft = n_mid;
    if (q_grass > 0.01 && near_fade > 0.01) {
        float tuft_micro = fbm3(pom_xz * 0.55) * 0.65 + n_micro * 0.35;
        tuft = mix(n_mid, tuft_micro, near_fade);
    }
    float turf_near = 1.0 - smoothstep(18.0, 75.0, dist);
    float tussock = n_mid;
    float blade_grain = 0.5;

    // Convex exposed ridges (wear > 0.55) vs concave gullies/hollows (wear < 0.45).
    float gully_mask = smoothstep(0.52, 0.36, wear);
    float ridge_mask = smoothstep(0.48, 0.66, wear);

    // Compute real biome weights BEFORE texture fetches so fetch guards match blend weights exactly.
    float w_grass = (1.0 - smoothstep(grass_line - 55.0, grass_line + 40.0, elev + (n_macro - 0.5) * 42.0))
        * (1.0 - smoothstep(0.18, 0.43, slope + (ridge_mask - 0.35) * 0.18));
    float w_scree = clamp((gully_mask * 0.85 + smoothstep(0.22, 0.42, slope) * (1.0 - smoothstep(water_level + 1.0, water_level + 32.0, elev)) * 0.65) * smoothstep(0.10, 0.30, slope) * (1.0 - smoothstep(0.42, 0.60, slope)), 0.0, 1.0);
    float outcrop = smoothstep(0.58, 0.78, fbm3(v_world_pos.xz * 0.065 + vec2(n_macro * 1.2, n_mid * 0.4)) + slope * 0.55 + ridge_mask * 0.25);
    float low_rock_bias = 0.06 * (1.0 - smoothstep(grass_line - 60.0, grass_line + 20.0, elev));
    // Expose slightly more cool grey fractured rock on steep ridge edges (slope > 0.36).
    float ridge_rock_expose = smoothstep(0.32, 0.48, slope) * (0.28 + ridge_mask * 0.24);
    float w_rock = clamp(
        smoothstep(rock_slope + low_rock_bias - 0.08, rock_slope + low_rock_bias + 0.14, slope + (wear - 0.5) * 0.28)
        + ridge_mask * 0.38 * smoothstep(grass_line - 90.0, snow_line + 40.0, elev)
        + ridge_rock_expose
        + outcrop * 0.30,
        0.0,
        1.0
    );
    // Snow settles in concave gullies & high flatter ridges while dark granite pokes through cliffs.
    float snow_elev = elev + (n_macro - 0.5) * 85.0 + gully_mask * 46.0 - couloir * 40.0;
    float w_snow = smoothstep(snow_line - 12.0, snow_line + 24.0, snow_elev)
        * (1.0 - smoothstep(0.32, 0.46, slope));
    // Multi-scale noise warp breaks up the horizontal shoreline edge around water_level.
    float shore_warp = (n_macro - 0.5) * 3.8 + (n_mid - 0.5) * 1.4 + (n_micro - 0.5) * 0.45;
    float w_shore = (1.0 - smoothstep(water_level - 0.8, water_level + 7.2, elev + shore_warp))
        * (1.0 - smoothstep(0.16, 0.36, slope));

    // Exact gating: layer height signals + final height-blend weights computed once, up front,
    // so every layer block can be gated on the weight its `mix(..., b_layer)` actually uses.
    float h_dirt = n_mid * 0.35;
    float h_grass = n_mid * 0.45 + n_micro * 0.25;
    float h_scree = gravel_tex * 0.55;
    float h_rock = strata * 0.55 + cracks * 0.45;
    float h_snow = n_micro * 0.35 + (1.0 - strata) * 0.20 + gully_mask * 0.25;
    float alpine_mask = smoothstep(290.0, 410.0, elev);
    float alpine_scour = smoothstep(0.30, 0.74, couloir * 0.65 + (1.0 - gully_mask) * 0.35);
    float b_grass = height_blend_factor(1.0 - w_grass, h_dirt, w_grass, h_grass, 0.08);
    float b_scree = height_blend_factor(1.0 - w_scree, h_grass, w_scree, h_scree, 0.07);
    float b_rock = height_blend_factor(1.0 - w_rock, h_scree, w_rock, h_rock, 0.07);
    float b_snow = height_blend_factor(1.0 - w_snow, h_rock, w_snow, h_snow, 0.025)
        * mix(1.0, mix(1.0, 0.62, alpine_scour * smoothstep(0.18, 0.42, slope)), alpine_mask);
    float b_shore = height_blend_factor(1.0 - w_shore, h_grass, w_shore, h_scree, 0.12);
    // Relief reads turf_sample/tussock/blade_grain outside any b_grass mix, so the grass block
    // is skipped only when b_grass == 0 AND rock/scree/snow relief fully mask turf_relief.
    bool turf_relief_used = ((1.0 - clamp(b_rock + b_scree * 0.65, 0.0, 1.0)) * (1.0 - b_snow)) > 0.0;
    bool quad_grass = quad_any((b_grass > 0.0) || turf_relief_used);
    bool quad_scree = quad_any((b_scree > 0.0) || (b_shore > 0.0));
    bool quad_rock = quad_any(b_rock > 0.0);
    bool quad_snow = quad_any(b_snow > 0.0);
    bool quad_shore = quad_any(b_shore > 0.0);

    // Dual-scale anti-tiled Nordic turf detail (gated to real w_grass weight).
    float turf_mid_fade = raw_mat ? 1.0 : (1.0 - smoothstep(260.0, 1100.0, dist));
    const mat2 ROT37 = mat2(0.7986355, -0.6018150, 0.6018150, 0.7986355);
    vec4 turf_sample = vec4(0.35, 0.42, 0.22, 0.5);

    // Deep lush Nordic moss-green turf palette (zero sandy yellow/orange cast).
    vec3 moss_dark = vec3(0.014, 0.032, 0.011);
    vec3 muted_turf = vec3(0.024, 0.050, 0.016);
    vec3 rusty_heather = vec3(0.028, 0.046, 0.018);
    vec3 forest_duff = vec3(0.014, 0.026, 0.010);
    vec3 grass_col = moss_dark;
    vec2 grass_pbr_rg = vec2(0.5);
    float grass_ao = 0.85;
    float grass_rough = 0.88;
    if (w_grass > 0.005 && quad_grass) {
        vec4 turf_no = vec4(0.5, 0.5, 0.85, 0.88);
        if (turf_mid_fade > 0.01) {
            vec4 turf_mid_s = (near_fade < 0.99)
                ? pbr_alb_tex(vec3((ROT37 * pom_xz) * 0.028, 1.0), terrain_split_aniso)
                : vec4(0.0);
            vec4 turf_mid_no = (near_fade < 0.99)
                ? pbr_no_tex(vec3((ROT37 * pom_xz) * 0.028, 1.0), terrain_split_aniso)
                : vec4(0.5, 0.5, 0.85, 0.88);
            vec4 turf_near_s = turf_mid_s;
            vec4 turf_near_no = turf_mid_no;
            if (near_fade > 0.01) {
                vec4 turf_a = pbr_alb_tex(vec3(pom_xz * 0.44, 1.0), terrain_split_aniso);
                vec4 turf_a_no = pbr_no_tex(vec3(pom_xz * 0.44, 1.0), terrain_split_aniso);
                if (turf_near > 0.01) {
                    vec4 turf_b = pbr_alb_tex(vec3((ROT37 * pom_xz) * 0.36, 1.0), terrain_split_aniso);
                    vec4 turf_b_no = pbr_no_tex(vec3((ROT37 * pom_xz) * 0.36, 1.0), terrain_split_aniso);
                    float tb_w = smoothstep(0.28, 0.72, n_macro);
                    turf_near_s = mix(turf_a, turf_b, tb_w);
                    turf_near_no = mix(turf_a_no, turf_b_no, tb_w);
                } else {
                    turf_near_s = turf_a;
                    turf_near_no = turf_a_no;
                }
            }
            turf_sample = mix(turf_mid_s, turf_near_s, near_fade);
            turf_no = mix(turf_mid_no, turf_near_no, near_fade);
            grass_pbr_rg = turf_no.rg;
            grass_ao = turf_no.b;
            grass_rough = clamp(turf_no.a, 0.65, 0.96);
        }
        vec3 turf_lin = srgb_to_linear(turf_sample.rgb);
        float turf_luma_mod = mix(0.68, 1.38, turf_sample.a);

        // Slope-warped organic biome flow (eliminates round camouflage blobs).
        vec2 flow_xz = v_world_pos.xz * 0.022 + macro_n.xz * 0.35;
        float flow_n = fbm3(flow_xz) * 0.60 + ridged_fbm3(flow_xz * 1.8) * 0.40;
        float aspect_warm = clamp(macro_n.z * 0.5 + 0.5, 0.0, 1.0);
        float tundra_t = clamp(
            smoothstep(0.28, 0.74, flow_n) + ridge_mask * 0.32 - gully_mask * 0.36
            + smoothstep(grass_line - 120.0, grass_line + 15.0, elev) * 0.28
            + (aspect_warm - 0.5) * 0.14,
            0.0,
            1.0
        );
        grass_col = mix(moss_dark, muted_turf, smoothstep(0.16, 0.74, tuft));
        grass_col = mix(grass_col, rusty_heather, tundra_t * 0.38);
        if (tundra_t > 0.30 && turf_mid_fade > 0.01) {
            vec3 h_col = pbr_alb_tex(vec3(pom_xz * 0.22, 7.0), terrain_split_aniso).rgb;
            vec4 h_no = pbr_no_tex(vec3(pom_xz * 0.22, 7.0), terrain_split_aniso);
            float hw = smoothstep(0.30, 0.85, tundra_t) * turf_mid_fade;
            if (raw_mat) {
                turf_lin = mix(turf_lin, srgb_to_linear(h_col), hw);
            } else {
                vec3 h_lin = srgb_to_linear(h_col);
                float h_luma = dot(h_lin, vec3(0.2126, 0.7152, 0.0722));
                vec3 h_green = mix(h_lin, vec3(h_luma), 0.72) * vec3(0.45, 0.78, 0.36);
                grass_col = mix(grass_col, h_green, hw * 0.40);
            }
            grass_pbr_rg = mix(grass_pbr_rg, h_no.rg, hw * 0.50);
            grass_ao = mix(grass_ao, h_no.b, hw * 0.50);
            grass_rough = mix(grass_rough, clamp(h_no.a, 0.65, 0.96), hw * 0.50);
        }
        if (raw_mat) {
            grass_col = turf_lin;
        } else {
            // Blend true linear PBR ground albedo graded to natural muted Nordic moss-green turf.
            float tl_luma = dot(turf_lin, vec3(0.2126, 0.7152, 0.0722));
            vec3 turf_green = mix(turf_lin, vec3(tl_luma), 0.72) * vec3(0.42, 0.66, 0.36);
            vec3 turf_true = turf_green * mix(0.76, 1.14, flow_n) * mix(vec3(1.0), vec3(0.95, 1.03, 0.93), tundra_t * 0.35);
            grass_col = mix(grass_col, turf_true, turf_mid_fade * mix(0.58, 0.85, near_fade));
        }
        // Ground spruce groves with conifer forest floor (layer 4) matching scatter.comp.
        float grove_m = fbm3(v_world_pos.xz * 0.030);
        float forest_zone = smoothstep(0.32, 0.66, grove_m)
            * (1.0 - smoothstep(265.0, 310.0, elev))
            * smoothstep(water_level + 2.8, water_level + 6.5, elev)
            * (1.0 - smoothstep(0.28, 0.42, slope))
            * (1.0 - smoothstep(0.54, 0.70, wear));
        vec3 duff_col = forest_duff * mix(0.75, 1.25, turf_sample.a);
        if (forest_zone > 0.04 && turf_mid_fade > 0.01) {
            vec3 ff = pbr_alb_tex(vec3(pom_xz * 0.34, 4.0), terrain_split_aniso).rgb;
            vec4 ff_no = pbr_no_tex(vec3(pom_xz * 0.34, 4.0), terrain_split_aniso);
            vec3 ff_lin = srgb_to_linear(ff);
            float ff_luma = dot(ff_lin, vec3(0.2126, 0.7152, 0.0722));
            vec3 ff_moss = mix(ff_lin, vec3(ff_luma), 0.65) * vec3(0.42, 0.64, 0.34);
            duff_col = raw_mat ? ff_lin : mix(duff_col, ff_moss, turf_mid_fade * 0.82);
            float ffw = forest_zone * turf_mid_fade * 0.65;
            grass_pbr_rg = mix(grass_pbr_rg, ff_no.rg, ffw);
            grass_ao = mix(grass_ao, ff_no.b, ffw);
            grass_rough = mix(grass_rough, clamp(ff_no.a, 0.65, 0.96), ffw);
        }
        grass_col = mix(grass_col, duff_col, forest_zone * 0.42);
        if (!raw_mat && turf_near > 0.01) {
            tussock = fbm3(pom_xz * 1.85) * 0.58 + ridged_fbm3(pom_xz * 3.4) * 0.42;
            blade_grain = noise2d(pom_xz * vec2(11.5, 16.5)) * 0.55
                + noise2d(pom_xz * vec2(26.0, 19.0)) * 0.45;
            float turf_contrast = mix(0.84, 1.18, tussock * 0.58 + blade_grain * 0.42);
            // Wet moss/grass variation + damp dark mud pockets + fallen pine/shrub litter.
            float moss_var = fbm3(pom_xz * 0.62 + vec2(4.7, 2.3));
            vec3 wet_moss = vec3(0.016, 0.048, 0.018);
            vec3 mud_col = vec3(0.020, 0.026, 0.016);
            vec3 litter_col = vec3(0.028, 0.038, 0.018);
            float mud_mask = (1.0 - smoothstep(0.18, 0.40, tussock)) * smoothstep(0.42, 0.78, gully_mask + (1.0 - moss_var) * 0.45) * 0.48;
            float litter_mask = smoothstep(0.56, 0.84, noise2d(pom_xz * 2.4 + vec2(9.1, 3.7))) * (0.18 + forest_zone * 0.36);
            vec3 detailed_grass = mix(grass_col * turf_contrast, wet_moss, smoothstep(0.35, 0.75, moss_var) * 0.28);
            detailed_grass = mix(detailed_grass, litter_col, litter_mask * 0.42);
            detailed_grass = mix(detailed_grass, mud_col, mud_mask);
            grass_col = mix(grass_col, detailed_grass, turf_near * 0.78);
            grass_rough = mix(grass_rough, 0.38, mud_mask * turf_near * 0.65);
        }
    }

    vec3 dirt_col = mix(vec3(0.024, 0.038, 0.018), vec3(0.038, 0.056, 0.026), n_mid);
    vec3 scree_col = mix(vec3(0.175, 0.172, 0.170), vec3(0.275, 0.270, 0.262), gravel_tex);
    vec4 pbr_s = vec4(0.5);
    vec2 scree_pbr_rg = vec2(0.5);
    float scree_ao = 0.82;
    float scree_rough = 0.85;
    bool has_pbr_s = (w_scree > 0.005 || w_shore > 0.005);
    if (has_pbr_s && quad_scree) {
        vec4 pbr_s_no;
        sample_hex_pbr(pom_xz * 0.24, 2.0, dist < 320.0, terrain_split_aniso, pbr_s, pbr_s_no);
        vec3 scree_lin = srgb_to_linear(pbr_s.rgb);
        if (raw_mat) {
            scree_col = scree_lin;
        } else {
            float scree_luma = dot(scree_lin, vec3(0.2126, 0.7152, 0.0722));
            scree_lin = mix(scree_lin, vec3(scree_luma), 0.28) * vec3(1.36, 1.38, 1.40);
            float scree_macro = mix(0.86, 1.14, fbm3(v_world_pos.xz * 0.018));
            scree_col = mix(scree_col, scree_lin, 0.86) * scree_macro;
        }
        scree_pbr_rg = pbr_s_no.rg;
        scree_ao = pbr_s_no.b;
        scree_rough = clamp(pbr_s_no.a, 0.80, 0.90);
    }

    float dip_band = ridged_fbm3(vec2(v_world_pos.y * 0.07 + pom_xz.x * 0.04 + n_macro * 2.4, pom_xz.y * 0.06));
    float strata_warp = fbm3(v_world_pos.xz * 0.014) * 14.0;
    float geo_strata = sin(0.32 * (v_world_pos.y + v_world_pos.x * 0.22 - v_world_pos.z * 0.14 + strata_warp));
    float geo_band = smoothstep(-0.45, 0.55, geo_strata);
    // Bright sunlit cool silver-beige granite (~1.42x lift) while preserving dark sharp crevices.
    vec3 rock_dark = vec3(0.10, 0.105, 0.115);
    vec3 rock_light = vec3(0.32, 0.325, 0.335);
    float rock_cavity_mod = mix(0.72, 1.16, dip_band)
        * mix(0.42, 1.0, pow(smoothstep(0.18, 0.76, couloir), 1.35))
        * mix(0.55, 1.0, cracks)
        * mix(1.0, 1.16, ridge_mask);
    vec3 rock_col = mix(rock_dark, rock_light, mix(strata, geo_band, 0.35) * mix(0.70, 1.15, micro_grain))
        * rock_cavity_mod;
    vec3 rock_pbr_pert = vec3(0.0);
    float rock_ao = 0.80;
    float rock_rough = mix(0.78, 0.68, geo_band);
    float rock_f0 = mix(0.048, 0.040, geo_band);
    if ((w_rock > 0.005 || w_shore > 0.005) && quad_rock) {
        vec2 uv_y = pom_xz * 0.085;
        vec2 uv_x = v_world_pos.zy * 0.085;
        vec2 uv_z = v_world_pos.xy * 0.085;
        vec4 r_x = vec4(0.0);
        vec4 r_y = vec4(0.0);
        vec4 r_z = vec4(0.0);
        vec4 pbr_no_x = vec4(0.5, 0.5, 0.8, 0.64);
        vec4 pbr_no_y = vec4(0.5, 0.5, 0.8, 0.64);
        vec4 pbr_no_z = vec4(0.5, 0.5, 0.8, 0.64);
        vec4 pbr_r;
        vec4 pbr_no;
        // Balanced variant: the dominant micro axis keeps the aniso-8 sampler (bindings
        // 13/14); the secondary axes route through the aniso-2 views (bindings 16/17).
        int dom_axis = 0;
        if (blend_w.y > blend_w.x && blend_w.y >= blend_w.z) {
            dom_axis = 1;
        } else if (blend_w.z > blend_w.x && blend_w.z > blend_w.y) {
            dom_axis = 2;
        }
        bool low_x = terrain_split_aniso && dom_axis != 0;
        bool low_y = terrain_split_aniso && dom_axis != 1;
        bool low_z = terrain_split_aniso && dom_axis != 2;
        if (fix_triplanar) {
            vec2 dux = dFdx(uv_x), duy = dFdy(uv_x);
            vec2 dvx = dFdx(uv_y), dvy = dFdy(uv_y);
            vec2 dzx = dFdx(uv_z), dzy = dFdy(uv_z);
            float tw_sum = 0.0;
            if (blend_w.x > 0.02) {
                sample_hex_pbr_grad(uv_x, dux, duy, 0.0, dist < 380.0 && blend_w.x > 0.22, low_x, r_x, pbr_no_x);
                tw_sum += blend_w.x;
            }
            if (blend_w.y > 0.02) {
                sample_hex_pbr_grad(uv_y, dvx, dvy, 0.0, dist < 380.0 && blend_w.y > 0.22, low_y, r_y, pbr_no_y);
                tw_sum += blend_w.y;
            }
            if (blend_w.z > 0.02) {
                sample_hex_pbr_grad(uv_z, dzx, dzy, 0.0, dist < 380.0 && blend_w.z > 0.22, low_z, r_z, pbr_no_z);
                tw_sum += blend_w.z;
            }
            float inv_tw = 1.0 / max(tw_sum, 1e-4);
            pbr_r = (r_x * blend_w.x + r_y * blend_w.y + r_z * blend_w.z) * inv_tw;
            pbr_no = (pbr_no_x * blend_w.x + pbr_no_y * blend_w.y + pbr_no_z * blend_w.z) * inv_tw;
            vec2 nx2 = pbr_no_x.rg * 2.0 - 1.0;
            vec2 ny2 = pbr_no_y.rg * 2.0 - 1.0;
            vec2 nz2 = pbr_no_z.rg * 2.0 - 1.0;
            float sx = (macro_n.x < 0.0) ? -1.0 : 1.0;
            float sz = (macro_n.z < 0.0) ? -1.0 : 1.0;
            rock_pbr_pert = (vec3(0.0, nx2.y, nx2.x * sx) * blend_w.x
                + vec3(ny2.x, 0.0, ny2.y) * blend_w.y
                + vec3(nz2.x * sz, nz2.y, 0.0) * blend_w.z) * (1.65 * inv_tw);
        } else {
            if (blend_w.x > 0.05) {
                sample_hex_pbr(uv_x, 0.0, dist < 380.0 && blend_w.x > 0.22, low_x, r_x, pbr_no_x);
            }
            if (blend_w.y > 0.05) {
                sample_hex_pbr(uv_y, 0.0, dist < 380.0 && blend_w.y > 0.22, low_y, r_y, pbr_no_y);
            }
            if (blend_w.z > 0.05) {
                sample_hex_pbr(uv_z, 0.0, dist < 380.0 && blend_w.z > 0.22, low_z, r_z, pbr_no_z);
            }
            pbr_r = r_x * blend_w.x + r_y * blend_w.y + r_z * blend_w.z;
            pbr_no = pbr_no_x * blend_w.x + pbr_no_y * blend_w.y + pbr_no_z * blend_w.z;
            vec2 nx2 = pbr_no_x.rg * 2.0 - 1.0;
            vec2 ny2 = pbr_no_y.rg * 2.0 - 1.0;
            vec2 nz2 = pbr_no_z.rg * 2.0 - 1.0;
            rock_pbr_pert = (vec3(0.0, nx2.y, nx2.x) * blend_w.x
                + vec3(ny2.x, 0.0, ny2.y) * blend_w.y
                + vec3(nz2.x, nz2.y, 0.0) * blend_w.z) * 1.65;
        }
        // Macro-scale (55m) 2K rock sample keeps crevices & detail crisp at 200-1450m+ distance.
        float macro_rock_w = smoothstep(45.0, 260.0, dist);
        if (terrain_macro_rock && macro_rock_w > 0.02) {
            // Balanced: keep only the two largest triplanar axes for the macro layer, renormalised.
            vec3 macro_w = blend_w;
            if (macro_axes < 3) {
                int drop = 0;
                if (macro_w.y <= macro_w.x && macro_w.y <= macro_w.z) {
                    drop = 1;
                } else if (macro_w.z <= macro_w.x && macro_w.z <= macro_w.y) {
                    drop = 2;
                }
                if (drop == 0) { macro_w.x = 0.0; }
                if (drop == 1) { macro_w.y = 0.0; }
                if (drop == 2) { macro_w.z = 0.0; }
                macro_w /= max(macro_w.x + macro_w.y + macro_w.z, 1e-4);
            }
            vec2 muv_y = pom_xz * 0.018;
            vec2 muv_x = v_world_pos.zy * 0.018;
            vec2 muv_z = v_world_pos.xy * 0.018;
            vec4 mr_x = vec4(0.0);
            vec4 mr_y = vec4(0.0);
            vec4 mr_z = vec4(0.0);
            vec4 mno_x = vec4(0.5, 0.5, 0.8, 0.72);
            vec4 mno_y = vec4(0.5, 0.5, 0.8, 0.72);
            vec4 mno_z = vec4(0.5, 0.5, 0.8, 0.72);
            float mw_sum = 0.0;
            vec3 macro_pert;
            if (fix_triplanar) {
                vec2 mdux = dFdx(muv_x), mduy = dFdy(muv_x);
                vec2 mdvx = dFdx(muv_y), mdvy = dFdy(muv_y);
                vec2 mdzx = dFdx(muv_z), mdzy = dFdy(muv_z);
                if (macro_w.x > 0.15) {
                    mr_x = pbr_alb_grad(vec3(muv_x, 0.0), mdux, mduy, terrain_split_aniso);
                    mno_x = pbr_no_grad(vec3(muv_x, 0.0), mdux, mduy, terrain_split_aniso);
                    mw_sum += macro_w.x;
                }
                if (macro_w.y > 0.15) {
                    mr_y = pbr_alb_grad(vec3(muv_y, 0.0), mdvx, mdvy, terrain_split_aniso);
                    mno_y = pbr_no_grad(vec3(muv_y, 0.0), mdvx, mdvy, terrain_split_aniso);
                    mw_sum += macro_w.y;
                }
                if (macro_w.z > 0.15) {
                    mr_z = pbr_alb_grad(vec3(muv_z, 0.0), mdzx, mdzy, terrain_split_aniso);
                    mno_z = pbr_no_grad(vec3(muv_z, 0.0), mdzx, mdzy, terrain_split_aniso);
                    mw_sum += macro_w.z;
                }
                mw_sum = max(mw_sum, 1e-4);
                vec2 mnx2 = mno_x.rg * 2.0 - 1.0;
                vec2 mny2 = mno_y.rg * 2.0 - 1.0;
                vec2 mnz2 = mno_z.rg * 2.0 - 1.0;
                float msx = (macro_n.x < 0.0) ? -1.0 : 1.0;
                float msz = (macro_n.z < 0.0) ? -1.0 : 1.0;
                macro_pert = (vec3(0.0, mnx2.y, mnx2.x * msx) * macro_w.x
                    + vec3(mny2.x, 0.0, mny2.y) * macro_w.y
                    + vec3(mnz2.x * msz, mnz2.y, 0.0) * macro_w.z) * (1.85 / mw_sum);
            } else {
                mr_x = (macro_w.x > 0.15) ? pbr_alb_tex(vec3(muv_x, 0.0), terrain_split_aniso) : vec4(0.0);
                mr_y = (macro_w.y > 0.15) ? pbr_alb_tex(vec3(muv_y, 0.0), terrain_split_aniso) : vec4(0.0);
                mr_z = (macro_w.z > 0.15) ? pbr_alb_tex(vec3(muv_z, 0.0), terrain_split_aniso) : vec4(0.0);
                mno_x = (macro_w.x > 0.15) ? pbr_no_tex(vec3(muv_x, 0.0), terrain_split_aniso) : vec4(0.5, 0.5, 0.8, 0.72);
                mno_y = (macro_w.y > 0.15) ? pbr_no_tex(vec3(muv_y, 0.0), terrain_split_aniso) : vec4(0.5, 0.5, 0.8, 0.72);
                mno_z = (macro_w.z > 0.15) ? pbr_no_tex(vec3(muv_z, 0.0), terrain_split_aniso) : vec4(0.5, 0.5, 0.8, 0.72);
                mw_sum = max(
                    (macro_w.x > 0.15 ? macro_w.x : 0.0)
                    + (macro_w.y > 0.15 ? macro_w.y : 0.0)
                    + (macro_w.z > 0.15 ? macro_w.z : 0.0),
                    1e-4
                );
                vec2 mnx2 = mno_x.rg * 2.0 - 1.0;
                vec2 mny2 = mno_y.rg * 2.0 - 1.0;
                vec2 mnz2 = mno_z.rg * 2.0 - 1.0;
                macro_pert = (vec3(0.0, mnx2.y, mnx2.x) * macro_w.x
                    + vec3(mny2.x, 0.0, mny2.y) * macro_w.y
                    + vec3(mnz2.x, mnz2.y, 0.0) * macro_w.z) * (1.85 / mw_sum);
            }
            vec4 macro_r = (mr_x * macro_w.x + mr_y * macro_w.y + mr_z * macro_w.z) / mw_sum;
            vec4 macro_no = (mno_x * macro_w.x + mno_y * macro_w.y + mno_z * macro_w.z) / mw_sum;
            pbr_r = mix(pbr_r, macro_r, macro_rock_w * 0.65);
            pbr_no = mix(pbr_no, macro_no, macro_rock_w * 0.60);
            rock_pbr_pert = mix(rock_pbr_pert, macro_pert, macro_rock_w * 0.72);
        }
        rock_ao = pbr_no.b;
        float iron_stain = fbm3(v_world_pos.xz * 0.011 + vec2(v_world_pos.y * 0.008));
        vec3 rock_macro_tint = mix(vec3(0.86, 0.91, 0.98), vec3(0.94, 0.96, 1.00), iron_stain);
        // Remove double AO multiply (pbr_ao modulates ao below) and grade warm sandstone to cool Nordic granite.
        vec3 rock_pbr_lin = srgb_to_linear(pbr_r.rgb);
        if (raw_mat) {
            rock_col = rock_pbr_lin;
        } else {
            float rock_luma = dot(rock_pbr_lin, vec3(0.2126, 0.7152, 0.0722));
            rock_pbr_lin = mix(rock_pbr_lin, vec3(rock_luma), 0.65) * vec3(1.32, 1.38, 1.48);
            rock_col = mix(rock_col, rock_pbr_lin * rock_cavity_mod, 0.85) * rock_macro_tint;
        }
        rock_rough = mix(rock_rough, clamp(pbr_no.a, 0.60, 0.85), 0.70);
        if (elev < water_level + 7.5) {
            float slate_w = 1.0 - smoothstep(water_level + 1.5, water_level + 7.5, elev);
            vec3 slate_c = pbr_alb_tex(vec3(uv_y * 1.4, 6.0), terrain_split_aniso).rgb;
            vec4 slate_no = pbr_no_tex(vec3(uv_y * 1.4, 6.0), terrain_split_aniso);
            vec3 slate_lin = srgb_to_linear(slate_c);
            rock_col = raw_mat
                ? mix(rock_col, slate_lin, slate_w * 0.78)
                : mix(rock_col, slate_lin * mix(0.45, 1.05, slate_no.b), slate_w * 0.78);
            rock_rough = mix(rock_rough, clamp(slate_no.a, 0.18, 0.55), slate_w * 0.80);
            rock_pbr_pert = mix(rock_pbr_pert, pbr_rg_to_world_pert(slate_no.rg, macro_n, tbn_t, tbn_b, 1.15), slate_w * 0.80);
            rock_ao = mix(rock_ao, slate_no.b, slate_w * 0.80);
        }
    }

    // Physical fresh snow: linear [0.88, 0.90, 0.92], roughness 0.80-0.92, f0 = 0.020.
    vec3 snow_col = mix(vec3(0.76, 0.80, 0.86), vec3(0.88, 0.90, 0.92), n_micro);
    vec2 snow_pbr_rg = vec2(0.5);
    float snow_ao = 0.92;
    float snow_rough = 0.86;
    if (w_snow > 0.005 && quad_snow) {
        vec4 pbr_sn = pbr_alb_tex(vec3(pom_xz * 0.12, 5.0), terrain_split_aniso);
        vec4 pbr_sn_no = pbr_no_tex(vec3(pom_xz * 0.12, 5.0), terrain_split_aniso);
        vec3 snow_lin = srgb_to_linear(pbr_sn.rgb);
        snow_col = raw_mat
            ? snow_lin
            : mix(snow_col, snow_lin * mix(0.84, 1.04, pbr_sn_no.b), 0.80);
        snow_pbr_rg = pbr_sn_no.rg;
        snow_ao = pbr_sn_no.b;
        snow_rough = clamp(mix(0.80, 0.92, pbr_sn_no.a), 0.80, 0.92);
    }
    float pebble_tex = n_mid;
    if (w_shore > 0.005 && quad_shore) {
        pebble_tex = fbm3(pom_xz * 1.4);
        if (near_fade > 0.01) {
            float pebble_hi = fbm3(pom_xz * 2.8) * 0.55 + noise2d(pom_xz * 7.5) * 0.45;
            pebble_tex = mix(pebble_tex, pebble_hi, near_fade);
        }
    }
    vec3 shingle_col = mix(vec3(0.11, 0.105, 0.098), vec3(0.24, 0.23, 0.21), pebble_tex);
    if (has_pbr_s && w_shore > 0.005) {
        vec3 sh_lin = srgb_to_linear(pbr_s.rgb);
        shingle_col = raw_mat ? sh_lin : mix(shingle_col, sh_lin * 1.05, 0.90);
    }

    // Layer height signals were computed with the biome weights above.
    vec3 albedo = dirt_col;
    vec3 pbr_pert = vec3(0.0);
    float pbr_ao = 0.88;
    float roughness = 0.82;
    float mat_f0 = 0.035;

    albedo = mix(albedo, grass_col, b_grass);
    pbr_pert = mix(pbr_pert, pbr_rg_to_world_pert(grass_pbr_rg, macro_n, tbn_t, tbn_b, 1.15), b_grass);
    pbr_ao = mix(pbr_ao, grass_ao, b_grass);
    roughness = mix(roughness, clamp(grass_rough, 0.85, 0.95), b_grass);
    mat_f0 = mix(mat_f0, 0.028, b_grass);

    albedo = mix(albedo, scree_col, b_scree);
    pbr_pert = mix(pbr_pert, pbr_rg_to_world_pert(scree_pbr_rg, macro_n, tbn_t, tbn_b, 1.25), b_scree);
    pbr_ao = mix(pbr_ao, scree_ao, b_scree);
    roughness = mix(roughness, scree_rough, b_scree);
    mat_f0 = mix(mat_f0, 0.040, b_scree);

    // Strengthen dark granite fractures, couloir crevices, and wind-scoured snow masks on high
    // alpine peaks (elev > 290 m) BEFORE blending rock into albedo so distant peaks stay sculpted.
    rock_col *= mix(1.0, mix(0.58, 1.06, pow(smoothstep(0.20, 0.78, couloir), 1.45) * cracks), alpine_mask);

    albedo = mix(albedo, rock_col, b_rock);
    pbr_pert = mix(pbr_pert, rock_pbr_pert, b_rock);
    pbr_ao = mix(pbr_ao, rock_ao, b_rock);
    roughness = mix(roughness, rock_rough, b_rock);
    mat_f0 = mix(mat_f0, rock_f0, b_rock);

    if (!raw_mat) {
        float ledge_lichen = b_rock * smoothstep(0.68, 0.88, macro_n.y) * smoothstep(0.45, 0.78, n_mid) * (1.0 - smoothstep(snow_line - 60.0, snow_line + 10.0, elev));
        albedo = mix(albedo, vec3(0.10, 0.16, 0.05), ledge_lichen * 0.42);
    }

    albedo = mix(albedo, snow_col, b_snow);
    pbr_pert = mix(pbr_pert, pbr_rg_to_world_pert(snow_pbr_rg, macro_n, tbn_t, tbn_b, 0.70), b_snow);
    pbr_ao = mix(pbr_ao, snow_ao, b_snow);
    roughness = mix(roughness, snow_rough, b_snow);
    mat_f0 = mix(mat_f0, 0.020, b_snow);

    // Shoreline shingle/pebbles band preserving 2K Poly Haven texture detail.
    float silt_mask = smoothstep(0.28, 0.72, n_macro * 0.65 + (1.0 - pebble_tex) * 0.35) * (1.0 - smoothstep(0.08, 0.22, slope));
    float stone_mask = smoothstep(0.55, 0.82, pebble_tex) * near_fade;
    vec3 shore_mix_col = raw_mat ? shingle_col : (shingle_col * mix(1.0, 0.72, silt_mask * 0.45));
    albedo = mix(albedo, shore_mix_col, b_shore * 0.90);
    pbr_pert = mix(pbr_pert, pbr_rg_to_world_pert(scree_pbr_rg, macro_n, tbn_t, tbn_b, 1.15), b_shore * 0.82);
    pbr_ao = mix(pbr_ao, scree_ao, b_shore * 0.82);
    roughness = mix(roughness, mix(scree_rough, 0.28, stone_mask * 0.65), b_shore * 0.82);

    float above_water = smoothstep(water_level - 0.35, water_level + 0.25, elev);
    float splash_wet = (1.0 - smoothstep(water_level + 0.05, water_level + 1.85, elev + shore_warp * 0.25)) * above_water;
    float submerged_dark = mix(0.62, 1.0, above_water);
    // Physical wetness darkening preserves underlying 2K pebble/rock detail (no flat grey paint-over).
    albedo *= submerged_dark * mix(1.0, 0.48, splash_wet);
    float kelp_mask = smoothstep(0.42, 0.78, n_mid);
    albedo = mix(albedo, vec3(0.022, 0.040, 0.026), kelp_mask * (1.0 - above_water) * 0.55);
    roughness = mix(0.84, roughness, above_water);
    roughness = mix(roughness, 0.18, splash_wet);
    mat_f0 = mix(mat_f0, 0.020, splash_wet);

    // Shallow shore puddles in flat depressions just above the waterline.
    float shore_puddle_zone = (1.0 - smoothstep(water_level + 0.3, water_level + 2.6, elev)) * above_water * (1.0 - smoothstep(0.06, 0.16, slope));
    float shore_puddle = 0.0;
    if (shore_puddle_zone > 0.0) {
        shore_puddle = smoothstep(0.50, 0.74, noise2d(v_world_pos.xz * 0.42 + vec2(1.7, 5.3))) * shore_puddle_zone;
    }
    albedo *= mix(1.0, 0.58, shore_puddle);
    roughness = mix(roughness, 0.05, shore_puddle);

    // 4 Seasons: Spring (0), Summer (1), Autumn (2), Winter (3) + Dynamic Wetness & Puddles.
    // TERRAIN_SEASONS=0 (low) skips both season grading and wetness/puddle grading.
    float snow_p = u_atmo.weather_and_season.z;
    float effective_snow = b_snow;
    if (terrain_seasons) {
        float season_f = u_atmo.weather_and_season.x;
        float wet = u_atmo.weather_and_season.w * above_water;
        float is_spring = clamp(1.0 - abs(season_f - 0.0), 0.0, 1.0);
        float is_autumn = clamp(1.0 - abs(season_f - 2.0), 0.0, 1.0);
        float is_winter = clamp(1.0 - abs(season_f - 3.0), 0.0, 1.0);

        float veg_mask = clamp(b_grass * (1.0 - b_snow) * above_water, 0.0, 1.0);
        albedo = mix(albedo, albedo * vec3(0.92, 1.18, 0.88), is_spring * veg_mask * 0.65);
        vec3 autumn_col = mix(vec3(0.14, 0.075, 0.022), vec3(0.19, 0.125, 0.032), n_macro);
        albedo = mix(albedo, autumn_col, is_autumn * veg_mask * (0.52 + 0.38 * n_mid));

        float melt_patch = 0.0;
        float melt_season = max(is_winter, snow_p * 0.62);
        if (melt_season > 0.0) {
            float melt_n = fbm3(v_world_pos.xz * 0.09) * 0.65 + n_mid * 0.35;
            melt_patch = smoothstep(0.28, 0.68, melt_n + (elev - water_level) * 0.008 - gully_mask * 0.18);
        }
        float season_snow = melt_season
            * smoothstep(0.34, 0.14, slope)
            * smoothstep(water_level + 1.0, water_level + 6.5, elev)
            * mix(1.0, melt_patch, near_fade * 0.75 + 0.25);
        albedo = mix(albedo, vec3(0.76, 0.81, 0.88), season_snow * 0.90);
        roughness = mix(roughness, 0.42, season_snow * 0.85);
        effective_snow = max(b_snow, season_snow);
    }

    if (!raw_mat) {
        // Multi-octave macro variation (@margoengine/materials: 40m / 10m / 2.5m, 4:2:1 weights).
        float mc_n = (noise2d(v_world_pos.xz * 0.025) * 4.0
            + noise2d(v_world_pos.xz * 0.10) * 2.0
            + noise2d(v_world_pos.xz * 0.40)) * (1.0 / 7.0) * 2.0 - 1.0;
        float mr_n = (noise2d(v_world_pos.xz * 0.025 + vec2(17.3, 9.1)) * 4.0
            + noise2d(v_world_pos.xz * 0.10 + vec2(5.7, 13.4)) * 2.0
            + noise2d(v_world_pos.xz * 0.40 + vec2(21.1, 3.8))) * (1.0 / 7.0) * 2.0 - 1.0;
        albedo *= (1.0 + 0.15 * mc_n);
        roughness = clamp(roughness + 0.10 * mr_n, 0.02, 1.0);
    }

    if (terrain_seasons) {
        float shore_wet = smoothstep(water_level + 1.6, water_level - 0.1, elev);
        float eff_wet = max(u_atmo.weather_and_season.w * above_water, shore_wet * 0.85);
        if (eff_wet > 0.005) {
            float wet_dry = eff_wet * (1.0 - effective_snow);
            float wet_share = 1.0 - (1.0 - 0.60) * (1.0 - exp(-3.0 * wet_dry)) / (1.0 - exp(-3.0));
            albedo *= wet_share;
            roughness = mix(roughness, roughness * 0.30, wet_dry * 0.88);
            mat_f0 = mix(mat_f0, 0.020, wet_dry * 0.75);
            float wet_snow = eff_wet * effective_snow;
            albedo = mix(albedo, vec3(0.60, 0.65, 0.68), wet_snow * 0.55);
            roughness = mix(roughness, 0.35, wet_snow * 0.75);
            float puddle_n = noise2d(v_world_pos.xz * 0.28 + vec2(3.1, 7.4));
            float puddle = smoothstep(0.48, 0.72, puddle_n) * (1.0 - smoothstep(0.05, 0.14, slope)) * wet_dry;
            albedo *= mix(1.0, 0.52, puddle);
            roughness = mix(roughness, 0.04, puddle);
        }
    }

    // Zero-tap 3D screen-space derivative bump mapping (dFdx/dFdy).
    float rock_hi = (near_fade > 0.01) ? (noise2d(pom_xz * 6.5) - 0.5) * 0.25 * near_fade : 0.0;
    float rock_relief = dip_band * 0.28 + geo_band * 0.22 + rock_hi + fracture * 0.44 + couloir * 0.22 + (micro_grain - 0.5) * 0.30 * near_fade;
    float turf_relief = mix(tuft * 0.45, turf_sample.a * 0.85 + tussock * 0.25, turf_mid_fade)
        + ((blade_grain - 0.5) * 0.20) * turf_near;
    float relief_h = mix(turf_relief, rock_relief, clamp(b_rock + b_scree * 0.65, 0.0, 1.0));
    relief_h = mix(relief_h, n_micro * 0.35, b_snow);
    float precip_lit = clamp(max(u_atmo.weather_and_season.y, u_atmo.weather_and_season.z), 0.0, 1.0);
    // Sharpen rock bump/grain under wet overcast conditions for crisp dark cliffs.
    float bump_scale = mix(mix(0.32, 0.58, turf_mid_fade), mix(1.25, 1.55, precip_lit), b_rock);
    bump_scale = mix(bump_scale, 0.65, b_scree);
    bump_scale = mix(bump_scale, 0.16, b_snow);
    bump_scale *= mix(0.55, 1.15, mid_fade);

    vec3 dpdx = dFdx(v_world_pos);
    vec3 dpdy = dFdy(v_world_pos);
    vec3 r1 = cross(dpdy, macro_n);
    vec3 r2 = cross(macro_n, dpdx);
    float det = dot(dpdx, r1);
    vec3 surf_grad = (abs(det) > 1e-6)
        ? (sign(det) * (dFdx(relief_h) * r1 + dFdy(relief_h) * r2) / max(abs(det), 1e-4))
        : vec3(0.0);
    // Clamp gradient magnitude to prevent grazing-angle fireflies
    float grad_len = length(surf_grad);
    if (grad_len > 2.4) {
        surf_grad *= 2.4 / grad_len;
    }
    float pbr_n_fade = raw_mat ? 1.0 : mix(0.78, 1.0, mid_fade);
    // Analytical 3D world-space geological strata + cross-fracture normal perturbation keeps
    // mid-ground peninsula and distant rock cliffs crisp past 1450 m.
    float far_rock_w = smoothstep(45.0, 260.0, dist) * clamp(b_rock + b_scree * 0.55, 0.0, 1.0) * (1.0 - b_snow * 0.85);
    float bed_p = (elev + v_world_pos.x * 0.14 - v_world_pos.z * 0.10) * 0.28;
    float frac_p = (v_world_pos.x * 0.09 + v_world_pos.z * 0.13 + elev * 0.06) * 0.34;
    float strata_dy = cos(bed_p) * 0.24;
    float frac_d = cos(frac_p) * 0.18;
    vec3 strata_n_pert = vec3(frac_d * 0.68, strata_dy, -frac_d * 0.73) * far_rock_w;
    vec3 n = raw_mat
        ? normalize(macro_n + pbr_pert)
        : normalize(macro_n + pbr_pert * pbr_n_fade + strata_n_pert - surf_grad * (bump_scale * 0.45));
    // Screen-space geometric specular AA to prevent shimmering/aliasing on distant rock normals.
    vec3 dndx = dFdx(n);
    vec3 dndy = dFdy(n);
    float geom_var = 0.5 * (dot(dndx, dndx) + dot(dndy, dndy));
    roughness = sqrt(clamp(roughness * roughness + min(geom_var, 0.25), 0.0016, 1.0));

    vec2 screen_uv = gl_FragCoord.xy / max(u_frame.resolution_and_time.xy, vec2(1.0));
    vec4 ao_bn = texture(u_ao, screen_uv);
    float gtao = ao_bn.a;
    vec3 bent_raw = ao_bn.rgb * 2.0 - 1.0;
    vec3 bent_n = (length(bent_raw) > 0.1) ? normalize(mix(n, normalize(bent_raw), 0.72)) : n;
    float slope_break = clamp(length(fwidth(macro_n)) * 6.5, 0.0, 0.35);
    float micro_ao = mix(mix(0.76, 0.68, b_rock), 1.0, smoothstep(0.18, 0.78, mix(tuft, couloir, b_rock))) * (1.0 - slope_break * (0.25 + 0.55 * b_rock));
    float ao = mix(0.42, 1.0, clamp(wear * 1.15, 0.0, 1.0)) * gtao * micro_ao * mix(0.45, 1.05, pbr_ao);

    // Direct sunlight (GGX Cook-Torrance) with CSM shadow (Sun by day, Moon by night) + terrain horizon map + moving cloud shadows.
    vec3 active_l = (l.y >= -0.02) ? l : normalize(-l);
    float shadow = sample_csm_shadow(v_world_pos, macro_n, active_l, dist);
    shadow *= pom_shadow * sample_terrain_horizon_vis(v_world_pos, active_l);
    if (active_l.y > 0.05) {
        float t_cloud = (2200.0 - v_world_pos.y) / active_l.y;
        float t_s = u_frame.resolution_and_time.z;
        vec2 proj_xz = v_world_pos.xz + active_l.xz * max(t_cloud, 0.0);
        vec2 uv_c1 = (proj_xz + vec2(t_s * 14.0, t_s * 6.0)) * (1.0 / 6500.0);
        vec2 uv_c2 = (proj_xz + vec2(t_s * 22.0, -t_s * 9.0)) * (1.0 / 3200.0);
        float c1 = texture(u_cloud_weather, uv_c1).r;
        float c2 = texture(u_cloud_weather, uv_c2).g;
        float cloud_cov = clamp(max(c1 * 0.88, c2 * 0.78) + u_atmo.radii_km.w * 0.55, 0.0, 1.0);
        float cloud_sh = smoothstep(0.30, 0.82, cloud_cov) * smoothstep(0.05, 0.16, active_l.y);
        shadow *= mix(1.0, 0.42, cloud_sh);
    }
    float r_cam = u_atmo.radii_km.x + max(v_world_pos.y * 0.001, 0.002);
    vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, l.y)).rgb;
    float sun_above = smoothstep(-0.02, 0.03, l.y);
    // Stronger valley/crevice ambient occlusion during overcast rain/snow.
    ao = clamp(ao, 0.02, 1.0);
    if (precip_lit > 0.0) {
        ao = pow(ao, mix(1.0, 1.65, precip_lit));
    }
    float sun_keep = mix(0.06, 0.14, clamp(snow_p, 0.0, 1.0));
    vec3 sun_radiance = sun_t * 10.2 * shadow * sun_above * mix(1.0, sun_keep, precip_lit);

    float n_dot_l = max(dot(n, l), 0.0);
    float n_dot_v = max(dot(n, v), 1e-4);
    vec3 h = normalize(l + v);
    float n_dot_h = max(dot(n, h), 0.0);
    float h_dot_v = max(dot(h, v), 0.0);

    vec3 f0 = vec3(mat_f0);
    vec3 fresnel = fresnel_schlick(h_dot_v, f0);
    float d = distribution_ggx(n_dot_h, roughness);
    float g_v = geometry_schlick(n_dot_v, roughness);
    float g = g_v * geometry_schlick(n_dot_l, roughness);
    vec3 spec = (d * g * fresnel) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    vec3 kd = (vec3(1.0) - fresnel);

    // Underwater seabed micro-relief: current sand ripples, cobbles & wet sheen.
    float depth_below = max(water_level - elev, 0.0);
    vec3 caustics_rgb = vec3(0.0);
    float caust_g = 0.0;
    bool cam_uw = ro.y < water_level;
    float caust_dist = 1.0 - smoothstep(22.0, 75.0, dist);
    if (terrain_underwater && depth_below > 0.01) {
        float flat_mask = 1.0 - smoothstep(0.25, 0.55, slope);
        float uw_det_fade = smoothstep(0.05, 0.8, depth_below) * (1.0 - smoothstep(18.0, 55.0, dist)) * flat_mask;
        if (uw_det_fade > 0.001) {
            float warp_s = noise2d(v_world_pos.xz * 0.22) * 3.2;
            float rip = sin(v_world_pos.x * 1.9 + v_world_pos.z * 0.85 + warp_s);
            float rip_dx = cos(v_world_pos.x * 1.9 + v_world_pos.z * 0.85 + warp_s) * 1.9;
            float rip_dz = cos(v_world_pos.x * 1.9 + v_world_pos.z * 0.85 + warp_s) * 0.85;
            vec2 cob_p = v_world_pos.xz * 1.6;
            float cob_x = noise2d(cob_p + vec2(0.08, 0.0)) - noise2d(cob_p);
            float cob_z = noise2d(cob_p + vec2(0.0, 0.08)) - noise2d(cob_p);
            n = normalize(n + vec3(rip_dx * 0.14 + cob_x * 0.9, 0.0, rip_dz * 0.14 + cob_z * 0.9) * uw_det_fade);
            n_dot_l = max(dot(n, l), 0.0);
            n_dot_v = max(dot(n, v), 1e-4);
            h = normalize(l + v);
            n_dot_h = max(dot(n, h), 0.0);
            float crest = rip * 0.5 + 0.5;
            albedo *= mix(0.64, 1.24, crest) * (1.0 - 0.14 * uw_det_fade) + vec3(0.025, 0.030, 0.024) * uw_det_fade * crest;
            // Subtle dark-olive algae/seagrass micro-patches on shallow sunlit slopes.
            float algae_n = noise2d(v_world_pos.xz * 0.35 + vec2(4.2, 8.1)) * noise2d(v_world_pos.xz * 1.15);
            float algae_mask = smoothstep(0.32, 0.62, algae_n) * (1.0 - smoothstep(6.0, 16.0, depth_below)) * flat_mask;
            albedo = mix(albedo, vec3(0.045, 0.062, 0.030), algae_mask * 0.48);
            roughness = mix(roughness, mix(0.26, 0.52, 1.0 - crest), uw_det_fade * 0.7);
            d = distribution_ggx(n_dot_h, roughness);
            g_v = geometry_schlick(n_dot_v, roughness);
            g = g_v * geometry_schlick(n_dot_l, roughness);
            spec = (d * g * fresnel) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
        }

        // Animated dual-layer chromatic sunlight & moonlight caustics on submerged lakebed.
        float t_uw = u_frame.resolution_and_time.z;
        vec2 c_uv1 = v_world_pos.xz * 0.46 + vec2(t_uw * 0.09, t_uw * 0.06);
        vec2 c_uv2 = v_world_pos.xz * 0.63 - vec2(t_uw * 0.07, -t_uw * 0.08);
        // c_g still feeds the point-light caustic modulation past 75 m; the two chroma-offset
        // pairs are multiplied by caust_dist == 0 there and can be skipped exactly.
        float c_g = pow(clamp(ridged_fbm3(c_uv1) * ridged_fbm3(c_uv2) * 1.54, 0.0, 1.0), 2.4);
        caust_g = c_g;
        if (caust_dist > 0.0) {
            vec2 chr = vec2(0.032, -0.021);
            float c_r = pow(clamp(ridged_fbm3(c_uv1 + chr) * ridged_fbm3(c_uv2 - chr) * 1.54, 0.0, 1.0), 2.4);
            float c_b = pow(clamp(ridged_fbm3(c_uv1 - chr) * ridged_fbm3(c_uv2 + chr) * 1.54, 0.0, 1.0), 2.4);
            caustics_rgb = vec3(c_r, c_g, c_b);
        }
    }

    vec3 direct = (kd * albedo * INV_PI + spec * mix(0.38, 1.0, above_water)) * sun_radiance * n_dot_l;
    if (terrain_underwater && depth_below > 0.01) {
        float c_boost = mix(0.38, 1.75, float(cam_uw));
        float c_atten = exp(-depth_below * 0.08) * max(n.y, 0.0) * shadow * caust_dist * c_boost;
        direct += (sun_t * vec3(1.02, 0.98, 0.84)) * caustics_rgb * (sun_above * c_atten);
        direct += vec3(0.24, 0.38, 0.62) * caustics_rgb * (smoothstep(0.05, -0.08, l.y) * max(-l.y, 0.0) * c_atten * 0.85);
    }

    // L2 Spherical Harmonics sky irradiance sampled with GTAO bent normal.
    float low_sun = smoothstep(0.35, 0.02, l.y) * sun_above;
    vec3 sky_up = sample_sky(vec3(0.0, 0.96, 0.0));
    vec3 sky_mid_sun = sample_sky(normalize(vec3(l.x, 0.40, l.z)));
    vec3 sky_irrad = fix_sky_sh ? eval_sky_sh(bent_n) : (eval_sky_sh(bent_n) * INV_PI);
    // Cool sky-blue daylight fill so shaded slopes stay readable without washing out contrast.
    sky_irrad += (sky_up * 0.18 + vec3(0.014, 0.026, 0.052)) * (sun_above * clamp(bent_n.y * 0.55 + 0.45, 0.22, 1.0));
    sky_irrad += (sky_up * 0.35 + vec3(0.018, 0.032, 0.068)) * (low_sun * clamp(bent_n.y * 0.5 + 0.5, 0.25, 1.0));
    if (precip_lit > 0.001) {
        float day_k = smoothstep(-0.08, 0.22, l.y);
        float overcast_hemi = clamp(n.y * 0.45 + 0.55, 0.35, 1.0);
        vec3 overcast_sky = vec3(0.36, 0.42, 0.48) * day_k * overcast_hemi;
        sky_irrad = mix(sky_irrad, overcast_sky, precip_lit * 0.84);
    }
    vec3 gtao_a = 2.0404 * albedo - 0.3324;
    vec3 gtao_b = -4.7951 * albedo + 0.6417;
    vec3 gtao_c = 2.7552 * albedo + 0.6903;
    vec3 ao_mb = gtao_poly(ao, gtao_a, gtao_b, gtao_c);
    vec3 ambient = albedo * sky_irrad * (0.76 * INV_PI) * ao_mb;

    // 1st-bounce sunlit slope/ground GI for shaded valley walls (warm indirect sunlight).
    float bounce_facing = clamp(dot(n, -vec3(l.x, -0.35, l.z)), 0.0, 1.0);
    ambient += albedo * sun_t * vec3(0.10, 0.088, 0.060)
        * bounce_facing * sun_above * mix(1.0, 0.15, precip_lit)
        * (1.0 - shadow * 0.55) * gtao_poly(gtao, gtao_a, gtao_b, gtao_c);

    float rim_grazing = pow(1.0 - n_dot_v, 3.2) * smoothstep(-0.25, 0.85, dot(v, -l));
    vec3 rim_light = (sky_mid_sun * 0.35 * mix(0.20, 1.0, shadow) + sun_t * 0.35 * shadow)
        * rim_grazing * (0.10 + 0.28 * low_sun) * sun_above * (0.35 + 0.65 * b_grass) * ao;
    direct += rim_light;

    // Gentle cool blue-silver moonlight after sunset so night ridges stay readable.
    vec3 moon_dir = normalize(-l);
    float moon_weight = smoothstep(0.05, -0.08, l.y) * max(moon_dir.y, 0.0);
    float night = smoothstep(0.04, -0.14, l.y);
    if (moon_weight > 0.001) {
        float m_ndl = max(dot(n, moon_dir), 0.0);
        vec3 moon_radiance = vec3(0.18, 0.24, 0.40) * moon_weight * shadow;
        vec3 mh = normalize(moon_dir + v);
        float m_ndh = max(dot(n, mh), 0.0);
        float m_hdv = max(dot(mh, v), 0.0);
        vec3 m_fresnel = fresnel_schlick(m_hdv, f0);
        float m_d = distribution_ggx(m_ndh, roughness);
        float m_g = g_v * geometry_schlick(m_ndl, roughness);
        vec3 m_spec = (m_d * m_g * m_fresnel) / max(4.0 * n_dot_v * m_ndl, 1e-4);
        vec3 m_kd = vec3(1.0) - m_fresnel;
        direct += (m_kd * albedo * INV_PI + m_spec) * moon_radiance * m_ndl;
        ambient += albedo * vec3(0.020, 0.030, 0.056) * moon_weight * INV_PI * ao;
    }

    vec3 color = direct + ambient;

    // External dynamic HDR point lights (GGX diffuse + specular).
    if (terrain_point_lights) {
        for (int pli = 0; pli < MAX_POINT_LIGHTS; pli++) {
            vec4 col_int = u_shadow.point_lights_col_int[pli];
            if (col_int.w <= 0.001) continue;
            vec4 pos_rad = u_shadow.point_lights_pos_rad[pli];
            vec3 to_l = pos_rad.xyz - v_world_pos;
            float d2 = dot(to_l, to_l);
            float rad = max(pos_rad.w, 0.1);
            if (d2 >= rad * rad) continue;
            float d = sqrt(d2);
            vec3 pl = to_l / max(d, 1e-4);
            float win = clamp(1.0 - pow(d / rad, 4.0), 0.0, 1.0);
            float att = (win * win) / (d2 + 1.0);
            float p_ndl = max(dot(n, pl), 0.0);
            if (p_ndl <= 0.001) continue;
            vec3 ph = normalize(pl + v);
            float p_ndh = max(dot(n, ph), 0.0);
            float p_hdv = max(dot(ph, v), 0.0);
            vec3 p_f = fresnel_schlick(p_hdv, f0);
            float p_d = distribution_ggx(p_ndh, roughness);
            float p_g = g_v * geometry_schlick(p_ndl, roughness);
            vec3 p_spec = (p_d * p_g * p_f) / max(4.0 * n_dot_v * p_ndl, 1e-4);
            vec3 p_kd = vec3(1.0) - p_f;
            float uw_caust_mod = (depth_below > 0.01) ? (0.82 + 0.36 * caust_g) : 1.0;
            color += (p_kd * albedo * INV_PI + p_spec * mix(0.55, 1.0, above_water)) * (col_int.rgb * col_int.w * att * uw_caust_mod) * p_ndl * ao;
        }
    }

    if (terrain_underwater && ro.y < water_level) {
        vec3 uw_trans = exp(-dist * vec3(0.046, 0.016, 0.010));
        float uw_light = clamp(max(l.y, 0.0) * 2.0, 0.0, 1.0) * sun_above + 0.08 * moon_weight + 0.018;
        float fwd_sun = pow(max(dot(-v, l), 0.0), 3.0) * sun_above;
        float fwd_moon = pow(max(dot(-v, moon_dir), 0.0), 3.0) * moon_weight;
        vec3 day_uw_fog = mix(vec3(0.006, 0.028, 0.050), vec3(0.016, 0.072, 0.098), clamp(-v.y * 0.5 + 0.5, 0.0, 1.0))
            + vec3(0.020, 0.068, 0.082) * fwd_sun;
        vec3 night_uw_fog = mix(vec3(0.008, 0.018, 0.048), vec3(0.016, 0.036, 0.082), clamp(-v.y * 0.5 + 0.5, 0.0, 1.0))
            + vec3(0.022, 0.045, 0.092) * fwd_moon;
        vec3 uw_fog = mix(day_uw_fog, night_uw_fog, night) * uw_light;
        color = color * uw_trans + uw_fog * (vec3(1.0) - uw_trans);
    } else {
        // Froxel volumetric fog (CSM god-rays + Mie scattering).
        float froxel_z = clamp(log(max(dist, FROXEL_NEAR) / FROXEL_NEAR) / log(FROXEL_FAR / FROXEL_NEAR), 0.0, 1.0);
        vec4 fog_vol = texture(u_froxel_fog, vec3(screen_uv, froxel_z));
        color = color * fog_vol.a + fog_vol.rgb;

        // Physical aerial perspective so distant mountains separate into layered alpine silhouettes.
        float fog_vis = clamp(u_atmo.tuning_a.x, 0.0, 1.5);
        float rain_f = clamp(u_atmo.weather_and_season.y, 0.0, 1.0);
        float snow_f = clamp(u_atmo.weather_and_season.z, 0.0, 1.0);
        float precip = max(rain_f, snow_f);
        float alt_att = exp(-max(v_world_pos.y - u_terrain.detail_params.w, 0.0) * mix(0.0014, 0.0009, precip));
        float fade_start = mix(480.0, 240.0, precip);
        float fade_rate = mix(0.00048, 0.00052, precip);
        float far_fade = clamp(1.0 - exp(-max(dist - fade_start, 0.0) * fade_rate * alt_att), 0.0, mix(0.68, 0.88, precip)) * fog_vis;
        vec3 view_dir = -v;
        vec3 horizon = sample_sky(normalize(vec3(view_dir.x, max(view_dir.y, 0.025), view_dir.z)));
        horizon = mix(horizon, horizon * vec3(0.86, 0.94, 1.08), 0.35 * (1.0 - precip));
        vec3 horizon_cool = sample_sky(normalize(vec3(-l.x, 0.42, -l.z)));
        float sun_backlit_sh = smoothstep(0.10, 0.92, dot(view_dir, l)) * (1.0 - shadow) * sun_above * (1.0 - precip);
        horizon = mix(horizon, horizon_cool, sun_backlit_sh * 0.88);
        horizon += sun_t * pow(max(dot(view_dir, l), 0.0), 6.0) * 0.06 * sun_above * (1.0 - precip) * shadow;
        horizon += vec3(0.007, 0.012, 0.026) * night;
        if (precip > 0.001) {
            float day_k = smoothstep(-0.08, 0.22, l.y);
            vec3 fog_day = mix(vec3(0.32, 0.37, 0.43), vec3(0.24, 0.28, 0.34), smoothstep(0.0, 0.2, rain_f));
            vec3 fog_night = vec3(0.015, 0.020, 0.030);
            vec3 w_fog_col = mix(fog_night, fog_day, day_k);
            horizon = mix(horizon, w_fog_col, precip * 0.78);
        }
        color = mix(color, horizon, far_fade);
    }

    int dbg = dbg_flags & 255;
    if (dbg == 1) {
        color = albedo;
    } else if (dbg == 2) {
        color = n * 0.5 + 0.5;
    } else if (dbg == 3) {
        color = vec3(roughness);
    } else if (dbg == 4) {
        color = vec3(ao);
    } else if (dbg == 5) {
        color = vec3(wear, gully_mask, ridge_mask);
    }

    o_hdr_color = vec4(max(color, vec3(0.0)), 1.0);
}
