#version 460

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
    const float dists[8] = float[8](24.0, 55.0, 110.0, 210.0, 380.0, 650.0, 1050.0, 1600.0);
    for (int i = 0; i < 8; i++) {
        float d = dists[i];
        vec2 p = world_pos.xz + dir_xz * d;
        vec2 huv = clamp(p / world_size + 0.5, vec2(0.0), vec2(1.0));
        float h = texture(u_heightmap, huv).r;
        float tan_h = (h - world_pos.y) / d;
        max_tan = max(max_tan, tan_h);
    }
    return smoothstep(-0.04, 0.04, sun_tan - max_tan);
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

float noise2d(vec2 p) {
    return texture(u_noise_lut, p * 0.03125).b;
}

float fbm3(vec2 p) {
    return texture(u_noise_lut, p * 0.125).r;
}

// Anisotropic 3-octave ridged noise for natural diagonal granite ledges & fractures.
float ridged_fbm3(vec2 p) {
    return texture(u_noise_lut, p * 0.125).g;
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

vec3 pbr_rg_to_world_pert(vec2 rg, vec3 macro_n, float strength) {
    // Reoriented Normal Mapping (RNM) in tangent space, transformed into world space.
    vec2 xy = (rg * 2.0 - 1.0) * strength;
    vec3 n1 = vec3(0.0, 0.0, 1.0);
    vec3 n2 = normalize(vec3(xy, 1.0));
    vec3 t_rnm = n1 + vec3(0.0, 0.0, 1.0);
    vec3 u_rnm = n2 * vec3(-1.0, -1.0, 1.0);
    vec3 rnm = normalize(t_rnm * (dot(t_rnm, u_rnm) / max(t_rnm.z, 1e-4)) - u_rnm);

    vec3 T = normalize(vec3(1.0, 0.0, 0.0) - macro_n * macro_n.x);
    vec3 B = cross(macro_n, T);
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
    vec3 k = vec3(clamp(r, 0.001, 0.999));
    vec3 lo = 0.5 * pow(2.0 * clamp(x, 0.0, 0.5), log(1.0 - k) / log(0.5));
    vec3 hi = 1.0 - 0.5 * pow(2.0 * (1.0 - clamp(x, 0.5, 1.0)), log(1.0 - k) / log(0.5));
    return mix(lo, hi, step(vec3(0.5), x));
}

// Mikkelsen (JCGT 2022) Practical Real-Time Hex-Tiling with per-hex rotation,
// luminance contrast weighting, Gain3 S-curve blending, and linear normal blending.
void sample_hex_pbr(vec2 uv, float layer, bool use_hex, out vec4 out_alb, out vec4 out_no) {
    vec2 ddx = dFdx(uv);
    vec2 ddy = dFdy(uv);
    if (!use_hex) {
        out_alb = textureGrad(u_pbr_albedo, vec3(uv, layer), ddx, ddy);
        out_no = textureGrad(u_pbr_norm_orm, vec3(uv, layer), ddx, ddy);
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

    vec4 a1 = textureGrad(u_pbr_albedo, vec3(uv1, layer), r1 * ddx, r1 * ddy);
    vec4 a2 = textureGrad(u_pbr_albedo, vec3(uv2, layer), r2 * ddx, r2 * ddy);
    vec4 a3 = textureGrad(u_pbr_albedo, vec3(uv3, layer), r3 * ddx, r3 * ddy);

    vec4 no1 = textureGrad(u_pbr_norm_orm, vec3(uv1, layer), r1 * ddx, r1 * ddy);
    vec4 no2 = textureGrad(u_pbr_norm_orm, vec3(uv2, layer), r2 * ddx, r2 * ddy);
    vec4 no3 = textureGrad(u_pbr_norm_orm, vec3(uv3, layer), r3 * ddx, r3 * ddy);

    // Luminance contrast weighting + Gain3 S-curve for albedo/AO/roughness.
    const vec3 Lw = vec3(0.2126, 0.7152, 0.0722);
    vec3 lum = vec3(dot(a1.rgb, Lw), dot(a2.rgb, Lw), dot(a3.rgb, Lw));
    vec3 dw = mix(vec3(1.0), lum, 0.6);
    vec3 wp = dw * pow(max(w, vec3(0.0)), vec3(7.0));
    wp /= max(wp.x + wp.y + wp.z, 1e-5);
    vec3 w_s = gain3(wp, 0.75);
    w_s /= max(w_s.x + w_s.y + w_s.z, 1e-5);

    out_alb = a1 * w_s.x + a2 * w_s.y + a3 * w_s.z;

    // Linear weights (r=0.5) for inverse-rotated tangent normals; S-curve weights for AO/roughness.
    vec2 n1 = transpose(r1) * (no1.rg * 2.0 - 1.0);
    vec2 n2 = transpose(r2) * (no2.rg * 2.0 - 1.0);
    vec2 n3 = transpose(r3) * (no3.rg * 2.0 - 1.0);
    vec2 n_blend = n1 * wp.x + n2 * wp.y + n3 * wp.z;
    vec2 ao_r = no1.ba * w_s.x + no2.ba * w_s.y + no3.ba * w_s.z;
    out_no = vec4(n_blend * 0.5 + 0.5, ao_r);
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
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec2 vogel_disk(int i, int count, float rot_rad) {
    float r = sqrt((float(i) + 0.5) / float(count));
    float theta = float(i) * 2.3999632 + rot_rad;
    return vec2(cos(theta), sin(theta)) * r;
}

vec3 gtao_multi_bounce(float vis, vec3 albedo) {
    vec3 a = 2.0404 * albedo - 0.3324;
    vec3 b = -4.7951 * albedo + 0.6417;
    vec3 c = 2.7552 * albedo + 0.6903;
    float v = clamp(vis, 0.0, 1.0);
    return max(vec3(v), ((v * a + b) * v + c) * v);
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

    // PCSS blocker search on cascades 0 & 1 (standard 0..1 depth: stored < ndc.z - slope_bias is a blocker).
    float pen_px = 1.6;
    if (cascade <= 1) {
        float search_r = ((cascade == 0) ? 4.5 : 2.8) * inv_map_size;
        float blocker_sum = 0.0;
        int blockers = 0;
        for (int i = 0; i < 6; i++) {
            vec2 suv = clamp(uv + vogel_disk(i, 6, rot_rad) * search_r, vec2(0.0), vec2(1.0));
            float stored = texture(u_csm_array, vec3(suv, float(cascade))).r;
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
        vec2 suv = clamp(uv + vogel_disk(i, taps, rot_rad) * texel, vec2(0.0), vec2(1.0));
        float stored = texture(u_csm_array, vec3(suv, float(cascade))).r;
        lit += (ndc.z - slope_bias <= stored) ? 1.0 : 0.0;
    }
    return lit / float(taps);
}

void main() {
    vec3 ro = u_frame.camera_pos_and_near.xyz;
    vec3 to_cam = ro - v_world_pos;
    float dist = length(to_cam);
    vec3 v = to_cam / max(dist, 1e-4);
    vec3 l = normalize(u_frame.sun_dir_and_intensity.xyz);

    vec4 nw = texture(u_normal_wear, v_uv);
    vec3 macro_n = normalize(nw.xyz);
    float wear = nw.w;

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
    if (pom_fade * pom_surface_mask > 0.02) {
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
        float denom = max(after_diff - prev_diff, 1e-4);
        float w_interp = clamp(after_diff / denom, 0.0, 1.0);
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
    blend_w = pow(blend_w, vec3(4.0));
    blend_w /= max(blend_w.x + blend_w.y + blend_w.z, 1e-4);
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

    // Dual-scale anti-tiled 512x512 Nordic turf detail (gated to grass & distance).
    float turf_mid_fade = 1.0 - smoothstep(120.0, 580.0, dist);
    const mat2 ROT37 = mat2(0.7986355, -0.6018150, 0.6018150, 0.7986355);
    vec4 turf_sample = vec4(0.35, 0.42, 0.22, 0.5);

    // Natural Nordic mossy-green tundra palette (linear albedo).
    vec3 moss_dark = vec3(0.024, 0.052, 0.017);
    vec3 muted_turf = vec3(0.054, 0.088, 0.028);
    vec3 rusty_heather = vec3(0.082, 0.084, 0.032);
    vec3 forest_duff = vec3(0.028, 0.044, 0.018);
    vec3 grass_col = moss_dark;
    vec2 grass_pbr_rg = vec2(0.5);
    float grass_ao = 0.85;
    float grass_rough = 0.88;
    if (q_grass > 0.01) {
        vec4 turf_no = vec4(0.5, 0.5, 0.85, 0.88);
        if (turf_mid_fade > 0.01) {
            vec4 turf_mid_s = (near_fade < 0.99)
                ? texture(u_pbr_albedo, vec3((ROT37 * pom_xz) * 0.052, 1.0))
                : vec4(0.0);
            vec4 turf_mid_no = (near_fade < 0.99)
                ? texture(u_pbr_norm_orm, vec3((ROT37 * pom_xz) * 0.052, 1.0))
                : vec4(0.5, 0.5, 0.85, 0.88);
            vec4 turf_near_s = turf_mid_s;
            vec4 turf_near_no = turf_mid_no;
            if (near_fade > 0.01) {
                vec4 turf_a = texture(u_pbr_albedo, vec3(pom_xz * 0.44, 1.0));
                vec4 turf_a_no = texture(u_pbr_norm_orm, vec3(pom_xz * 0.44, 1.0));
                if (turf_near > 0.01) {
                    vec4 turf_b = texture(u_pbr_albedo, vec3((ROT37 * pom_xz) * 0.36, 1.0));
                    vec4 turf_b_no = texture(u_pbr_norm_orm, vec3((ROT37 * pom_xz) * 0.36, 1.0));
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
        vec3 turf_lin = turf_sample.rgb * turf_sample.rgb;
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
            vec3 h_col = texture(u_pbr_albedo, vec3(pom_xz * 0.22, 7.0)).rgb;
            vec4 h_no = texture(u_pbr_norm_orm, vec3(pom_xz * 0.22, 7.0));
            float hw = smoothstep(0.30, 0.85, tundra_t) * turf_mid_fade;
            grass_col = mix(grass_col, h_col * h_col, hw * 0.45);
            grass_pbr_rg = mix(grass_pbr_rg, h_no.rg, hw * 0.50);
            grass_ao = mix(grass_ao, h_no.b, hw * 0.50);
            grass_rough = mix(grass_rough, clamp(h_no.a, 0.65, 0.96), hw * 0.50);
        }
        // Blend true linear PBR ground albedo so grey pebbles, damp humus, lichen, and needles keep authentic colors.
        vec3 turf_true = turf_lin * mix(0.76, 1.24, flow_n) * mix(vec3(1.0), vec3(1.06, 0.98, 0.90), tundra_t * 0.45);
        grass_col = mix(grass_col, turf_true, turf_mid_fade * mix(0.45, 0.92, near_fade));
        // Ground spruce groves with conifer forest floor (layer 4) matching scatter.comp.
        float grove_m = fbm3(v_world_pos.xz * 0.030);
        float forest_zone = smoothstep(0.32, 0.66, grove_m)
            * (1.0 - smoothstep(265.0, 310.0, elev))
            * smoothstep(water_level + 2.8, water_level + 6.5, elev)
            * (1.0 - smoothstep(0.28, 0.42, slope))
            * (1.0 - smoothstep(0.54, 0.70, wear));
        vec3 duff_col = forest_duff * mix(0.75, 1.25, turf_sample.a);
        if (forest_zone > 0.04 && turf_mid_fade > 0.01) {
            vec3 ff = texture(u_pbr_albedo, vec3(pom_xz * 0.34, 4.0)).rgb;
            vec4 ff_no = texture(u_pbr_norm_orm, vec3(pom_xz * 0.34, 4.0));
            duff_col = mix(duff_col, ff * ff, turf_mid_fade * 0.82);
            float ffw = forest_zone * turf_mid_fade * 0.65;
            grass_pbr_rg = mix(grass_pbr_rg, ff_no.rg, ffw);
            grass_ao = mix(grass_ao, ff_no.b, ffw);
            grass_rough = mix(grass_rough, clamp(ff_no.a, 0.65, 0.96), ffw);
        }
        grass_col = mix(grass_col, duff_col, forest_zone * 0.42);
        if (turf_near > 0.01) {
            tussock = fbm3(pom_xz * 1.85) * 0.58 + ridged_fbm3(pom_xz * 3.4) * 0.42;
            blade_grain = noise2d(pom_xz * vec2(11.5, 16.5)) * 0.55
                + noise2d(pom_xz * vec2(26.0, 19.0)) * 0.45;
            float turf_contrast = mix(0.84, 1.18, tussock * 0.58 + blade_grain * 0.42);
            // Wet moss/grass variation + damp dark mud pockets + fallen pine/shrub litter.
            float moss_var = fbm3(pom_xz * 0.62 + vec2(4.7, 2.3));
            vec3 wet_moss = vec3(0.020, 0.048, 0.022);
            vec3 mud_col = vec3(0.032, 0.026, 0.020);
            vec3 litter_col = vec3(0.058, 0.038, 0.020);
            float mud_mask = (1.0 - smoothstep(0.18, 0.40, tussock)) * smoothstep(0.42, 0.78, gully_mask + (1.0 - moss_var) * 0.45) * 0.48;
            float litter_mask = smoothstep(0.56, 0.84, noise2d(pom_xz * 2.4 + vec2(9.1, 3.7))) * (0.18 + forest_zone * 0.36);
            vec3 detailed_grass = mix(grass_col * turf_contrast, wet_moss, smoothstep(0.35, 0.75, moss_var) * 0.28);
            detailed_grass = mix(detailed_grass, litter_col, litter_mask * 0.42);
            detailed_grass = mix(detailed_grass, mud_col, mud_mask);
            grass_col = mix(grass_col, detailed_grass, turf_near * 0.78);
            grass_rough = mix(grass_rough, 0.38, mud_mask * turf_near * 0.65);
        }
    }

    vec3 dirt_col = mix(vec3(0.048, 0.064, 0.030), vec3(0.082, 0.098, 0.046), n_mid);
    vec3 scree_col = mix(vec3(0.145, 0.138, 0.125), vec3(0.275, 0.262, 0.240), gravel_tex);
    vec4 pbr_s = vec4(0.5);
    vec2 scree_pbr_rg = vec2(0.5);
    float scree_ao = 0.82;
    float scree_rough = 0.78;
    bool has_pbr_s = (q_shore > 0.01 || slope > 0.14);
    if (has_pbr_s) {
        vec4 pbr_s_no;
        sample_hex_pbr(pom_xz * 0.24, 2.0, dist < 320.0, pbr_s, pbr_s_no);
        float scree_macro = mix(0.84, 1.16, fbm3(v_world_pos.xz * 0.018));
        scree_col = mix(scree_col, (pbr_s.rgb * pbr_s.rgb) * 1.15, 0.70) * scree_macro;
        scree_pbr_rg = pbr_s_no.rg;
        scree_ao = pbr_s_no.b;
        scree_rough = clamp(pbr_s_no.a, 0.45, 0.90);
    }

    float dip_band = ridged_fbm3(vec2(v_world_pos.y * 0.07 + pom_xz.x * 0.04 + n_macro * 2.4, pom_xz.y * 0.06));
    vec3 rock_dark = vec3(0.018, 0.020, 0.025);
    vec3 rock_light = vec3(0.285, 0.280, 0.268);
    vec3 rock_col = mix(rock_dark, rock_light, strata * mix(0.65, 1.15, micro_grain))
        * mix(0.68, 1.18, dip_band)
        * mix(0.32, 1.0, pow(smoothstep(0.18, 0.76, couloir), 1.35))
        * mix(0.50, 1.0, cracks)
        * mix(1.0, 1.20, ridge_mask);
    vec3 rock_pbr_pert = vec3(0.0);
    float rock_ao = 0.80;
    float rock_rough = 0.64;
    if (q_rock > 0.01 || slope > 0.16) {
        vec2 uv_y = pom_xz * 0.085;
        vec2 uv_x = v_world_pos.zy * 0.085;
        vec2 uv_z = v_world_pos.xy * 0.085;
        vec4 r_x = vec4(0.0);
        vec4 r_y = vec4(0.0);
        vec4 r_z = vec4(0.0);
        vec4 pbr_no_x = vec4(0.5, 0.5, 0.8, 0.64);
        vec4 pbr_no_y = vec4(0.5, 0.5, 0.8, 0.64);
        vec4 pbr_no_z = vec4(0.5, 0.5, 0.8, 0.64);
        if (blend_w.x > 0.05) {
            sample_hex_pbr(uv_x, 0.0, dist < 380.0 && blend_w.x > 0.22, r_x, pbr_no_x);
        }
        if (blend_w.y > 0.05) {
            sample_hex_pbr(uv_y, 0.0, dist < 380.0 && blend_w.y > 0.22, r_y, pbr_no_y);
        }
        if (blend_w.z > 0.05) {
            sample_hex_pbr(uv_z, 0.0, dist < 380.0 && blend_w.z > 0.22, r_z, pbr_no_z);
        }
        vec4 pbr_r = r_x * blend_w.x + r_y * blend_w.y + r_z * blend_w.z;
        vec4 pbr_no = pbr_no_x * blend_w.x + pbr_no_y * blend_w.y + pbr_no_z * blend_w.z;
        vec2 nx2 = pbr_no_x.rg * 2.0 - 1.0;
        vec2 ny2 = pbr_no_y.rg * 2.0 - 1.0;
        vec2 nz2 = pbr_no_z.rg * 2.0 - 1.0;
        rock_pbr_pert = (vec3(0.0, nx2.y, nx2.x) * blend_w.x
            + vec3(ny2.x, 0.0, ny2.y) * blend_w.y
            + vec3(nz2.x, nz2.y, 0.0) * blend_w.z) * 1.35;
        rock_ao = pbr_no.b;
        float iron_stain = fbm3(v_world_pos.xz * 0.011 + vec2(v_world_pos.y * 0.008));
        vec3 rock_macro_tint = mix(vec3(0.90, 0.94, 1.04), vec3(1.10, 0.99, 0.88), iron_stain);
        rock_col = mix(rock_col, (pbr_r.rgb * pbr_r.rgb) * mix(0.35, 1.15, pbr_no.b), 0.62) * rock_macro_tint;
        rock_rough = mix(0.64, clamp(pbr_no.a, 0.35, 0.96), 0.72);
        if (elev < water_level + 7.5) {
            float slate_w = 1.0 - smoothstep(water_level + 1.5, water_level + 7.5, elev);
            vec3 slate_c = texture(u_pbr_albedo, vec3(uv_y * 1.4, 6.0)).rgb;
            vec4 slate_no = texture(u_pbr_norm_orm, vec3(uv_y * 1.4, 6.0));
            rock_col = mix(rock_col, (slate_c * slate_c) * mix(0.45, 1.05, slate_no.b), slate_w * 0.78);
            rock_rough = mix(rock_rough, clamp(slate_no.a, 0.18, 0.55), slate_w * 0.80);
            rock_pbr_pert = mix(rock_pbr_pert, pbr_rg_to_world_pert(slate_no.rg, macro_n, 1.15), slate_w * 0.80);
            rock_ao = mix(rock_ao, slate_no.b, slate_w * 0.80);
        }
    }

    vec3 snow_col = mix(vec3(0.76, 0.82, 0.90), vec3(0.96, 0.97, 0.99), n_micro);
    vec2 snow_pbr_rg = vec2(0.5);
    float snow_ao = 0.92;
    float snow_rough = 0.36;
    if (q_snow > 0.01) {
        vec4 pbr_sn = texture(u_pbr_albedo, vec3(pom_xz * 0.12, 5.0));
        vec4 pbr_sn_no = texture(u_pbr_norm_orm, vec3(pom_xz * 0.12, 5.0));
        snow_col = mix(snow_col, (pbr_sn.rgb * pbr_sn.rgb) * mix(0.72, 1.08, pbr_sn_no.b), 0.68);
        snow_pbr_rg = pbr_sn_no.rg;
        snow_ao = pbr_sn_no.b;
        snow_rough = clamp(pbr_sn_no.a, 0.22, 0.48);
    }
    float pebble_tex = n_mid;
    if (q_shore > 0.01) {
        pebble_tex = fbm3(pom_xz * 1.4);
        if (near_fade > 0.01) {
            float pebble_hi = fbm3(pom_xz * 2.8) * 0.55 + noise2d(pom_xz * 7.5) * 0.45;
            pebble_tex = mix(pebble_tex, pebble_hi, near_fade);
        }
    }
    vec3 shingle_col = mix(vec3(0.11, 0.105, 0.098), vec3(0.24, 0.23, 0.21), pebble_tex);
    if (has_pbr_s && q_shore > 0.01) {
        shingle_col = mix(shingle_col, (pbr_s.rgb * pbr_s.rgb) * 1.05, 0.72);
    }

    // Biome weights fed into height-blending for crisp natural boundaries.
    float w_grass = (1.0 - smoothstep(grass_line - 55.0, grass_line + 40.0, elev + (n_macro - 0.5) * 42.0))
        * (1.0 - smoothstep(0.18, 0.43, slope + (ridge_mask - 0.35) * 0.18));
    float w_scree = clamp((gully_mask * 0.85 + smoothstep(0.22, 0.42, slope) * (1.0 - smoothstep(water_level + 1.0, water_level + 32.0, elev)) * 0.65) * smoothstep(0.10, 0.30, slope) * (1.0 - smoothstep(0.42, 0.60, slope)), 0.0, 1.0);
    float outcrop = smoothstep(0.58, 0.78, fbm3(v_world_pos.xz * 0.065 + vec2(n_macro * 1.2, n_mid * 0.4)) + slope * 0.55 + ridge_mask * 0.25);
    float low_rock_bias = 0.06 * (1.0 - smoothstep(grass_line - 60.0, grass_line + 20.0, elev));
    float w_rock = clamp(
        smoothstep(rock_slope + low_rock_bias - 0.08, rock_slope + low_rock_bias + 0.14, slope + (wear - 0.5) * 0.28)
        + ridge_mask * 0.38 * smoothstep(grass_line - 90.0, snow_line + 40.0, elev)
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

    // Layer height signals for crisp height-blending.
    float h_dirt = n_mid * 0.35;
    float h_grass = n_mid * 0.45 + n_micro * 0.25;
    float h_scree = gravel_tex * 0.55;
    float h_rock = strata * 0.55 + cracks * 0.45;
    float h_snow = n_micro * 0.35 + (1.0 - strata) * 0.20 + gully_mask * 0.25;

    vec3 albedo = dirt_col;
    vec3 pbr_pert = vec3(0.0);
    float pbr_ao = 0.88;
    float roughness = 0.90;

    float b_grass = height_blend_factor(1.0 - w_grass, h_dirt, w_grass, h_grass, 0.08);
    albedo = mix(albedo, grass_col, b_grass);
    pbr_pert = mix(pbr_pert, pbr_rg_to_world_pert(grass_pbr_rg, macro_n, 1.15), b_grass);
    pbr_ao = mix(pbr_ao, grass_ao, b_grass);
    roughness = mix(roughness, grass_rough, b_grass);

    float b_scree = height_blend_factor(1.0 - w_scree, h_grass, w_scree, h_scree, 0.07);
    albedo = mix(albedo, scree_col, b_scree);
    pbr_pert = mix(pbr_pert, pbr_rg_to_world_pert(scree_pbr_rg, macro_n, 1.25), b_scree);
    pbr_ao = mix(pbr_ao, scree_ao, b_scree);
    roughness = mix(roughness, scree_rough, b_scree);

    float b_rock = height_blend_factor(1.0 - w_rock, h_scree, w_rock, h_rock, 0.07);
    albedo = mix(albedo, rock_col, b_rock);
    pbr_pert = mix(pbr_pert, rock_pbr_pert, b_rock);
    pbr_ao = mix(pbr_ao, rock_ao, b_rock);
    roughness = mix(roughness, rock_rough, b_rock);

    float ledge_lichen = b_rock * smoothstep(0.68, 0.88, macro_n.y) * smoothstep(0.45, 0.78, n_mid) * (1.0 - smoothstep(snow_line - 60.0, snow_line + 10.0, elev));
    albedo = mix(albedo, vec3(0.072, 0.088, 0.042), ledge_lichen * 0.45);

    // Strengthen dark granite fractures, couloir crevices, and wind-scoured snow masks on high
    // alpine peaks (elev > 290 m) BEFORE aerial/froxel fog so distant peaks stay sculpted.
    float alpine_mask = smoothstep(290.0, 410.0, elev);
    float alpine_scour = smoothstep(0.30, 0.74, couloir * 0.65 + (1.0 - gully_mask) * 0.35);
    rock_col *= mix(1.0, mix(0.58, 1.06, pow(smoothstep(0.20, 0.78, couloir), 1.45) * cracks), alpine_mask);
    float b_snow = height_blend_factor(1.0 - w_snow, h_rock, w_snow, h_snow, 0.025)
        * mix(1.0, mix(1.0, 0.62, alpine_scour * smoothstep(0.18, 0.42, slope)), alpine_mask);
    albedo = mix(albedo, snow_col, b_snow);
    pbr_pert = mix(pbr_pert, pbr_rg_to_world_pert(snow_pbr_rg, macro_n, 0.70), b_snow);
    pbr_ao = mix(pbr_ao, snow_ao, b_snow);
    roughness = mix(roughness, snow_rough, b_snow);

    // Shoreline shingle/pebbles band + damp silt, wet dark stones & shallow shore puddles.
    float b_shore = height_blend_factor(1.0 - w_shore, h_grass, w_shore, h_scree, 0.12);
    vec3 silt_col = mix(vec3(0.052, 0.047, 0.040), vec3(0.082, 0.074, 0.062), n_mid);
    vec3 wet_stone_col = mix(vec3(0.038, 0.039, 0.042), vec3(0.095, 0.093, 0.088), pebble_tex);
    float silt_mask = smoothstep(0.28, 0.72, n_macro * 0.65 + (1.0 - pebble_tex) * 0.35) * (1.0 - smoothstep(0.08, 0.22, slope));
    float stone_mask = smoothstep(0.55, 0.82, pebble_tex) * near_fade;
    vec3 shore_mix_col = mix(shingle_col, silt_col, silt_mask * 0.58);
    shore_mix_col = mix(shore_mix_col, wet_stone_col, stone_mask * 0.55);
    albedo = mix(albedo, shore_mix_col, b_shore * 0.84);
    pbr_pert = mix(pbr_pert, pbr_rg_to_world_pert(scree_pbr_rg, macro_n, 1.15), b_shore * 0.82);
    pbr_ao = mix(pbr_ao, scree_ao, b_shore * 0.82);
    roughness = mix(roughness, mix(scree_rough, 0.28, stone_mask * 0.65), b_shore * 0.82);

    float above_water = smoothstep(water_level - 0.35, water_level + 0.25, elev);
    float splash_wet = (1.0 - smoothstep(water_level + 0.05, water_level + 1.85, elev + shore_warp * 0.25)) * above_water;
    float submerged_dark = mix(0.38, 1.0, above_water);
    albedo *= submerged_dark * mix(vec3(1.0), vec3(0.36, 0.31, 0.24), splash_wet);
    float kelp_mask = smoothstep(0.42, 0.78, n_mid);
    albedo = mix(albedo, vec3(0.022, 0.040, 0.026), kelp_mask * (1.0 - above_water) * 0.55);
    roughness = mix(0.84, roughness, above_water);
    roughness = mix(roughness, 0.16, splash_wet);

    // Shallow shore puddles in flat depressions just above the waterline.
    float shore_puddle_zone = (1.0 - smoothstep(water_level + 0.3, water_level + 2.6, elev)) * above_water * (1.0 - smoothstep(0.06, 0.16, slope));
    float shore_puddle = smoothstep(0.50, 0.74, noise2d(v_world_pos.xz * 0.42 + vec2(1.7, 5.3))) * shore_puddle_zone;
    albedo *= mix(1.0, 0.58, shore_puddle);
    roughness = mix(roughness, 0.05, shore_puddle);

    // 4 Seasons: Spring (0), Summer (1), Autumn (2), Winter (3) + Dynamic Wetness & Puddles.
    float season_f = u_atmo.weather_and_season.x;
    float snow_p = u_atmo.weather_and_season.z;
    float wet = u_atmo.weather_and_season.w * above_water;
    float is_spring = clamp(1.0 - abs(season_f - 0.0), 0.0, 1.0);
    float is_autumn = clamp(1.0 - abs(season_f - 2.0), 0.0, 1.0);
    float is_winter = clamp(1.0 - abs(season_f - 3.0), 0.0, 1.0);

    float veg_mask = clamp(b_grass * (1.0 - b_snow) * above_water, 0.0, 1.0);
    albedo = mix(albedo, albedo * vec3(0.92, 1.18, 0.88), is_spring * veg_mask * 0.65);
    vec3 autumn_col = mix(vec3(0.14, 0.075, 0.022), vec3(0.19, 0.125, 0.032), n_macro);
    albedo = mix(albedo, autumn_col, is_autumn * veg_mask * (0.52 + 0.38 * n_mid));

    float melt_n = fbm3(v_world_pos.xz * 0.09) * 0.65 + n_mid * 0.35;
    float melt_patch = smoothstep(0.28, 0.68, melt_n + (elev - water_level) * 0.008 - gully_mask * 0.18);
    float season_snow = max(is_winter, snow_p * 0.62)
        * smoothstep(0.34, 0.14, slope)
        * smoothstep(water_level + 1.0, water_level + 6.5, elev)
        * mix(1.0, melt_patch, near_fade * 0.75 + 0.25);
    albedo = mix(albedo, vec3(0.76, 0.81, 0.88), season_snow * 0.90);
    roughness = mix(roughness, 0.42, season_snow * 0.85);
    float effective_snow = max(b_snow, season_snow);

    if (wet > 0.005) {
        float wet_dry = wet * (1.0 - effective_snow);
        albedo *= mix(1.0, 0.58, wet_dry);
        roughness = mix(roughness, 0.14, wet_dry * 0.88);
        float puddle_n = noise2d(v_world_pos.xz * 0.28 + vec2(3.1, 7.4));
        float puddle = smoothstep(0.48, 0.72, puddle_n) * (1.0 - smoothstep(0.05, 0.14, slope)) * wet_dry;
        albedo *= mix(1.0, 0.52, puddle);
        roughness = mix(roughness, 0.04, puddle);
    }

    // Zero-tap 3D screen-space derivative bump mapping (dFdx/dFdy).
    float rock_hi = (near_fade > 0.01) ? (noise2d(pom_xz * 6.5) - 0.5) * 0.25 * near_fade : 0.0;
    float rock_relief = dip_band * 0.30 + rock_hi + fracture * 0.44 + couloir * 0.22 + (micro_grain - 0.5) * 0.30 * near_fade;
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
    float pbr_n_fade = mix(0.50, 1.0, mid_fade);
    vec3 n = normalize(macro_n + pbr_pert * pbr_n_fade - surf_grad * (bump_scale * 0.45));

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
        vec2 wind = vec2(u_frame.resolution_and_time.z * 14.0, u_frame.resolution_and_time.z * 6.0);
        vec2 cloud_uv = (v_world_pos.xz + active_l.xz * max(t_cloud, 0.0) + wind) * (1.0 / 16000.0);
        float cloud_cov = clamp(texture(u_cloud_weather, cloud_uv).r + u_atmo.radii_km.w * 0.65, 0.0, 1.0);
        shadow *= mix(1.0, 0.32, smoothstep(0.25, 0.85, cloud_cov));
    }
    float r_cam = u_atmo.radii_km.x + max(v_world_pos.y * 0.001, 0.002);
    vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, l.y)).rgb;
    float sun_above = smoothstep(-0.02, 0.03, l.y);
    // Stronger valley/crevice ambient occlusion during overcast rain/snow.
    ao = pow(clamp(ao, 0.02, 1.0), mix(1.0, 1.65, precip_lit));
    float sun_keep = mix(0.06, 0.14, clamp(snow_p, 0.0, 1.0));
    vec3 sun_radiance = sun_t * 6.5 * shadow * sun_above * mix(1.0, sun_keep, precip_lit);

    float n_dot_l = max(dot(n, l), 0.0);
    float n_dot_v = max(dot(n, v), 1e-4);
    vec3 h = normalize(l + v);
    float n_dot_h = max(dot(n, h), 0.0);
    float h_dot_v = max(dot(h, v), 0.0);

    vec3 f0 = vec3(0.04);
    vec3 fresnel = fresnel_schlick(h_dot_v, f0);
    float d = distribution_ggx(n_dot_h, roughness);
    float g = geometry_schlick(n_dot_v, roughness) * geometry_schlick(n_dot_l, roughness);
    vec3 spec = (d * g * fresnel) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    vec3 kd = (vec3(1.0) - fresnel);

    // Underwater seabed micro-relief: current sand ripples, cobbles & wet sheen.
    float depth_below = max(water_level - elev, 0.0);
    vec3 caustics_rgb = vec3(0.0);
    float caust_g = 0.0;
    if (depth_below > 0.01) {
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
            g = geometry_schlick(n_dot_v, roughness) * geometry_schlick(n_dot_l, roughness);
            spec = (d * g * fresnel) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
        }

        // Animated dual-layer chromatic sunlight & moonlight caustics on submerged lakebed.
        bool cam_uw = ro.y < water_level;
        float caust_dist = 1.0 - smoothstep(22.0, 75.0, dist);
        float t_uw = u_frame.resolution_and_time.z;
        vec2 c_uv1 = v_world_pos.xz * 0.46 + vec2(t_uw * 0.09, t_uw * 0.06);
        vec2 c_uv2 = v_world_pos.xz * 0.63 - vec2(t_uw * 0.07, -t_uw * 0.08);
        vec2 chr = vec2(0.032, -0.021);
        float c_r = pow(clamp(ridged_fbm3(c_uv1 + chr) * ridged_fbm3(c_uv2 - chr) * 1.54, 0.0, 1.0), 2.4);
        float c_g = pow(clamp(ridged_fbm3(c_uv1) * ridged_fbm3(c_uv2) * 1.54, 0.0, 1.0), 2.4);
        float c_b = pow(clamp(ridged_fbm3(c_uv1 - chr) * ridged_fbm3(c_uv2 + chr) * 1.54, 0.0, 1.0), 2.4);
        caustics_rgb = vec3(c_r, c_g, c_b);
        caust_g = c_g;
    }

    vec3 direct = (kd * albedo * INV_PI + spec * mix(0.38, 1.0, above_water)) * sun_radiance * n_dot_l;
    if (depth_below > 0.01) {
        bool cam_uw = ro.y < water_level;
        float caust_dist = 1.0 - smoothstep(22.0, 75.0, dist);
        float c_boost = mix(0.38, 1.75, float(cam_uw));
        float c_atten = exp(-depth_below * 0.08) * max(n.y, 0.0) * shadow * caust_dist * c_boost;
        direct += (sun_t * vec3(1.02, 0.98, 0.84)) * caustics_rgb * (sun_above * c_atten);
        direct += vec3(0.24, 0.38, 0.62) * caustics_rgb * (smoothstep(0.05, -0.08, l.y) * max(-l.y, 0.0) * c_atten * 0.85);
    }

    // L2 Spherical Harmonics sky irradiance sampled with GTAO bent normal.
    float low_sun = smoothstep(0.35, 0.02, l.y) * sun_above;
    vec3 sky_up = sample_sky(vec3(0.0, 0.96, 0.0));
    vec3 sky_mid_sun = sample_sky(normalize(vec3(l.x, 0.40, l.z)));
    vec3 sky_irrad = eval_sky_sh(bent_n) * INV_PI;
    // Lift sunset/twilight shadows with authentic cool zenith blue sky fill instead of black-brown crush.
    sky_irrad += (sky_up * 0.55 + vec3(0.018, 0.032, 0.068)) * (low_sun * clamp(bent_n.y * 0.5 + 0.5, 0.25, 1.0));
    if (precip_lit > 0.001) {
        float day_k = smoothstep(-0.08, 0.22, l.y);
        float overcast_hemi = clamp(n.y * 0.45 + 0.55, 0.35, 1.0);
        vec3 overcast_sky = vec3(0.36, 0.42, 0.48) * day_k * overcast_hemi;
        sky_irrad = mix(sky_irrad, overcast_sky, precip_lit * 0.84);
    }
    vec3 ao_mb = gtao_multi_bounce(ao, albedo);
    vec3 ambient = albedo * sky_irrad * (1.42 * INV_PI) * ao_mb;

    // 1st-bounce sunlit slope/ground GI for shaded valley walls (warm indirect sunlight).
    float bounce_facing = clamp(dot(n, -vec3(l.x, -0.35, l.z)), 0.0, 1.0);
    ambient += albedo * sun_t * vec3(0.16, 0.14, 0.09)
        * bounce_facing * sun_above * mix(1.0, 0.15, precip_lit)
        * (1.0 - shadow * 0.55) * gtao_multi_bounce(gtao, albedo);

    float rim_grazing = pow(1.0 - n_dot_v, 3.2) * smoothstep(-0.25, 0.85, dot(v, -l));
    vec3 rim_light = (sky_mid_sun * 0.45 + sun_t * 0.35)
        * rim_grazing * (0.12 + 0.36 * low_sun) * (0.35 + 0.65 * b_grass) * ao;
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
        float m_g = geometry_schlick(n_dot_v, roughness) * geometry_schlick(m_ndl, roughness);
        vec3 m_spec = (m_d * m_g * m_fresnel) / max(4.0 * n_dot_v * m_ndl, 1e-4);
        vec3 m_kd = vec3(1.0) - m_fresnel;
        direct += (m_kd * albedo * INV_PI + m_spec) * moon_radiance * m_ndl;
        ambient += albedo * vec3(0.020, 0.030, 0.056) * moon_weight * INV_PI * ao;
    }

    vec3 color = direct + ambient;

    // External dynamic HDR point lights (GGX diffuse + specular).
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
        float p_g = geometry_schlick(n_dot_v, roughness) * geometry_schlick(p_ndl, roughness);
        vec3 p_spec = (p_d * p_g * p_f) / max(4.0 * n_dot_v * p_ndl, 1e-4);
        vec3 p_kd = vec3(1.0) - p_f;
        float uw_caust_mod = (depth_below > 0.01) ? (0.82 + 0.36 * caust_g) : 1.0;
        color += (p_kd * albedo * INV_PI + p_spec * mix(0.55, 1.0, above_water)) * (col_int.rgb * col_int.w * att * uw_caust_mod) * p_ndl * ao;
    }

    if (ro.y < water_level) {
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

        // Physical aerial perspective so distant mountains recede naturally into the overcast sky horizon.
        float rain_f = clamp(u_atmo.weather_and_season.y, 0.0, 1.0);
        float snow_f = clamp(u_atmo.weather_and_season.z, 0.0, 1.0);
        float precip = max(rain_f, snow_f);
        float alt_att = exp(-max(v_world_pos.y - 180.0, 0.0) * mix(0.0011, 0.00072, precip));
        float fade_start = mix(680.0, 440.0, precip);
        float fade_rate = mix(0.00023, 0.00029, precip);
        float far_fade = clamp(1.0 - exp(-max(dist - fade_start, 0.0) * fade_rate * alt_att), 0.0, mix(0.74, 0.84, precip));
        vec3 view_dir = -v;
        vec3 horizon = sample_sky(normalize(vec3(view_dir.x, max(view_dir.y, 0.025), view_dir.z)));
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

    int dbg = int(u_atmo.radii_km.z + 0.5);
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
