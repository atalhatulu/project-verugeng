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
layout(set = 0, binding = 8) uniform sampler3D u_froxel_fog;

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
    float abs_coc = pow(abs(raw_coc), 1.15);

    vec4 dof = texture(u_dof_bokeh, uv);
    float far_mask = smoothstep(220.0, 420.0, center_dist);
    float bg_blend = smoothstep(0.12, 0.65, abs_coc) * far_mask * 0.55;
    float fg_blend = smoothstep(0.25, 0.75, dof.a) * (1.0 - smoothstep(1.3, 1.8, center_dist));
    float blend = min(max(bg_blend, fg_blend), 0.75);
    return mix(sharp_hdr, dof.rgb, clamp(blend * strength, 0.0, 1.0));
}

float uw_hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
}

vec3 uw_hash33(vec3 p3) {
    p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

float uw_noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(uw_hash21(i), uw_hash21(i + vec2(1.0, 0.0)), u.x),
        mix(uw_hash21(i + vec2(0.0, 1.0)), uw_hash21(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

// Underwater volumetric Sun/Moon god-rays + lit marine snow (0 ms cost above water).
vec3 eval_underwater_shafts(vec2 uv, vec3 ro, float raw_depth, vec3 sun_dir, float time_s) {
    float WATER_Y = u_frame.env_params.x;
    float sun_above = smoothstep(-0.02, 0.14, sun_dir.y);
    vec3 moon_dir = normalize(-sun_dir);
    float moon_weight = smoothstep(0.05, -0.08, sun_dir.y) * max(moon_dir.y, 0.0);
    float active_strength = max(sun_above, moon_weight * 0.65);
    if (active_strength <= 0.001) {
        return vec3(0.0);
    }

    vec3 light_dir = (sun_above >= moon_weight) ? sun_dir : moon_dir;
    vec3 beam_tint = mix(
        vec3(0.18, 0.34, 0.62) * moon_weight * 0.58,
        vec3(0.42, 0.86, 0.96) * sun_above,
        smoothstep(0.0, 0.2, sun_above)
    );

    vec2 ndc = uv * 2.0 - 1.0;
    vec4 wp_far = u_frame.inv_view_proj * vec4(ndc, 0.01, 1.0);
    vec3 rd = normalize(wp_far.xyz / wp_far.w - ro);
    float max_dist = min(linear_depth_dof(raw_depth), 42.0);
    if (max_dist <= 1.2) {
        return vec3(0.0);
    }

    // Refracted light direction traveling downward into the lake.
    vec3 light_uw = normalize(vec3(light_dir.x * 0.72, max(light_dir.y, 0.28), light_dir.z * 0.72));
    float cos_s = max(dot(rd, light_uw), 0.0);
    float phase = 0.28 + 0.72 * pow(cos_s, 3.0) + 0.45 * pow(cos_s, 14.0);

    const int STEPS = 10;
    float jitter = hash12(gl_FragCoord.xy + fract(time_s * 0.37) * 53.0);
    float step_len = (max_dist - 1.0) / float(STEPS);
    float acc = 0.0;
    for (int i = 0; i < STEPS; i++) {
        float t = 1.0 + (float(i) + jitter) * step_len;
        vec3 p = ro + rd * t;
        float depth_m = WATER_Y - p.y;
        if (depth_m <= 0.05) {
            continue;
        }
        // Project sample up along refracted light vector onto the water surface.
        vec2 s_xz = p.xz + light_uw.xz * (depth_m / max(light_uw.y, 0.18));
        float w1 = uw_noise2(s_xz * 0.34 + vec2(time_s * 0.16, time_s * 0.11));
        float w2 = uw_noise2(s_xz * 0.62 - vec2(time_s * 0.12, -time_s * 0.14));
        float streak = pow(clamp(w1 * 0.6 + w2 * 0.65, 0.0, 1.0), 4.2);
        // Add coherent diagonal ray modulation so shafts separate cleanly.
        float ray_band = 0.55 + 0.45 * sin(s_xz.x * 0.42 + s_xz.y * 0.18 + time_s * 0.25);
        float atten = exp(-depth_m * 0.075) * exp(-t * 0.042);
        acc += streak * ray_band * atten * step_len;
    }

    vec3 shaft_col = beam_tint * acc * 0.085 * phase;

    // Fine lit marine snow / micro-bubbles drifting slowly upward near the camera.
    float snow_dist = min(max_dist, 14.0);
    float snow = 0.0;
    for (int l = 0; l < 2; l++) {
        float scale = (l == 0) ? 26.0 : 44.0;
        vec2 suv = uv * vec2(u_frame.resolution_and_time.x / max(u_frame.resolution_and_time.y, 1.0), 1.0) * scale;
        suv += vec2(time_s * (0.04 + 0.02 * float(l)), -time_s * (0.14 + 0.06 * float(l)));
        vec2 cid = floor(suv);
        vec2 cf = fract(suv) - 0.5;
        float rnd = uw_hash21(cid + float(l) * 19.7);
        if (rnd > 0.91) {
            vec2 off = vec2(uw_hash21(cid + 3.1) - 0.5, uw_hash21(cid + 7.7) - 0.5) * 0.65;
            float d = length(cf - off);
            snow += smoothstep(0.085, 0.015, d) * (0.35 + 0.65 * uw_hash21(cid + 11.3));
        }
    }
    vec3 snow_tint = mix(vec3(0.32, 0.52, 0.80) * moon_weight, vec3(0.55, 0.88, 0.96) * sun_above, smoothstep(0.0, 0.2, sun_above));
    vec3 snow_col = snow_tint * snow * smoothstep(1.5, 8.0, snow_dist) * (0.18 + 0.45 * phase) * 0.14;
    return shaft_col + snow_col;
}

void main() {
    bool cam_underwater = (u_frame.resolution_and_time.w <= 0.5) && (u_frame.camera_pos_and_near.y < u_frame.env_params.x);
    vec3 hdr;
    if (cam_underwater) {
        float time_s = u_frame.resolution_and_time.z;
        vec2 uw_warp = vec2(
            sin(v_uv.y * 14.0 + time_s * 1.45),
            cos(v_uv.x * 11.0 - time_s * 1.2)
        ) * 0.0014;
        vec2 sample_uv = clamp(v_uv + uw_warp, vec2(0.002), vec2(0.998));
        float raw_d = texture(u_depth, sample_uv).r;
        float uw_dist = linear_depth_dof(raw_d);
        float blur_t = smoothstep(2.5, 26.0, uw_dist);
        vec2 texel = 1.0 / max(u_frame.resolution_and_time.xy, vec2(1.0));
        vec2 r = mix(0.6, 2.8, blur_t) * texel;
        vec2 d_uv = v_uv - 0.5;
        float edge_ca = dot(d_uv, d_uv) * 0.0018;

        vec3 base_c = vec3(
            texture(u_hdr_color, clamp(sample_uv + vec2(edge_ca, 0.0), vec2(0.002), vec2(0.998))).r,
            texture(u_hdr_color, sample_uv).g,
            texture(u_hdr_color, clamp(sample_uv - vec2(edge_ca, 0.0), vec2(0.002), vec2(0.998))).b
        );
        vec3 b_sum = base_c
            + texture(u_hdr_color, clamp(sample_uv + vec2(r.x, 0.0), vec2(0.002), vec2(0.998))).rgb
            + texture(u_hdr_color, clamp(sample_uv - vec2(r.x, 0.0), vec2(0.002), vec2(0.998))).rgb
            + texture(u_hdr_color, clamp(sample_uv + vec2(0.0, r.y), vec2(0.002), vec2(0.998))).rgb
            + texture(u_hdr_color, clamp(sample_uv - vec2(0.0, r.y), vec2(0.002), vec2(0.998))).rgb;
        hdr = mix(base_c, b_sum * 0.2, 0.32 + 0.52 * blur_t);

        hdr += eval_underwater_shafts(
            sample_uv,
            u_frame.camera_pos_and_near.xyz,
            raw_d,
            normalize(u_frame.sun_dir_and_intensity.xyz),
            time_s
        );
    } else {
        hdr = sample_inspect_dof(v_uv, u_push.inspect_dof_strength);
        float raw_d_bg = texture(u_depth, v_uv).r;
        float scene_dist = linear_depth_dof(raw_d_bg);
        if (raw_d_bg <= 1e-6) {
            vec4 bg_fog = texture(u_froxel_fog, vec3(v_uv, 1.0));
            hdr = hdr * bg_fog.a + bg_fog.rgb;
        }

        // Fog-Density-Driven Depth-Safe Micro-Contrast & Scattering Softening:
        // powered by real 3D froxel fog optical thickness. Foreground (< 22m) stays
        // razor sharp; high-altitude mountains keep sculpted snow/rock contrast.
        float froxel_z = clamp(log(max(scene_dist, 1.0)) / log(1200.0), 0.0, 1.0);
        vec4 fog_vol = texture(u_froxel_fog, vec3(v_uv, froxel_z));
        float fog_opacity = clamp(1.0 - fog_vol.a, 0.0, 1.0);
        float precip_blur = clamp(max(u_atmo.weather_and_season.y, u_atmo.weather_and_season.z), 0.0, 1.0);
        float fog_blur = smoothstep(0.38, 0.82, fog_opacity)
                       * smoothstep(22.0, 75.0, scene_dist)
                       * max(precip_blur, smoothstep(0.45, 0.85, fog_opacity));
        if (fog_blur > 0.005) {
            vec3 ro_fog = u_frame.camera_pos_and_near.xyz;
            vec2 ndc_fog = v_uv * 2.0 - 1.0;
            vec4 wp_fog = u_frame.inv_view_proj * vec4(ndc_fog, 0.01, 1.0);
            vec3 rd_fog = normalize(wp_fog.xyz / wp_fog.w - ro_fog);
            vec3 world_p = ro_fog + rd_fog * scene_dist;
            float mtn_mask = smoothstep(260.0, 420.0, world_p.y);
            float fog_blur_eff = fog_blur * mix(1.0, 0.35, mtn_mask) * max(u_atmo.tuning_a.z, 0.0);

            vec2 texel = 1.0 / max(u_frame.resolution_and_time.xy, vec2(1.0));
            vec2 r = mix(0.4, 2.2, fog_blur_eff) * texel;
            const vec2 OFFS[8] = vec2[8](
                vec2( 1.0,  0.0),
                vec2(-1.0,  0.0),
                vec2( 0.0,  1.0),
                vec2( 0.0, -1.0),
                vec2( 0.7071,  0.7071),
                vec2(-0.7071,  0.7071),
                vec2( 0.7071, -0.7071),
                vec2(-0.7071, -0.7071)
            );
            const float WTS[8] = float[8](0.12, 0.12, 0.12, 0.12, 0.08, 0.08, 0.08, 0.08);
            vec3 blur_sum = hdr * 0.20;
            float w_sum = 0.20;
            for (int i = 0; i < 8; i++) {
                vec2 suv = clamp(v_uv + OFFS[i] * r, vec2(0.002), vec2(0.998));
                float tap_dist = linear_depth_dof(texture(u_depth, suv).r);
                if (tap_dist >= scene_dist * 0.85) {
                    blur_sum += texture(u_hdr_color, suv).rgb * WTS[i];
                    w_sum += WTS[i];
                }
            }
            vec3 local_mean = blur_sum / max(w_sum, 1e-4);
            float blur_w = fog_blur_eff * 0.34 * (1.0 - smoothstep(0.65, 0.95, fog_opacity) * 0.55);
            hdr = mix(hdr, local_mean, blur_w);
            hdr = mix(hdr, max(hdr, fog_vol.rgb), fog_blur_eff * 0.12);
        }

        float rain_f = u_atmo.weather_and_season.y;
        float snow_f = u_atmo.weather_and_season.z;
        if (rain_f > 0.01 || snow_f > 0.01) {
            float time_s = u_frame.resolution_and_time.z;
            vec3 ro = u_frame.camera_pos_and_near.xyz;
            vec2 ndc = v_uv * 2.0 - 1.0;
            vec4 wp_far = u_frame.inv_view_proj * vec4(ndc, 0.01, 1.0);
            vec3 rd = normalize(wp_far.xyz / wp_far.w - ro);
            vec3 sun_d = normalize(u_frame.sun_dir_and_intensity.xyz);
            float day_lit = 0.18 + 0.82 * smoothstep(-0.08, 0.25, sun_d.y);

            // True 3D world-space Amanatides-Woo grid DDA traversal (isotropic X/Y/Z:
            // zero overhead polar/cylinder hole, 100% locked to world coordinates).
            vec3 r_inv = 1.0 / max(abs(rd), vec3(1e-5));
            vec3 step_dir = sign(rd);

            if (rain_f > 0.01) {
                // Fine wind-drifted misty drizzle streaks (thin, semi-transparent, low-contrast).
                const float CELL = 1.45;
                const float VX = 2.6;
                const float VY = 12.5;
                vec3 ro_r = ro + vec3(time_s * VX, time_s * VY, time_s * 0.6);
                float max_t = min(scene_dist, 26.0);
                vec3 p = ro_r + rd * 0.8;
                vec3 cell = floor(p / CELL);
                vec3 next_b = (cell + max(step_dir, vec3(0.0))) * CELL;
                vec3 t_max = (next_b - ro_r) * sign(rd) * r_inv;
                vec3 t_delta = CELL * r_inv;

                float rain_acc = 0.0;
                for (int i = 0; i < 16; i++) {
                    vec3 h3 = uw_hash33(cell);
                    vec3 pt = (cell + 0.15 + 0.70 * h3) * CELL;
                    if (pt.y - time_s * VY >= u_frame.env_params.x) {
                        float t_p = dot(pt - ro_r, rd);
                        if (t_p >= 0.8 && t_p <= max_t) {
                            vec3 d = (ro_r + rd * t_p) - pt;
                            // Diagonal wind shear + elongated vertical motion blur for fine falling rain streaks.
                            d.x -= d.y * 0.18;
                            d.y *= 0.045;
                            float r = 0.0038 + 0.0018 * h3.x;
                            float drop = smoothstep(r, r * 0.25, length(d));
                            float near_fade = smoothstep(0.8, 2.2, t_p);
                            rain_acc += drop * near_fade / (1.0 + t_p * 0.16);
                        }
                    }
                    if (t_max.x < t_max.y) {
                        if (t_max.x < t_max.z) {
                            if (t_max.x > max_t) break;
                            cell.x += step_dir.x;
                            t_max.x += t_delta.x;
                        } else {
                            if (t_max.z > max_t) break;
                            cell.z += step_dir.z;
                            t_max.z += t_delta.z;
                        }
                    } else {
                        if (t_max.y < t_max.z) {
                            if (t_max.y > max_t) break;
                            cell.y += step_dir.y;
                            t_max.y += t_delta.y;
                        } else {
                            if (t_max.z > max_t) break;
                            cell.z += step_dir.z;
                            t_max.z += t_delta.z;
                        }
                    }
                }
                hdr += vec3(0.68, 0.75, 0.83) * rain_acc * rain_f * day_lit * 0.24;
            }

            if (snow_f > 0.01) {
                // Subtle, wind-drifted, motion-blurred micro-precipitation / delicate windswept snow streaks.
                // Zero floating white dots or star silhouettes: thin, semi-transparent, low-contrast.
                const float CELL = 1.5;
                const float VX = 1.85;
                const float VY = 1.45;
                const float VZ = 0.55;
                vec3 ro_s = ro + vec3(time_s * VX, time_s * VY, time_s * VZ);
                float max_t = min(scene_dist, 18.0);
                vec3 p = ro_s + rd * 0.9;
                vec3 cell = floor(p / CELL);
                vec3 next_b = (cell + max(step_dir, vec3(0.0))) * CELL;
                vec3 t_max = (next_b - ro_s) * sign(rd) * r_inv;
                vec3 t_delta = CELL * r_inv;

                float snow_acc = 0.0;
                for (int i = 0; i < 16; i++) {
                    vec3 h3 = uw_hash33(cell + 17.3);
                    vec3 sway = vec3(
                        sin(time_s * 0.95 + h3.x * 6.2831),
                        0.0,
                        cos(time_s * 0.80 + h3.z * 6.2831)
                    ) * 0.18;
                    vec3 pt = (cell + 0.18 + 0.64 * h3) * CELL + sway;
                    if (pt.y - time_s * VY >= u_frame.env_params.x) {
                        float t_p = dot(pt - ro_s, rd);
                        if (t_p >= 0.9 && t_p <= max_t) {
                            vec3 d = (ro_s + rd * t_p) - pt;
                            // Windswept motion-blur streak aligned with fall/drift vector.
                            d.x -= d.y * 0.55;
                            d.z -= d.y * 0.18;
                            d.y *= 0.24;
                            float r = 0.0045 + 0.0022 * h3.y;
                            float streak = smoothstep(r, r * 0.30, length(d));
                            float near_fade = smoothstep(0.9, 2.5, t_p);
                            float far_fade = 1.0 - smoothstep(10.0, 18.0, t_p);
                            snow_acc += streak * near_fade * far_fade * (0.45 + 0.55 * h3.x) / (1.0 + t_p * 0.22);
                        }
                    }
                    if (t_max.x < t_max.y) {
                        if (t_max.x < t_max.z) {
                            if (t_max.x > max_t) break;
                            cell.x += step_dir.x;
                            t_max.x += t_delta.x;
                        } else {
                            if (t_max.z > max_t) break;
                            cell.z += step_dir.z;
                            t_max.z += t_delta.z;
                        }
                    } else {
                        if (t_max.y < t_max.z) {
                            if (t_max.y > max_t) break;
                            cell.y += step_dir.y;
                            t_max.y += t_delta.y;
                        } else {
                            if (t_max.z > max_t) break;
                            cell.z += step_dir.z;
                            t_max.z += t_delta.z;
                        }
                    }
                }
                hdr += vec3(0.76, 0.82, 0.89) * snow_acc * snow_f * day_lit * 0.16;
            }
        }
    }
    vec3 bloom = texture(u_bloom, v_uv).rgb;
    vec3 combined = hdr + bloom * vec3(1.06, 0.98, 0.92) * 0.016;
    float ev = u_atmo.ground_albedo_and_exposure.w + u_push.exposure_override + u_atmo.tuning_b.w;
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

    // Soft optical vignette (< 8% above water, slightly stronger cool lens rim underwater).
    vec2 p = v_uv * 2.0 - 1.0;
    p.x *= u_frame.resolution_and_time.x / max(u_frame.resolution_and_time.y, 1.0) * 0.5625;
    if (cam_underwater) {
        float uw_vig = 1.0 - 0.16 * smoothstep(0.28, 1.25, dot(p, p));
        display_rgb *= mix(vec3(0.76, 0.92, 1.0), vec3(1.0), uw_vig);
    } else {
        float vig = 1.0 - 0.075 * smoothstep(0.35, 1.35, dot(p, p));
        display_rgb *= vig;
    }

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
