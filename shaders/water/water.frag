#version 460

#include "frame_constants.glsl"
#include "atmosphere_constants.glsl"
#include "terrain_constants.glsl"
#include "shadow_constants.glsl"

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in float v_wave_crest;

layout(location = 0) out vec4 o_hdr_color;

layout(set = 0, binding = 3) uniform sampler2D u_scene_color;
layout(set = 0, binding = 4) uniform sampler2D u_depth;
layout(set = 0, binding = 5) uniform sampler2D u_transmittance;
layout(set = 0, binding = 6) uniform sampler2D u_sky_view;
layout(set = 0, binding = 8) uniform sampler2DArray u_csm_array;
layout(set = 0, binding = 9) uniform sampler3D u_froxel_fog;
layout(set = 0, binding = 10) uniform sampler2D u_cloud_weather;
layout(set = 0, binding = 11) uniform sampler2D u_heightmap;
layout(set = 0, binding = 12) uniform sampler2DArray u_fft_disp;
layout(set = 0, binding = 13) uniform sampler2DArray u_fft_grad_foam;
layout(set = 0, binding = 14) uniform sampler2D u_swe_state;

layout(push_constant) uniform WaterPush {
    vec2 water_origin_xz;
    float cell_size;
    float water_level_m;
    vec2 swe_origin_xz;
    float swe_world_size_m;
    float swe_strength;
    uint debug_mode;
    float wave_amplitude;
    float clarity;
    float foam_intensity;
    vec4 deep_color_refl;
    vec4 shallow_color_ext;
} pc;

const float L_CASCADE[3] = float[3](240.0, 64.0, 12.0);

const float FROXEL_NEAR = 1.0;
const float FROXEL_FAR = 1200.0;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
}

float noise2d(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
        mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float ripple_fbm(vec2 p) {
    return noise2d(p) * 0.55 + noise2d(p * 2.13 + vec2(3.7, 1.9)) * 0.30 + noise2d(p * 4.31) * 0.15;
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

vec3 reconstruct_world(vec2 uv, float depth) {
    vec2 ndc = uv * 2.0 - 1.0;
    vec4 wp = u_frame.inv_view_proj * vec4(ndc, depth, 1.0);
    return wp.xyz / wp.w;
}

float sample_csm_shadow(vec3 world_pos, float dist) {
    int cascade = 2;
    if (dist < u_shadow.cascade_splits_m.x) {
        cascade = 0;
    } else if (dist < u_shadow.cascade_splits_m.y) {
        cascade = 1;
    }
    vec4 sc = u_shadow.cascade_view_proj[cascade] * vec4(world_pos, 1.0);
    vec3 ndc = sc.xyz / max(sc.w, 1e-5);
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    // Expand shadow blend smoothly across cascade splits so there is no hard diagonal seam.
    float stored = texture(u_csm_array, vec3(uv, float(cascade))).r;
    float s_raw = (ndc.z - 0.002 <= stored) ? 1.0 : 0.25;
    float edge_fade = smoothstep(0.0, 0.06, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    return mix(1.0, s_raw, edge_fade);
}

vec4 trace_ssr(vec3 ro, vec3 refl_dir, float water_dist, float water_y) {
    vec3 cam_pos = u_frame.camera_pos_and_near.xyz;
    ivec2 depth_size = textureSize(u_depth, 0);
    vec3 prev_pos = ro;
    vec3 pos = ro + refl_dir * 1.2;
    float step_len = 2.0;
    for (int i = 0; i < 48; i++) {
        prev_pos = pos;
        pos += refl_dir * step_len;
        step_len *= 1.075;
        vec4 clip = u_frame.view_proj * vec4(pos, 1.0);
        if (clip.w <= 0.01) {
            break;
        }
        vec3 ndc = clip.xyz / clip.w;
        vec2 uv = ndc.xy * 0.5 + 0.5;
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z <= 0.0) {
            break;
        }
        ivec2 dp = clamp(ivec2(uv * vec2(depth_size)), ivec2(0), depth_size - 1);
        float scene_d = texelFetch(u_depth, dp, 0).r;
        if (scene_d > 1e-6 && ndc.z < scene_d) {
            vec3 hit_pos = reconstruct_world(uv, scene_d);
            float cam_hit_dist = length(hit_pos - cam_pos);
            float hit_err = length(hit_pos - pos);
            if (!(cam_hit_dist > water_dist * 0.98 && hit_pos.y >= water_y - 0.5 && hit_err < max(step_len * 1.5, 4.0))) {
                continue;
            }
            // 4-step binary refinement for crisp snow-peak reflections.
            vec3 lo = prev_pos;
            vec3 hi = pos;
            vec2 hit_uv = uv;
            for (int r = 0; r < 4; r++) {
                vec3 mid = (lo + hi) * 0.5;
                vec4 mc = u_frame.view_proj * vec4(mid, 1.0);
                vec3 mndc = mc.xyz / max(mc.w, 1e-5);
                vec2 muv = mndc.xy * 0.5 + 0.5;
                ivec2 mdp = clamp(ivec2(muv * vec2(depth_size)), ivec2(0), depth_size - 1);
                float md = texelFetch(u_depth, mdp, 0).r;
                if (md > 1e-6 && mndc.z < md) {
                    hi = mid;
                    hit_uv = muv;
                } else {
                    lo = mid;
                }
            }
        float edge = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
        float fade = smoothstep(0.0, 0.22, edge);
            ivec2 fdp = clamp(ivec2(hit_uv * vec2(depth_size)), ivec2(0), depth_size - 1);
            float final_d = texelFetch(u_depth, fdp, 0).r;
            vec3 final_hit_pos = reconstruct_world(hit_uv, final_d);
            if (!(length(final_hit_pos - cam_pos) > water_dist * 0.98
                && final_hit_pos.y >= water_y - 0.5
                && length(final_hit_pos - hi) < max(step_len * 1.5, 4.0))) {
                continue;
            }
            return vec4(texture(u_scene_color, hit_uv).rgb, fade);
        }
    }
    return vec4(0.0);
}

vec4 trace_heightmap_reflection(vec3 origin, vec3 refl_dir, vec3 sun_dir, vec3 sun_t, float night) {
    if (refl_dir.y > 0.45) {
        return vec4(0.0);
    }
    float world_size = u_terrain.world_size_and_elevation.x;
    float snow_line = u_terrain.detail_params.x;
    float grass_line = u_terrain.detail_params.y;
    float t = 8.0;
    float prev_t = 0.0;
    float step_len = 12.0;
    for (int i = 0; i < 24; i++) {
        vec3 p = origin + refl_dir * t;
        vec2 huv = p.xz / world_size + 0.5;
        if (huv.x < 0.01 || huv.x > 0.99 || huv.y < 0.01 || huv.y > 0.99) {
            break;
        }
        float h = texture(u_heightmap, huv).r;
        if (p.y < h) {
            // 3-step binary refinement between prev_t and t for continuous silhouettes.
            float lo_t = prev_t;
            float hi_t = t;
            vec3 hit_p = p;
            vec2 hit_uv = huv;
            float hit_h = h;
            for (int r = 0; r < 3; r++) {
                float mid_t = (lo_t + hi_t) * 0.5;
                vec3 mid_p = origin + refl_dir * mid_t;
                vec2 mid_uv = clamp(mid_p.xz / world_size + 0.5, vec2(0.01), vec2(0.99));
                float mid_h = texture(u_heightmap, mid_uv).r;
                if (mid_p.y < mid_h) {
                    hi_t = mid_t;
                    hit_p = mid_p;
                    hit_uv = mid_uv;
                    hit_h = mid_h;
                } else {
                    lo_t = mid_t;
                }
            }
            float hx = texture(u_heightmap, hit_uv + vec2(0.002, 0.0)).r - hit_h;
            float hz = texture(u_heightmap, hit_uv + vec2(0.0, 0.002)).r - hit_h;
            vec3 mn = normalize(vec3(-hx * 12.0, 1.0, -hz * 12.0));
            float slope = 1.0 - clamp(mn.y, 0.0, 1.0);
            vec3 alb = mix(vec3(0.048, 0.078, 0.028), vec3(0.11, 0.105, 0.10), smoothstep(0.18, 0.36, slope));
            alb = mix(alb, vec3(0.80, 0.85, 0.92), smoothstep(snow_line - 35.0, snow_line + 50.0, hit_h) * (1.0 - smoothstep(0.28, 0.50, slope)));
            alb = mix(alb, vec3(0.09, 0.09, 0.095), smoothstep(grass_line - 15.0, grass_line + 35.0, hit_h) * smoothstep(0.20, 0.38, slope));
            float ndl = max(dot(mn, sun_dir), 0.0);
            vec3 sky_amb = sample_sky(vec3(0.0, 0.85, 0.0)) * 0.85;
            vec3 lit = alb * (sun_t * 5.2 * ndl * smoothstep(-0.02, 0.03, sun_dir.y) + sky_amb) * INV_PI;
            float fog = clamp(1.0 - exp(-max(hi_t - 450.0, 0.0) * 0.00045), 0.0, 1.0);
            vec3 hor = sample_sky(normalize(vec3(refl_dir.x, max(refl_dir.y, 0.015), refl_dir.z)))
                + vec3(0.007, 0.012, 0.026) * night;
            return vec4(mix(lit, hor, fog), smoothstep(0.015, 0.08, refl_dir.y) * 0.92);
        }
        prev_t = t;
        t += step_len;
        step_len *= 1.15;
    }
    return vec4(0.0);
}

float fresnel_water(float cos_i) {
    const float eta = 1.0 / 1.333;
    float c = clamp(cos_i, 0.0, 1.0);
    float sin_t2 = eta * eta * max(0.0, 1.0 - c * c);
    if (sin_t2 >= 1.0) {
        return 1.0;
    }
    float cos_t = sqrt(1.0 - sin_t2);
    float rs = (eta * c - cos_t) / max(eta * c + cos_t, 1e-5);
    float rp = (c - eta * cos_t) / max(c + eta * cos_t, 1e-5);
    return 0.5 * (rs * rs + rp * rp);
}

void main() {
    vec3 ro = u_frame.camera_pos_and_near.xyz;
    vec3 to_cam = ro - v_world_pos;
    float dist = length(to_cam);
    vec3 v = to_cam / max(dist, 1e-4);
    vec3 l = normalize(u_frame.sun_dir_and_intensity.xyz);
    float time_s = u_frame.resolution_and_time.z;

    vec2 screen_uv = gl_FragCoord.xy / max(u_frame.resolution_and_time.xy, vec2(1.0));
    ivec2 depth_size = textureSize(u_depth, 0);
    float bed_depth = texelFetch(u_depth, clamp(ivec2(gl_FragCoord.xy), ivec2(0), depth_size - 1), 0).r;
    float water_depth = 80.0;
    if (bed_depth > 1e-6) {
        vec3 bed_pos = reconstruct_world(screen_uv, bed_depth);
        water_depth = max(v_world_pos.y - bed_pos.y, 0.0);
    }

    // Distance-faded delicate capillary wind ripples; couple perturbation to wind + local froxel fog
    // so open breezy water stays crisp while foggy coves soften naturally.
    float precip_w_top = clamp(max(u_atmo.weather_and_season.y, u_atmo.weather_and_season.z), 0.0, 1.0);
    float froxel_z = clamp(log(max(dist, FROXEL_NEAR) / FROXEL_NEAR) / log(FROXEL_FAR / FROXEL_NEAR), 0.0, 1.0);
    vec4 fog_vol = texture(u_froxel_fog, vec3(screen_uv, froxel_z));
    float local_fog = clamp(1.0 - fog_vol.a, 0.0, 1.0);
    // Low-frequency calm/breeze patches + shore shelter so near-shore reflections read softly.
    float breeze_mask = mix(0.26, 0.90, smoothstep(0.28, 0.76, ripple_fbm(v_world_pos.xz * 0.0085 + vec2(3.7, 11.2))));
    float shore_calm = smoothstep(0.0, 6.5, water_depth);
    float calm_scale = mix(0.24, 0.65, breeze_mask * shore_calm);
    float open_wind_boost = mix(1.0, 1.32, smoothstep(25.0, 160.0, dist) * (1.0 - local_fog * 0.6));
    float ripple_fade = mix(0.34, 0.62, 1.0 - smoothstep(150.0, 1800.0, dist))
        * mix(1.0, 1.50, clamp(precip_w_top + local_fog * 0.65, 0.0, 1.0))
        * open_wind_boost
        * calm_scale
        * max(u_atmo.tuning_b.y, 0.0);
    vec2 wind_xz = v_world_pos.xz * vec2(1.0, 1.65);
    vec2 p1 = wind_xz * 0.55 + vec2(time_s * 0.32, time_s * 0.14);
    vec2 p2 = wind_xz * 1.15 + vec2(-time_s * 0.24, time_s * 0.28);
    vec2 p3 = wind_xz * 2.35 + vec2(time_s * 0.18, -time_s * 0.22);
    float rx = (ripple_fbm(p1 + vec2(0.04, 0.0)) - ripple_fbm(p1))
        + (ripple_fbm(p2 + vec2(0.04, 0.0)) - ripple_fbm(p2)) * 0.75
        + (ripple_fbm(p3 + vec2(0.04, 0.0)) - ripple_fbm(p3)) * 0.45;
    float rz = (ripple_fbm(p1 + vec2(0.0, 0.04)) - ripple_fbm(p1))
        + (ripple_fbm(p2 + vec2(0.0, 0.04)) - ripple_fbm(p2)) * 0.75
        + (ripple_fbm(p3 + vec2(0.0, 0.04)) - ripple_fbm(p3)) * 0.45;
    // 3-cascade FFT spectral slopes + persistent Jacobian foam, blended with close-up capillary detail.
    float c2_fade = 1.0 - smoothstep(120.0, 420.0, dist);
    vec4 gf0 = texture(u_fft_grad_foam, vec3(v_world_pos.xz / L_CASCADE[0], 0.0));
    vec4 gf1 = texture(u_fft_grad_foam, vec3(v_world_pos.xz / L_CASCADE[1], 1.0));
    vec4 gf2 = texture(u_fft_grad_foam, vec3(v_world_pos.xz / L_CASCADE[2], 2.0));
    vec2 fft_slope = (gf0.xy + gf1.xy * 0.85 + gf2.xy * 0.65 * c2_fade)
        * mix(1.0, 1.45, precip_w_top) * calm_scale * clamp(u_atmo.tuning_b.y, 0.2, 2.5);
    float fft_foam = clamp(max(gf0.z, gf1.z), 0.0, 1.0);

    float cap_fade = (1.0 - smoothstep(10.0, 35.0, dist)) * 0.45;
    vec3 n = normalize(vec3(-fft_slope.x, 1.0, -fft_slope.y) + vec3(rx, 0.0, rz) * ripple_fade * (0.25 + cap_fade));
    float swe_foam_grad = 0.0;
    if (pc.swe_strength > 0.001) {
        vec2 swe_uv = (v_world_pos.xz - pc.swe_origin_xz) / max(pc.swe_world_size_m, 1.0) + 0.5;
        if (swe_uv.x > 0.01 && swe_uv.x < 0.99 && swe_uv.y > 0.01 && swe_uv.y < 0.99) {
            float e = 1.0 / 256.0;
            float hl = texture(u_swe_state, swe_uv - vec2(e, 0.0)).r;
            float hr = texture(u_swe_state, swe_uv + vec2(e, 0.0)).r;
            float hd = texture(u_swe_state, swe_uv - vec2(0.0, e)).r;
            float hu = texture(u_swe_state, swe_uv + vec2(0.0, e)).r;
            float edge = min(min(swe_uv.x, 1.0 - swe_uv.x), min(swe_uv.y, 1.0 - swe_uv.y));
            float sponge = smoothstep(0.0, 0.08, edge);
            vec2 swe_grad = vec2(hr - hl, hu - hd) * (1.8 * sponge * pc.swe_strength);
            n = normalize(n - vec3(swe_grad.x, 0.0, swe_grad.y));
            swe_foam_grad = smoothstep(0.14, 0.55, length(swe_grad)) * sponge * pc.swe_strength;
        }
    }

    // 3-layer staggered concentric circular raindrop impact ripples + brief splash crown glint.
    float rain_f = u_atmo.weather_and_season.y;
    float rain_crown = 0.0;
    if (ro.y >= v_world_pos.y && rain_f > 0.01 && dist < 75.0) {
        float r_dist_fade = 1.0 - smoothstep(22.0, 75.0, dist);
        const float r_scales[3] = float[3](0.60, 1.05, 1.65);
        vec2 r_pert = vec2(0.0);
        for (int ri = 0; ri < 3; ri++) {
            float sc = r_scales[ri];
            vec2 r_cell = v_world_pos.xz * sc + vec2(float(ri) * 7.31, float(ri) * 13.73);
            vec2 ci = floor(r_cell);
            vec2 cf = fract(r_cell) - 0.5;
            float h_seed = hash21(ci + vec2(float(ri) * 3.17));
            vec2 jitter = (vec2(hash21(ci + vec2(11.3, 5.7)), hash21(ci + vec2(23.1, 17.9))) - 0.5) * 0.56;
            vec2 rel = cf - jitter;
            float d_drop = length(rel);
            float t_drop = fract(time_s * (1.25 + 0.35 * h_seed) + h_seed);
            float radius = t_drop * 0.42;
            float ring = sin((d_drop - radius) * 52.0)
                * exp(-abs(d_drop - radius) * 24.0)
                * smoothstep(0.0, 0.12, t_drop)
                * (1.0 - t_drop);
            vec2 r_dir = rel / max(d_drop, 0.02);
            r_pert += r_dir * ring;
            if (t_drop < 0.10 && d_drop < 0.035) {
                rain_crown += (1.0 - t_drop / 0.10) * (1.0 - d_drop / 0.035);
            }
        }
        n = normalize(n + vec3(r_pert.x, 0.0, r_pert.y) * (0.85 * rain_f * r_dist_fade));
        rain_crown = clamp(rain_crown * rain_f * r_dist_fade * 0.22, 0.0, 0.35);
    }

    bool underwater = ro.y < v_world_pos.y;

    // Refraction with fallback if perturbed sample hits above-water terrain or foreground occluders.
    vec2 refr_offset = n.xz * 0.018 * clamp(water_depth * 0.25, 0.0, 1.0);
    vec2 refr_uv = clamp(screen_uv + refr_offset, vec2(0.0), vec2(1.0));
    if (!underwater) {
        float refr_d = texelFetch(u_depth, clamp(ivec2(refr_uv * vec2(depth_size)), ivec2(0), depth_size - 1), 0).r;
        if (refr_d <= 1e-6 || refr_d > gl_FragCoord.z || reconstruct_world(refr_uv, refr_d).y > v_world_pos.y) {
            refr_uv = screen_uv;
        }
    }
    vec3 bed_color = texture(u_scene_color, refr_uv).rgb;

    // Lighting weights shared across deep scatter, reflections, specular, and foam.
    float night = smoothstep(0.04, -0.14, l.y);
    vec3 moon_dir = normalize(-l);
    float moon_weight = smoothstep(0.05, -0.08, l.y) * max(moon_dir.y, 0.0);
    float sun_above = smoothstep(-0.02, 0.03, l.y);

    // Shallow-readable clear coastal/alpine water -> turbid overcast rain absorption.
    float clarity_scale = 1.0 / clamp(pc.clarity, 0.1, 5.0);
    vec3 k_clear = vec3(0.26, 0.14, 0.16) * clarity_scale;
    vec3 k_overcast = (vec3(0.450, 0.110, 0.220) + 0.150) * clarity_scale;
    vec3 absorption = exp(-water_depth * mix(k_clear, k_overcast, precip_w_top));
    float water_light = clamp(max(l.y, 0.0) * 2.2, 0.0, 1.0) * sun_above + 0.06 * moon_weight + 0.015;
    float shallow_t = exp(-water_depth * 0.35);
    vec3 base_scatter = mix(pc.deep_color_refl.rgb, pc.shallow_color_ext.rgb, shallow_t);
    vec3 deep_scatter = mix(base_scatter, vec3(0.006, 0.012, 0.015), precip_w_top * 0.92) * water_light;
    vec3 refracted = mix(deep_scatter, bed_color, absorption);

    vec3 color;
    float shadow = sample_csm_shadow(v_world_pos, dist);
    if (underwater) {
        // Continuous liquid-mirror underside ceiling with zero critical-angle ring
        // and no spotted noise — smoothly blends sky refraction into wave reflection.
        vec3 n_dn = normalize(-v_normal - vec3(rx, 0.0, rz) * 1.35);
        float cos_theta = max(dot(n_dn, v), 0.0);
        float grazing = pow(1.0 - cos_theta, 2.0);
        float refl_mix = clamp(0.16 + 0.68 * grazing, 0.16, 0.84);

        // Refracted outside world with chromatic dispersion across all viewing angles.
        vec2 uw_refr_off = n_dn.xz * 0.062 * (1.0 - cos_theta * 0.42);
        vec2 uv_r = clamp(screen_uv + uw_refr_off * 0.92, vec2(0.002), vec2(0.998));
        vec2 uv_g = clamp(screen_uv + uw_refr_off, vec2(0.002), vec2(0.998));
        vec2 uv_b = clamp(screen_uv + uw_refr_off * 1.08, vec2(0.002), vec2(0.998));
        vec3 transmit_col = vec3(
            texture(u_scene_color, uv_r).r,
            texture(u_scene_color, uv_g).g,
            texture(u_scene_color, uv_b).b
        ) * vec3(0.76, 0.94, 0.98);

        // Bright refracted Sun & Moon disc shimmer shining down through the ripples.
        vec3 refr_ray = normalize(mix(-v, refract(-v, n_dn, 1.333), 0.65));
        float sun_win = pow(max(dot(refr_ray, l), 0.0), 42.0) * 3.8 + pow(max(dot(refr_ray, l), 0.0), 220.0) * 12.0;
        float moon_win = pow(max(dot(refr_ray, moon_dir), 0.0), 64.0) * 1.4 * moon_weight;
        float r_cam = u_atmo.radii_km.x + max(v_world_pos.y * 0.001, 0.002);
        vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, l.y)).rgb;
        transmit_col += sun_t * min(sun_win, 12.0) * sun_above + vec3(0.32, 0.46, 0.78) * moon_win;

        // Smooth wave-slope-driven water reflection (replaces spotted TIR noise).
        float wave_slope = clamp(length(n_dn.xz) * 2.4, 0.0, 1.0);
        vec3 water_refl = mix(vec3(0.010, 0.044, 0.068), vec3(0.032, 0.125, 0.165), wave_slope) * water_light;
        color = mix(transmit_col, water_refl, refl_mix);

        // Continuous glossy wave highlights across all angles (including straight overhead).
        vec3 sky_h = normalize(normalize(vec3(l.x, 0.88, l.z)) + v);
        float crest_sheen = pow(max(dot(n_dn, sky_h), 0.0), 36.0) * 0.24
            + pow(max(dot(n_dn, sky_h), 0.0), 180.0) * 1.35;
        float overhead_rip = wave_slope * 0.18 * (1.0 - grazing * 0.5);
        color += (vec3(0.76, 0.92, 0.98) * 0.65 + sun_t * 0.35)
            * (crest_sheen + overhead_rip) * water_light * sun_above;

        // Reflected dynamic point lights on the underside of the water ripples.
        for (int pli = 0; pli < MAX_POINT_LIGHTS; pli++) {
            vec4 col_int = u_shadow.point_lights_col_int[pli];
            if (col_int.w <= 0.001) continue;
            vec4 pos_rad = u_shadow.point_lights_pos_rad[pli];
            vec3 to_l = pos_rad.xyz - v_world_pos;
            float d2 = dot(to_l, to_l);
            float rad = max(pos_rad.w, 0.1) * 1.4;
            if (d2 >= rad * rad) continue;
            float d = sqrt(d2);
            vec3 pl = to_l / max(d, 1e-4);
            float win = clamp(1.0 - pow(d / rad, 4.0), 0.0, 1.0);
            float att = (win * win) / (d2 + 1.2);
            vec3 ph = normalize(pl + v);
            float p_ndh = max(dot(n_dn, ph), 0.0);
            float p_spec = pow(p_ndh, 96.0) * 3.8 + pow(p_ndh, 18.0) * 0.45;
            color += col_int.rgb * col_int.w * att * p_spec;
        }

        // Richer oceanic Beer-Lambert distance fog matching clipmap.frag (turquoise day -> indigo night).
        vec3 uw_trans = exp(-dist * vec3(0.046, 0.016, 0.010));
        float fwd_sun = pow(max(dot(-v, l), 0.0), 3.0) * sun_above;
        float fwd_moon = pow(max(dot(-v, moon_dir), 0.0), 3.0) * moon_weight;
        vec3 day_uw_fog = mix(vec3(0.006, 0.028, 0.050), vec3(0.016, 0.072, 0.098), clamp(-v.y * 0.5 + 0.5, 0.0, 1.0))
            + vec3(0.020, 0.068, 0.082) * fwd_sun;
        vec3 night_uw_fog = mix(vec3(0.008, 0.018, 0.048), vec3(0.016, 0.036, 0.082), clamp(-v.y * 0.5 + 0.5, 0.0, 1.0))
            + vec3(0.022, 0.045, 0.092) * fwd_moon;
        vec3 uw_fog = mix(day_uw_fog, night_uw_fog, night) * water_light;
        color = color * uw_trans + uw_fog * (vec3(1.0) - uw_trans);
    } else {
        // Exact unpolarized dielectric Fresnel (eta = 1/1.333) + binary-refined SSR + sky & cloud reflection fallback.
        float cos_theta = max(dot(n, v), 0.0);
        float fresnel = fresnel_water(cos_theta);
        vec3 refl_dir = normalize(reflect(-v, n));
        refl_dir.y = max(refl_dir.y, 0.015);
        vec3 sky_refl = sample_sky(refl_dir)
            + mix(vec3(0.007, 0.012, 0.026), vec3(0.0025, 0.005, 0.014), clamp(refl_dir.y * 1.4, 0.0, 1.0)) * night;
        float r_cam = u_atmo.radii_km.x + max(v_world_pos.y * 0.001, 0.002);
        vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, l.y)).rgb;

        // Pitch-invariant two-layer analytical cloud reflection matching clouds.comp across
        // all times of day & weather (no screen-space sky_clip pop when tilting camera).
        float t_cloud_r = (2100.0 - v_world_pos.y) / max(refl_dir.y, 0.04);
        float cloud_speed = max(u_atmo.tuning_b.x, 0.0);
        vec2 wind_macro = vec2(time_s * 18.0, time_s * 7.5) * cloud_speed;
        vec2 wind_puff = vec2(time_s * 28.0, -time_s * 11.0) * cloud_speed;
        vec2 hit_xz = v_world_pos.xz + refl_dir.xz * min(t_cloud_r, 20000.0);
        vec4 w_macro = texture(u_cloud_weather, (hit_xz + wind_macro) * (1.0 / 16000.0));
        vec4 w_puff = texture(u_cloud_weather, (hit_xz + wind_puff) * (1.35 / 16000.0));
        float base_cov = max(w_macro.r * 0.92, w_puff.g * 0.85);
        float cloud_type = mix(w_puff.b * 0.65, w_macro.b, w_macro.r);
        float cov_boost = u_atmo.radii_km.w + u_atmo.tuning_a.w;
        float cloud_cov = clamp(base_cov + cov_boost * (0.45 + 0.55 * cloud_type), 0.0, 1.0);
        float cloud_r = smoothstep(0.28, 0.76, cloud_cov) * smoothstep(0.02, 0.14, refl_dir.y);
        float sun_hg = pow(max(dot(refl_dir, l), 0.0), 6.0);
        vec3 cloud_day = sun_t * (1.85 + 2.4 * sun_hg) * (0.45 + 0.55 * sun_above)
            + sample_sky(vec3(0.0, 0.85, 0.0)) * 0.72;
        vec3 cloud_night = vec3(0.03, 0.045, 0.085) * max(moon_weight, 0.15);
        vec3 cloud_refl_col = mix(cloud_night, cloud_day, sun_above);
        sky_refl = mix(sky_refl, cloud_refl_col, cloud_r * 0.85);

        if (precip_w_top > 0.001) {
            float day_k = smoothstep(-0.08, 0.22, l.y);
            vec3 overcast_sky = mix(vec3(0.022, 0.030, 0.046), vec3(0.24, 0.28, 0.33), day_k);
            sky_refl = mix(sky_refl, overcast_sky, precip_w_top * 0.92);
        }
        vec4 hm_refl = trace_heightmap_reflection(v_world_pos, refl_dir, l, sun_t, night);
        vec3 env_refl = mix(sky_refl, hm_refl.rgb, hm_refl.a * smoothstep(0.20, 1.8, water_depth));
        vec4 ssr = trace_ssr(v_world_pos, refl_dir, dist, v_world_pos.y);
        vec3 reflected = mix(env_refl, ssr.rgb, ssr.a * 0.94);
        if (precip_w_top > 0.001) {
            float day_k = smoothstep(-0.08, 0.22, l.y);
            // Only apply gentle distance mist matting beyond 180 m so near/mid reflections stay sharp.
            float refl_dist_matte = smoothstep(180.0, 950.0, dist);
            vec3 overcast_mist = mix(vec3(0.020, 0.028, 0.042), vec3(0.42, 0.46, 0.50), day_k);
            reflected = mix(reflected, overcast_mist, refl_dist_matte * 0.38 * precip_w_top);
        }

        // Sun specular glint modulated by CSM and two-scale soft cloud shadows.
        float water_cloud_sh = 0.0;
        if (l.y > 0.05) {
            float t_cloud = (2200.0 - v_world_pos.y) / l.y;
            vec2 proj_xz = v_world_pos.xz + l.xz * max(t_cloud, 0.0);
            vec2 uv_c1 = (proj_xz + vec2(time_s * 14.0, time_s * 6.0)) * (1.0 / 6500.0);
            vec2 uv_c2 = (proj_xz + vec2(time_s * 22.0, -time_s * 9.0)) * (1.0 / 3200.0);
            float c1 = texture(u_cloud_weather, uv_c1).r;
            float c2 = texture(u_cloud_weather, uv_c2).g;
            float cloud_cov = clamp(max(c1 * 0.88, c2 * 0.78) + u_atmo.radii_km.w * 0.55, 0.0, 1.0);
            water_cloud_sh = smoothstep(0.30, 0.82, cloud_cov) * smoothstep(0.05, 0.16, l.y);
            shadow *= mix(1.0, 0.35, water_cloud_sh);
        }

        vec3 h = normalize(l + v);
        float ndh = max(dot(n, h), 0.0);
        // Dual-lobe sun sparkle: broad wave sheen + sharp capillary facet glitter (AgX-safe clamp).
        float spec_glint = (pow(ndh, 52.0) * 1.15 + pow(ndh, 420.0) * 20.0) * shadow * sun_above;
        spec_glint = min(spec_glint, 18.0);
        vec3 sun_spec = sun_t * spec_glint;
        if (moon_weight > 0.001) {
            vec3 mh = normalize(moon_dir + v);
            float m_ndh = max(dot(n, mh), 0.0);
            float m_spec = pow(m_ndh, 64.0) * 0.45 + pow(m_ndh, 320.0) * 2.8;
            sun_spec += vec3(0.35, 0.48, 0.78) * m_spec * moon_weight * shadow;
        }

        float refl_fresnel = clamp(fresnel * max(u_atmo.tuning_b.z, 0.0) * 1.12 * clamp(pc.deep_color_refl.a, 0.0, 2.5), 0.03, 0.96);
        float mist_refl_atten = mix(1.0, 0.55, local_fog);
        color = mix(refracted, reflected, refl_fresnel * mist_refl_atten) + sun_spec * mix(1.0, 0.08, precip_w_top) * mist_refl_atten;
        color *= mix(1.0, 0.68, water_cloud_sh * sun_above * (1.0 - precip_w_top * 0.8));
        // Under overcast precipitation, pull lake saturation ~30% down toward cold steel grey-blue.
        if (precip_w_top > 0.001) {
            float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
            vec3 steel_tint = vec3(0.86, 0.96, 1.06) * luma;
            color = mix(color, steel_tint, 0.30 * precip_w_top);
        }

        // External dynamic HDR point light dual-lobe reflections on water ripples.
        for (int pli = 0; pli < MAX_POINT_LIGHTS; pli++) {
            vec4 col_int = u_shadow.point_lights_col_int[pli];
            if (col_int.w <= 0.001) continue;
            vec4 pos_rad = u_shadow.point_lights_pos_rad[pli];
            vec3 to_l = pos_rad.xyz - v_world_pos;
            float d2 = dot(to_l, to_l);
            float rad = max(pos_rad.w, 0.1) * 1.4;
            if (d2 >= rad * rad) continue;
            float d = sqrt(d2);
            vec3 pl = to_l / max(d, 1e-4);
            float win = clamp(1.0 - pow(d / rad, 4.0), 0.0, 1.0);
            float att = (win * win) / (d2 + 1.2);
            vec3 ph = normalize(pl + v);
            float p_ndh = max(dot(n, ph), 0.0);
            float p_spec = (pow(p_ndh, 180.0) * 5.2 + pow(p_ndh, 24.0) * 0.95) * mix(0.35, 1.0, fresnel)
                + max(dot(n, pl), 0.0) * 0.14;
            color += col_int.rgb * col_int.w * att * p_spec;
        }
    }

    if (!underwater) {
        // Seamless water-edge feather blending smoothly into the wet pebble shoreline.
        float edge_blend = smoothstep(0.0, 0.18, water_depth);
        color = mix(bed_color, color, edge_blend);

        float depth_aa = max(fwidth(water_depth), 0.05);
        float foam_noise = ripple_fbm(v_world_pos.xz * 0.52 + vec2(time_s * 0.18, -time_s * 0.12));
        float foam_fine = noise2d(v_world_pos.xz * 1.65 - vec2(time_s * 0.10, time_s * 0.08));
        float foam_pat = foam_noise * 0.65 + foam_fine * 0.35;
        float foam_inner = smoothstep(0.0, max(0.18, depth_aa * 1.8), water_depth);
        float foam_band = exp(-water_depth * 2.8) * foam_inner;
        float foam_dist_fade = mix(0.10, 0.04, smoothstep(80.0, 480.0, dist));
        float foam_mult = clamp(pc.foam_intensity, 0.0, 3.5);
        float shore_foam = foam_band * smoothstep(0.38, 0.80, foam_pat) * foam_dist_fade * foam_mult;
        float contact_foam = exp(-water_depth * 6.5) * smoothstep(0.0, 0.06, water_depth) * smoothstep(0.35, 0.78, foam_pat) * 0.36 * foam_mult;
        float crest_foam = max(
            smoothstep(0.75, 0.98, v_wave_crest) * smoothstep(0.50, 0.85, foam_noise) * 0.08,
            fft_foam * smoothstep(0.32, 0.80, foam_pat) * mix(0.10, 0.28, precip_w_top)
        ) * foam_mult;
        vec3 foam_day = mix(vec3(0.45, 0.52, 0.58), vec3(0.90, 0.94, 0.97), max(l.y, 0.2) * shadow);
        vec3 foam_night = vec3(0.06, 0.09, 0.15) * max(moon_weight, 0.25);
        vec3 foam_col = mix(foam_night, foam_day, sun_above);
        float swe_foam = swe_foam_grad * smoothstep(0.40, 0.82, foam_pat) * 0.42 * foam_mult;
        if (pc.debug_mode > 0u) {
            vec2 dbg_uv = (v_world_pos.xz - pc.swe_origin_xz) / max(pc.swe_world_size_m, 1.0) + 0.5;
            bool in_swe = dbg_uv.x > 0.005 && dbg_uv.x < 0.995 && dbg_uv.y > 0.005 && dbg_uv.y < 0.995;
            vec2 suv = clamp(dbg_uv, vec2(0.004), vec2(0.996));
            float dbg_edge = min(min(dbg_uv.x, 1.0 - dbg_uv.x), min(dbg_uv.y, 1.0 - dbg_uv.y));
            float dbg_sponge = smoothstep(0.0, 0.08, dbg_edge);
            vec3 dbg_col = color * (pc.debug_mode == 3u ? 0.45 : 0.55);
            if (in_swe && (pc.debug_mode == 1u || pc.debug_mode == 4u)) {
                float e = 1.0 / 256.0;
                float dbg_h = texture(u_swe_state, suv).r;
                float hl = texture(u_swe_state, clamp(suv - vec2(e, 0.0), vec2(0.004), vec2(0.996))).r;
                float hr = texture(u_swe_state, clamp(suv + vec2(e, 0.0), vec2(0.004), vec2(0.996))).r;
                float hd = texture(u_swe_state, clamp(suv - vec2(0.0, e), vec2(0.004), vec2(0.996))).r;
                float hu = texture(u_swe_state, clamp(suv + vec2(0.0, e), vec2(0.004), vec2(0.996))).r;
                float dbg_lap = dbg_h - 0.25 * (hl + hr + hd + hu);
                float dbg_grad = length(vec2(hr - hl, hu - hd));
                float ring_mag = clamp((dbg_grad * 14.0 + abs(dbg_lap) * 28.0) * dbg_sponge, 0.0, 1.0);
                vec3 neg_c = vec3(0.08, 0.62, 1.0);
                vec3 pos_c = vec3(1.0, 0.84, 0.14);
                vec3 wave_c = (dbg_lap >= 0.0) ? pos_c : neg_c;
                dbg_col = mix(dbg_col, wave_c, ring_mag * 0.85);
                float contour = smoothstep(0.84, 0.96, abs(fract(dbg_h * 40.0) - 0.5) * 2.0) * smoothstep(0.08, 0.25, ring_mag);
                dbg_col = mix(dbg_col, vec3(1.0), contour * 0.75);
            }
            if (pc.debug_mode == 2u) {
                float d_norm = clamp(water_depth / 20.0, 0.0, 1.0);
                vec3 depth_col = mix(vec3(0.15, 0.92, 0.74), vec3(0.04, 0.14, 0.36), d_norm);
                dbg_col = mix(dbg_col, depth_col, 0.50);
                float d_line = smoothstep(0.92, 0.99, abs(fract(water_depth) - 0.5) * 2.0);
                dbg_col = mix(dbg_col, vec3(1.0), d_line * 0.45);
            } else if (pc.debug_mode == 3u) {
                vec3 foam_vis = vec3(shore_foam * 4.0, contact_foam * 3.0, (swe_foam + crest_foam) * 3.5);
                dbg_col = mix(dbg_col, clamp(foam_vis, 0.0, 1.0), clamp(length(foam_vis), 0.0, 0.9));
            } else if (pc.debug_mode == 4u) {
                float d_line = smoothstep(0.94, 0.99, abs(fract(water_depth * 0.5) - 0.5) * 2.0);
                dbg_col = mix(dbg_col, vec3(0.25, 0.9, 0.75), d_line * 0.35);
            }
            color = dbg_col;
        } else {
            color = mix(color, foam_col, clamp(shore_foam + contact_foam + crest_foam + swe_foam, 0.0, 0.50));
        }
        if (rain_crown > 0.001) {
            color += foam_col * rain_crown;
        }

        // Froxel volumetric fog integration (sampled earlier for local_fog coupling).
        color = color * fog_vol.a + fog_vol.rgb;

        // Unified low-lying shore/cove water steam anchored to 3D froxel local_fog (no double-fogging).
        float rain_w = clamp(u_atmo.weather_and_season.y, 0.0, 1.0);
        float snow_w = clamp(u_atmo.weather_and_season.z, 0.0, 1.0);
        float precip_w = max(rain_w, snow_w);
        if (precip_w > 0.001 || local_fog > 0.01) {
            float day_k = smoothstep(-0.08, 0.22, l.y);
            float cove_n = ripple_fbm(v_world_pos.xz * 0.042 + vec2(time_s * 0.012, -time_s * 0.008));
            float cove_wisp = noise2d(v_world_pos.xz * 0.095 - vec2(time_s * 0.018, time_s * 0.010));
            float steam_strength = max(local_fog, precip_w * 0.36);
            // Thinner, more broken noise-sculpted shore/cove steam drifting in delicate wisps.
        // Soften shallow-water cove mist decay so submerged ridge contours don't form a hard diagonal line.
        float cove_mist = exp(-water_depth * 0.24)
            * smoothstep(18.0, 115.0, dist)
            * smoothstep(0.42, 0.84, cove_n * 0.68 + cove_wisp * 0.32)
            * steam_strength
            * (1.0 - local_fog * 0.55)
            * 0.24;
            vec3 cove_col = mix(vec3(0.36, 0.41, 0.46) * day_k, fog_vol.rgb / max(local_fog, 0.15), clamp(local_fog * 1.4, 0.0, 0.85));
            color = mix(color, cove_col, clamp(cove_mist, 0.0, 0.30));
        }

        float alt_att = exp(-max(v_world_pos.y - 180.0, 0.0) * mix(0.0011, 0.00072, precip_w));
        float fade_start = mix(680.0, 440.0, precip_w);
        float fade_rate = mix(0.00023, 0.00029, precip_w);
        float far_fade = clamp(1.0 - exp(-max(dist - fade_start, 0.0) * fade_rate * alt_att), 0.0, mix(0.74, 0.84, precip_w));
        float ocean_horizon = smoothstep(1400.0, 4200.0, dist);
        far_fade = max(far_fade, ocean_horizon);
        vec3 horizon = sample_sky(normalize(vec3(-v.x, max(-v.y, 0.025), -v.z))) + vec3(0.007, 0.012, 0.026) * night;
        if (precip_w > 0.001) {
            float day_k = smoothstep(-0.08, 0.22, l.y);
            // Match clouds.comp & sky_hdr.frag exact overcast horizon color so distant ocean melts seamlessly.
            vec3 overcast_hor = vec3(0.24, 0.28, 0.33) * day_k;
            vec3 fog_night = vec3(0.015, 0.020, 0.030);
            vec3 w_fog_col = mix(fog_night, overcast_hor, day_k);
            horizon = mix(horizon, w_fog_col, precip_w * 0.96);
        }
        if (bed_depth <= 1e-6) {
            // Distant ocean past terrain edge: blend into the exact pre-composited sky+cloud
            // pixel behind the water so there is ZERO sharp pale ocean horizon band.
            vec3 exact_sky = texture(u_scene_color, screen_uv).rgb;
            horizon = mix(horizon, exact_sky, 0.96);
            far_fade = max(far_fade, smoothstep(900.0, 2200.0, dist));
        }
        color = mix(color, horizon, far_fade);
    }

    o_hdr_color = vec4(max(color, vec3(0.0)), 1.0);
}
