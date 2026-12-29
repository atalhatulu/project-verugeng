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
    float stored = texture(u_csm_array, vec3(uv, float(cascade))).r;
    return (ndc.z - 0.002 <= stored) ? 1.0 : 0.25;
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
            float fade = smoothstep(0.0, 0.16, edge);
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

    // Distance-faded delicate capillary wind ripples so reflections stay crisp.
    float ripple_fade = mix(0.32, 0.56, 1.0 - smoothstep(150.0, 1800.0, dist));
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
    vec3 n = normalize(v_normal + vec3(rx, 0.0, rz) * ripple_fade);

    // Refraction with fallback if perturbed sample hits above-water terrain or foreground occluders.
    vec2 refr_offset = n.xz * 0.018 * clamp(water_depth * 0.25, 0.0, 1.0);
    vec2 refr_uv = clamp(screen_uv + refr_offset, vec2(0.0), vec2(1.0));
    float refr_d = texelFetch(u_depth, clamp(ivec2(refr_uv * vec2(depth_size)), ivec2(0), depth_size - 1), 0).r;
    if (refr_d <= 1e-6 || refr_d > gl_FragCoord.z || reconstruct_world(refr_uv, refr_d).y > v_world_pos.y) {
        refr_uv = screen_uv;
    }
    vec3 bed_color = texture(u_scene_color, refr_uv).rgb;

    // Lighting weights shared across deep scatter, reflections, specular, and foam.
    float night = smoothstep(0.04, -0.14, l.y);
    vec3 moon_dir = normalize(-l);
    float moon_weight = smoothstep(0.05, -0.08, l.y) * max(moon_dir.y, 0.0);
    float sun_above = smoothstep(-0.02, 0.03, l.y);

    // Beer-Lambert absorption for clear emerald-turquoise shallows -> deep alpine blue.
    vec3 absorption = exp(-water_depth * vec3(0.55, 0.19, 0.22));
    float water_light = clamp(max(l.y, 0.0) * 2.2, 0.0, 1.0) * sun_above + 0.06 * moon_weight + 0.015;
    vec3 deep_scatter = vec3(0.004, 0.022, 0.032) * water_light;
    vec3 refracted = mix(deep_scatter, bed_color, absorption);

    bool underwater = ro.y < v_world_pos.y;
    vec3 color;
    float shadow = sample_csm_shadow(v_world_pos, dist);
    if (underwater) {
        n = -n;
        float cos_theta = max(dot(n, v), 0.0);
        float snell = smoothstep(0.58, 0.74, cos_theta);
        vec3 tir_col = vec3(0.012, 0.048, 0.068) * water_light;
        vec3 transmit_col = bed_color * vec3(0.65, 0.88, 0.92);
        color = mix(tir_col, transmit_col, snell) * exp(-dist * vec3(0.14, 0.05, 0.03));
    } else {
        // Schlick Fresnel + binary-refined SSR + sky & cloud reflection fallback.
        float cos_theta = max(dot(n, v), 0.0);
        float fresnel = 0.02 + 0.98 * pow(1.0 - cos_theta, 5.0);
        vec3 refl_dir = normalize(reflect(-v, n));
        refl_dir.y = max(refl_dir.y, 0.015);
        vec3 sky_refl = sample_sky(refl_dir)
            + mix(vec3(0.007, 0.012, 0.026), vec3(0.0025, 0.005, 0.014), clamp(refl_dir.y * 1.4, 0.0, 1.0)) * night;
        float r_cam = u_atmo.radii_km.x + max(v_world_pos.y * 0.001, 0.002);
        vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, l.y)).rgb;

        // Physically-lit analytical cloud reflection fallback (for off-screen/occluded sky rays).
        float t_cloud_r = (2100.0 - v_world_pos.y) / max(refl_dir.y, 0.04);
        vec2 wind_r = vec2(time_s * 14.0, time_s * 6.0);
        vec2 cloud_uv_r = (v_world_pos.xz + refl_dir.xz * min(t_cloud_r, 20000.0) + wind_r) * (1.0 / 16000.0);
        float cloud_cov = clamp(texture(u_cloud_weather, cloud_uv_r).r + u_atmo.radii_km.w * 0.65, 0.0, 1.0)
            * (0.78 + 0.35 * ripple_fbm(cloud_uv_r * 6.0));
        float cloud_r = smoothstep(0.28, 0.76, cloud_cov) * smoothstep(0.02, 0.14, refl_dir.y);
        float sun_hg = pow(max(dot(refl_dir, l), 0.0), 6.0);
        vec3 cloud_day = sun_t * (1.85 + 2.4 * sun_hg) * (0.45 + 0.55 * sun_above)
            + sample_sky(vec3(0.0, 0.85, 0.0)) * 0.72;
        vec3 cloud_night = vec3(0.03, 0.045, 0.085) * max(moon_weight, 0.15);
        vec3 cloud_refl_col = mix(cloud_night, cloud_day, sun_above);
        sky_refl = mix(sky_refl, cloud_refl_col, cloud_r * 0.85);

        // On-screen exact volumetric cloud reflection from pre-composited HDR scene buffer.
        vec4 sky_clip = u_frame.view_proj * vec4(ro + refl_dir * 50000.0, 1.0);
        if (sky_clip.w > 0.0) {
            vec2 sky_uv = (sky_clip.xyz / sky_clip.w).xy * 0.5 + 0.5;
            if (sky_uv.x > 0.0 && sky_uv.x < 1.0 && sky_uv.y > 0.0 && sky_uv.y < 1.0) {
                ivec2 depth_size = textureSize(u_depth, 0);
                ivec2 sdp = clamp(ivec2(sky_uv * vec2(depth_size)), ivec2(0), depth_size - 1);
                float sd = texelFetch(u_depth, sdp, 0).r;
                if (sd <= 1e-6) {
                    float edge_dist = min(min(sky_uv.x, 1.0 - sky_uv.x), min(sky_uv.y, 1.0 - sky_uv.y));
                    sky_refl = mix(sky_refl, texture(u_scene_color, sky_uv).rgb, smoothstep(0.0, 0.08, edge_dist));
                }
            }
        }

        vec4 hm_refl = trace_heightmap_reflection(v_world_pos, refl_dir, l, sun_t, night);
        vec3 env_refl = mix(sky_refl, hm_refl.rgb, hm_refl.a * smoothstep(0.20, 1.8, water_depth));
        vec4 ssr = trace_ssr(v_world_pos, refl_dir, dist, v_world_pos.y);
        vec3 reflected = mix(env_refl, ssr.rgb, ssr.a * 0.94);

        // Sun specular glint modulated by CSM and cloud shadows.
        if (l.y > 0.05) {
            float t_cloud = (2200.0 - v_world_pos.y) / l.y;
            vec2 wind = vec2(time_s * 14.0, time_s * 6.0);
            vec2 cloud_uv = (v_world_pos.xz + l.xz * max(t_cloud, 0.0) + wind) * (1.0 / 16000.0);
            shadow *= mix(1.0, 0.32, smoothstep(0.25, 0.85, clamp(texture(u_cloud_weather, cloud_uv).r + u_atmo.radii_km.w * 0.65, 0.0, 1.0)));
        }

        vec3 h = normalize(l + v);
        float ndh = max(dot(n, h), 0.0);
        float spec_glint = (pow(ndh, 160.0) * 6.5 + pow(ndh, 640.0) * 22.0) * shadow * sun_above;
        spec_glint = min(spec_glint, 16.0);
        vec3 sun_spec = sun_t * spec_glint;
        if (moon_weight > 0.001) {
            vec3 mh = normalize(moon_dir + v);
            float m_ndh = max(dot(n, mh), 0.0);
            sun_spec += vec3(0.35, 0.48, 0.78) * pow(m_ndh, 240.0) * 2.2 * moon_weight * shadow;
        }

        color = mix(refracted, reflected, clamp(fresnel, 0.02, 0.88)) + sun_spec;

        // External dynamic HDR point light reflections on water ripples.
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
            float p_spec = pow(p_ndh, 120.0) * 3.5 + max(dot(n, pl), 0.0) * 0.18;
            color += col_int.rgb * col_int.w * att * p_spec;
        }
    }

    // Seamless water-edge feather blending smoothly into the wet pebble shoreline.
    float edge_blend = smoothstep(0.0, 0.18, water_depth);
    color = mix(bed_color, color, edge_blend);
    if (!underwater) {
        float depth_aa = max(fwidth(water_depth), 0.05);
        float foam_noise = ripple_fbm(v_world_pos.xz * 0.52 + vec2(time_s * 0.18, -time_s * 0.12));
        float foam_fine = noise2d(v_world_pos.xz * 1.65 - vec2(time_s * 0.10, time_s * 0.08));
        float foam_pat = foam_noise * 0.65 + foam_fine * 0.35;
        float foam_inner = smoothstep(0.0, max(0.18, depth_aa * 1.8), water_depth);
        float foam_band = exp(-water_depth * 2.8) * foam_inner;
        float foam_dist_fade = mix(0.24, 0.10, smoothstep(80.0, 480.0, dist));
        float shore_foam = foam_band * smoothstep(0.38, 0.80, foam_pat) * foam_dist_fade;
        float crest_foam = smoothstep(0.80, 0.98, v_wave_crest) * smoothstep(0.55, 0.85, foam_noise) * 0.08;
        vec3 foam_day = mix(vec3(0.45, 0.52, 0.58), vec3(0.90, 0.94, 0.97), max(l.y, 0.2) * shadow);
        vec3 foam_night = vec3(0.06, 0.09, 0.15) * max(moon_weight, 0.25);
        vec3 foam_col = mix(foam_night, foam_day, sun_above);
        color = mix(color, foam_col, clamp(shore_foam + crest_foam, 0.0, 0.52));
    }

    // Froxel volumetric fog integration.
    float froxel_z = clamp(log(max(dist, FROXEL_NEAR) / FROXEL_NEAR) / log(FROXEL_FAR / FROXEL_NEAR), 0.0, 1.0);
    vec4 fog_vol = texture(u_froxel_fog, vec3(screen_uv, froxel_z));
    color = color * fog_vol.a + fog_vol.rgb;

    float alt_att = exp(-max(v_world_pos.y - 180.0, 0.0) * 0.0011);
    float far_fade = clamp(1.0 - exp(-max(dist - 680.0, 0.0) * 0.00023 * alt_att), 0.0, 0.74);
    float ocean_horizon = smoothstep(2600.0, 7800.0, dist);
    far_fade = max(far_fade, ocean_horizon);
    vec3 horizon = sample_sky(normalize(vec3(-v.x, max(-v.y, 0.025), -v.z))) + vec3(0.007, 0.012, 0.026) * night;
    color = mix(color, horizon, far_fade);

    o_hdr_color = vec4(max(color, vec3(0.0)), 1.0);
}
