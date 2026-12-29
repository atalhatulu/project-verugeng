#version 460

#include "frame_constants.glsl"
#include "atmosphere_constants.glsl"
#include "shadow_constants.glsl"

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec3 v_color;
layout(location = 3) in float v_archetype;
layout(location = 4) in float v_crown_ao;
layout(location = 5) in vec3 v_local_pos;
layout(location = 6) in float v_tip_weight;
layout(location = 7) in vec2 v_uv;
layout(location = 8) in float v_biome_var;

layout(location = 0) out vec4 o_hdr_color;

layout(set = 0, binding = 8) uniform sampler2D u_transmittance;
layout(set = 0, binding = 9) uniform sampler2D u_sky_view;
layout(set = 0, binding = 10) uniform sampler2DArray u_csm_array;
layout(set = 0, binding = 11) uniform sampler3D u_froxel_fog;
layout(set = 0, binding = 12) uniform sampler2D u_cloud_weather;
layout(set = 0, binding = 13) uniform sampler2D u_branch_tex;
layout(set = 0, binding = 14) uniform sampler2D u_bark_tex;
layout(set = 0, binding = 15) uniform sampler2D u_impostor_tex;
layout(set = 0, binding = 16) uniform sampler2D u_rock_tex;

const float FROXEL_NEAR = 1.0;
const float FROXEL_FAR = 1200.0;
const float WATER_LEVEL = 195.0;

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

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float sample_csm_shadow(vec3 world_pos, vec3 n, float dist) {
    int cascade = 2;
    if (dist < u_shadow.cascade_splits_m.x) {
        cascade = 0;
    } else if (dist < u_shadow.cascade_splits_m.y) {
        cascade = 1;
    }
    vec3 offset_pos = world_pos + n * (0.08 + float(cascade) * 0.12);
    vec4 sc = u_shadow.cascade_view_proj[cascade] * vec4(offset_pos, 1.0);
    vec3 ndc = sc.xyz / max(sc.w, 1e-5);
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    const vec2 PCF4[4] = vec2[4](
        vec2(-0.58, -0.35), vec2(0.45, -0.62),
        vec2(-0.32,  0.65), vec2(0.62,  0.42)
    );
    float ang = hash21(gl_FragCoord.xy) * 6.2831853;
    float cs = cos(ang); float sn = sin(ang);
    mat2 rot = mat2(cs, -sn, sn, cs);
    float texel = (1.6 + float(cascade) * 0.6) / max(u_shadow.cascade_splits_m.w, 1.0);
    float bias = 0.0018 + float(cascade) * 0.0005;
    float lit = 0.0;
    for (int i = 0; i < 4; i++) {
        vec2 suv = clamp(uv + (rot * PCF4[i]) * texel, vec2(0.0), vec2(1.0));
        float stored = texture(u_csm_array, vec3(suv, float(cascade))).r;
        lit += (ndc.z - bias <= stored) ? 1.0 : 0.28;
    }
    return lit * 0.25;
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

void main() {
    vec4 branch_sample = vec4(1.0);
    bool is_impostor = v_uv.x >= 3.5;
    bool is_bark_uv = v_uv.x >= 1.5 && !is_impostor;
    bool is_frond = v_uv.x >= 0.0 && !is_bark_uv && !is_impostor;
    if (is_impostor) {
        branch_sample = texture(u_impostor_tex, vec2(v_uv.x - 4.0, v_uv.y));
        if (branch_sample.a < 0.42) {
            discard;
        }
    } else if (is_frond) {
        branch_sample = texture(u_branch_tex, v_uv);
        if (branch_sample.a < 0.42) {
            discard;
        }
    }

    vec3 ro = u_frame.camera_pos_and_near.xyz;
    vec3 to_cam = ro - v_world_pos;
    float dist = length(to_cam);
    vec3 v = to_cam / max(dist, 1e-4);
    vec3 n = normalize(v_normal);
    vec3 l = normalize(u_frame.sun_dir_and_intensity.xyz);

    vec3 base_color = v_color;
    bool is_bark = !is_frond && !is_impostor && (v_archetype < 5.5) && (v_color.r > v_color.g * 1.05);
    float rock_wet = 0.0;
    float pom_self_shadow = 1.0;
    if (is_impostor) {
        vec3 imp_lin = (branch_sample.rgb * branch_sample.rgb) * v_color * 1.85;
        float luma = dot(imp_lin, vec3(0.299, 0.587, 0.114));
        base_color = mix(vec3(luma), imp_lin, 0.72) * pow(v_crown_ao, 0.55);
    } else if (is_frond && v_archetype > 6.5) {
        // 3-species Nordic shrub shading reusing u_branch_tex luminance detail
        float detail = dot(branch_sample.rgb, vec3(0.299, 0.587, 0.114));
        detail = detail * detail * 4.8;
        vec3 sp_col;
        if (v_biome_var < 0.35) {
            // Prostrate juniper
            sp_col = mix(vec3(0.052, 0.105, 0.056), vec3(0.088, 0.148, 0.072), v_tip_weight);
        } else if (v_biome_var <= 0.72) {
            // Nordic heather
            sp_col = mix(vec3(0.112, 0.088, 0.056), vec3(0.175, 0.118, 0.088), v_tip_weight);
        } else {
            // Dwarf birch / bilberry
            sp_col = mix(vec3(0.142, 0.128, 0.048), vec3(0.215, 0.158, 0.058), v_tip_weight);
        }
        base_color = sp_col * v_color * detail * mix(0.48, 1.0, smoothstep(-0.05, 0.50, v_local_pos.y));
    } else if (is_frond) {
        vec3 frond_lin = (branch_sample.rgb * branch_sample.rgb) * v_color * 2.15;
        float luma = dot(frond_lin, vec3(0.299, 0.587, 0.114));
        base_color = mix(vec3(luma), frond_lin, 0.72) * pow(v_crown_ao, 1.35);
    } else if (v_archetype > 5.5 && v_archetype < 6.5) {
        // Smooth 3-way Blended Triplanar Granite + Grazing-Tapered POM + Self-Shadowing
        vec3 tw = pow(abs(n), vec3(6.0));
        tw /= max(tw.x + tw.y + tw.z, 1e-4);
        vec2 uv_x = v_local_pos.zy * 0.72;
        vec2 uv_y = v_local_pos.xz * 0.72;
        vec2 uv_z = v_local_pos.xy * 0.72;

        vec3 an = abs(n);
        int dom_axis = (an.y >= an.x && an.y >= an.z) ? 1 : ((an.x >= an.z) ? 0 : 2);
        vec2 ruv = (dom_axis == 1) ? uv_y : ((dom_axis == 0) ? uv_x : uv_z);
        vec3 t_u = (dom_axis == 0) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 t_v = (dom_axis == 1) ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);

        if (dist < 36.0) {
            float grazing = pow(max(dot(n, v), 0.0), 1.5);
            float rock_pom_fade = 1.0 - smoothstep(14.0, 36.0, dist);
            float rock_pom_depth = 0.016 * rock_pom_fade * grazing;
            if (rock_pom_depth > 0.0005) {
                vec2 v_tan = vec2(dot(v, t_u), dot(v, t_v));
                float v_n = max(abs(dot(v, n)), 0.25);
                const int ROCK_POM_STEPS = 6;
                float layer_d = 1.0 / float(ROCK_POM_STEPS);
                vec2 p_step = (v_tan / v_n) * (rock_pom_depth * layer_d);
                float cur_d = 0.0;
                vec2 cur_uv = ruv;
                float cur_h = texture(u_rock_tex, cur_uv).a;
                float prev_diff = (1.0 - cur_h) - cur_d;
                for (int i = 0; i < ROCK_POM_STEPS; i++) {
                    if (cur_d >= (1.0 - cur_h)) {
                        break;
                    }
                    prev_diff = (1.0 - cur_h) - cur_d;
                    cur_uv -= p_step;
                    cur_d += layer_d;
                    cur_h = texture(u_rock_tex, cur_uv).a;
                }
                float after_diff = (1.0 - cur_h) - cur_d;
                float denom = max(prev_diff - after_diff, 1e-4);
                float w_interp = clamp(-after_diff / denom, 0.0, 1.0);
                vec2 pom_uv = cur_uv + p_step * w_interp;
                if (dom_axis == 1) {
                    uv_y = pom_uv;
                } else if (dom_axis == 0) {
                    uv_x = pom_uv;
                } else {
                    uv_z = pom_uv;
                }
                ruv = pom_uv;

                // 2-step POM self-shadowing toward sun
                float l_n = dot(l, n);
                if (l_n > 0.05) {
                    vec2 l_tan = vec2(dot(l, t_u), dot(l, t_v));
                    vec2 l_step = (l_tan / max(l_n, 0.25)) * (rock_pom_depth / 2.0);
                    float h0 = texture(u_rock_tex, ruv).a;
                    float occ = 0.0;
                    for (int s = 1; s <= 2; s++) {
                        float sh = texture(u_rock_tex, ruv + l_step * float(s)).a;
                        float ray_h = h0 + (1.0 - h0) * (float(s) / 2.0);
                        occ = max(occ, sh - ray_h);
                    }
                    pom_self_shadow = mix(1.0, 1.0 - clamp(occ * 2.2, 0.0, 0.65), rock_pom_fade);
                }
            }
        }

        vec4 rx = texture(u_rock_tex, uv_x);
        vec4 ry = texture(u_rock_tex, uv_y);
        vec4 rz = texture(u_rock_tex, uv_z);
        vec4 rk = rx * tw.x + ry * tw.y + rz * tw.z;

        float h_dom = (dom_axis == 1) ? ry.a : ((dom_axis == 0) ? rx.a : rz.a);
        float h_u = texture(u_rock_tex, ruv + vec2(0.008, 0.0)).a - h_dom;
        float h_v = texture(u_rock_tex, ruv + vec2(0.0, 0.008)).a - h_dom;
        vec3 n_pert = -t_u * h_u - t_v * h_v;
        n = normalize(n + n_pert * 1.65);

        vec3 rock_col = (rk.rgb * rk.rgb) * mix(0.38, 1.0, rk.a) * v_color;
        rock_col *= mix(0.46, 1.0, smoothstep(-0.20, 0.55, v_local_pos.y));

        // Restrained crusty top lichen/moss only on upward crevices
        if (n.y > 0.56) {
            float crevice = smoothstep(0.72, 0.25, rk.a);
            float top_mask = smoothstep(0.56, 0.84, n.y) * crevice;
            if (v_biome_var > 0.67) {
                rock_col = mix(rock_col, vec3(0.042, 0.072, 0.026), top_mask * 0.32);
            } else if (v_biome_var >= 0.33) {
                rock_col = mix(rock_col, vec3(0.145, 0.152, 0.105), top_mask * 0.30);
            }
        }

        // Wet dark glossy shoreline skirt
        if (v_biome_var < 0.33) {
            rock_wet = smoothstep(0.5, -0.1, v_local_pos.y);
        }
        float shore_wet = (1.0 - smoothstep(WATER_LEVEL - 0.2, WATER_LEVEL + 2.4, v_world_pos.y))
            * smoothstep(WATER_LEVEL - 1.8, WATER_LEVEL - 0.1, v_world_pos.y);
        rock_wet = max(rock_wet, shore_wet);
        rock_col *= mix(1.0, 0.42, rock_wet);
        base_color = rock_col;
    } else if (is_bark_uv) {
        vec2 buv = vec2(v_uv.x - 2.0, v_uv.y);
        vec3 t_u = normalize(vec3(-n.z, 0.0, n.x) + vec3(1e-4));
        vec3 t_v = vec3(0.0, 1.0, 0.0);

        if (dist < 30.0) {
            float bark_pom_fade = 1.0 - smoothstep(12.0, 30.0, dist);
            float bark_graz = pow(max(dot(n, v), 0.0), 1.2);
            float pom_depth = 0.026 * bark_pom_fade * bark_graz;
            if (pom_depth > 0.0005) {
                vec2 v_tan = vec2(dot(v, t_u), dot(v, t_v));
                float v_n = max(abs(dot(v, n)), 0.25);
                const int BARK_POM_STEPS = 5;
                float layer_d = 1.0 / float(BARK_POM_STEPS);
                vec2 p_step = (v_tan / v_n) * (pom_depth * layer_d);
                float cur_d = 0.0;
                vec2 cur_uv = buv;
                float cur_h = dot(texture(u_bark_tex, cur_uv).rgb, vec3(0.299, 0.587, 0.114));
                float prev_diff = (1.0 - cur_h) - cur_d;
                for (int i = 0; i < BARK_POM_STEPS; i++) {
                    if (cur_d >= (1.0 - cur_h)) {
                        break;
                    }
                    prev_diff = (1.0 - cur_h) - cur_d;
                    cur_uv -= p_step;
                    cur_d += layer_d;
                    cur_h = dot(texture(u_bark_tex, cur_uv).rgb, vec3(0.299, 0.587, 0.114));
                }
                float after_diff = (1.0 - cur_h) - cur_d;
                float denom = max(prev_diff - after_diff, 1e-4);
                float w_interp = clamp(-after_diff / denom, 0.0, 1.0);
                buv = cur_uv + p_step * w_interp;

                // 2-step POM self-shadowing toward sun
                float l_n = dot(l, n);
                if (l_n > 0.05) {
                    vec2 l_tan = vec2(dot(l, t_u), dot(l, t_v));
                    vec2 l_step = (l_tan / max(l_n, 0.25)) * (pom_depth / 2.0);
                    float h0 = dot(texture(u_bark_tex, buv).rgb, vec3(0.299, 0.587, 0.114));
                    float occ = 0.0;
                    for (int s = 1; s <= 2; s++) {
                        float sh = dot(texture(u_bark_tex, buv + l_step * float(s)).rgb, vec3(0.299, 0.587, 0.114));
                        float ray_h = h0 + (1.0 - h0) * (float(s) / 2.0);
                        occ = max(occ, sh - ray_h);
                    }
                    pom_self_shadow = mix(1.0, 1.0 - clamp(occ * 2.0, 0.0, 0.58), bark_pom_fade);
                }
            }
        }

        vec3 bt = texture(u_bark_tex, buv).rgb;
        vec3 bt_u = texture(u_bark_tex, buv + vec2(0.012, 0.0)).rgb;
        vec3 bt_v = texture(u_bark_tex, buv + vec2(0.0, 0.008)).rgb;
        float l_c = dot(bt, vec3(0.299, 0.587, 0.114));
        float du = dot(bt_u, vec3(0.299, 0.587, 0.114)) - l_c;
        float dv = dot(bt_v, vec3(0.299, 0.587, 0.114)) - l_c;
        n = normalize(n - t_u * (du * 1.6) - t_v * (dv * 0.7));
        base_color = (bt * bt) * mix(0.65, 1.05, v_crown_ao);
        float moss = smoothstep(2.4, 0.25, v_local_pos.y) * smoothstep(0.22, 0.58, l_c);
        base_color = mix(base_color, vec3(0.028, 0.056, 0.018), moss * 0.60);
    } else if (is_bark) {
        float ang = atan(v_local_pos.z, v_local_pos.x);
        float fissure = noise2d(vec2(ang * 7.5, v_local_pos.y * 2.4)) * 0.65
            + noise2d(vec2(ang * 16.0, v_local_pos.y * 6.0)) * 0.35;
        float f_dx = noise2d(vec2(ang * 7.5 + 0.15, v_local_pos.y * 2.4)) - fissure;
        n = normalize(n + vec3(f_dx * 0.55, 0.0, -f_dx * 0.55));
        base_color *= mix(0.58, 1.06, fissure);
        float moss = smoothstep(2.4, 0.25, v_local_pos.y) * smoothstep(0.35, 0.72, fissure);
        base_color = mix(base_color, vec3(0.032, 0.062, 0.022), moss * 0.65);
    } else if (v_archetype < 5.5) {
        float needle_var = noise2d(v_local_pos.xz * 4.5 + v_local_pos.y * 2.5);
        base_color *= mix(0.84, 1.12, needle_var);
    }

    float shadow = sample_csm_shadow(v_world_pos, n, dist);
    if (l.y > 0.05) {
        float time_s = u_frame.resolution_and_time.z;
        float t_cloud = (2200.0 - v_world_pos.y) / l.y;
        vec2 wind = vec2(time_s * 14.0, time_s * 6.0);
        vec2 cloud_uv = (v_world_pos.xz + l.xz * max(t_cloud, 0.0) + wind) * (1.0 / 16000.0);
        shadow *= mix(1.0, 0.35, smoothstep(0.25, 0.85, texture(u_cloud_weather, cloud_uv).r));
    }
    shadow *= pom_self_shadow;

    float r_cam = u_atmo.radii_km.x + max(v_world_pos.y * 0.001, 0.002);
    vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, l.y)).rgb;
    float sun_above = smoothstep(-0.02, 0.03, l.y);
    vec3 sun_rad = sun_t * 6.0 * shadow * sun_above;

    float ndl = max(dot(n, l), 0.0);
    float is_rock = (abs(v_archetype - 6.0) < 0.2) ? 1.0 : 0.0;
    float is_leaf = 1.0 - is_rock;
    // Crown-AO-weighted subsurface translucency for thin outer branch tips & grass blades.
    float tip_mask = smoothstep(0.30, 0.92, v_tip_weight);
    float back_lit = pow(clamp(dot(-v, l), 0.0, 1.0), 3.2) * 0.48 * is_leaf * tip_mask * (0.45 + 0.55 * v_crown_ao);

    vec3 h = normalize(l + v);
    float ndh = max(dot(n, h), 0.0);
    float spec_pow = mix(mix(36.0, 18.0, is_rock), 72.0, rock_wet);
    float spec_str = mix(mix(0.018, 0.024, is_rock), 0.24, rock_wet);
    float spec_term = pow(ndh, spec_pow) * spec_str;
    vec3 direct = (base_color * INV_PI * (ndl + back_lit) + vec3(spec_term) * ndl) * sun_rad;

    // 3-way Sky IBL + subtle ground bounce modulated by crown AO.
    vec3 sky_up = sample_sky(vec3(0.0, 0.92, 0.0));
    vec3 sky_sun = sample_sky(normalize(vec3(l.x, 0.22, l.z)));
    vec3 sky_opp = sample_sky(normalize(vec3(-l.x, 0.25, -l.z)));
    float sun_facing = clamp(dot(normalize(vec3(n.x, 0.0, n.z) + vec3(1e-4)), normalize(vec3(l.x, 0.0, l.z))) * 0.5 + 0.5, 0.0, 1.0);
    vec3 sky_horiz = mix(sky_opp, sky_sun, sun_facing);
    vec3 sky_diffuse = mix(sky_horiz, sky_up, clamp(n.y * 0.7 + 0.2, 0.0, 1.0)) * 1.05;
    vec3 ground_bounce = (sky_sun * 0.14 + sun_t * 0.10 * max(l.y, 0.04)) * clamp(1.0 - n.y * 0.6, 0.25, 1.0) * sun_above;
    vec3 ambient = base_color * (sky_diffuse + ground_bounce) * INV_PI * v_crown_ao;

    // Subtle cool blue moonlight after sunset.
    vec3 moon_dir = normalize(-l);
    float moon_weight = smoothstep(0.05, -0.08, l.y) * max(moon_dir.y, 0.0);
    if (moon_weight > 0.001) {
        float m_ndl = max(dot(n, moon_dir), 0.0);
        direct += base_color * INV_PI * vec3(0.09, 0.13, 0.22) * moon_weight * m_ndl;
        ambient += base_color * vec3(0.016, 0.025, 0.046) * moon_weight * INV_PI * v_crown_ao;
    }

    vec3 color = direct + ambient;

    if (v_world_pos.y < WATER_LEVEL && is_rock > 0.5) {
        float time_s = u_frame.resolution_and_time.z;
        vec2 c_uv = v_world_pos.xz * 0.35;
        float caust = noise2d(c_uv + vec2(time_s * 0.35, time_s * 0.22))
            * noise2d(c_uv * 1.6 - vec2(time_s * 0.28, time_s * 0.41));
        float caust_mask = max(n.y, 0.0) * exp(-(WATER_LEVEL - v_world_pos.y) * 0.08) * sun_above;
        color += vec3(0.08, 0.16, 0.18) * smoothstep(0.18, 0.55, caust) * caust_mask;
    }

    if (ro.y < WATER_LEVEL) {
        vec3 uw_trans = exp(-dist * vec3(0.055, 0.022, 0.015));
        vec3 uw_fog = vec3(0.010, 0.044, 0.068) * (clamp(max(l.y, 0.0) * 2.0, 0.0, 1.0) * sun_above + 0.04);
        color = color * uw_trans + uw_fog * (vec3(1.0) - uw_trans);
    } else {
        vec2 screen_uv = gl_FragCoord.xy / max(u_frame.resolution_and_time.xy, vec2(1.0));
        float froxel_z = clamp(log(max(dist, FROXEL_NEAR) / FROXEL_NEAR) / log(FROXEL_FAR / FROXEL_NEAR), 0.0, 1.0);
        vec4 fog_vol = texture(u_froxel_fog, vec3(screen_uv, froxel_z));
        color = color * fog_vol.a + fog_vol.rgb;

        float far_fade = clamp(1.0 - exp(-max(dist - FROXEL_FAR, 0.0) * 0.00028), 0.0, 1.0);
        float alt_atten = mix(1.0, 0.45, smoothstep(60.0, 320.0, ro.y));
        far_fade *= alt_atten;
        vec3 horizon = sample_sky(normalize(vec3(-v.x, max(-v.y, 0.015), -v.z)));
        color = mix(color, horizon, far_fade);
    }

    o_hdr_color = vec4(max(color, vec3(0.0)), 1.0);
}
