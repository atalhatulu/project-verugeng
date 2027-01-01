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
layout(location = 9) in float v_gust;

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
layout(set = 0, binding = 17) uniform sampler2DArray u_pbr_albedo;
layout(set = 0, binding = 18) uniform sampler2DArray u_pbr_norm_orm;
layout(std430, set = 0, binding = 19) readonly buffer SkyShBuffer {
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

const float FROXEL_NEAR = 1.0;
const float FROXEL_FAR = 1200.0;
// Water surface height comes from FrameUniforms.env_params.x (single source of truth).

vec3 srgb_to_linear(vec3 c) {
    bvec3 lo = lessThanEqual(c, vec3(0.04045));
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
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

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec3 gtao_multi_bounce(float vis, vec3 albedo) {
    vec3 a = 2.0404 * albedo - 0.3324;
    vec3 b = -4.7951 * albedo + 0.6417;
    vec3 c = 2.7552 * albedo + 0.6903;
    float x = clamp(vis, 0.0, 1.0);
    return max(vec3(x), ((x * a + b) * x + c) * x);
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
    float bias = 0.0018 + float(cascade) * 0.0005;
    float texel = (1.6 + float(cascade) * 0.6) / max(u_shadow.cascade_splits_m.w, 1.0);
    if (cascade == 0) {
        // Rotated 8-tap Vogel Disk for smoother contact shadows on trunks & boulders.
        float phi0 = ign(gl_FragCoord.xy) * 6.2831853;
        float lit = 0.0;
        const int TAPS = 8;
        for (int i = 0; i < TAPS; i++) {
            float r = sqrt((float(i) + 0.5) / float(TAPS));
            float theta = float(i) * 2.3999632 + phi0;
            vec2 off = vec2(cos(theta), sin(theta)) * (r * texel * 1.35);
            vec2 suv = clamp(uv + off, vec2(0.0), vec2(1.0));
            float stored = texture(u_csm_array, vec3(suv, 0.0)).r;
            lit += (ndc.z - bias <= stored) ? 1.0 : 0.0;
        }
        return lit / float(TAPS);
    }
    const vec2 PCF4[4] = vec2[4](
        vec2(-0.58, -0.35), vec2(0.45, -0.62),
        vec2(-0.32,  0.65), vec2(0.62,  0.42)
    );
    float ang = ign(gl_FragCoord.xy) * 6.2831853;
    float cs = cos(ang); float sn = sin(ang);
    mat2 rot = mat2(cs, -sn, sn, cs);
    float lit = 0.0;
    for (int i = 0; i < 4; i++) {
        vec2 suv = clamp(uv + (rot * PCF4[i]) * texel, vec2(0.0), vec2(1.0));
        float stored = texture(u_csm_array, vec3(suv, float(cascade))).r;
        lit += (ndc.z - bias <= stored) ? 1.0 : 0.0;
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
    // 2K PBR Material Preview Sphere for Inspector Studio (v_archetype == 10.0).
    if (v_archetype > 9.5) {
        vec3 n = normalize(v_normal);
        vec3 ro = u_frame.camera_pos_and_near.xyz;
        vec3 v = normalize(ro - v_world_pos);
        vec3 l = normalize(u_frame.sun_dir_and_intensity.xyz);
        float layer = clamp(floor(v_biome_var + 0.5), 0.0, 7.0);
        vec2 suv = vec2(v_uv.x * 2.0, v_uv.y);

        vec3 t_up = (abs(n.y) < 0.99) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 tangent = normalize(cross(t_up, n));
        vec3 bitangent = cross(n, tangent);

        vec3 albedo = texture(u_pbr_albedo, vec3(suv, layer)).rgb;
        vec4 norm_orm = texture(u_pbr_norm_orm, vec3(suv, layer));
        vec2 n_xy = norm_orm.rg * 2.0 - 1.0;
        float pbr_ao = norm_orm.b;
        float rough = clamp(norm_orm.a, 0.08, 0.98);
        n = normalize(n + tangent * n_xy.x * 1.1 + bitangent * n_xy.y * 1.1);

        float wet_f = u_atmo.weather_and_season.w;
        albedo *= mix(1.0, 0.62, wet_f);
        rough = mix(rough, max(rough * 0.45, 0.14), wet_f);

        float ndl = max(dot(n, l), 0.0);
        float ndv = max(dot(n, v), 1e-4);
        vec3 h = normalize(l + v);
        float ndh = max(dot(n, h), 0.0);
        float hdv = max(dot(h, v), 0.0);

        // Cook-Torrance GGX specular
        float a = rough * rough;
        float a2 = a * a;
        float denom = (ndh * ndh * (a2 - 1.0) + 1.0);
        float D = a2 / max(PI * denom * denom, 1e-5);
        float k = ((rough + 1.0) * (rough + 1.0)) * 0.125;
        float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
        vec3 F0 = vec3(0.04);
        vec3 F = F0 + (1.0 - F0) * pow(1.0 - hdv, 5.0);
        vec3 spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-4);

        float r_cam = u_atmo.radii_km.x + 0.005;
        vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, l.y)).rgb;
        float sun_above = smoothstep(-0.02, 0.03, l.y);
        vec3 sun_rad = sun_t * 6.0 * sun_above;
        vec3 direct = (albedo * INV_PI * (1.0 - F) + spec) * sun_rad * ndl;

        vec3 sky_up = sample_sky(vec3(0.0, 0.96, 0.0));
        vec3 sky_horiz = sample_sky(normalize(vec3(n.x, max(n.y * 0.35 + 0.12, 0.04), n.z)));
        vec3 sky_irrad = mix(sky_horiz, sky_up, clamp(n.y * 0.65 + 0.25, 0.0, 1.0));
        vec3 ambient = albedo * sky_irrad * 1.35 * INV_PI * gtao_multi_bounce(pbr_ao, albedo);

        // Subtle Fresnel grazing rim for studio clarity
        float rim = pow(1.0 - ndv, 4.0) * 0.22;
        vec3 rim_col = sky_up * rim * (1.0 - rough * 0.5);

        o_hdr_color = vec4(max(direct + ambient + rim_col, vec3(0.0)), 1.0);
        return;
    }

    // Emissive 3D sphere body for dynamic point lights (v_archetype == 9.0).
    if (v_archetype > 8.5) {
        vec3 v_orb = normalize(u_frame.camera_pos_and_near.xyz - v_world_pos);
        float ndv = clamp(dot(normalize(v_normal), v_orb), 0.0, 1.0);
        vec3 core = mix(v_color, vec3(1.0), pow(ndv, 2.0) * 0.65);
        o_hdr_color = vec4(core * clamp(v_crown_ao * 0.22, 2.0, 6.0), 1.0);
        return;
    }

    vec3 ro = u_frame.camera_pos_and_near.xyz;
    vec3 to_cam = ro - v_world_pos;
    float dist = length(to_cam);
    vec3 v = to_cam / max(dist, 1e-4);

    vec4 branch_sample = vec4(1.0);
    bool is_impostor = (v_archetype > 4.5 && v_archetype < 5.5) && (v_uv.x >= 3.5);
    bool is_bark_uv = v_uv.x >= 1.5 && !is_impostor;
    bool is_broadleaf = v_uv.x <= -1.5 && v_uv.x >= -3.5;
    bool is_frond = v_uv.x >= 0.0 && !is_bark_uv && !is_impostor;
    float broadleaf_vein = 0.0;
    bool is_birch_leaf = v_color.g > 0.22;
    vec4 bl_sample = vec4(0.0);
    if (is_broadleaf) {
        vec2 luv = vec2(v_uv.x + 3.0, v_uv.y);
        bl_sample = texture(u_rock_tex, luv);
        float bl_cut = mix(0.42, 0.22, smoothstep(20.0, 140.0, dist));
        if (bl_sample.a < bl_cut) {
            discard;
        }
        broadleaf_vein = dot(bl_sample.rgb, vec3(0.299, 0.587, 0.114));
    } else if (is_impostor) {
        branch_sample = texture(u_impostor_tex, vec2(v_uv.x - 4.0, v_uv.y));
        float imp_cut = mix(0.32, 0.16, smoothstep(180.0, 520.0, dist));
        if (branch_sample.a < imp_cut) {
            discard;
        }
    } else if (is_frond) {
        branch_sample = texture(u_branch_tex, v_uv);
        float frond_cut = mix(0.40, 0.16, smoothstep(22.0, 190.0, dist));
        if (branch_sample.a < frond_cut) {
            discard;
        }
    }

    vec3 n = normalize(v_normal);
    vec3 l = normalize(u_frame.sun_dir_and_intensity.xyz);

    vec3 base_color = v_color;
    bool is_bark = !is_frond && !is_impostor && (v_archetype < 5.5) && (v_color.r > v_color.g * 1.05);
    float rock_wet = 0.0;
    float pom_self_shadow = 1.0;
    if (is_broadleaf) {
        float season_bl = u_atmo.weather_and_season.x;
        float aut_w = clamp(1.0 - abs(season_bl - 2.0), 0.0, 1.0);
        vec3 atlas_lin = srgb_to_linear(bl_sample.rgb);
        vec3 summer_col = is_birch_leaf ? vec3(0.075, 0.145, 0.038) : vec3(0.072, 0.148, 0.042);
        vec3 autumn_tint = is_birch_leaf ? vec3(0.62, 0.44, 0.05) : vec3(0.46, 0.19, 0.04);
        vec3 leaf_tex_col = mix(summer_col * mix(0.75, 1.25, broadleaf_vein), atlas_lin * 1.15, 0.55);
        base_color = mix(leaf_tex_col, autumn_tint * mix(0.65, 1.25, broadleaf_vein), aut_w)
            * mix(0.45, 1.0, clamp(v_crown_ao, 0.0, 1.0));
    } else if (is_impostor) {
        vec3 imp_lin = (branch_sample.rgb * branch_sample.rgb) * v_color * 0.95;
        float luma = dot(imp_lin, vec3(0.299, 0.587, 0.114));
        float tree_h = hash21(floor(v_world_pos.xz * 0.22));
        vec3 age_tint = mix(vec3(0.84, 0.96, 0.92), vec3(1.04, 0.96, 0.78), tree_h);
        age_tint = mix(age_tint, vec3(1.02, 0.88, 0.68), smoothstep(0.35, 0.85, v_biome_var) * 0.65);
        // Single radial crown AO (no double-squaring in ambient pass below).
        base_color = mix(vec3(luma), imp_lin, 0.68) * vec3(0.82, 0.92, 0.72) * age_tint * mix(0.50, 1.0, clamp(v_crown_ao, 0.0, 1.0));
        // Bend impostor normal radially around trunk axis to eliminate '+' cross-card seams.
        vec3 radial_n = normalize(vec3(v_local_pos.x, max(v_local_pos.y, 1.0) * 0.55, v_local_pos.z) + vec3(1e-4));
        n = normalize(mix(n, radial_n, 0.62));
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
        vec3 frond_lin = (branch_sample.rgb * branch_sample.rgb) * v_color * 1.12;
        float luma = dot(frond_lin, vec3(0.299, 0.587, 0.114));
        float tree_h = hash21(floor(v_world_pos.xz * 0.22));
        vec3 age_tint = mix(vec3(0.86, 0.98, 0.94), vec3(1.08, 0.98, 0.78), tree_h);
        age_tint = mix(age_tint, vec3(1.04, 0.90, 0.70), smoothstep(0.35, 0.85, v_biome_var) * 0.65);
        float lower_shade = mix(0.56, 1.0, smoothstep(0.0, 3.6, v_local_pos.y));
        float clump_var = noise2d(v_local_pos.xz * 3.8 + v_local_pos.y * 2.1);
        base_color = mix(vec3(luma), frond_lin, 0.58) * vec3(0.86, 0.96, 0.74) * age_tint * mix(0.86, 1.14, clump_var) * lower_shade * pow(v_crown_ao, 1.55);
    } else if (v_archetype > 5.5 && v_archetype < 6.5) {
        // Smooth 3-way Blended Triplanar Granite + Grazing-Tapered POM + Self-Shadowing
        vec3 tw = pow(abs(n), vec3(6.0));
        tw /= max(tw.x + tw.y + tw.z, 1e-4);
        vec2 uv_x = v_local_pos.zy * 0.78;
        vec2 uv_y = v_local_pos.xz * 0.78;
        vec2 uv_z = v_local_pos.xy * 0.78;

        vec3 an = abs(n);
        int dom_axis = (an.y >= an.x && an.y >= an.z) ? 1 : ((an.x >= an.z) ? 0 : 2);
        vec2 ruv = (dom_axis == 1) ? uv_y : ((dom_axis == 0) ? uv_x : uv_z);
        vec3 t_u = (dom_axis == 0) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 t_v = (dom_axis == 1) ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);

        if (dist < 36.0) {
            float grazing = pow(max(dot(n, v), 0.0), 1.5);
            float rock_pom_fade = 1.0 - smoothstep(14.0, 36.0, dist);
            float rock_pom_depth = 0.010 * rock_pom_fade * grazing;
            if (rock_pom_depth > 0.0005) {
                vec2 v_tan = vec2(dot(v, t_u), dot(v, t_v));
                float v_n = max(abs(dot(v, n)), 0.25);
                const int ROCK_POM_STEPS = 6;
                float layer_d = 1.0 / float(ROCK_POM_STEPS);
                vec2 p_step = (v_tan / v_n) * (rock_pom_depth * layer_d);
                float cur_d = 0.0;
                vec2 cur_uv = ruv;
                float cur_h = texture(u_pbr_albedo, vec3(cur_uv, 0.0)).a;
                float prev_diff = (1.0 - cur_h) - cur_d;
                for (int i = 0; i < ROCK_POM_STEPS; i++) {
                    if (cur_d >= (1.0 - cur_h)) {
                        break;
                    }
                    prev_diff = (1.0 - cur_h) - cur_d;
                    cur_uv -= p_step;
                    cur_d += layer_d;
                    cur_h = texture(u_pbr_albedo, vec3(cur_uv, 0.0)).a;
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
                    float h0 = texture(u_pbr_albedo, vec3(ruv, 0.0)).a;
                    float occ = 0.0;
                    for (int s = 1; s <= 2; s++) {
                        float sh = texture(u_pbr_albedo, vec3(ruv + l_step * float(s), 0.0)).a;
                        float ray_h = h0 + (1.0 - h0) * (float(s) / 2.0);
                        occ = max(occ, sh - ray_h);
                    }
                    pom_self_shadow = mix(1.0, 1.0 - clamp(occ * 1.4, 0.0, 0.45), rock_pom_fade);
                }
            }
        }

        vec3 rx = texture(u_pbr_albedo, vec3(uv_x, 0.0)).rgb;
        vec3 ry = texture(u_pbr_albedo, vec3(uv_y, 0.0)).rgb;
        vec3 rz = texture(u_pbr_albedo, vec3(uv_z, 0.0)).rgb;
        vec3 rk = rx * tw.x + ry * tw.y + rz * tw.z;

        vec4 nox = texture(u_pbr_norm_orm, vec3(uv_x, 0.0));
        vec4 noy = texture(u_pbr_norm_orm, vec3(uv_y, 0.0));
        vec4 noz = texture(u_pbr_norm_orm, vec3(uv_z, 0.0));
        vec4 no = nox * tw.x + noy * tw.y + noz * tw.z;
        vec2 nx2 = nox.rg * 2.0 - 1.0;
        vec2 ny2 = noy.rg * 2.0 - 1.0;
        vec2 nz2 = noz.rg * 2.0 - 1.0;
        vec3 tri_pert = vec3(0.0, nx2.y, nx2.x) * tw.x
            + vec3(ny2.x, 0.0, ny2.y) * tw.y
            + vec3(nz2.x, nz2.y, 0.0) * tw.z;
        // Apply real 2K Poly Haven triplanar normal map & albedo (no floor() derivative bump).
        n = normalize(n + tri_pert * 0.95);
        float rock_ao = clamp(no.b, 0.25, 1.0);
        float g_48 = noise2d(v_local_pos.xz * 24.0 + v_local_pos.y * 13.0);
        vec3 rk_lin = srgb_to_linear(rk);
        float rk_luma = dot(rk_lin, vec3(0.2126, 0.7152, 0.0722));
        rk_lin = mix(rk_lin, vec3(rk_luma), 0.72) * vec3(1.65, 1.70, 1.78);

        // Subtle damp moisture darkening near base & sheltered pockets.
        float damp_pockets = smoothstep(0.76, 0.38, rock_ao);
        vec3 rock_col = rk_lin * mix(0.60, 1.08, rock_ao) * v_color;
        rock_col *= mix(1.0, 0.76, damp_pockets * 0.45);
        float base_ground = 1.0 - smoothstep(-0.30, 0.32, v_local_pos.y);
        rock_col = mix(rock_col, vec3(0.028, 0.044, 0.016), base_ground * 0.58);
        rock_col *= mix(0.36, 1.0, smoothstep(-0.28, 0.44, v_local_pos.y));

        // High-frequency micro-speckled moss & lichen tucked into crevices (no giant smooth green blobs).
        if (n.y > 0.36 && v_world_pos.y > u_frame.env_params.x + 1.2) {
            float m_8 = noise2d(v_world_pos.xz * 8.0 + vec2(v_local_pos.y * 4.0, 1.7));
            float m_26 = noise2d(v_world_pos.xz * 26.0 - vec2(v_local_pos.y * 9.0, 5.3));
            float l_26 = noise2d(v_world_pos.xz * 26.0 + vec2(4.7, 9.1));
            float crevice = smoothstep(0.78, 0.22, rock_ao);
            float shore_moss_boost = mix(1.0, 1.45, smoothstep(u_frame.env_params.x + 10.0, u_frame.env_params.x + 0.5, v_world_pos.y));
            float moss_mask = clamp(smoothstep(0.38, 0.74, n.y) * smoothstep(0.38, 0.76, m_8 * 0.55 + m_26 * 0.45) * (0.35 + 0.65 * crevice) * shore_moss_boost, 0.0, 1.0);
            float lichen_mask = smoothstep(0.44, 0.78, n.y) * smoothstep(0.58, 0.86, l_26 * 0.65 + g_48 * 0.35);
            rock_col = mix(rock_col, vec3(0.165, 0.175, 0.125), lichen_mask * 0.44);
            rock_col = mix(rock_col, vec3(0.052, 0.080, 0.026), moss_mask * 0.78);
        }

        // Crisp granular micro-speckled frost/snow dusting in crevices & ledges (zero smooth cow-spots).
        float r_winter = clamp(1.0 - abs(u_atmo.weather_and_season.x - 3.0), 0.0, 1.0);
        float r_snow_p = u_atmo.weather_and_season.z;
        float frost_env = max(r_winter, r_snow_p * 0.85);
        if (frost_env > 0.01 && n.y > 0.26 && v_world_pos.y > u_frame.env_params.x + 0.6) {
            float f_14 = noise2d(v_world_pos.xz * 14.0 + vec2(v_local_pos.y * 6.0, 2.9));
            float f_38 = noise2d(v_world_pos.xz * 38.0 - vec2(v_local_pos.y * 11.0, 7.3));
            float frost_crev = smoothstep(0.80, 0.20, rock_ao);
            float frost_mask = smoothstep(0.32, 0.74, n.y) * smoothstep(0.48, 0.78, f_14 * 0.55 + f_38 * 0.45 + frost_crev * 0.32) * frost_env;
            rock_col = mix(rock_col, vec3(0.76, 0.82, 0.90), frost_mask * 0.78);
        }

        // Wet dark glossy shoreline skirt
        bool rock_tree_lab = u_frame.resolution_and_time.w > 0.5;
        if (v_biome_var < 0.33) {
            rock_wet = smoothstep(0.5, -0.1, v_local_pos.y);
        }
        float shore_wet = rock_tree_lab ? 0.0 : (1.0 - smoothstep(u_frame.env_params.x - 0.2, u_frame.env_params.x + 2.4, v_world_pos.y));
        float above_water_rock = rock_tree_lab ? 1.0 : smoothstep(u_frame.env_params.x - 0.35, u_frame.env_params.x + 0.25, v_world_pos.y);
        rock_wet = max(rock_wet, shore_wet);
        rock_col *= mix(1.0, 0.42, rock_wet) * mix(0.32, 1.0, above_water_rock);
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

        vec3 bt = texture(u_pbr_albedo, vec3(buv, 3.0)).rgb;
        vec4 bno = texture(u_pbr_norm_orm, vec3(buv, 3.0));
        vec2 b_xy = bno.rg * 2.0 - 1.0;
        float bark_ao = bno.b;
        n = normalize(n + t_u * (b_xy.x * 1.15) + t_v * (b_xy.y * 0.85));
        if (v_color.r > 0.38 && v_color.g > 0.36 && v_color.b > 0.32 && abs(v_color.r - v_color.b) < 0.14) {
            // Bright papery white birch bark with dark horizontal lenticel bands and rough dark base.
            float band = smoothstep(0.68, 0.86, noise2d(vec2(buv.x * 3.0, buv.y * 14.0)));
            float base_rough = smoothstep(0.95, 0.18, v_local_pos.y);
            vec3 papery = mix(vec3(0.88, 0.86, 0.82), vec3(0.14, 0.12, 0.11), band * 0.78);
            base_color = mix(papery, vec3(0.16, 0.14, 0.12), base_rough * 0.86) * mix(0.72, 1.05, bark_ao);
        } else {
            base_color = srgb_to_linear(bt) * mix(0.32, 1.0, bark_ao) * mix(0.65, 1.05, v_crown_ao);
            float moss = smoothstep(2.4, 0.25, v_local_pos.y) * smoothstep(0.22, 0.58, bark_ao);
            base_color = mix(base_color, vec3(0.028, 0.056, 0.018), moss * 0.60);
        }
    } else if (is_bark) {
        float ang = atan(v_local_pos.z, v_local_pos.x);
        float fissure = noise2d(vec2(ang * 7.5, v_local_pos.y * 2.4)) * 0.65
            + noise2d(vec2(ang * 16.0, v_local_pos.y * 6.0)) * 0.35;
        float f_dx = noise2d(vec2(ang * 7.5 + 0.15, v_local_pos.y * 2.4)) - fissure;
        n = normalize(n + vec3(f_dx * 0.55, 0.0, -f_dx * 0.55));
        base_color *= mix(0.58, 1.06, fissure);
        float moss = smoothstep(2.4, 0.25, v_local_pos.y) * smoothstep(0.35, 0.72, fissure);
        base_color = mix(base_color, vec3(0.032, 0.062, 0.022), moss * 0.65);
    } else if (v_archetype > 7.5) {
        // Luminous sage-olive-cream Nordic meadow grass: similar hue family, subtle per-blade variation.
        float blade_u = clamp((v_uv.x + 1.0) * 1.25, 0.0, 1.0);
        float blade_v = clamp(v_uv.y, 0.0, 1.0);
        float midrib = exp(-pow((blade_u - 0.5) * 9.0, 2.0));
        float fibers = 0.92 + 0.08 * sin(blade_u * 26.0 + v_biome_var * 12.0);
        float patch_n = noise2d(v_world_pos.xz * 0.14) * 0.62 + noise2d(v_world_pos.xz * 0.52) * 0.38;
        float mix_t = clamp(patch_n * 0.68 + v_biome_var * 0.32, 0.0, 1.0);

        vec3 g_root = vec3(0.014, 0.032, 0.010);
        vec3 mid_deep = vec3(0.048, 0.105, 0.025);
        vec3 mid_sage = vec3(0.082, 0.138, 0.036);
        vec3 mid_gold = vec3(0.118, 0.162, 0.048);
        vec3 mid_straw = vec3(0.152, 0.180, 0.064);

        vec3 tip_sage = vec3(0.215, 0.265, 0.095);
        vec3 tip_cream = vec3(0.320, 0.340, 0.145);
        vec3 tip_wheat = vec3(0.390, 0.395, 0.195);

        vec3 g_mid = mix(mid_deep, mid_sage, smoothstep(0.12, 0.45, mix_t));
        g_mid = mix(g_mid, mid_gold, smoothstep(0.46, 0.78, mix_t));
        g_mid = mix(g_mid, mid_straw, smoothstep(0.76, 0.98, mix_t));
        vec3 g_tip = mix(tip_sage, tip_cream, smoothstep(0.22, 0.66, mix_t));
        g_tip = mix(g_tip, tip_wheat, smoothstep(0.66, 0.96, mix_t));

        vec3 grass_col = (blade_v < 0.28)
            ? mix(g_root, g_mid, blade_v / 0.28)
            : mix(g_mid, g_tip, (blade_v - 0.28) / 0.72);
        float root_ao = mix(0.45, 1.0, smoothstep(0.0, 0.30, blade_v));
        // Ghost of Tsushima rolling wind-wave shimmer: gust crests turn sunlit cream-green.
        float wave_lum = mix(0.84, 1.32, v_gust * blade_v);
        vec3 wave_tint = mix(vec3(1.0), vec3(1.10, 1.12, 0.92), v_gust * blade_v * 0.65);
        base_color = grass_col * v_color * fibers * mix(0.86, 1.12, midrib) * root_ao * wave_lum * wave_tint;
    } else if (v_archetype < 5.5) {
        float needle_var = noise2d(v_local_pos.xz * 4.5 + v_local_pos.y * 2.5);
        base_color *= mix(0.84, 1.12, needle_var);
    }

    vec3 active_l = (l.y >= -0.02) ? l : normalize(-l);
    float shadow = sample_csm_shadow(v_world_pos, n, dist);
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
        shadow *= mix(1.0, 0.45, cloud_sh);
    }
    shadow *= pom_self_shadow;

    float r_cam = u_atmo.radii_km.x + max(v_world_pos.y * 0.001, 0.002);
    vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, l.y)).rgb;
    float sun_above = smoothstep(-0.02, 0.03, l.y);
    vec3 sun_rad = sun_t * 9.0 * shadow * sun_above;

    float is_rock = (abs(v_archetype - 6.0) < 0.2) ? 1.0 : 0.0;
    float is_leaf = 1.0 - is_rock;
    // Two-sided normal orientation for thin leaves/needles.
    vec3 n_shade = (is_leaf > 0.5 && !gl_FrontFacing) ? -n : n;
    float ndl = max(dot(n_shade, l), 0.0);
    // Barré-Brisebois & Bouchard (2011) view-dependent backlighting SSS.
    float tip_mask = smoothstep(0.26, 0.90, v_tip_weight);
    float thickness = mix(0.22, 0.62, tip_mask) * (0.45 + 0.55 * v_crown_ao);
    vec3 l_dist = l + n_shade * 0.2;
    float v_dot_l = clamp(dot(v, -l_dist), 0.0, 1.0);
    float back_lit = pow(v_dot_l, 4.0) * thickness * is_leaf;
    if (v_archetype > 7.5) {
        back_lit *= 1.45;
    } else if (v_archetype > 6.5) {
        back_lit *= 1.15;
    }

    float season_f = u_atmo.weather_and_season.x;
    float snow_p = u_atmo.weather_and_season.z;
    bool is_tree_lab = u_frame.resolution_and_time.w > 0.5;
    float above_water = is_tree_lab ? 1.0 : smoothstep(u_frame.env_params.x - 0.35, u_frame.env_params.x + 0.25, v_world_pos.y);
    float uw_sun_atten = is_tree_lab ? 1.0 : exp(-max(u_frame.env_params.x - v_world_pos.y, 0.0) * 0.25);
    float wet_f = u_atmo.weather_and_season.w * above_water;
    float is_spring = clamp(1.0 - abs(season_f - 0.0), 0.0, 1.0);
    float is_autumn = clamp(1.0 - abs(season_f - 2.0), 0.0, 1.0);
    float is_winter = clamp(1.0 - abs(season_f - 3.0), 0.0, 1.0);
    if (is_leaf > 0.5 && !is_broadleaf) {
        base_color = mix(base_color, base_color * vec3(0.92, 1.16, 0.88), is_spring * 0.55);
        vec3 autumn_leaf = (v_archetype > 4.5)
            ? vec3(0.24, 0.11, 0.025)
            : base_color * vec3(1.18, 0.92, 0.62);
        base_color = mix(base_color, autumn_leaf, is_autumn * 0.72);
    }
    float snow_cap = smoothstep(0.30, 0.78, n.y) * max(is_winter, snow_p * 0.75) * above_water;
    base_color = mix(base_color, vec3(0.76, 0.82, 0.90), snow_cap * 0.88);
    if (wet_f > 0.005) {
        base_color *= mix(1.0, 0.68, wet_f * (1.0 - snow_cap));
    }

    // Ground-contact darkening and subtle terrain-to-foliage root blending.
    if (!is_tree_lab && is_rock < 0.5 && v_local_pos.y < 1.2) {
        float h_blend = clamp(v_local_pos.y / 0.75, 0.0, 1.0);
        base_color = mix(vec3(0.075, 0.095, 0.045), base_color, mix(0.45, 1.0, h_blend));
        base_color *= mix(0.68, 1.0, clamp(v_local_pos.y / 1.1, 0.0, 1.0));
    }
    if (is_leaf > 0.5 && !is_tree_lab) {
        float fl_luma = dot(base_color, vec3(0.2126, 0.7152, 0.0722));
        if (v_archetype < 5.5) {
            base_color = mix(base_color, vec3(fl_luma), 0.32) * vec3(0.76, 0.84, 0.74);
        } else {
            base_color = mix(base_color, vec3(fl_luma), 0.22) * vec3(0.86, 0.92, 0.84);
        }
    }

    float precip_lit = clamp(max(u_atmo.weather_and_season.y, u_atmo.weather_and_season.z), 0.0, 1.0);
    float ao_term = is_impostor ? 1.0 : v_crown_ao;
    if (precip_lit > 0.01) {
        // Deepen under-canopy/base AO under cold overcast diffuse light for grounded depth.
        float overcast_ao = pow(clamp(v_crown_ao, 0.0, 1.0), mix(1.0, 1.48, precip_lit));
        ao_term = mix(v_crown_ao, overcast_ao, smoothstep(0.01, 0.25, precip_lit));
    }
    vec3 h = normalize(l + v);
    // Blend grass specular normal toward +Y with distance to prevent far-field specular shimmering.
    vec3 n_spec = (v_archetype > 7.5)
        ? normalize(mix(n_shade, vec3(0.0, 1.0, 0.0), smoothstep(12.0, 55.0, dist)))
        : n_shade;
    float ndh = max(dot(n_spec, h), 0.0);
    float n_dot_v = max(dot(n_shade, v), 1e-4);
    float leaf_rough = mix(mix(0.58, 0.72, is_rock), 0.24, max(rock_wet, wet_f * 0.65));
    float spec_occ = clamp(pow(n_dot_v + ao_term, exp2(-16.0 * leaf_rough - 1.0)) - 1.0 + ao_term, 0.0, 1.0);
    float spec_pow = (v_archetype > 7.5) ? 28.0 : mix(mix(36.0, 18.0, is_rock), 72.0, rock_wet);
    float spec_str = (v_archetype > 7.5)
        ? (0.045 * smoothstep(0.25, 1.0, v_tip_weight))
        : mix(mix(0.018, 0.024, is_rock), 0.24, rock_wet);
    float spec_term = pow(ndh, spec_pow) * spec_str * above_water * spec_occ;
    // Wrap diffuse: soft sunlit wrap for golden meadow grass, tight for crisp Nordic conifers.
    float i_wrap = max(0.0, dot(n_shade, l) + 0.35) / 1.82;
    float leaf_ndl = (v_archetype > 7.5)
        ? clamp(dot(n_shade, l) * 0.65 + 0.35, 0.08, 1.0)
        : (is_broadleaf
            ? mix(ndl, i_wrap * 0.92, 0.26)
            : mix(ndl, i_wrap * 1.0, is_leaf * 0.28));
    vec3 sss_tint = (v_archetype > 7.5)
        ? vec3(1.15, 0.98, 0.55)
        : mix(vec3(1.0), vec3(0.88, 1.18, 0.65), is_leaf * 0.55);
    if (is_leaf > 0.5 && precip_lit > 0.01) {
        float dist_desat = smoothstep(75.0, 290.0, dist) * precip_lit * 0.48;
        float leaf_luma = dot(base_color, vec3(0.2126, 0.7152, 0.0722));
        base_color = mix(base_color, vec3(leaf_luma * 0.92, leaf_luma * 0.98, leaf_luma * 1.02), dist_desat);
    }
    vec3 direct = (base_color * INV_PI * (leaf_ndl + back_lit * sss_tint) + vec3(spec_term) * ndl) * sun_rad * uw_sun_atten;

    // Sky-View L2 Spherical Harmonics irradiance matched to terrain.
    float low_sun = smoothstep(0.35, 0.02, l.y) * sun_above;
    vec3 sky_up = sample_sky(vec3(0.0, 0.96, 0.0));
    vec3 sky_mid_sun = sample_sky(normalize(vec3(l.x, 0.40, l.z)));
    vec3 sky_n = normalize(mix(n_shade, vec3(0.0, 1.0, 0.0), 0.35 * is_leaf));
    bool fix_sky_sh = (int(u_atmo.radii_km.z + 0.5) & 1024) != 0;
    vec3 sky_irrad = fix_sky_sh ? eval_sky_sh(sky_n) : (eval_sky_sh(sky_n) * INV_PI);
    direct *= mix(1.0, 0.20, precip_lit);
    sky_irrad += (sky_up * 0.55 + vec3(0.018, 0.032, 0.068)) * (low_sun * clamp(sky_n.y * 0.5 + 0.5, 0.25, 1.0));
    if (precip_lit > 0.001) {
        float day_k = smoothstep(-0.08, 0.22, l.y);
        sky_irrad = mix(sky_irrad, vec3(0.38, 0.42, 0.46) * day_k, precip_lit * 0.78);
    }
    vec3 ground_bounce = (sky_mid_sun * 0.08 + sun_t * 0.06 * max(l.y, 0.04)) * clamp(1.0 - n_shade.y * 0.6, 0.25, 1.0) * sun_above;
    vec3 grass_sky = (v_archetype > 7.5)
        ? mix(sky_irrad, vec3(0.14, 0.15, 0.14), 0.25)
        : sky_irrad;
    vec3 ambient = base_color * (grass_sky * 0.72 + ground_bounce) * INV_PI * gtao_multi_bounce(ao_term, base_color);
    if (v_archetype > 7.5) {
        ambient *= 0.80;
    }

    // Subtle cool blue moonlight after sunset.
    vec3 moon_dir = normalize(-l);
    float moon_weight = smoothstep(0.05, -0.08, l.y) * max(moon_dir.y, 0.0);
    if (moon_weight > 0.001) {
        float m_ndl = max(dot(n, moon_dir), 0.0);
        float m_back = pow(clamp(dot(-v, moon_dir), 0.0, 1.0), 3.0) * 0.35 * is_leaf * tip_mask * (0.45 + 0.55 * v_crown_ao);
        direct += base_color * INV_PI * vec3(0.15, 0.21, 0.36) * moon_weight * shadow * (m_ndl + m_back);
        ambient += base_color * vec3(0.016, 0.025, 0.046) * moon_weight * INV_PI * v_crown_ao;
    }

    vec3 color = direct + ambient;

    // External dynamic HDR point lights with rich foliage/grass subsurface translucency.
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
        float att = (win * win) / (d2 + 0.85);
        float p_ndl = max(dot(n, pl), 0.0);
        float p_diff = (v_archetype > 7.5) ? (p_ndl * 0.68 + 0.32) : p_ndl;
        float p_back = pow(clamp(dot(-v, pl), 0.0, 1.0), 2.5) * 0.75 * is_leaf * (0.35 + 0.65 * tip_mask) * (0.45 + 0.55 * v_crown_ao);
        vec3 ph = normalize(pl + v);
        float p_spec = pow(max(dot(n, ph), 0.0), spec_pow) * spec_str * above_water * p_ndl;
        color += (base_color * INV_PI * (p_diff + p_back) + vec3(p_spec)) * (col_int.rgb * col_int.w * att);
    }

    if (!is_tree_lab && v_world_pos.y < u_frame.env_params.x && is_rock > 0.5) {
        float time_s = u_frame.resolution_and_time.z;
        vec2 c_uv = v_world_pos.xz * 0.35;
        float caust = noise2d(c_uv + vec2(time_s * 0.35, time_s * 0.22))
            * noise2d(c_uv * 1.6 - vec2(time_s * 0.28, time_s * 0.41));
        float caust_dist = 1.0 - smoothstep(14.0, 52.0, dist);
        float caust_mask = max(n.y, 0.0) * exp(-(u_frame.env_params.x - v_world_pos.y) * 0.08) * sun_above * shadow * caust_dist;
        color += vec3(0.035, 0.068, 0.075) * smoothstep(0.18, 0.55, caust) * caust_mask;
    }

    if (!is_tree_lab && ro.y < u_frame.env_params.x) {
        vec3 uw_trans = exp(-dist * vec3(0.055, 0.022, 0.015));
        vec3 uw_fog = vec3(0.010, 0.044, 0.068) * (clamp(max(l.y, 0.0) * 2.0, 0.0, 1.0) * sun_above + 0.04);
        color = color * uw_trans + uw_fog * (vec3(1.0) - uw_trans);
    } else {
        vec2 screen_uv = gl_FragCoord.xy / max(u_frame.resolution_and_time.xy, vec2(1.0));
        float froxel_z = clamp(log(max(dist, FROXEL_NEAR) / FROXEL_NEAR) / log(FROXEL_FAR / FROXEL_NEAR), 0.0, 1.0);
        vec4 fog_vol = texture(u_froxel_fog, vec3(screen_uv, froxel_z));
        color = color * fog_vol.a + fog_vol.rgb;

        float fog_vis = clamp(u_atmo.tuning_a.x, 0.0, 1.5);
        float alt_att = exp(-max(v_world_pos.y - 195.0, 0.0) * 0.0014);
        float far_fade = clamp(1.0 - exp(-max(dist - 480.0, 0.0) * 0.00046 * alt_att), 0.0, 0.68) * fog_vis;
        vec3 horizon = sample_sky(normalize(vec3(-v.x, max(-v.y, 0.025), -v.z)))
            + vec3(0.007, 0.012, 0.026) * smoothstep(0.04, -0.14, l.y);
        horizon = mix(horizon, horizon * vec3(0.86, 0.94, 1.08), 0.35);
        float rain_f = clamp(u_atmo.weather_and_season.y, 0.0, 1.0);
        float snow_f = clamp(u_atmo.weather_and_season.z, 0.0, 1.0);
        float precip = max(rain_f, snow_f);
        if (precip > 0.001) {
            float day_k = smoothstep(-0.08, 0.22, l.y);
            vec3 fog_day = mix(vec3(0.34, 0.38, 0.44), vec3(0.20, 0.23, 0.27), smoothstep(0.0, 0.2, rain_f));
            vec3 fog_night = vec3(0.015, 0.020, 0.030);
            vec3 w_fog_col = mix(fog_night, fog_day, day_k);
            horizon = mix(horizon, w_fog_col, precip * 0.85);
        }
        color = mix(color, horizon, far_fade);
    }

    int dbg = int(u_atmo.radii_km.z + 0.5) & 255;
    if (dbg == 1) {
        color = base_color;
    } else if (dbg == 2) {
        color = n * 0.5 + 0.5;
    } else if (dbg == 3) {
        color = vec3(mix(0.82, 0.25, rock_wet));
    } else if (dbg == 4) {
        color = vec3(v_crown_ao);
    } else if (dbg == 5) {
        color = vec3(v_biome_var);
    }

    o_hdr_color = vec4(max(color, vec3(0.0)), 1.0);
}
