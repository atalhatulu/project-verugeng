#version 460

#include "frame_constants.glsl"
#include "atmosphere_constants.glsl"
#include "terrain_constants.glsl"
#include "shadow_constants.glsl"

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec2 v_uv;

layout(location = 0) out vec4 o_hdr_color;

layout(set = 0, binding = 4) uniform sampler2D u_normal_wear;
layout(set = 0, binding = 5) uniform sampler2D u_transmittance;
layout(set = 0, binding = 6) uniform sampler2D u_sky_view;
layout(set = 0, binding = 8) uniform sampler2DArray u_csm_array;
layout(set = 0, binding = 9) uniform sampler2D u_ao;
layout(set = 0, binding = 10) uniform sampler3D u_froxel_fog;
layout(set = 0, binding = 11) uniform sampler2D u_cloud_weather;
layout(set = 0, binding = 12) uniform sampler2D u_noise_lut;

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

float sample_csm_shadow(vec3 world_pos, vec3 n, vec3 l, float dist) {
    int cascade = 2;
    float bias = 0.0022;
    float filter_px = 1.6;
    if (dist < u_shadow.cascade_splits_m.x) {
        cascade = 0;
        bias = 0.0010;
        filter_px = 1.4;
    } else if (dist < u_shadow.cascade_splits_m.y) {
        cascade = 1;
        bias = 0.0016;
        filter_px = 1.5;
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
    float texel = filter_px / max(u_shadow.cascade_splits_m.w, 1.0);

    float angle = hash21(gl_FragCoord.xy) * 2.0 * PI;
    float s = sin(angle);
    float c = cos(angle);
    mat2 rot = mat2(c, -s, s, c);

    int taps = (cascade == 0) ? 16 : 8;
    float lit = 0.0;
    for (int i = 0; i < taps; i++) {
        vec2 suv = clamp(uv + (rot * POISSON_16[i]) * texel, vec2(0.0), vec2(1.0));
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
    float cracks = smoothstep(0.28, 0.78, fracture);
    float micro_grain = mix(0.5, n_grain, near_fade);
    float gravel_tex = fbm3(v_world_pos.xz * 1.35 + n_mid * 0.6) * 0.65 + micro_grain * 0.35;

    // Triplanar vertical granite couloirs/ribs for mid and distant mountain faces.
    float couloir_x = ridged_fbm3(vec2(v_world_pos.z * 0.055, v_world_pos.y * 0.014) + strata_x * 0.35);
    float couloir_z = ridged_fbm3(vec2(v_world_pos.x * 0.055, v_world_pos.y * 0.014) + strata_z * 0.35);
    float couloir = couloir_x * blend_w.x + frac_y * blend_w.y + couloir_z * blend_w.z;
    float tuft_micro = fbm3(pom_xz * 0.55) * 0.65 + n_micro * 0.35;
    float tuft = mix(n_mid, tuft_micro, near_fade);

    // Convex exposed ridges (wear > 0.55) vs concave gullies/hollows (wear < 0.45).
    float gully_mask = smoothstep(0.52, 0.36, wear);
    float ridge_mask = smoothstep(0.48, 0.66, wear);

    // Rich alpine biome palette (linear albedo).
    vec3 moss_dark = vec3(0.018, 0.044, 0.013);
    vec3 olive_heather = vec3(0.068, 0.094, 0.024);
    vec3 dry_ochre = vec3(0.135, 0.115, 0.038);
    float aspect_warm = clamp(macro_n.z * 0.5 + 0.5, 0.0, 1.0);
    float tundra_t = clamp(smoothstep(0.28, 0.72, n_macro) + ridge_mask * 0.25 - gully_mask * 0.30 + (aspect_warm - 0.5) * 0.18, 0.0, 1.0);
    vec3 grass_col = mix(moss_dark, olive_heather, smoothstep(0.18, 0.72, tuft));
    grass_col = mix(grass_col, dry_ochre, tundra_t * smoothstep(0.35, 0.80, tuft) * 0.65);

    vec3 dirt_col = mix(vec3(0.078, 0.062, 0.044), vec3(0.138, 0.112, 0.078), n_mid);
    vec3 scree_col = mix(vec3(0.082, 0.080, 0.076), vec3(0.175, 0.168, 0.155), gravel_tex);

    float dip_band = ridged_fbm3(vec2(v_world_pos.y * 0.07 + pom_xz.x * 0.04 + n_macro * 2.4, pom_xz.y * 0.06));
    vec3 rock_dark = vec3(0.018, 0.020, 0.025);
    vec3 rock_light = vec3(0.175, 0.172, 0.165);
    vec3 rock_col = mix(rock_dark, rock_light, strata * mix(0.65, 1.15, micro_grain))
        * mix(0.68, 1.18, dip_band)
        * mix(0.32, 1.0, pow(smoothstep(0.18, 0.76, couloir), 1.35))
        * mix(0.50, 1.0, cracks)
        * mix(1.0, 1.20, ridge_mask);

    vec3 snow_col = mix(vec3(0.76, 0.82, 0.90), vec3(0.96, 0.97, 0.99), n_micro);
    float pebble_tex = fbm3(pom_xz * 1.4);
    if (near_fade > 0.01) {
        float pebble_hi = fbm3(pom_xz * 2.8) * 0.55 + noise2d(pom_xz * 7.5) * 0.45;
        pebble_tex = mix(pebble_tex, pebble_hi, near_fade);
    }
    vec3 shingle_col = mix(vec3(0.11, 0.105, 0.098), vec3(0.24, 0.23, 0.21), pebble_tex);

    // Biome weights fed into height-blending for crisp natural boundaries.
    float w_grass = (1.0 - smoothstep(grass_line - 55.0, grass_line + 40.0, elev + (n_macro - 0.5) * 42.0))
        * (1.0 - smoothstep(0.18, 0.43, slope + (ridge_mask - 0.35) * 0.18));
    float w_scree = gully_mask * smoothstep(0.10, 0.30, slope) * (1.0 - smoothstep(0.38, 0.56, slope)) * 0.85;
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
    float w_shore = (1.0 - smoothstep(water_level - 0.5, water_level + 6.5, elev + (n_macro - 0.5) * 2.5))
        * (1.0 - smoothstep(0.16, 0.34, slope));

    // Layer height signals for crisp height-blending.
    float h_dirt = n_mid * 0.35;
    float h_grass = n_mid * 0.45 + n_micro * 0.25;
    float h_scree = gravel_tex * 0.55;
    float h_rock = strata * 0.55 + cracks * 0.45;
    float h_snow = n_micro * 0.35 + (1.0 - strata) * 0.20 + gully_mask * 0.25;

    vec3 albedo = dirt_col;
    float roughness = 0.90;

    float b_grass = height_blend_factor(1.0 - w_grass, h_dirt, w_grass, h_grass, 0.14);
    albedo = mix(albedo, grass_col, b_grass);
    roughness = mix(roughness, 0.84, b_grass);

    float b_scree = height_blend_factor(1.0 - w_scree, h_grass, w_scree, h_scree, 0.12);
    albedo = mix(albedo, scree_col, b_scree);
    roughness = mix(roughness, 0.78, b_scree);

    float b_rock = height_blend_factor(1.0 - w_rock, h_scree, w_rock, h_rock, 0.12);
    albedo = mix(albedo, rock_col, b_rock);
    roughness = mix(roughness, 0.64, b_rock);

    float ledge_lichen = b_rock * smoothstep(0.68, 0.88, macro_n.y) * smoothstep(0.45, 0.78, n_mid) * (1.0 - smoothstep(snow_line - 60.0, snow_line + 10.0, elev));
    albedo = mix(albedo, vec3(0.072, 0.088, 0.042), ledge_lichen * 0.45);

    float b_snow = height_blend_factor(1.0 - w_snow, h_rock, w_snow, h_snow, 0.025);
    albedo = mix(albedo, snow_col, b_snow);
    roughness = mix(roughness, 0.36, b_snow);

    // Shoreline shingle/pebbles band + wet darkening & gloss near the lake.
    float b_shore = height_blend_factor(1.0 - w_shore, h_grass, w_shore, h_scree, 0.12);
    albedo = mix(albedo, shingle_col, b_shore * 0.82);
    roughness = mix(roughness, 0.72, b_shore * 0.82);

    float above_water = smoothstep(water_level - 0.35, water_level + 0.25, elev);
    float splash_wet = (1.0 - smoothstep(water_level + 0.05, water_level + 1.65, elev)) * above_water;
    float submerged_dark = mix(0.38, 1.0, above_water);
    albedo *= submerged_dark * mix(vec3(1.0), vec3(0.36, 0.31, 0.24), splash_wet);
    float kelp_mask = smoothstep(0.42, 0.78, n_mid);
    albedo = mix(albedo, vec3(0.022, 0.040, 0.026), kelp_mask * (1.0 - above_water) * 0.55);
    roughness = mix(0.84, roughness, above_water);
    roughness = mix(roughness, 0.16, splash_wet);

    // Zero-tap 3D screen-space derivative bump mapping (dFdx/dFdy).
    float rock_hi = (near_fade > 0.01) ? (noise2d(pom_xz * 6.5) - 0.5) * 0.25 * near_fade : 0.0;
    float rock_relief = dip_band * 0.30 + rock_hi + fracture * 0.44 + couloir * 0.22 + (micro_grain - 0.5) * 0.30 * near_fade;
    float turf_relief = tuft * 0.55 + (micro_grain - 0.5) * 0.22 * near_fade;
    float relief_h = mix(turf_relief, rock_relief, clamp(b_rock + b_scree * 0.65, 0.0, 1.0));
    relief_h = mix(relief_h, n_micro * 0.35, b_snow);
    float bump_scale = mix(0.28, 0.95, b_rock);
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
    vec3 n = normalize(macro_n - surf_grad * bump_scale);

    vec2 screen_uv = gl_FragCoord.xy / max(u_frame.resolution_and_time.xy, vec2(1.0));
    float gtao = texture(u_ao, screen_uv).r;
    float slope_break = clamp(length(fwidth(macro_n)) * 6.5, 0.0, 0.35);
    float micro_ao = mix(mix(0.76, 0.68, b_rock), 1.0, smoothstep(0.18, 0.78, mix(tuft, couloir, b_rock))) * (1.0 - slope_break * (0.25 + 0.55 * b_rock));
    float ao = mix(0.54, 1.0, clamp(wear * 1.15, 0.0, 1.0)) * gtao * micro_ao;

    // Direct sunlight (GGX Cook-Torrance) with CSM shadow + moving cloud shadows.
    float shadow = sample_csm_shadow(v_world_pos, macro_n, l, dist);
    shadow *= pom_shadow;
    if (l.y > 0.05) {
        float t_cloud = (2200.0 - v_world_pos.y) / l.y;
        vec2 wind = vec2(u_frame.resolution_and_time.z * 14.0, u_frame.resolution_and_time.z * 6.0);
        vec2 cloud_uv = (v_world_pos.xz + l.xz * max(t_cloud, 0.0) + wind) * (1.0 / 16000.0);
        float cloud_cov = texture(u_cloud_weather, cloud_uv).r;
        shadow *= mix(1.0, 0.32, smoothstep(0.25, 0.85, cloud_cov));
    }
    float r_cam = u_atmo.radii_km.x + max(v_world_pos.y * 0.001, 0.002);
    vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, l.y)).rgb;
    float sun_above = smoothstep(-0.02, 0.03, l.y);
    vec3 sun_radiance = sun_t * 6.5 * shadow * sun_above;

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
    vec3 direct = (kd * albedo * INV_PI + spec * above_water) * sun_radiance * n_dot_l;

    // Animated dual-layer sunlight caustics on submerged lakebed.
    float depth_below = max(water_level - elev, 0.0);
    if (depth_below > 0.01) {
        float t_uw = u_frame.resolution_and_time.z;
        vec2 c_uv1 = v_world_pos.xz * 0.16 + vec2(t_uw * 0.09, t_uw * 0.06);
        vec2 c_uv2 = v_world_pos.xz * 0.23 - vec2(t_uw * 0.07, -t_uw * 0.08);
        float caustics = pow(clamp(ridged_fbm3(c_uv1) * ridged_fbm3(c_uv2) * 1.45, 0.0, 1.0), 3.0);
        float c_atten = exp(-depth_below * 0.11) * max(n.y, 0.0) * sun_above * shadow;
        direct += vec3(0.45, 0.85, 0.92) * caustics * 1.65 * c_atten;
    }

    // 3-way Sky IBL ambient modulated solely by GTAO * cavity AO.
    vec3 sky_up = sample_sky(vec3(0.0, 0.92, 0.0));
    vec3 sky_sun = sample_sky(normalize(vec3(l.x, 0.22, l.z)));
    vec3 sky_opp = sample_sky(normalize(vec3(-l.x, 0.25, -l.z)));
    float sun_facing = clamp(dot(normalize(vec3(n.x, 0.0, n.z) + vec3(1e-4)), normalize(vec3(l.x, 0.0, l.z))) * 0.5 + 0.5, 0.0, 1.0);
    vec3 sky_horiz = mix(sky_opp, sky_sun, sun_facing);
    vec3 sky_diffuse = mix(sky_horiz, sky_up, clamp(n.y * 0.75 + 0.15, 0.0, 1.0)) * 1.15;
    vec3 ambient = albedo * sky_diffuse * INV_PI * ao;

    // Subtle ground bounce fill and low-sun horizon rim light to keep backlit slopes readable.
    vec3 ground_bounce = (sky_sun * 0.14 + sun_t * 0.12 * max(l.y, 0.04))
        * clamp(1.0 - n.y * 0.65, 0.25, 1.0) * sun_above;
    ambient += albedo * ground_bounce * INV_PI * ao;

    float rim_grazing = pow(1.0 - n_dot_v, 3.2) * smoothstep(-0.25, 0.85, dot(v, -l));
    float low_sun = smoothstep(0.35, 0.04, l.y) * sun_above;
    vec3 rim_light = (sky_sun * 0.45 + sun_t * 0.35)
        * rim_grazing * (0.12 + 0.36 * low_sun) * (0.35 + 0.65 * b_grass) * ao;
    direct += rim_light;

    // Gentle cool blue-silver moonlight after sunset so night ridges stay readable.
    vec3 moon_dir = normalize(-l);
    float moon_weight = smoothstep(0.05, -0.08, l.y) * max(moon_dir.y, 0.0);
    float night = smoothstep(0.04, -0.14, l.y);
    if (moon_weight > 0.001) {
        float m_ndl = max(dot(n, moon_dir), 0.0);
        vec3 moon_radiance = vec3(0.11, 0.15, 0.26) * moon_weight;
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

    if (ro.y < water_level) {
        vec3 uw_trans = exp(-dist * vec3(0.052, 0.020, 0.014));
        float uw_light = clamp(max(l.y, 0.0) * 2.0, 0.0, 1.0) * sun_above + 0.06 * moon_weight + 0.02;
        vec3 uw_fog = mix(vec3(0.008, 0.036, 0.058), vec3(0.016, 0.068, 0.092), clamp(-v.y * 0.5 + 0.5, 0.0, 1.0)) * uw_light;
        color = color * uw_trans + uw_fog * (vec3(1.0) - uw_trans);
    } else {
        // Froxel volumetric fog (CSM god-rays + Mie scattering).
        float froxel_z = clamp(log(max(dist, FROXEL_NEAR) / FROXEL_NEAR) / log(FROXEL_FAR / FROXEL_NEAR), 0.0, 1.0);
        vec4 fog_vol = texture(u_froxel_fog, vec3(screen_uv, froxel_z));
        color = color * fog_vol.a + fog_vol.rgb;

        // Smooth horizon aerial perspective beyond froxel far plane.
        float alt_att = exp(-max(v_world_pos.y - 210.0, 0.0) * 0.0038);
        float far_fade = clamp(1.0 - exp(-max(dist - FROXEL_FAR, 0.0) * 0.00014 * alt_att), 0.0, 0.65);
        vec3 view_dir = -v;
        vec3 horizon = sample_sky(normalize(vec3(view_dir.x, max(view_dir.y, 0.015), view_dir.z)));
        horizon += vec3(0.007, 0.012, 0.026) * night;
        color = mix(color, horizon, far_fade);
    }

    o_hdr_color = vec4(max(color, vec3(0.0)), 1.0);
}
