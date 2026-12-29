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

layout(location = 0) out vec4 o_hdr_color;

layout(set = 0, binding = 8) uniform sampler2D u_transmittance;
layout(set = 0, binding = 9) uniform sampler2D u_sky_view;
layout(set = 0, binding = 10) uniform sampler2DArray u_csm_array;
layout(set = 0, binding = 11) uniform sampler3D u_froxel_fog;
layout(set = 0, binding = 12) uniform sampler2D u_cloud_weather;
layout(set = 0, binding = 13) uniform sampler2D u_branch_tex;
layout(set = 0, binding = 14) uniform sampler2D u_bark_tex;

const float FROXEL_NEAR = 1.0;
const float FROXEL_FAR = 1200.0;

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
    return (ndc.z - 0.0022 <= stored) ? 1.0 : 0.28;
}

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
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

void main() {
    vec4 branch_sample = vec4(1.0);
    bool is_bark_uv = v_uv.x >= 1.5;
    bool is_frond = v_uv.x >= 0.0 && !is_bark_uv;
    if (is_frond) {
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
    bool is_bark = !is_frond && (v_archetype < 5.5) && (v_color.r > v_color.g * 1.05);
    if (is_frond) {
        vec3 frond_lin = (branch_sample.rgb * branch_sample.rgb) * v_color * 2.15;
        float luma = dot(frond_lin, vec3(0.299, 0.587, 0.114));
        base_color = mix(vec3(luma), frond_lin, 0.72) * pow(v_crown_ao, 1.35);
    } else if (is_bark_uv) {
        vec2 buv = vec2(v_uv.x - 2.0, v_uv.y);
        vec3 bt = texture(u_bark_tex, buv).rgb;
        vec3 bt_u = texture(u_bark_tex, buv + vec2(0.012, 0.0)).rgb;
        vec3 bt_v = texture(u_bark_tex, buv + vec2(0.0, 0.008)).rgb;
        float l_c = dot(bt, vec3(0.299, 0.587, 0.114));
        float du = dot(bt_u, vec3(0.299, 0.587, 0.114)) - l_c;
        float dv = dot(bt_v, vec3(0.299, 0.587, 0.114)) - l_c;
        n = normalize(n + vec3(du * 1.4, dv * 0.6, -du * 1.4));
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

    float shadow = sample_csm_shadow(v_world_pos, dist);
    if (l.y > 0.05) {
        float time_s = u_frame.resolution_and_time.z;
        float t_cloud = (2200.0 - v_world_pos.y) / l.y;
        vec2 wind = vec2(time_s * 14.0, time_s * 6.0);
        vec2 cloud_uv = (v_world_pos.xz + l.xz * max(t_cloud, 0.0) + wind) * (1.0 / 16000.0);
        shadow *= mix(1.0, 0.35, smoothstep(0.25, 0.85, texture(u_cloud_weather, cloud_uv).r));
    }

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
    float spec_term = pow(ndh, mix(36.0, 48.0, is_rock)) * mix(0.018, 0.14, is_rock);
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

    vec2 screen_uv = gl_FragCoord.xy / max(u_frame.resolution_and_time.xy, vec2(1.0));
    float froxel_z = clamp(log(max(dist, FROXEL_NEAR) / FROXEL_NEAR) / log(FROXEL_FAR / FROXEL_NEAR), 0.0, 1.0);
    vec4 fog_vol = texture(u_froxel_fog, vec3(screen_uv, froxel_z));
    color = color * fog_vol.a + fog_vol.rgb;

    float far_fade = clamp(1.0 - exp(-max(dist - 900.0, 0.0) * 0.00032), 0.0, 1.0);
    vec3 horizon = sample_sky(normalize(vec3(-v.x, max(-v.y, 0.015), -v.z)));
    color = mix(color, horizon, far_fade);

    o_hdr_color = vec4(max(color, vec3(0.0)), 1.0);
}
