#version 460

#include "frame_constants.glsl"
#include "atmosphere_constants.glsl"
#include "terrain_constants.glsl"

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec2 v_uv;

layout(location = 0) out vec4 o_hdr_color;

layout(set = 0, binding = 4) uniform sampler2D u_normal_wear;
layout(set = 0, binding = 5) uniform sampler2D u_transmittance;
layout(set = 0, binding = 6) uniform sampler2D u_sky_view;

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

float fbm3(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.8, -0.6, 0.6, 0.8);
    for (int i = 0; i < 3; i++) {
        v += a * noise2d(p);
        p = rot * p * 2.05;
        a *= 0.5;
    }
    return v;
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

void main() {
    vec3 ro = u_frame.camera_pos_and_near.xyz;
    vec3 to_cam = ro - v_world_pos;
    float dist = length(to_cam);
    vec3 v = to_cam / max(dist, 1e-4);
    vec3 l = normalize(u_frame.sun_dir_and_intensity.xyz);

    vec4 nw = texture(u_normal_wear, v_uv);
    vec3 macro_n = normalize(nw.xyz);
    float wear = nw.w;

    // Multi-scale procedural micro detail faded with distance to avoid shimmering.
    float detail_fade = 1.0 - smoothstep(140.0, 900.0, dist);
    float n_macro = fbm3(v_world_pos.xz * 0.06);
    float n_mid = fbm3(v_world_pos.xz * 0.35);
    float n_micro = noise2d(v_world_pos.xz * 1.9);
    vec2 strata_uv = vec2(v_world_pos.y * 0.14 + n_macro * 1.8, (v_world_pos.x + v_world_pos.z) * 0.03);
    float strata = fbm3(strata_uv);

    vec3 bump = vec3(
        (fbm3(v_world_pos.xz * 0.28 + vec2(0.1, 0.0)) - n_mid),
        0.0,
        (fbm3(v_world_pos.xz * 0.28 + vec2(0.0, 0.1)) - n_mid)
    ) * (1.6 * detail_fade);
    vec3 n = normalize(macro_n + bump);

    float slope = 1.0 - clamp(macro_n.y, 0.0, 1.0);
    float elev = v_world_pos.y;
    float snow_line = u_terrain.detail_params.x;
    float grass_line = u_terrain.detail_params.y;
    float rock_slope = u_terrain.detail_params.z;

    // Biome material palette (linear albedo).
    vec3 grass_col = mix(vec3(0.055, 0.095, 0.032), vec3(0.095, 0.125, 0.042), n_macro);
    vec3 dirt_col = mix(vec3(0.11, 0.082, 0.056), vec3(0.16, 0.125, 0.088), n_mid);
    vec3 rock_col = mix(vec3(0.095, 0.092, 0.088), vec3(0.21, 0.195, 0.175), strata);
    vec3 snow_col = mix(vec3(0.76, 0.80, 0.86), vec3(0.88, 0.90, 0.93), n_micro);

    float grass_mask = (1.0 - smoothstep(grass_line - 35.0, grass_line + 55.0, elev))
        * (1.0 - smoothstep(0.16, 0.34, slope));
    float rock_mask = smoothstep(rock_slope - 0.10, rock_slope + 0.18, slope + (wear - 0.5) * 0.20);
    float snow_mask = smoothstep(snow_line - 55.0, snow_line + 85.0, elev + (n_macro - 0.5) * 90.0)
        * (1.0 - smoothstep(0.38, 0.62, slope));

    vec3 albedo = dirt_col;
    float roughness = 0.90;

    albedo = mix(albedo, grass_col, grass_mask);
    roughness = mix(roughness, 0.84, grass_mask);

    albedo = mix(albedo, rock_col, rock_mask);
    roughness = mix(roughness, 0.72, rock_mask);

    albedo = mix(albedo, snow_col, snow_mask);
    roughness = mix(roughness, 0.42, snow_mask);

    // Subtle cavity ambient occlusion from curvature/wear map.
    float ao = mix(0.62, 1.0, clamp(wear * 1.15, 0.0, 1.0));

    // Direct sunlight (GGX Cook-Torrance) attenuated by physical transmittance LUT.
    float r_cam = u_atmo.radii_km.x + max(v_world_pos.y * 0.001, 0.002);
    vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, l.y)).rgb;
    vec3 sun_radiance = sun_t * 6.5;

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
    vec3 direct = (kd * albedo * INV_PI + spec) * sun_radiance * n_dot_l;

    // Hemisphere Sky IBL sampled from the live Hillaire sky-view LUT.
    vec3 sky_up = sample_sky(vec3(0.0, 0.92, 0.0));
    vec3 sky_n = sample_sky(normalize(vec3(n.x, max(n.y, 0.12), n.z)));
    vec3 sky_diffuse = mix(sky_up, sky_n, 0.55) * 0.95;
    vec3 ambient = albedo * sky_diffuse * INV_PI * ao;

    vec3 color = direct + ambient;

    // Physical aerial perspective blending distant peaks into the horizon sky LUT.
    float fog_density = 0.00024 * exp(-max(v_world_pos.y, 0.0) * 0.0012);
    float fog = clamp(1.0 - exp(-dist * fog_density), 0.0, 1.0);
    vec3 view_dir = -v;
    vec3 horizon = sample_sky(normalize(vec3(view_dir.x, max(view_dir.y, 0.015), view_dir.z)));
    color = mix(color, horizon, fog);

    o_hdr_color = vec4(max(color, vec3(0.0)), 1.0);
}
