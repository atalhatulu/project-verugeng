#version 460

#include "frame_constants.glsl"
#include "atmosphere_constants.glsl"

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_hdr_color;

layout(set = 0, binding = 2) uniform sampler2D u_transmittance;
layout(set = 0, binding = 3) uniform sampler2D u_sky_view;

vec2 sky_view_uv(vec3 rd) {
    float azimuth = atan(rd.z, rd.x);
    if (azimuth < 0.0) {
        azimuth += 2.0 * PI;
    }
    float u = azimuth / (2.0 * PI);
    float lat = asin(clamp(rd.y, -1.0, 1.0));
    float v;
    if (lat < 0.0) {
        v = 0.5 - 0.5 * sqrt(clamp(-lat / (0.5 * PI), 0.0, 1.0));
    } else {
        v = 0.5 + 0.5 * sqrt(clamp(lat / (0.5 * PI), 0.0, 1.0));
    }
    return vec2(u, v);
}

vec3 sample_sky(vec3 rd) {
    return texture(u_sky_view, sky_view_uv(rd)).rgb;
}

void main() {
    vec2 ndc = v_uv * 2.0 - 1.0;
    vec4 world_far = u_frame.inv_view_proj * vec4(ndc, 0.5, 1.0);
    vec3 world_pos = world_far.xyz / world_far.w;
    vec3 ro = u_frame.camera_pos_and_near.xyz;
    vec3 rd = normalize(world_pos - ro);
    vec3 sun_dir = normalize(u_frame.sun_dir_and_intensity.xyz);

    vec3 color = sample_sky(rd);

    // Physical sun disk (~0.53 deg angular diameter) with limb darkening.
    float cos_sun = dot(rd, sun_dir);
    float sun_cos_radius = cos(radians(0.265));
    if (cos_sun > sun_cos_radius && rd.y > -0.02) {
        float r_cam = u_atmo.radii_km.x + max(ro.y * 0.001, 0.002);
        vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, sun_dir.y)).rgb;
        float t_edge = clamp((cos_sun - sun_cos_radius) / (1.0 - sun_cos_radius), 0.0, 1.0);
        float limb = pow(t_edge, 0.4);
        color += sun_t * limb * 80.0;
    }

    // Optional reference ground plane (toggle with G) to verify reversed-Z and camera fly.
    bool show_ground = u_frame.resolution_and_time.w > 0.5;
    float frag_depth = 0.0;

    if (show_ground && ro.y > 0.0 && rd.y < -1e-4) {
        float t = -ro.y / rd.y;
        if (t > u_frame.camera_pos_and_near.w && t < 50000.0) {
            vec3 hit = ro + rd * t;
            vec4 clip = u_frame.view_proj * vec4(hit, 1.0);
            frag_depth = clamp(clip.z / clip.w, 0.0, 1.0);

            // Subtle anti-aliased metric grid (10 m minor / 100 m major).
            vec2 g10 = abs(fract(hit.xz * 0.1 - 0.5) - 0.5) / max(fwidth(hit.xz * 0.1), vec2(1e-4));
            vec2 g100 = abs(fract(hit.xz * 0.01 - 0.5) - 0.5) / max(fwidth(hit.xz * 0.01), vec2(1e-4));
            float line10 = 1.0 - min(min(g10.x, g10.y), 1.0);
            float line100 = 1.0 - min(min(g100.x, g100.y), 1.0);

            vec3 albedo = u_atmo.ground_albedo_and_exposure.xyz;
            albedo = mix(albedo, albedo * 1.35, line10 * 0.25);
            albedo = mix(albedo, vec3(0.45, 0.42, 0.36), line100 * 0.45);

            float r_cam = u_atmo.radii_km.x + max(ro.y * 0.001, 0.002);
            vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, sun_dir.y)).rgb;
            float n_dot_l = max(sun_dir.y, 0.0);
            vec3 sky_ambient = sample_sky(vec3(0.0, 0.85, 0.0)) * 0.85;
            vec3 direct = sun_t * n_dot_l * 6.0;
            vec3 ground_lit = albedo * (direct + sky_ambient) * INV_PI;

            // Simple exponential aerial perspective toward horizon sky color.
            float fog = 1.0 - exp(-t * 0.00022);
            vec3 horizon = sample_sky(normalize(vec3(rd.x, max(rd.y, 0.01), rd.z)));
            color = mix(ground_lit, horizon, clamp(fog, 0.0, 1.0));
        }
    }

    gl_FragDepth = frag_depth;
    o_hdr_color = vec4(max(color, vec3(0.0)), 1.0);
}
