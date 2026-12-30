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

float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

vec3 hash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

float noise3d(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + vec3(0, 0, 0));
    float n100 = hash31(i + vec3(1, 0, 0));
    float n010 = hash31(i + vec3(0, 1, 0));
    float n110 = hash31(i + vec3(1, 1, 0));
    float n001 = hash31(i + vec3(0, 0, 1));
    float n101 = hash31(i + vec3(1, 0, 1));
    float n011 = hash31(i + vec3(0, 1, 1));
    float n111 = hash31(i + vec3(1, 1, 1));
    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z
    );
}

vec3 procedural_stars(vec3 rd, float time_s) {
    if (rd.y <= 0.02) {
        return vec3(0.0);
    }
    vec3 p = rd * 165.0;
    vec3 cell = floor(p);
    vec3 local = fract(p) - 0.5;
    vec3 rnd = hash33(cell);
    vec3 star_pos = (rnd - 0.5) * 0.65;
    float d = length(local - star_pos);

    float density = hash31(cell + 17.3);
    float mask = step(0.955, density);
    float bright = pow(clamp((density - 0.955) / 0.045, 0.0, 1.0), 1.8);
    float size = mix(0.07, 0.14, bright);
    float core = smoothstep(size, 0.0, d) * mask;
    float twinkle = 0.85 + 0.15 * sin(time_s * (1.5 + rnd.x * 3.0) + rnd.y * 62.83);

    vec3 tint = mix(vec3(0.72, 0.84, 1.0), vec3(1.0, 0.88, 0.72), rnd.z);
    float horizon_fade = smoothstep(0.02, 0.24, rd.y);
    return tint * core * (0.4 + bright * 2.4) * twinkle * horizon_fade;
}

void main() {
    vec2 ndc = v_uv * 2.0 - 1.0;
    vec4 world_far = u_frame.inv_view_proj * vec4(ndc, 0.5, 1.0);
    vec3 world_pos = world_far.xyz / world_far.w;
    vec3 ro = u_frame.camera_pos_and_near.xyz;
    vec3 rd = normalize(world_pos - ro);
    vec3 sun_dir = normalize(u_frame.sun_dir_and_intensity.xyz);
    float time_s = u_frame.resolution_and_time.z;

    bool tree_lab_sky = u_frame.resolution_and_time.w > 0.5;
    if (tree_lab_sky) {
        float t_sky = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
        vec3 studio_blue = mix(vec3(0.18, 0.38, 0.72), vec3(0.36, 0.62, 0.96), t_sky);
        gl_FragDepth = 0.0;
        o_hdr_color = vec4(studio_blue, 1.0);
        return;
    }

    vec3 sky_rd = (rd.y < 0.0) ? normalize(vec3(rd.x, 0.003, rd.z)) : rd;
    vec3 color = sample_sky(sky_rd);
    if (rd.y < 0.0) {
        color *= mix(0.68, 1.0, exp(rd.y * 24.0));
    }

    // Subtle deep-blue night sky gradient, Milky Way band, stars, and Moon disk.
    float night = smoothstep(0.04, -0.14, sun_dir.y);
    if (night > 0.001) {
        vec3 zenith_night = vec3(0.0025, 0.005, 0.014);
        vec3 horizon_night = vec3(0.007, 0.012, 0.026);
        color += mix(horizon_night, zenith_night, clamp(rd.y * 1.4, 0.0, 1.0)) * night;

        if (rd.y > 0.0) {
            vec3 gal_axis = normalize(vec3(0.42, 0.58, 0.70));
            float band = pow(1.0 - abs(dot(rd, gal_axis)), 6.0);
            float mw_n = noise3d(rd * 7.5) * 0.65 + noise3d(rd * 16.0) * 0.35;
            vec3 milky_way = vec3(0.012, 0.018, 0.036) * band * smoothstep(0.32, 0.85, mw_n) * smoothstep(0.0, 0.25, rd.y);
            color += (milky_way + procedural_stars(rd, time_s)) * night;
        }

        vec3 moon_dir = normalize(-sun_dir);
        if (moon_dir.y > -0.05 && rd.y > -0.02) {
            float cos_moon = dot(rd, moon_dir);
            float moon_rad = radians(0.48);
            float moon_cos_radius = cos(moon_rad);
            float moon_vis = smoothstep(-0.05, 0.08, moon_dir.y) * night;
            // Two-lobe cool atmospheric lunar halo & aureole.
            float halo = pow(max(cos_moon, 0.0), 120.0) * 0.14 + pow(max(cos_moon, 0.0), 18.0) * 0.035;
            color += vec3(0.46, 0.62, 0.92) * halo * moon_vis;
            if (cos_moon > moon_cos_radius) {
                vec3 m_up = (abs(moon_dir.y) > 0.95) ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
                vec3 m_t = normalize(cross(m_up, moon_dir));
                vec3 m_b = cross(moon_dir, m_t);
                vec2 m_uv = vec2(dot(rd - moon_dir, m_t), dot(rd - moon_dir, m_b)) / max(sin(moon_rad), 1e-4);
                float r2 = clamp(dot(m_uv, m_uv), 0.0, 1.0);
                vec3 m_norm = normalize(vec3(m_uv, sqrt(max(1.0 - r2, 0.0))));
                float maria = noise3d(rd * 48.0) * 0.65 + noise3d(rd * 115.0) * 0.35;
                float albedo_m = mix(0.46, 1.0, smoothstep(0.28, 0.72, maria));
                float phase = smoothstep(-0.15, 0.45, dot(m_norm, normalize(vec3(0.55, 0.30, 0.78))));
                float limb = smoothstep(1.0, 0.86, r2);
                color += vec3(0.84, 0.90, 1.0) * albedo_m * (0.14 + 0.86 * phase) * limb * 5.2 * moon_vis;
            }
        }
    }

    float rain_f = clamp(u_atmo.weather_and_season.y, 0.0, 1.0);
    float snow_f = clamp(u_atmo.weather_and_season.z, 0.0, 1.0);
    float raw_precip = max(rain_f, snow_f);

    // Physical Mie solar corona + aureole + limb-darkened sun disk (suppressed under overcast).
    float sun_glare_mask = 1.0 - smoothstep(0.01, 0.35, raw_precip);
    float cos_sun = dot(rd, sun_dir);
    if (sun_dir.y > -0.05 && rd.y > -0.04 && sun_glare_mask > 0.001) {
        float r_cam = u_atmo.radii_km.x + max(ro.y * 0.001, 0.002);
        vec3 sun_t = texture(u_transmittance, transmittance_uv(r_cam, sun_dir.y)).rgb;
        float sun_vis = smoothstep(-0.05, 0.06, sun_dir.y) * sun_glare_mask;
        float corona = pow(max(cos_sun, 0.0), 420.0) * 1.45
            + pow(max(cos_sun, 0.0), 48.0) * 0.22
            + pow(max(cos_sun, 0.0), 8.0) * 0.035;
        color += sun_t * corona * sun_vis;

        float sun_cos_radius = cos(radians(0.265));
        if (cos_sun > sun_cos_radius && rd.y > -0.02 && sun_dir.y > -0.03) {
            float t_edge = clamp((cos_sun - sun_cos_radius) / (1.0 - sun_cos_radius), 0.0, 1.0);
            float limb = pow(t_edge, 0.4);
            color += sun_t * limb * 80.0 * smoothstep(-0.03, 0.02, sun_dir.y) * sun_glare_mask;
        }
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

    float precip = clamp(rain_f * 0.94 + snow_f * 0.78, 0.0, 0.94);
    if (precip > 0.01) {
        float day_k = smoothstep(-0.08, 0.22, sun_dir.y);
        float elev = clamp(rd.y * 0.85 + 0.15, 0.0, 1.0);
        // Cohesive cool grey-blue overcast palette blending horizon gradually into the dark cloud canopy.
        float break_n = noise3d(rd * 3.4 + vec3(time_s * 0.008, 0.0, time_s * 0.004)) * 0.62
                      + noise3d(rd * 7.8 - vec3(time_s * 0.012, 0.0, 0.0)) * 0.38;
        float silver_break = smoothstep(0.38, 0.80, break_n) * smoothstep(0.08, 0.62, max(rd.y, 0.0));
        vec3 horizon_cool = vec3(0.24, 0.28, 0.33);
        vec3 storm_base = vec3(0.20, 0.23, 0.28);
        vec3 silver_top = vec3(0.48, 0.52, 0.58);
        vec3 rain_grey = mix(storm_base, silver_top, elev * 0.42 + silver_break * 0.58);
        rain_grey = mix(horizon_cool, rain_grey, smoothstep(0.0, 0.36, max(rd.y, 0.0)));
        vec3 snow_grey = mix(vec3(0.25, 0.29, 0.35), vec3(0.58, 0.62, 0.68), elev * 0.45 + silver_break * 0.55);
        snow_grey = mix(vec3(0.32, 0.36, 0.42), snow_grey, smoothstep(0.0, 0.36, max(rd.y, 0.0)));
        vec3 overcast_day = mix(snow_grey, rain_grey, smoothstep(0.0, 0.2, rain_f));
        vec3 overcast_night = vec3(0.014, 0.020, 0.032);
        vec3 overcast_sky = mix(overcast_night, overcast_day, day_k);
        color = mix(color, overcast_sky, precip);
    }

    gl_FragDepth = frag_depth;
    o_hdr_color = vec4(max(color, vec3(0.0)), 1.0);
}
