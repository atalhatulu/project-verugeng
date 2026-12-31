// Project Verugeng — Shared Hillaire (2020) atmosphere constants & helpers.
// Must match `crate::gfx::gpu_types::AtmosphereUniforms` byte-for-byte (128 bytes).

#ifndef VERUGENG_ATMOSPHERE_CONSTANTS_GLSL
#define VERUGENG_ATMOSPHERE_CONSTANTS_GLSL

const float PI = 3.14159265359;
const float INV_PI = 0.31830988618;

layout(std140, set = 0, binding = 1) uniform AtmosphereUniforms {
    vec4 rayleigh_scattering_and_scale; // xyz: sigma_s (1/km), w: scale height (km)
    vec4 mie_scattering_and_scale;      // xyz: sigma_s (1/km), w: scale height (km)
    vec4 ozone_absorption_and_g;        // xyz: sigma_a (1/km), w: mie anisotropy g
    vec4 ground_albedo_and_exposure;    // xyz: albedo, w: exposure EV
    vec4 radii_km;                      // x: planet radius, y: atmosphere radius, z: debug, w: cloud boost
    vec4 weather_and_season;            // x: season (0..3), y: rain (0..1), z: snow (0..1), w: wetness (0..1)
    vec4 tuning_a;                      // x: fog_density_scale, y: fog_height_bias, z: fog_blur_scale, w: cloud_coverage_offset
    vec4 tuning_b;                      // x: cloud_speed_scale, y: water_ripple_scale, z: water_refl_scale, w: exposure_offset
} u_atmo;

vec2 ray_sphere_intersect(vec3 ro, vec3 rd, float r) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - r * r;
    float d = b * b - c;
    if (d < 0.0) {
        return vec2(-1.0);
    }
    float sd = sqrt(d);
    return vec2(-b - sd, -b + sd);
}

void compute_medium(
    float altitude_km,
    out vec3 rayleigh_s,
    out vec3 mie_s,
    out vec3 extinction
) {
    float h = max(altitude_km, 0.0);
    float d_rayleigh = exp(-h / u_atmo.rayleigh_scattering_and_scale.w);
    float d_mie = exp(-h / u_atmo.mie_scattering_and_scale.w);
    float d_ozone = max(0.0, 1.0 - abs(h - 25.0) / 15.0);

    rayleigh_s = u_atmo.rayleigh_scattering_and_scale.xyz * d_rayleigh;
    mie_s = u_atmo.mie_scattering_and_scale.xyz * d_mie;
    vec3 mie_a = u_atmo.mie_scattering_and_scale.xyz * 0.1 * d_mie;
    vec3 ozone_a = u_atmo.ozone_absorption_and_g.xyz * d_ozone;

    extinction = rayleigh_s + mie_s + mie_a + ozone_a;
}

float rayleigh_phase(float cos_theta) {
    return (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta);
}

float cornette_shanks_mie_phase(float cos_theta, float g) {
    float g2 = g * g;
    float num = 3.0 * (1.0 - g2) * (1.0 + cos_theta * cos_theta);
    float denom = 8.0 * PI * (2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5);
    return num / denom;
}

vec2 transmittance_uv(float r, float mu) {
    float r_bottom = u_atmo.radii_km.x;
    float r_top = u_atmo.radii_km.y;
    float h = sqrt(max(r_top * r_top - r_bottom * r_bottom, 0.0));
    float rho = sqrt(max(r * r - r_bottom * r_bottom, 0.0));
    float disc = max(r * r * (mu * mu - 1.0) + r_top * r_top, 0.0);
    float d = max(0.0, -r * mu + sqrt(disc));
    float d_min = r_top - r;
    float d_max = rho + h;
    float x_mu = (d - d_min) / max(d_max - d_min, 1e-5);
    float x_r = rho / max(h, 1e-5);
    return clamp(vec2(x_mu, x_r), 0.0, 1.0);
}

void inv_transmittance_uv(vec2 uv, out float r, out float mu) {
    float r_bottom = u_atmo.radii_km.x;
    float r_top = u_atmo.radii_km.y;
    float h = sqrt(max(r_top * r_top - r_bottom * r_bottom, 0.0));
    float rho = h * uv.y;
    r = sqrt(rho * rho + r_bottom * r_bottom);
    float d_min = r_top - r;
    float d_max = rho + h;
    float d = d_min + uv.x * (d_max - d_min);
    mu = (d == 0.0) ? 1.0 : (h * h - rho * rho - d * d) / (2.0 * r * d);
    mu = clamp(mu, -1.0, 1.0);
}

vec2 multiscatter_uv(float r, float mu_s) {
    float r_bottom = u_atmo.radii_km.x;
    float r_top = u_atmo.radii_km.y;
    float u = mu_s * 0.5 + 0.5;
    float v = (r - r_bottom) / max(r_top - r_bottom, 1e-5);
    return clamp(vec2(u, v), 0.0, 1.0);
}

#endif
