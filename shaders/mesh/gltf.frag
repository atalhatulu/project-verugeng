#version 460

#include "frame_constants.glsl"
#include "atmosphere_constants.glsl"
#include "shadow_constants.glsl"
#include "pbr_ops.glsl"

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec2 v_uv;

layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 3) uniform sampler2D u_transmittance;
layout(set = 0, binding = 4) uniform sampler2D u_sky_view;
layout(set = 0, binding = 5) uniform sampler2DArray u_csm;
layout(std430, set = 0, binding = 6) readonly buffer SkyShBuf {
    vec4 coeffs[9];
} u_sky_sh;
layout(set = 1, binding = 0) uniform sampler2D u_base_color;

layout(push_constant) uniform GltfPush {
    vec4 base_color_factor;
    float alpha_cutoff;
    uint flags; // bit 0 = ground plane
    uint _pad0;
    uint _pad1;
} pc;

vec3 eval_sky_sh(vec3 n) {
    vec3 e = u_sky_sh.coeffs[0].rgb * 0.28209479;
    e += u_sky_sh.coeffs[1].rgb * (0.48860251 * n.y);
    e += u_sky_sh.coeffs[2].rgb * (0.48860251 * n.z);
    e += u_sky_sh.coeffs[3].rgb * (0.48860251 * n.x);
    e += u_sky_sh.coeffs[4].rgb * (1.09254843 * n.x * n.y);
    e += u_sky_sh.coeffs[5].rgb * (1.09254843 * n.y * n.z);
    e += u_sky_sh.coeffs[6].rgb * (0.31539157 * (3.0 * n.y * n.y - 1.0));
    e += u_sky_sh.coeffs[7].rgb * (1.09254843 * n.x * n.z);
    e += u_sky_sh.coeffs[8].rgb * (0.54627422 * (n.x * n.x - n.z * n.z));
    return max(e, vec3(0.0));
}

vec3 eval_transmittance(float r_km, float mu) {
    float r_b = u_atmo.radii_km.x;
    float r_t = u_atmo.radii_km.y;
    float h = sqrt(max(r_t * r_t - r_b * r_b, 0.0));
    float rho = sqrt(max(r_km * r_km - r_b * r_b, 0.0));
    float disc = max(r_km * r_km * (mu * mu - 1.0) + r_t * r_t, 0.0);
    float d = max(-r_km * mu + sqrt(disc), 0.0);
    float d_min = r_t - r_km;
    float d_max = rho + h;
    float u = clamp((d - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0);
    float v = clamp(rho / max(h, 1e-5), 0.0, 1.0);
    return texture(u_transmittance, vec2(u, v)).rgb;
}

vec3 sample_sky(vec3 dir) {
    dir = normalize(dir);
    // Must match sky_view_uv() in sky_hdr.frag / sky_sh.comp (azimuth 0..2pi mapped to 0..1).
    float azimuth = atan(dir.z, dir.x);
    if (azimuth < 0.0) {
        azimuth += 2.0 * PI;
    }
    float u = azimuth / (2.0 * PI);
    float lat = asin(clamp(dir.y, -1.0, 1.0));
    float v;
    if (lat < 0.0) {
        v = 0.5 - 0.5 * sqrt(clamp(-lat / (0.5 * PI), 0.0, 1.0));
    } else {
        v = 0.5 + 0.5 * sqrt(clamp(lat / (0.5 * PI), 0.0, 1.0));
    }
    return texture(u_sky_view, vec2(u, v)).rgb;
}

float sample_csm_shadow(vec3 world_pos, vec3 n, vec3 l) {
    float view_dist = length(world_pos - u_frame.camera_pos_and_near.xyz);
    int cascade = 2;
    if (view_dist < u_shadow.cascade_splits_m.x) {
        cascade = 0;
    } else if (view_dist < u_shadow.cascade_splits_m.y) {
        cascade = 1;
    }
    vec3 biased_pos = world_pos + n * (0.06 + float(cascade) * 0.14);
    vec4 sc = u_shadow.cascade_view_proj[cascade] * vec4(biased_pos, 1.0);
    vec3 ndc = sc.xyz / max(sc.w, 1e-6);
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    float bias = max(0.0014 * (1.0 - max(dot(n, l), 0.0)), 0.0005);
    float texel = 1.0 / max(u_shadow.cascade_splits_m.w, 1.0);
    float sum = 0.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            float d = texture(u_csm, vec3(uv + vec2(float(x), float(y)) * texel, float(cascade))).r;
            sum += (ndc.z - bias <= d) ? 1.0 : 0.0;
        }
    }
    return sum * (1.0 / 9.0);
}

void main() {
    bool is_ground = (pc.flags & 1u) != 0u;
    vec3 base_color;
    if (is_ground) {
        // Match sky_hdr.frag ground albedo with a subtle 2m grid for shadow/scale readability.
        vec2 cell = floor(v_world_pos.xz * 0.5);
        float chk = mod(cell.x + cell.y, 2.0);
        vec3 g_alb = u_atmo.ground_albedo_and_exposure.xyz;
        base_color = mix(g_alb * 0.94, g_alb * 1.04, chk);
    } else {
        vec4 tex = texture(u_base_color, v_uv);
        if (pc.alpha_cutoff > 0.0 && tex.a < pc.alpha_cutoff) {
            discard;
        }
        base_color = tex.rgb * pc.base_color_factor.rgb;
    }

    vec3 n = normalize(v_world_normal);
    if (!gl_FrontFacing) {
        n = -n;
    }
    vec3 v = normalize(u_frame.camera_pos_and_near.xyz - v_world_pos);
    vec3 l = normalize(u_frame.sun_dir_and_intensity.xyz);
    // Match foliage.frag sun radiance scale exactly (no lux blow-up).
    float sun_above = smoothstep(-0.02, 0.03, l.y);
    vec3 sun_t = eval_transmittance(u_atmo.radii_km.x + max(v_world_pos.y, 0.0) * 0.001, max(l.y, 0.01));
    float shadow = (sun_above > 0.01) ? sample_csm_shadow(v_world_pos, n, l) : 0.0;
    vec3 sun_rad = sun_t * 6.0 * shadow * sun_above;

    float ndl = max(dot(n, l), 0.0);
    float i_wrap = max(0.0, dot(n, l) + 0.5) / 2.25;
    float leaf_ndl = is_ground ? ndl : mix(ndl, i_wrap * 1.25, 0.45);
    vec3 direct = base_color * INV_PI * leaf_ndl * sun_rad;

    vec3 sky_n = is_ground ? n : normalize(mix(n, vec3(0.0, 1.0, 0.0), 0.35));
    bool fix_sky_sh = (int(u_atmo.radii_km.z + 0.5) & 1024) != 0;
    vec3 sky_irrad = fix_sky_sh ? eval_sky_sh(sky_n) : (eval_sky_sh(sky_n) * INV_PI);
    float low_sun = smoothstep(0.35, 0.02, l.y) * sun_above;
    vec3 sky_up = sample_sky(vec3(0.0, 0.96, 0.0));
    sky_irrad += (sky_up * 0.55 + vec3(0.018, 0.032, 0.068)) * (low_sun * clamp(sky_n.y * 0.5 + 0.5, 0.25, 1.0));
    vec3 sky_mid_sun = sample_sky(normalize(vec3(l.x, 0.40, l.z)));
    vec3 ground_bounce = (sky_mid_sun * 0.08 + sun_t * 0.06 * max(l.y, 0.04)) * clamp(1.0 - n.y * 0.6, 0.25, 1.0) * sun_above;
    float ao_term = is_ground ? 1.0 : 0.84;
    vec3 a = 2.0404 * base_color - 0.3324;
    vec3 b = -4.7951 * base_color + 0.6417;
    vec3 c = 2.7552 * base_color + 0.6903;
    vec3 ao_mb = max(vec3(ao_term), ((ao_term * a + b) * ao_term + c) * ao_term);
    vec3 ambient = base_color * (sky_irrad * 1.22 + ground_bounce) * INV_PI * ao_mb;

    vec3 color = direct + ambient;
    if (is_ground) {
        float dist = length(v_world_pos - u_frame.camera_pos_and_near.xyz);
        vec3 horizon = sample_sky(normalize(vec3(v_world_pos.x - u_frame.camera_pos_and_near.x, 0.02, v_world_pos.z - u_frame.camera_pos_and_near.z)));
        color = mix(color, horizon, clamp(smoothstep(90.0, 320.0, dist), 0.0, 1.0));
    }
    o_color = vec4(color, 1.0);
}
