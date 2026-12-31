#version 460

#include "frame_constants.glsl"

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 1) uniform sampler3D u_fog_vol;
layout(set = 0, binding = 2) uniform sampler2D u_depth;

layout(push_constant) uniform FogLabPush {
    vec4 box_min_pad;      // xyz: world min
    vec4 box_size_density; // xyz: world size, w: density scale
    vec4 light_dir_jitter; // xyz: key light dir, w: temporal jitter [0,1)
} pc;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 reconstruct_world(vec2 uv, float depth) {
    vec2 ndc = uv * 2.0 - 1.0;
    vec4 wp = u_frame.inv_view_proj * vec4(ndc, depth, 1.0);
    return wp.xyz / wp.w;
}

vec2 intersect_aabb(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax) {
    vec3 inv_d = 1.0 / max(abs(rd), vec3(1e-5)) * sign(rd + vec3(1e-6));
    vec3 t0 = (bmin - ro) * inv_d;
    vec3 t1 = (bmax - ro) * inv_d;
    vec3 tmin = min(t0, t1);
    vec3 tmax = max(t0, t1);
    float enter = max(max(tmin.x, tmin.y), tmin.z);
    float exit = min(min(tmax.x, tmax.y), tmax.z);
    return vec2(max(enter, 0.0), exit);
}

void main() {
    vec3 ro = u_frame.camera_pos_and_near.xyz;
    vec3 far_p = reconstruct_world(v_uv, 1e-4);
    vec3 rd = normalize(far_p - ro);

    vec3 bmin = pc.box_min_pad.xyz;
    vec3 bsize = pc.box_size_density.xyz;
    vec3 bmax = bmin + bsize;

    vec2 hit = intersect_aabb(ro, rd, bmin, bmax);
    if (hit.y <= hit.x) {
        discard;
    }

    float scene_d = texture(u_depth, v_uv).r;
    float t_limit = hit.y;
    if (scene_d > 1e-6) {
        vec3 scene_p = reconstruct_world(v_uv, scene_d);
        t_limit = min(t_limit, length(scene_p - ro));
    }
    if (t_limit <= hit.x) {
        discard;
    }

    const int STEPS = 28;
    float ray_len = t_limit - hit.x;
    float dt = ray_len / float(STEPS);
    float jitter = fract(hash12(gl_FragCoord.xy) + pc.light_dir_jitter.w);
    vec3 ldir = normalize(pc.light_dir_jitter.xyz);
    float g = 0.55;
    float cos_t = dot(rd, ldir);
    float hg = (1.0 - g * g) / (4.0 * 3.14159 * pow(max(1.0 + g * g - 2.0 * g * cos_t, 0.05), 1.5));

    float transmittance = 1.0;
    vec3 scattered = vec3(0.0);
    vec3 light_col = vec3(1.0, 0.94, 0.85) * 1.45;
    vec3 amb_col = vec3(0.24, 0.30, 0.38);

    for (int i = 0; i < STEPS; i++) {
        float t = hit.x + (float(i) + jitter) * dt;
        vec3 p = ro + rd * t;
        vec3 uvw = (p - bmin) / bsize;
        if (any(lessThan(uvw, vec3(0.0))) || any(greaterThan(uvw, vec3(1.0)))) {
            continue;
        }
        float d = texture(u_fog_vol, uvw).r * pc.box_size_density.w;
        if (d > 0.002) {
            // Soft one-tap directional self-shadowing along key light.
            vec3 l_uvw = uvw + (ldir * 0.9) / bsize;
            float d_sun = texture(u_fog_vol, clamp(l_uvw, vec3(0.0), vec3(1.0))).r;
            float lit = exp(-d_sun * 2.2);
            vec3 in_scat = amb_col + light_col * lit * (0.45 + hg * 1.6);
            float step_tr = exp(-d * dt * 1.35);
            scattered += transmittance * in_scat * (1.0 - step_tr);
            transmittance *= step_tr;
            if (transmittance < 0.03) {
                break;
            }
        }
    }

    float alpha = clamp(1.0 - transmittance, 0.0, 0.96);
    if (alpha < 0.003) {
        discard;
    }
    o_color = vec4(scattered / max(alpha, 1e-4), alpha);
}
