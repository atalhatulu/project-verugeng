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

float hash13(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

float noise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash13(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash13(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash13(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash13(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash13(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash13(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash13(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash13(i + vec3(1.0, 1.0, 1.0));
    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}

float fbm3(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 3; i++) {
        v += a * noise3(p);
        p = p * 2.03 + vec3(13.1, 7.7, 5.3);
        a *= 0.5;
    }
    return v;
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
    float g = 0.52;
    float cos_t = dot(rd, ldir);
    float hg = clamp(
        (1.0 - g * g) / (4.0 * 3.14159 * pow(max(1.0 + g * g - 2.0 * g * cos_t, 0.05), 1.5)),
        0.0,
        0.45
    );

    float transmittance = 1.0;
    vec3 scattered = vec3(0.0);
    vec3 light_col = vec3(0.88, 0.85, 0.80) * 0.72;
    vec3 amb_col = vec3(0.16, 0.20, 0.26);

    for (int i = 0; i < STEPS; i++) {
        float t = hit.x + (float(i) + jitter) * dt;
        vec3 p = ro + rd * t;
        vec3 uvw = (p - bmin) / bsize;
        if (any(lessThan(uvw, vec3(0.0))) || any(greaterThan(uvw, vec3(1.0)))) {
            continue;
        }
        float min_uvw = min(min(uvw.x, 1.0 - uvw.x), min(min(uvw.y, 1.0 - uvw.y), min(uvw.z, 1.0 - uvw.z)));
        float edge_fade = smoothstep(0.0, 0.12, min_uvw);
        float base_d = texture(u_fog_vol, uvw).r * pc.box_size_density.w * edge_fade;
        if (base_d > 0.002) {
            float detail = fbm3(p * 0.65 + vec3(u_frame.resolution_and_time.z * 0.12, 0.0, -u_frame.resolution_and_time.z * 0.06));
            float d = base_d * mix(0.55, 1.35, detail);
            // Soft one-tap directional self-shadowing along key light.
            vec3 l_uvw = uvw + (ldir * 0.9) / bsize;
            float d_sun = texture(u_fog_vol, clamp(l_uvw, vec3(0.0), vec3(1.0))).r;
            float lit = exp(-d_sun * 2.2);
            vec3 in_scat = amb_col + light_col * lit * (0.45 + hg * 1.1);
            float step_tr = exp(-d * dt * 1.35);
            scattered += transmittance * in_scat * (1.0 - step_tr);
            transmittance *= step_tr;
            if (transmittance < 0.03) {
                break;
            }
        }
    }

    float alpha = clamp(1.0 - transmittance, 0.0, 0.94);
    if (alpha < 0.003) {
        discard;
    }
    vec3 out_rgb = scattered / max(alpha, 1e-4);
    out_rgb = out_rgb / (vec3(1.0) + out_rgb * 0.55);
    o_color = vec4(out_rgb, alpha);
}
