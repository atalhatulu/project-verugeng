#version 460

#include "frame_constants.glsl"
#include "shadow_constants.glsl"

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;

layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 8) uniform sampler2DArray u_csm;
layout(set = 0, binding = 9) uniform sampler3D u_froxel_fog;

layout(push_constant) uniform MeshPush {
    mat4 model;
    vec4 normal_col0;      // xyz: col0, w: flags
    vec4 normal_col1;      // xyz: col1, w: metallic
    vec4 normal_col2;      // xyz: col2, w: reserved
    vec4 albedo_roughness; // xyz: albedo RGB, w: roughness
} pc;

float sample_csm_shadow(vec3 world_pos, vec3 n, vec3 l) {
    float view_dist = length(world_pos - u_frame.camera_pos_and_near.xyz);
    int cascade = 2;
    if (view_dist < u_shadow.cascade_splits_m.x) {
        cascade = 0;
    } else if (view_dist < u_shadow.cascade_splits_m.y) {
        cascade = 1;
    }
    vec3 biased_pos = world_pos + n * (0.08 + float(cascade) * 0.18);
    vec4 sc = u_shadow.cascade_view_proj[cascade] * vec4(biased_pos, 1.0);
    vec3 ndc = sc.xyz / max(sc.w, 1e-6);
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    float bias = max(0.0012 * (1.0 - max(dot(n, l), 0.0)), 0.0004);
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
    uint flags = uint(pc.normal_col0.w + 0.5);
    bool use_editor_light = (flags & 1u) != 0u;
    bool white_bg = (flags & 2u) != 0u;
    bool wireframe = (flags & 4u) != 0u;
    bool output_srgb = (flags & 8u) != 0u;
    bool is_cloth = (flags & 16u) != 0u;

    if (wireframe) {
        vec3 wcol = white_bg ? vec3(0.012, 0.014, 0.018) : vec3(0.82, 0.84, 0.86);
        o_color = vec4(wcol, 1.0);
        return;
    }

    vec3 n = normalize(v_world_normal);
    if (!gl_FrontFacing) {
        n = -n;
    }
    vec3 v = normalize(u_frame.camera_pos_and_near.xyz - v_world_pos);
    vec3 albedo = clamp(pc.albedo_roughness.rgb, vec3(0.0), vec3(1.0));
    float rough = clamp(pc.albedo_roughness.w, 0.05, 1.0);
    float metallic = clamp(pc.normal_col1.w, 0.0, 1.0);
    if (is_cloth) {
        vec2 wp = floor(v_world_pos.xy * 4.0);
        float chk = mod(wp.x + wp.y, 2.0);
        albedo = mix(vec3(0.76, 0.28, 0.20), vec3(0.62, 0.20, 0.14), chk * 0.45);
    }
    // Darken and gloss rigid bodies around/below the waterline for clear water-contact readability.
    float wet_band = 0.0;
    if (!use_editor_light && !is_cloth && u_frame.resolution_and_time.w < 0.5) {
        wet_band = 1.0 - smoothstep(194.85, 195.65, v_world_pos.y);
        albedo *= mix(1.0, 0.42, wet_band);
    }

    float shininess = mix(96.0, 16.0, rough);
    float spec_k = mix(0.18, 0.75, metallic) + (1.0 - rough) * 0.22;
    vec3 color = vec3(0.0);
    if (use_editor_light) {
        vec3 l = normalize(vec3(0.45, 0.82, 0.35));
        vec3 h = normalize(l + v);
        float ndl = max(dot(n, l), 0.0);
        float spec = pow(max(dot(n, h), 0.0), shininess) * spec_k * ndl;
        vec3 hemi = mix(vec3(0.09, 0.10, 0.12), vec3(0.32, 0.35, 0.40), n.y * 0.5 + 0.5);
        color = albedo * (1.0 - metallic * 0.35) * (hemi + vec3(1.15, 1.12, 1.08) * ndl)
            + mix(vec3(1.0), albedo, metallic) * spec;
    } else {
        vec3 l = normalize(u_frame.sun_dir_and_intensity.xyz);
        vec3 h = normalize(l + v);
        float ndl = max(dot(n, l), 0.0);
        float shadow = (ndl > 0.0) ? sample_csm_shadow(v_world_pos, n, l) : 0.0;
        float spec = pow(max(dot(n, h), 0.0), shininess) * spec_k * ndl * shadow;
        vec3 sun_col = vec3(1.0, 0.95, 0.86) * 2.2;
        vec3 sky_amb = mix(vec3(0.10, 0.11, 0.13), vec3(0.34, 0.44, 0.58), n.y * 0.5 + 0.5);
        color = albedo * (1.0 - metallic * 0.35) * (sky_amb + sun_col * ndl * shadow)
            + mix(vec3(1.0), albedo, metallic) * spec;
    }
    if (is_cloth) {
        color += vec3(0.14, 0.08, 0.06) * pow(1.0 - max(dot(n, v), 0.0), 2.5);
    }

    for (int i = 0; i < MAX_POINT_LIGHTS; i++) {
        float rad = u_shadow.point_lights_pos_rad[i].w;
        float intensity = u_shadow.point_lights_col_int[i].w;
        if (rad <= 0.0 || intensity <= 0.0) {
            continue;
        }
        vec3 to_l = u_shadow.point_lights_pos_rad[i].xyz - v_world_pos;
        float dist = length(to_l);
        if (dist >= rad) {
            continue;
        }
        vec3 pl = to_l / max(dist, 1e-4);
        float ndl = max(dot(n, pl), 0.0);
        float att = pow(clamp(1.0 - dist / rad, 0.0, 1.0), 2.0) * intensity / (1.0 + dist * dist * 0.08);
        color += albedo * u_shadow.point_lights_col_int[i].rgb * (ndl * att);
    }

    // Apply 3D froxel volumetric fog (same accumulation as terrain/water/foliage).
    vec2 screen_uv = gl_FragCoord.xy / max(u_frame.resolution_and_time.xy, vec2(1.0));
    float view_dist = length(v_world_pos - u_frame.camera_pos_and_near.xyz);
    float froxel_z = clamp(log(max(view_dist, 1.0)) / log(1200.0), 0.0, 1.0);
    vec4 fog_vol = texture(u_froxel_fog, vec3(screen_uv, froxel_z));
    color = color * fog_vol.a + fog_vol.rgb;

    if (output_srgb) {
        color = color / (color + vec3(1.0));
    }
    o_color = vec4(color, 1.0);
}
