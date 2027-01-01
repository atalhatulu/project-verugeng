#version 460

#include "frame_constants.glsl"
#include "shadow_constants.glsl"

layout(location = 0) in vec3 i_pos;
layout(location = 1) in vec3 i_normal;
layout(location = 2) in vec4 i_color_sway; // rgb: albedo tint, a: wind sway weight
layout(location = 3) in vec2 i_uv;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec3 v_color;
layout(location = 3) out float v_archetype;
layout(location = 4) out float v_crown_ao;
layout(location = 5) out vec3 v_local_pos;
layout(location = 6) out float v_tip_weight;
layout(location = 7) out vec2 v_uv;
layout(location = 8) out float v_biome_var;
layout(location = 9) out float v_gust;

struct FoliageInstance {
    vec4 pos_scale;
    vec4 rot_type_seed;
};

float grass_hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float grass_noise2d(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = grass_hash21(i);
    float b = grass_hash21(i + vec2(1.0, 0.0));
    float c = grass_hash21(i + vec2(0.0, 1.0));
    float d = grass_hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

layout(std430, set = 0, binding = 5) readonly buffer InstanceBuf {
    FoliageInstance instances[];
} u_instances;

void main() {
    // Emissive 3D sphere bodies for dynamic point lights (sentinel uv.x < -8.0).
    if (i_uv.x < -8.0) {
        vec4 pos_rad = u_shadow.point_lights_pos_rad[gl_InstanceIndex];
        vec4 col_int = u_shadow.point_lights_col_int[gl_InstanceIndex];
        if (col_int.w <= 0.001) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
        vec3 wp = pos_rad.xyz + i_pos * 0.28;
        v_world_pos = wp;
        v_normal = normalize(i_normal);
        v_color = col_int.rgb;
        v_archetype = 9.0;
        v_crown_ao = col_int.w;
        v_local_pos = i_pos;
        v_tip_weight = 1.0;
        v_uv = i_uv;
        v_biome_var = 0.0;
        gl_Position = u_frame.view_proj * vec4(wp, 1.0);
        return;
    }

    FoliageInstance inst = u_instances.instances[gl_InstanceIndex];
    vec3 base_pos = inst.pos_scale.xyz;
    float scale = inst.pos_scale.w;
    float yaw = inst.rot_type_seed.x;
    float archetype = inst.rot_type_seed.y;
    float seed = inst.rot_type_seed.z;
    float biome_var = inst.rot_type_seed.w;
    // 2K PBR Material Preview Sphere for Inspector Studio (archetype == 10.0).
    if (archetype > 9.5) {
        vec3 wp = base_pos + i_pos;
        v_world_pos = wp;
        v_normal = normalize(i_normal);
        v_color = vec3(1.0);
        v_archetype = 10.0;
        v_crown_ao = 1.0;
        v_local_pos = i_pos;
        v_tip_weight = 1.0;
        v_uv = i_uv;
        v_biome_var = biome_var;
        gl_Position = u_frame.view_proj * vec4(wp, 1.0);
        return;
    }
    vec3 ground_n = vec3(0.0, 1.0, 0.0);
    if (biome_var >= 2.0) {
        float shifted = biome_var - 2.0;
        uint packed = uint(floor(shifted));
        biome_var = fract(shifted);
        float gnx = (float(packed / 64u) / 63.0 - 0.5) / 0.7;
        float gnz = (float(packed % 64u) / 63.0 - 0.5) / 0.7;
        float gny = sqrt(max(1.0 - gnx * gnx - gnz * gnz, 0.1));
        ground_n = normalize(vec3(gnx, gny, gnz));
    }

    float c = cos(yaw);
    float s = sin(yaw);
    mat3 rot_y = mat3(
        c, 0.0, -s,
        0.0, 1.0, 0.0,
        s, 0.0, c
    );

    float dist_cam = length(base_pos.xz - u_frame.camera_pos_and_near.xz);
    bool is_tree = archetype < 5.5;
    bool is_rock = archetype > 5.5 && archetype < 6.5;
    bool is_shrub = archetype > 6.5 && archetype < 7.5;
    bool is_grass = archetype > 7.5;
    if (!is_grass) {
        float fade_start = is_tree ? 1580.0 : (is_rock ? 470.0 : 330.0);
        float fade_end = is_tree ? 1800.0 : (is_rock ? 570.0 : 420.0);
        scale *= 1.0 - smoothstep(fade_start, fade_end, dist_cam);
    }

    vec3 local_pos = i_pos * scale;
    vec3 world_normal = normalize(rot_y * i_normal);

    if (is_tree) {
        local_pos.xz *= mix(0.84, 1.18, fract(seed * 13.3));
        local_pos.y *= mix(0.88, 1.14, fract(seed * 23.7));
        float tx = (fract(seed * 17.3) - 0.5) * 0.157;
        float tz = (fract(seed * 29.7) - 0.5) * 0.157;
        float cx = cos(tx); float sx = sin(tx);
        float cz = cos(tz); float sz = sin(tz);
        mat3 tilt = mat3(
            cz, sz, 0.0,
            -sz * cx, cz * cx, sx,
            sz * sx, -cz * sx, cx
        );
        local_pos = tilt * local_pos;
        world_normal = normalize(rot_y * (tilt * i_normal));
    } else if (is_rock) {
        vec3 p_dir = normalize(i_pos + vec3(1e-4));
        float w1 = sin(p_dir.x * 3.1 + seed * 19.3) * cos(p_dir.z * 2.7 - seed * 11.7) * sin(p_dir.y * 2.9 + seed * 7.1);
        float w2 = cos((p_dir.x - p_dir.z) * 5.2 + seed * 29.1) * sin((p_dir.y + p_dir.x) * 4.7 - seed * 17.3);
        local_pos = (i_pos * (1.0 + w1 * 0.22 + w2 * 0.10)) * scale;
        vec3 aniso = (biome_var < 0.33)
            ? vec3(1.35, 0.58, 1.15)
            : vec3(
                mix(0.95, 1.45, fract(seed * 13.7)),
                mix(0.82, 1.32, fract(seed * 23.1)),
                mix(0.90, 1.30, fract(seed * 37.9))
            );
        local_pos *= aniso;
        float tx = (fract(seed * 19.3) - 0.5) * 0.70;
        float tz = (fract(seed * 31.7) - 0.5) * 0.70;
        float cx = cos(tx); float sx = sin(tx);
        float cz = cos(tz); float sz = sin(tz);
        mat3 tilt = mat3(
            cz, sz, 0.0,
            -sz * cx, cz * cx, sx,
            sz * sx, -cz * sx, cx
        );
        local_pos = tilt * local_pos;
        vec3 aniso_n = i_normal / aniso;
        world_normal = normalize(rot_y * (tilt * aniso_n));
    } else if (is_shrub) {
        local_pos.xz *= mix(0.80, 1.25, fract(seed * 19.1));
        local_pos.y *= mix(0.78, 1.24, fract(seed * 31.7));
    }

    // Multi-frequency wind sway weighted by vertex height/flexibility.
    float t = u_frame.resolution_and_time.z;
    float sway = i_color_sway.a;
    float phase = t * 1.9 + base_pos.x * 0.08 + base_pos.z * 0.06 + seed * 6.28;
    float gust = sin(phase) * 0.7 + sin(phase * 2.3 + 1.1) * 0.3;
    float grass_gust = 0.0;
    if (is_grass) {
        // Ghost of Tsushima-inspired drifting 2D noise wind field + smooth parabolic arc bend.
        float angle_noise = (grass_noise2d(base_pos.xz * 0.032 + vec2(t * 0.08, -t * 0.05)) - 0.5) * 0.85;
        float wind_angle = 0.54 + angle_noise;
        vec2 wind_dir = vec2(cos(wind_angle), sin(wind_angle));
        float n_macro = grass_noise2d(base_pos.xz * 0.065 - wind_dir * (t * 0.85));
        float n_gust = grass_noise2d(base_pos.xz * 0.16 - wind_dir * (t * 1.65) + vec2(7.3, 3.1));
        float gust_strength = smoothstep(0.20, 0.85, n_macro * 0.65 + n_gust * 0.35);
        grass_gust = gust_strength;
        float base_lean = 0.08 + gust_strength * 0.24;
        float flutter = sin(t * 4.5 + base_pos.x * 1.7 + base_pos.z * 1.3 + seed * 6.28) * (0.018 + 0.032 * gust_strength);
        float bend_w = sway * sway; // t^2 continuous parabolic bend (sway is linear t in [0, 1])
        vec2 disp_xz = wind_dir * (base_lean + flutter) * bend_w * scale;
        local_pos.xz += disp_xz;
        float disp_len = length(disp_xz);
        local_pos.y -= disp_len * disp_len * 0.35 / max(scale * 0.45, 0.28);
    } else if (is_tree) {
        float h_norm = clamp(i_pos.y / 10.6, 0.0, 1.0);
        float bend = h_norm * h_norm;
        local_pos.x += gust * 0.28 * bend * scale;
        local_pos.z += cos(phase * 1.3) * 0.18 * bend * scale;
        if (sway > 0.001) {
            float flutter_x = sin(phase * 3.6 + seed * 11.0 + i_pos.y * 0.7) * 0.045 * sway * sway * scale;
            float flutter_y = sin(phase * 3.6 + seed * 11.0 + i_pos.y * 0.7) * 0.025 * sway * sway * scale;
            local_pos.x += flutter_x;
            local_pos.y += flutter_y;
        }
    } else if (sway > 0.001) {
        float flutter = sin(phase * 3.6 + seed * 11.0) * 0.08 * sway * sway * scale;
        local_pos.x += (gust * 0.32 * sway * scale) + flutter;
        local_pos.z += cos(phase * 1.3) * 0.20 * sway * scale;
    }

    vec3 world_offset = rot_y * local_pos;
    if (is_rock || is_shrub || is_grass) {
        float align_w = is_grass ? 0.55 : (is_rock ? 0.65 : 0.80);
        vec3 up_a = normalize(mix(vec3(0.0, 1.0, 0.0), ground_n, align_w));
        vec3 ref_a = (abs(up_a.z) < 0.95) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 right_a = normalize(cross(up_a, ref_a));
        vec3 fwd_a = cross(right_a, up_a);
        mat3 slope_align = mat3(right_a, up_a, fwd_a);
        world_offset = slope_align * world_offset;
        world_normal = normalize(slope_align * world_normal);
    }

    vec3 world_pos = base_pos + world_offset;
    v_world_pos = world_pos;
    v_normal = is_grass ? normalize(mix(world_normal, ground_n, 0.48)) : world_normal;
    if (is_shrub) {
        v_color = i_color_sway.rgb;
    } else if (is_tree) {
        float tv = clamp(seed * 0.72 + biome_var * 0.28, 0.0, 1.0);
        vec3 tint_var = (tv < 0.5)
            ? mix(vec3(0.66, 0.84, 0.74), vec3(0.90, 0.98, 0.84), tv * 2.0)
            : mix(vec3(0.90, 0.98, 0.84), vec3(1.14, 1.00, 0.72), (tv - 0.5) * 2.0);
        if (fract(seed * 41.7) > 0.96) {
            tint_var *= vec3(1.18, 0.88, 0.72);
        }
        v_color = i_color_sway.rgb * tint_var;
    } else {
        v_color = i_color_sway.rgb * vec3(mix(0.84, 1.14, seed));
    }
    v_archetype = archetype;
    v_tip_weight = is_grass
        ? clamp(i_pos.y / 0.36, 0.0, 1.0)
        : (is_tree
            ? smoothstep(0.45, 2.4, length(i_pos.xz))
            : (is_rock ? 0.0 : smoothstep(0.2, 0.9, i_pos.y)));
    v_crown_ao = is_grass
        ? clamp(0.65 + v_tip_weight * 0.35, 0.65, 1.0)
        : (is_tree
            ? clamp(0.42 + length(i_pos.xz) * 0.22 + i_pos.y * 0.055, 0.38, 1.0)
            : clamp(0.65 + i_pos.y * 0.35, 0.55, 1.0));
    v_local_pos = i_pos;
    v_uv = i_uv;
    v_biome_var = biome_var;
    v_gust = grass_gust;

    gl_Position = u_frame.view_proj * vec4(world_pos, 1.0);
}
