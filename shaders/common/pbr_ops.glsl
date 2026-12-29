// Shared tileable Substance-style procedural PBR building blocks.
#ifndef VERUGENG_PBR_OPS_GLSL
#define VERUGENG_PBR_OPS_GLSL

float hash21(ivec2 p, int period, uint seed) {
    ivec2 w = ivec2(
        ((p.x % period) + period) % period,
        ((p.y % period) + period) % period
    );
    uint h = uint(w.x) * 374761393u ^ uint(w.y) * 668265263u ^ seed * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= h >> 16u;
    return float(h & 0x00FFFFFFu) / 16777215.0;
}

vec2 hash22(ivec2 p, int period, uint seed) {
    return vec2(hash21(p, period, seed), hash21(p, period, seed + 101u));
}

float tile_noise(vec2 uv, int period, uint seed) {
    vec2 p = uv * float(period);
    ivec2 i = ivec2(floor(p));
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float n00 = hash21(i, period, seed);
    float n10 = hash21(i + ivec2(1, 0), period, seed);
    float n01 = hash21(i + ivec2(0, 1), period, seed);
    float n11 = hash21(i + ivec2(1, 1), period, seed);
    return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y);
}

float tile_fbm(vec2 uv, int base_period, uint seed) {
    float sum = 0.0;
    float amp = 0.52;
    int p = base_period;
    for (int i = 0; i < 4; i++) {
        sum += amp * tile_noise(uv, p, seed + uint(i) * 37u);
        p *= 2;
        amp *= 0.5;
    }
    return clamp(sum, 0.0, 1.0);
}

float tile_ridged(vec2 uv, int base_period, uint seed) {
    float sum = 0.0;
    float amp = 0.52;
    float norm = 0.0;
    int p = base_period;
    for (int i = 0; i < 5; i++) {
        float n = tile_noise(uv, p, seed + uint(i) * 53u);
        float r = 1.0 - abs(n * 2.0 - 1.0);
        sum += amp * r * r;
        norm += amp;
        p *= 2;
        amp *= 0.52;
    }
    return clamp(sum / max(norm, 1e-4), 0.0, 1.0);
}

// Returns vec3(f1, f2 - f1, cell_id_hash)
vec3 tile_voronoi(vec2 uv, int period, uint seed) {
    vec2 p = uv * float(period);
    ivec2 c = ivec2(floor(p));
    float f1 = 1e9;
    float f2 = 1e9;
    float cid = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            ivec2 g = c + ivec2(dx, dy);
            vec2 o = hash22(g, period, seed);
            vec2 dvec = p - (vec2(g) + o);
            float d = length(dvec);
            if (d < f1) {
                f2 = f1;
                f1 = d;
                cid = hash21(g, period, seed + 211u);
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return vec3(f1, clamp(f2 - f1, 0.0, 1.0), cid);
}

// Overlapping rotated 3D stones blended by max-height.
// Returns vec3(height, stone_id, edge_mask).
vec3 tile_sampler_stones(vec2 uv, int grid, uint seed) {
    vec2 p = uv * float(grid);
    ivec2 c = ivec2(floor(p));
    float best_h = 0.0;
    float best_id = 0.0;
    float best_edge = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            ivec2 g = c + ivec2(dx, dy);
            vec2 off = hash22(g, grid, seed) * 0.72 + 0.14;
            float ang = hash21(g, grid, seed + 31u) * 6.2831853;
            float ca = cos(ang);
            float sa = sin(ang);
            vec2 rel = p - (vec2(g) + off);
            vec2 rot = vec2(rel.x * ca - rel.y * sa, rel.x * sa + rel.y * ca);
            float sx = 0.34 + 0.24 * hash21(g, grid, seed + 53u);
            float sy = 0.24 + 0.22 * hash21(g, grid, seed + 79u);
            float r = length(vec2(rot.x / sx, rot.y / sy));
            if (r < 1.0) {
                float sid = hash21(g, grid, seed + 131u);
                float dome = sqrt(max(1.0 - r * r, 0.0));
                float h = dome * (0.62 + 0.38 * sid);
                if (h > best_h) {
                    best_h = h;
                    best_id = sid;
                    best_edge = smoothstep(1.0, 0.65, r);
                }
            }
        }
    }
    return vec3(clamp(best_h, 0.0, 1.0), best_id, best_edge);
}

// Overlapping rotated conifer needles and occasional woody twigs.
// Returns vec3(height, needle_id, twig_mask).
vec3 tile_sampler_needles(vec2 uv, int grid, uint seed) {
    vec2 p = uv * float(grid);
    ivec2 c = ivec2(floor(p));
    float best_h = 0.0;
    float best_id = 0.0;
    float best_twig = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            ivec2 g = c + ivec2(dx, dy);
            vec2 off = hash22(g, grid, seed) * 0.8 + 0.1;
            float ang = hash21(g, grid, seed + 19u) * 6.2831853;
            float ca = cos(ang);
            float sa = sin(ang);
            vec2 rel = p - (vec2(g) + off);
            vec2 rot = vec2(rel.x * ca - rel.y * sa, rel.x * sa + rel.y * ca);
            float nid = hash21(g, grid, seed + 67u);
            bool is_twig = nid > 0.88;
            float half_len = is_twig ? 0.68 : (0.38 + 0.24 * hash21(g, grid, seed + 97u));
            float half_w = is_twig ? 0.055 : 0.032;
            float ax = abs(rot.x) / half_len;
            float ay = abs(rot.y) / half_w;
            if (ax < 1.0 && ay < 1.0) {
                float prof = (1.0 - ay * ay) * (1.0 - ax * ax * 0.45);
                float h = prof * (is_twig ? 0.92 : (0.42 + 0.46 * nid));
                if (h > best_h) {
                    best_h = h;
                    best_id = nid;
                    best_twig = is_twig ? 1.0 : 0.0;
                }
            }
        }
    }
    return vec3(clamp(best_h, 0.0, 1.0), best_id, best_twig);
}

#endif
