//! Pure-Rust deterministic CPU reference mirroring the GPU erosion shaders:
//! - Thermal talus + stream-power incision (`shaders/terrain/erode.comp`)
//! - Hydraulic droplet erosion (`shaders/terrain/droplet_erode.comp`)
//!
//! Zero GPU or windowing dependencies.

pub const INV_SCALE: f32 = 1.0 / 4096.0;
pub const SCALE: f32 = 4096.0;

// Beyer (2015) Table 6.1/6.2 constants matching shaders/terrain/droplet_erode.comp.
pub const INERTIA: f32 = 0.30;
pub const CAPACITY: f32 = 8.0;
pub const DEPOSITION: f32 = 0.25;
pub const EROSION: f32 = 0.45;
pub const EVAPORATION: f32 = 0.02;
pub const MIN_SLOPE: f32 = 0.01;
pub const GRAVITY: f32 = 10.0;
pub const RADIUS: i32 = 4;
pub const MAX_PATH: usize = 72;

#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub fn wang_hash(mut s: u32) -> u32 {
    s = (s ^ 61u32) ^ (s >> 16);
    s = s.wrapping_mul(9);
    s ^= s >> 4;
    s = s.wrapping_mul(0x27d4_eb2d);
    s ^= s >> 15;
    s
}

#[inline]
pub fn rand01(state: &mut u32) -> f32 {
    *state = wang_hash(*state);
    (*state as f32) * (1.0 / 4_294_967_296.0)
}

/// Parameters for one thermal erosion pass matching `shaders/terrain/erode.comp`.
#[derive(Clone, Copy, Debug)]
pub struct ThermalParams {
    pub world_size_m: f32,
    pub max_elevation_m: f32,
    /// When false, runs only the 8-neighbor thermal talus transport (mass-conservative).
    /// When true, also applies stream-power incision, alluvium, and spike damping.
    pub include_stream_power: bool,
}

impl Default for ThermalParams {
    fn default() -> Self {
        Self {
            world_size_m: 1024.0,
            max_elevation_m: 400.0,
            include_stream_power: true,
        }
    }
}

/// Runs one thermal talus erosion pass on a square `size x size` heightfield.
pub fn thermal_erode_step(src: &[f32], size: usize, params: ThermalParams) -> Vec<f32> {
    assert_eq!(src.len(), size * size);
    if size == 0 {
        return Vec::new();
    }

    const OFFSETS: [(i32, i32); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];
    const DISTS: [f32; 8] = [
        1.0,
        1.0,
        1.0,
        1.0,
        std::f32::consts::SQRT_2,
        std::f32::consts::SQRT_2,
        std::f32::consts::SQRT_2,
        std::f32::consts::SQRT_2,
    ];
    const WEIGHTS: [f32; 8] = [0.16, 0.16, 0.16, 0.16, 0.09, 0.09, 0.09, 0.09];

    let cell_m = params.world_size_m / size as f32;
    let max_elev = params.max_elevation_m.max(1.0);
    let max_idx = (size - 1) as i32;
    let mut dst = vec![0.0f32; src.len()];

    for y in 0..size {
        for x in 0..size {
            let h = src[y * size + x];
            let elev_frac = (h / max_elev).clamp(0.0, 1.0);
            let talus_tan = mix(0.64, 1.45, smoothstep(0.28, 0.72, elev_frac));

            let mut total_excess = 0.0f32;
            let mut deposit = 0.0f32;
            let mut avg8 = 0.0f32;
            let mut nh = [0.0f32; 8];

            for i in 0..8 {
                let nx = (x as i32 + OFFSETS[i].0).clamp(0, max_idx) as usize;
                let ny = (y as i32 + OFFSETS[i].1).clamp(0, max_idx) as usize;
                let neighbor = src[ny * size + nx];
                nh[i] = neighbor;
                avg8 += neighbor * WEIGHTS[i];

                let dist = cell_m * DISTS[i];
                let talus = dist * talus_tan;
                let diff = h - neighbor;
                if diff > talus {
                    total_excess += (diff - talus) * WEIGHTS[i];
                } else if -diff > talus {
                    deposit += (-diff - talus) * WEIGHTS[i];
                }
            }

            let mut delta = (deposit - total_excess) * 0.28;

            if params.include_stream_power {
                let gx = (nh[1] - nh[0]) / (2.0 * cell_m).max(0.1);
                let gz = (nh[3] - nh[2]) / (2.0 * cell_m).max(0.1);
                let slope = (gx * gx + gz * gz).sqrt();

                let concavity = avg8 - h;
                let channel_mask = smoothstep(0.0, cell_m * 0.15, concavity);
                let ridge_protect = 1.0 - smoothstep(-cell_m * 0.06, -cell_m * 0.28, concavity);
                let incision = channel_mask * smoothstep(0.16, 0.68, slope) * cell_m * 0.026;
                let alluvium =
                    channel_mask * (1.0 - smoothstep(0.08, 0.24, slope)) * concavity * 0.16;

                delta += (alluvium - incision) * ridge_protect;
            }

            let max_step = cell_m * 0.28;
            delta = delta.clamp(-max_step, max_step);
            let mut next_h = h + delta;
            if params.include_stream_power && (h - avg8).abs() > cell_m * 0.75 {
                next_h = mix(next_h, avg8, 0.06);
            }

            dst[y * size + x] = next_h;
        }
    }

    dst
}

/// Parameters for one hydraulic droplet batch matching `shaders/terrain/droplet_erode.comp`.
#[derive(Clone, Copy, Debug)]
pub struct DropletParams {
    pub batch_seed: u32,
    pub droplet_count: u32,
    pub water_level_m: f32,
}

impl Default for DropletParams {
    fn default() -> Self {
        Self {
            batch_seed: 1,
            droplet_count: 512,
            water_level_m: 0.0,
        }
    }
}

/// Summary statistics from a droplet erosion batch.
#[derive(Clone, Copy, Debug, Default)]
pub struct DropletStats {
    pub spawned: u32,
    pub total_eroded_m: f64,
    pub total_deposited_m: f64,
    pub residual_sediment_m: f64,
}

/// Runs one hydraulic droplet erosion batch on a square `size x size` heightfield.
///
/// Mirrors the fixed-point (`SCALE = 4096.0`) accumulation of
/// `shaders/terrain/droplet_erode.comp`.
pub fn droplet_erode_batch(
    heights: &mut [f32],
    size: usize,
    params: DropletParams,
) -> DropletStats {
    assert_eq!(heights.len(), size * size);
    let mut stats = DropletStats::default();
    if size < 14 {
        return stats;
    }

    let n = size as i32;
    let h_fixed: Vec<i32> = heights
        .iter()
        .map(|&h| (h * SCALE).round() as i32)
        .collect();
    let mut h_delta = vec![0i32; heights.len()];

    let read_h = |x: i32, y: i32| -> f32 { (h_fixed[(y * n + x) as usize] as f32) * INV_SCALE };
    let mut add_h = |x: i32, y: i32, delta_m: f32| {
        let di = (delta_m * SCALE).round() as i32;
        if di != 0 {
            h_delta[(y * n + x) as usize] += di;
        }
    };

    // Precompute normalized circular falloff brush (RADIUS = 4).
    let mut brush_offsets = Vec::new();
    let mut w_sum = 0.0f32;
    for dy in -RADIUS..=RADIUS {
        for dx in -RADIUS..=RADIUS {
            let dist = ((dx * dx + dy * dy) as f32).sqrt();
            if dist < RADIUS as f32 {
                let w = RADIUS as f32 - dist;
                w_sum += w;
                brush_offsets.push((dx, dy, w));
            }
        }
    }
    let inv_w = if w_sum > 1e-5 { 1.0 / w_sum } else { 0.0 };

    let min_spawn = 6.0f32;
    let max_spawn = (n - 7) as f32;

    for gid in 0..params.droplet_count {
        let mut rng = wang_hash(
            gid ^ params
                .batch_seed
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223),
        );

        let mut pos_x = min_spawn + rand01(&mut rng) * (max_spawn - min_spawn);
        let mut pos_y = min_spawn + rand01(&mut rng) * (max_spawn - min_spawn);

        let sx = pos_x as i32;
        let sy = pos_y as i32;
        let h0 = read_h(sx, sy);
        if h0 < params.water_level_m + 1.0 {
            continue;
        }

        stats.spawned += 1;
        let mut dir_x = 0.0f32;
        let mut dir_y = 0.0f32;
        let mut speed = 1.0f32;
        let mut water = 1.0f32;
        let mut sediment = 0.0f32;

        for _step in 0..MAX_PATH {
            let node_x = pos_x.floor() as i32;
            let node_y = pos_y.floor() as i32;
            if node_x < 4 || node_x > n - 6 || node_y < 4 || node_y > n - 6 {
                break;
            }

            let cell_u = pos_x - node_x as f32;
            let cell_v = pos_y - node_y as f32;

            let h00 = read_h(node_x, node_y);
            let h10 = read_h(node_x + 1, node_y);
            let h01 = read_h(node_x, node_y + 1);
            let h11 = read_h(node_x + 1, node_y + 1);

            let grad_x = (h10 - h00) * (1.0 - cell_v) + (h11 - h01) * cell_v;
            let grad_y = (h01 - h00) * (1.0 - cell_u) + (h11 - h10) * cell_u;
            let old_h = (h00 * (1.0 - cell_u) + h10 * cell_u) * (1.0 - cell_v)
                + (h01 * (1.0 - cell_u) + h11 * cell_u) * cell_v;

            if old_h < params.water_level_m - 2.0 {
                break;
            }

            dir_x = dir_x * INERTIA - grad_x * (1.0 - INERTIA);
            dir_y = dir_y * INERTIA - grad_y * (1.0 - INERTIA);
            let dlen = (dir_x * dir_x + dir_y * dir_y).sqrt();
            if dlen < 1e-5 {
                let ang = rand01(&mut rng) * 6.283_185_5;
                dir_x = ang.cos();
                dir_y = ang.sin();
            } else {
                dir_x /= dlen;
                dir_y /= dlen;
            }

            let new_x = pos_x + dir_x;
            let new_y = pos_y + dir_y;
            let n_x = new_x.floor() as i32;
            let n_y = new_y.floor() as i32;
            if n_x < 4 || n_x > n - 6 || n_y < 4 || n_y > n - 6 {
                break;
            }

            let nu = new_x - n_x as f32;
            let nv = new_y - n_y as f32;
            let nh00 = read_h(n_x, n_y);
            let nh10 = read_h(n_x + 1, n_y);
            let nh01 = read_h(n_x, n_y + 1);
            let nh11 = read_h(n_x + 1, n_y + 1);
            let new_h =
                (nh00 * (1.0 - nu) + nh10 * nu) * (1.0 - nv) + (nh01 * (1.0 - nu) + nh11 * nu) * nv;

            let delta_h = new_h - old_h;
            let capacity = (-delta_h).max(MIN_SLOPE) * speed * water * CAPACITY;

            if sediment > capacity || delta_h > 0.0 {
                let deposit = if delta_h > 0.0 {
                    delta_h.min(sediment)
                } else {
                    (sediment - capacity) * DEPOSITION
                };
                sediment -= deposit;
                stats.total_deposited_m += deposit as f64;

                add_h(node_x, node_y, deposit * (1.0 - cell_u) * (1.0 - cell_v));
                add_h(node_x + 1, node_y, deposit * cell_u * (1.0 - cell_v));
                add_h(node_x, node_y + 1, deposit * (1.0 - cell_u) * cell_v);
                add_h(node_x + 1, node_y + 1, deposit * cell_u * cell_v);
            } else {
                let elev_t = ((old_h - params.water_level_m) / 260.0).clamp(0.0, 1.0);
                let hardness = mix(1.15, 0.65, smoothstep(0.15, 0.85, elev_t));
                let erode_amount = ((capacity - sediment) * EROSION * hardness).min(-delta_h);
                sediment += erode_amount;
                stats.total_eroded_m += erode_amount as f64;

                for &(dx, dy, w_raw) in &brush_offsets {
                    let ex = (node_x + dx).clamp(1, n - 2);
                    let ey = (node_y + dy).clamp(1, n - 2);
                    let w = w_raw * inv_w;
                    add_h(ex, ey, -erode_amount * w);
                }
            }

            speed = (speed * speed + (-delta_h) * GRAVITY).max(0.01).sqrt();
            water *= 1.0 - EVAPORATION;
            pos_x = new_x;
            pos_y = new_y;
        }

        stats.residual_sediment_m += sediment as f64;
    }

    for (h, &d) in heights.iter_mut().zip(h_delta.iter()) {
        *h += (d as f32) * INV_SCALE;
    }

    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_alpine_ridge(size: usize) -> Vec<f32> {
        let mut h = vec![0.0f32; size * size];
        let half = size as f32 * 0.5;
        for y in 0..size {
            for x in 0..size {
                let dx = (x as f32 - half) / half;
                let dy = (y as f32 - half) / half;
                let ridge = (1.0 - dx.abs()).max(0.0).powf(2.0) * 320.0;
                let peak = (-((dx * dx + dy * dy) * 6.0)).exp() * 140.0;
                let ripples = (x as f32 * 0.23).sin() * (y as f32 * 0.19).cos() * 12.0;
                h[y * size + x] = (ridge + peak + ripples + 20.0).max(0.0);
            }
        }
        h
    }

    fn max_slope(h: &[f32], size: usize, cell_m: f32) -> f32 {
        let mut max_s = 0.0f32;
        for y in 1..size - 1 {
            for x in 1..size - 1 {
                let gx = (h[y * size + x + 1] - h[y * size + x - 1]) / (2.0 * cell_m);
                let gz = (h[(y + 1) * size + x] - h[(y - 1) * size + x]) / (2.0 * cell_m);
                let s = (gx * gx + gz * gz).sqrt();
                if s > max_s {
                    max_s = s;
                }
            }
        }
        max_s
    }

    #[test]
    fn determinism_bit_identical_across_runs() {
        let size = 48;
        let base = synthetic_alpine_ridge(size);
        let t_params = ThermalParams {
            world_size_m: 192.0,
            max_elevation_m: 480.0,
            include_stream_power: true,
        };
        let d_params = DropletParams {
            batch_seed: 42,
            droplet_count: 256,
            water_level_m: 5.0,
        };

        let mut run_a = thermal_erode_step(&base, size, t_params);
        droplet_erode_batch(&mut run_a, size, d_params);

        let mut run_b = thermal_erode_step(&base, size, t_params);
        droplet_erode_batch(&mut run_b, size, d_params);

        for (i, (&a, &b)) in run_a.iter().zip(run_b.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch at cell {i}: {a} != {b}");
        }
    }

    #[test]
    fn stability_no_nan_or_inf_on_steep_alpine_terrain() {
        let size = 48;
        let mut h = synthetic_alpine_ridge(size);
        let t_params = ThermalParams {
            world_size_m: 96.0,
            max_elevation_m: 480.0,
            include_stream_power: true,
        };

        for batch in 0..4 {
            h = thermal_erode_step(&h, size, t_params);
            droplet_erode_batch(
                &mut h,
                size,
                DropletParams {
                    batch_seed: 100 + batch,
                    droplet_count: 300,
                    water_level_m: 10.0,
                },
            );
        }

        assert!(
            h.iter().all(|v| v.is_finite()),
            "non-finite value detected after erosion passes"
        );
    }

    #[test]
    fn mass_conservation_closed_interior_and_droplet_budget() {
        let size = 40;
        let mut h = vec![50.0f32; size * size];
        // Centered smooth dome well inside the interior so boundary clamp never activates.
        let c = (size / 2) as f32;
        for y in 4..size - 4 {
            for x in 4..size - 4 {
                let r2 = (x as f32 - c).powi(2) + (y as f32 - c).powi(2);
                h[y * size + x] += (-r2 / 18.0).exp() * 6.0;
            }
        }

        let sum_before: f64 = h.iter().map(|&v| v as f64).sum();
        // Use max_elevation_m = 1000.0 so all cells stay in the uniform valley-scree
        // talus band (elev_frac < 0.28 => talus_tan = 0.64), verifying exact pairwise
        // conservation of the 8-neighbor thermal talus transport.
        let after_thermal = thermal_erode_step(
            &h,
            size,
            ThermalParams {
                world_size_m: 40.0,
                max_elevation_m: 1000.0,
                include_stream_power: false,
            },
        );
        let sum_after: f64 = after_thermal.iter().map(|&v| v as f64).sum();
        let rel_err = (sum_after - sum_before).abs() / sum_before;
        assert!(
            rel_err < 1e-6,
            "thermal talus mass drift too large: before={sum_before}, after={sum_after}, rel_err={rel_err}"
        );

        let stats = droplet_erode_batch(
            &mut h,
            size,
            DropletParams {
                batch_seed: 7,
                droplet_count: 256,
                water_level_m: 0.0,
            },
        );
        let budget_err =
            (stats.total_eroded_m - stats.total_deposited_m - stats.residual_sediment_m).abs();
        assert!(
            budget_err < 1e-3,
            "droplet sediment budget mismatch: err={budget_err}"
        );
    }

    #[test]
    fn erosion_effectiveness_reduces_steep_ridge_slope() {
        let size = 48;
        let world_size_m = 48.0;
        let cell_m = world_size_m / size as f32;
        let mut h = synthetic_alpine_ridge(size);
        // Add a sharp spire to guarantee steep excess slope above talus threshold.
        h[(size / 2) * size + (size / 2)] += 80.0;

        let slope_before = max_slope(&h, size, cell_m);
        let t_params = ThermalParams {
            world_size_m,
            max_elevation_m: 500.0,
            include_stream_power: true,
        };
        for _ in 0..8 {
            h = thermal_erode_step(&h, size, t_params);
        }
        droplet_erode_batch(
            &mut h,
            size,
            DropletParams {
                batch_seed: 99,
                droplet_count: 400,
                water_level_m: 5.0,
            },
        );
        let slope_after = max_slope(&h, size, cell_m);

        assert!(
            slope_after < slope_before,
            "expected max slope to decrease: before={slope_before}, after={slope_after}"
        );
    }
}
