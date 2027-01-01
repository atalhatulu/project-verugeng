//! Minimal semi-Lagrangian 3D fog advection solver with box obstacle edge damping and NaN guards.

use glam::Vec3;

pub const FOG_W: usize = 32;
pub const FOG_H: usize = 16;
pub const FOG_D: usize = 32;
pub const FOG_VOXEL_COUNT: usize = FOG_W * FOG_H * FOG_D;

const MAX_WIND_SPEED: f32 = 8.0;

#[derive(Debug, Clone, Copy)]
pub struct FogBoxObstacle {
    pub min: Vec3,
    pub max: Vec3,
    pub edge_softness: f32,
}

#[derive(Debug, Clone)]
pub struct FogSim {
    pub origin: Vec3,
    pub size: Vec3,
    pub density: Vec<f32>,
    pub prev_density: Vec<f32>,
    pub wind_vel: Vec3,
    pub dissipation: f32,
    pub obstacles: Vec<FogBoxObstacle>,
    pub last_step_ms: f32,
}

impl FogSim {
    pub fn new(origin: Vec3, size: Vec3) -> Self {
        Self {
            origin,
            size: size.max(Vec3::splat(1.0)),
            density: vec![0.0; FOG_VOXEL_COUNT],
            prev_density: vec![0.0; FOG_VOXEL_COUNT],
            wind_vel: Vec3::new(2.2, 0.06, 0.35),
            dissipation: 0.988,
            obstacles: Vec::new(),
            last_step_ms: 0.0,
        }
    }

    #[inline]
    fn idx(x: usize, y: usize, z: usize) -> usize {
        (z * FOG_H + y) * FOG_W + x
    }

    fn sample_trilinear(grid: &[f32], origin: Vec3, size: Vec3, p: Vec3) -> f32 {
        let uvw = (p - origin) / size;
        if uvw.x <= 0.0
            || uvw.x >= 1.0
            || uvw.y <= 0.0
            || uvw.y >= 1.0
            || uvw.z <= 0.0
            || uvw.z >= 1.0
        {
            return 0.0;
        }
        let fx = (uvw.x * FOG_W as f32 - 0.5).clamp(0.0, (FOG_W - 1) as f32);
        let fy = (uvw.y * FOG_H as f32 - 0.5).clamp(0.0, (FOG_H - 1) as f32);
        let fz = (uvw.z * FOG_D as f32 - 0.5).clamp(0.0, (FOG_D - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let z0 = fz.floor() as usize;
        let x1 = (x0 + 1).min(FOG_W - 1);
        let y1 = (y0 + 1).min(FOG_H - 1);
        let z1 = (z0 + 1).min(FOG_D - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let c00 = lerp(grid[Self::idx(x0, y0, z0)], grid[Self::idx(x1, y0, z0)], tx);
        let c10 = lerp(grid[Self::idx(x0, y1, z0)], grid[Self::idx(x1, y1, z0)], tx);
        let c01 = lerp(grid[Self::idx(x0, y0, z1)], grid[Self::idx(x1, y0, z1)], tx);
        let c11 = lerp(grid[Self::idx(x0, y1, z1)], grid[Self::idx(x1, y1, z1)], tx);
        lerp(lerp(c00, c10, ty), lerp(c01, c11, ty), tz)
    }

    fn obstacle_mask_and_deflect(&self, p: Vec3, vel: Vec3) -> (f32, Vec3) {
        let mut mask = 1.0_f32;
        let mut deflected = vel;
        for obs in &self.obstacles {
            let center = (obs.min + obs.max) * 0.5;
            let half = (obs.max - obs.min) * 0.5;
            let rel = p - center;
            let q = rel.abs() - half;
            let outside = q.max(Vec3::ZERO);
            let dist = outside.length();
            if dist <= 0.0 {
                return (0.0, Vec3::ZERO);
            }
            let soft = obs.edge_softness.max(0.05);
            if dist < soft {
                let t = (dist / soft).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                mask = mask.min(s);

                // Push velocity tangentially along the box face and add a gentle swirl.
                let n = (outside * rel.signum()).normalize_or_zero();
                let into = deflected.dot(n);
                let influence = 1.0 - s;
                if into < 0.0 {
                    deflected -= n * (into * (0.85 * influence));
                }
                let tangent = Vec3::new(-n.z, 0.0, n.x).normalize_or_zero();
                deflected += tangent * (0.65 * influence * deflected.length().min(MAX_WIND_SPEED));
            }
        }
        (mask, deflected.clamp_length_max(MAX_WIND_SPEED))
    }

    pub fn step(&mut self, time_sec: f32, dt_sec: f32, external_wind: Vec3) {
        let t0 = std::time::Instant::now();
        let dt = dt_sec.clamp(1e-5, 0.05);
        let wind = if external_wind.is_finite() {
            external_wind.clamp_length_max(MAX_WIND_SPEED)
        } else {
            self.wind_vel
        };
        let t = if time_sec.is_finite() { time_sec } else { 0.0 };
        let diss = self.dissipation.clamp(0.85, 0.999);

        std::mem::swap(&mut self.prev_density, &mut self.density);
        let inv_w = 1.0 / FOG_W as f32;
        let inv_h = 1.0 / FOG_H as f32;
        let inv_d = 1.0 / FOG_D as f32;

        for z in 0..FOG_D {
            let uz = (z as f32 + 0.5) * inv_d;
            let pz = self.origin.z + uz * self.size.z;
            for y in 0..FOG_H {
                let uy = (y as f32 + 0.5) * inv_h;
                let py = self.origin.y + uy * self.size.y;
                for x in 0..FOG_W {
                    let ux = (x as f32 + 0.5) * inv_w;
                    let px = self.origin.x + ux * self.size.x;
                    let p = Vec3::new(px, py, pz);

                    // Gentle divergence-free-ish curl swirl layered onto wind.
                    let sx = (pz * 0.45 + t * 0.85).sin() * 0.55;
                    let sy = (px * 0.52 - t * 0.65).cos() * 0.25;
                    let sz = (px * 0.41 + py * 0.63 + t * 0.72).sin() * 0.55;
                    let base_vel = (wind + Vec3::new(sx, sy, sz)).clamp_length_max(MAX_WIND_SPEED);
                    let (obs_mask, vel) = self.obstacle_mask_and_deflect(p, base_vel);
                    if obs_mask <= 0.0 {
                        self.density[Self::idx(x, y, z)] = 0.0;
                        continue;
                    }
                    let src = p - vel * dt;

                    let mut d =
                        Self::sample_trilinear(&self.prev_density, self.origin, self.size, src)
                            * diss;

                    // Soft Gaussian ellipsoidal plume emitter on the -X side with 2-octave wisps.
                    let emitter_center = self.origin + Vec3::new(2.0, 1.5, 8.0);
                    let emitter_radii = Vec3::new(1.4, 1.4, 3.2);
                    let rel = (p - emitter_center) / emitter_radii;
                    let r2 = rel.length_squared();
                    if r2 < 2.25 {
                        let falloff = (-r2 * 1.45).exp();
                        let wisp1 = (py * 1.3 + t * 1.4).sin() * (pz * 0.9 - t * 1.1).cos();
                        let wisp2 = (px * 2.1 - pz * 1.7 + t * 2.3).sin() * 0.5;
                        let puff = ((wisp1 + wisp2) * 0.35 + 0.5).clamp(0.0, 1.0);
                        d += falloff * (0.045 + 0.115 * puff) * (dt * 60.0).min(1.5);
                    }

                    d *= obs_mask;
                    self.density[Self::idx(x, y, z)] = if d.is_finite() {
                        d.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        }

        self.last_step_ms = t0.elapsed().as_secs_f32() * 1000.0;
    }

    pub fn write_r8_bytes(&self, out: &mut [u8]) {
        let n = out.len().min(self.density.len());
        for (dst, &d) in out[..n].iter_mut().zip(self.density[..n].iter()) {
            let v = if d.is_finite() {
                d.clamp(0.0, 1.0)
            } else {
                0.0
            };
            *dst = (v * 255.0).round() as u8;
        }
    }

    /// Returns `(mean_density, max_density, nan_count)` for telemetry.
    pub fn stats(&self) -> (f32, f32, usize) {
        let mut sum = 0.0_f32;
        let mut max_d = 0.0_f32;
        let mut nans = 0usize;
        for &d in &self.density {
            if d.is_finite() {
                sum += d;
                max_d = max_d.max(d);
            } else {
                nans += 1;
            }
        }
        (sum / self.density.len().max(1) as f32, max_d, nans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semi_lagrangian_advection_moves_density_along_wind_without_nan() {
        let mut fog = FogSim::new(Vec3::new(-8.0, 0.0, -8.0), Vec3::new(16.0, 8.0, 16.0));
        for i in 0..90 {
            fog.step(i as f32 / 60.0, 1.0 / 60.0, Vec3::new(3.5, 0.0, 0.0));
        }
        let (mean, max_d, nans) = fog.stats();
        assert_eq!(nans, 0);
        assert!(mean > 0.01 && max_d <= 1.0);
        // Density should have advected past the center plane x = 0.
        let downwind = fog.density[FogSim::idx(20, 4, 16)];
        assert!(
            downwind > 0.005,
            "expected fog to advect downwind, got {downwind}"
        );
    }

    #[test]
    fn box_obstacle_damps_density_at_edges_and_interior() {
        let mut fog = FogSim::new(Vec3::new(-8.0, 0.0, -8.0), Vec3::new(16.0, 8.0, 16.0));
        fog.obstacles.push(FogBoxObstacle {
            min: Vec3::new(-1.0, 0.0, -1.0),
            max: Vec3::new(1.0, 4.0, 1.0),
            edge_softness: 0.8,
        });
        for i in 0..90 {
            fog.step(i as f32 / 60.0, 1.0 / 60.0, Vec3::new(3.0, 0.0, 0.0));
        }
        // Center of obstacle is voxel (16, 4, 16).
        let inside = fog.density[FogSim::idx(16, 4, 16)];
        assert_eq!(inside, 0.0, "expected zero fog inside obstacle box");
        assert_eq!(fog.stats().2, 0);
    }

    #[test]
    fn extreme_wind_and_dt_stay_clamped_and_finite() {
        let mut fog = FogSim::new(Vec3::new(-8.0, 0.0, -8.0), Vec3::new(16.0, 8.0, 16.0));
        for i in 0..30 {
            fog.step(i as f32, 99.0, Vec3::new(f32::NAN, 1000.0, -1000.0));
        }
        let (_, max_d, nans) = fog.stats();
        assert_eq!(nans, 0);
        assert!(max_d <= 1.0);
    }
}
