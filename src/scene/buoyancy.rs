//! GPU-independent 3D buoyancy, choppiness-inverted water height queries, and ripple impulse events.

use glam::{Mat3, Quat, Vec3};

pub const WATER_DENSITY_KG_M3: f32 = 1000.0;
pub const GRAVITY_M_S2: f32 = 9.81;
pub const DEFAULT_SUBSTEPS: usize = 4;

const CHOP_INVERT_ITERS: usize = 4;
const SEABED_FRICTION_MU: f32 = 0.65;
const SLEEP_LINEAR_THRESH: f32 = 0.03;
const SLEEP_ANGULAR_THRESH: f32 = 0.03;
const SLEEP_TIME_SEC: f32 = 0.6;

/// Water surface state queried at a world `(x, z)` coordinate.
#[derive(Clone, Copy, Debug)]
pub struct WaterSample {
    pub height_m: f32,
    pub velocity: Vec3,
    pub normal: Vec3,
}

/// Shared CPU water surface query interface (analytic or FFT displacement readback).
pub trait WaterSurface {
    fn sample(&self, x: f32, z: f32, time_sec: f32, terrain_y: f32) -> WaterSample;
}

/// Spawn/throw brush options for the interactive water & physics workbench.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpawnBrushKind {
    WoodLog,
    HollowCrate,
    GraniteRock,
    WaterSplash,
}

/// Ripple impulse emitted when a rigid body impacts or displaces the water surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterImpulse {
    pub world_xz: [f32; 2],
    pub radius_m: f32,
    pub delta_h: f32,
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Single authority note: `collision.rs` only reads `BoxCollider` for the kinematic Play-mode
/// player and never applies impulses to rigid bodies. `FloatingBody` owns all fluid forces,
/// shallow-water seabed grounding, and Coulomb friction (`SEABED_FRICTION_MU`).
/// Periodic CPU copy of GPU FFT cascade-0 displacement `(dx, dy, dz)` for synchronized buoyancy.
#[derive(Debug, Clone)]
pub struct FftDisplacementGrid {
    pub size: usize,
    pub patch_size_m: f32,
    pub water_level_m: f32,
    pub choppiness: f32,
    pub readback_latency_sec: f32,
    pub weather_boost: f32,
    pub disp: Vec<Vec3>,
    pub prev_disp: Vec<Vec3>,
    pub disp_c12: [Vec<Vec3>; 2],
    pub prev_disp_c12: [Vec<Vec3>; 2],
    pub dt_sec: f32,
}

impl FftDisplacementGrid {
    pub const L_CASCADE: [f32; 3] = [240.0, 64.0, 12.0];
    pub const CASCADE_WEIGHTS: [f32; 3] = [1.0, 0.85, 0.55];

    pub fn new_flat(size: usize, patch_size_m: f32, water_level_m: f32, choppiness: f32) -> Self {
        let s = size.max(2);
        let count = s * s;
        Self {
            size: s,
            patch_size_m: patch_size_m.max(1.0),
            water_level_m,
            choppiness,
            readback_latency_sec: 1.0 / 60.0,
            weather_boost: 1.0,
            disp: vec![Vec3::ZERO; count],
            prev_disp: vec![Vec3::ZERO; count],
            disp_c12: [vec![Vec3::ZERO; count], vec![Vec3::ZERO; count]],
            prev_disp_c12: [vec![Vec3::ZERO; count], vec![Vec3::ZERO; count]],
            dt_sec: 1.0 / 60.0,
        }
    }

    pub fn update_displacement(&mut self, next_disp: Vec<Vec3>, dt_sec: f32) {
        if next_disp.len() == self.disp.len() {
            self.prev_disp = std::mem::replace(&mut self.disp, next_disp);
            self.dt_sec = dt_sec.max(1e-4);
        }
    }

    fn decode_layer_rgba16f(bytes: &[u8], expected_cells: usize) -> Vec<Vec3> {
        let mut next = Vec::with_capacity(expected_cells);
        for chunk in bytes[..expected_cells * 8].as_chunks::<8>().0 {
            let x = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])).clamp(-2.5, 2.5);
            let y = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]])).clamp(-2.5, 2.5);
            let z = f16_to_f32(u16::from_le_bytes([chunk[4], chunk[5]])).clamp(-2.5, 2.5);
            next.push(Vec3::new(
                if x.is_finite() { x } else { 0.0 },
                if y.is_finite() { y } else { 0.0 },
                if z.is_finite() { z } else { 0.0 },
            ));
        }
        next
    }

    /// Decodes a tightly packed `R16G16B16A16_SFLOAT` cascade-0 layer (128x128x8 bytes).
    pub fn update_from_rgba16f(&mut self, bytes: &[u8], dt_sec: f32) {
        let count = self.size * self.size;
        let expected = count * 8;
        if bytes.len() < expected {
            return;
        }
        let next = Self::decode_layer_rgba16f(bytes, count);
        self.update_displacement(next, dt_sec);
    }

    /// Decodes all 3 FFT cascades (3 * 128x128x8 bytes) matching `water.vert`.
    pub fn update_from_rgba16f_cascades(&mut self, bytes: &[u8], dt_sec: f32) {
        let count = self.size * self.size;
        let layer = count * 8;
        if bytes.len() < layer {
            return;
        }
        let c0 = Self::decode_layer_rgba16f(&bytes[0..layer], count);
        self.prev_disp = std::mem::replace(&mut self.disp, c0);
        if bytes.len() >= layer * 3 {
            let c1 = Self::decode_layer_rgba16f(&bytes[layer..layer * 2], count);
            let c2 = Self::decode_layer_rgba16f(&bytes[layer * 2..layer * 3], count);
            self.prev_disp_c12[0] = std::mem::replace(&mut self.disp_c12[0], c1);
            self.prev_disp_c12[1] = std::mem::replace(&mut self.disp_c12[1], c2);
        }
        self.dt_sec = dt_sec.max(1e-4);
    }

    /// Returns `(max_abs_y_c0, max_abs_y_3c_weighted)` for telemetry.
    pub fn amplitude_stats(&self) -> (f32, f32) {
        let c0 = self.disp.iter().map(|v| v.y.abs()).fold(0.0_f32, f32::max);
        let c1 = self.disp_c12[0]
            .iter()
            .map(|v| v.y.abs())
            .fold(0.0_f32, f32::max);
        let c2 = self.disp_c12[1]
            .iter()
            .map(|v| v.y.abs())
            .fold(0.0_f32, f32::max);
        let boost = self.weather_boost.clamp(0.2, 2.5);
        let total = (c0 * Self::CASCADE_WEIGHTS[0]
            + c1 * Self::CASCADE_WEIGHTS[1]
            + c2 * Self::CASCADE_WEIGHTS[2])
            * boost;
        (c0, total.min(2.5))
    }

    /// Matches Vulkan `VK_FILTER_LINEAR` + `REPEAT` texel-center convention used in `water.vert`.
    fn sample_bilinear(grid: &[Vec3], size: usize, patch: f32, x: f32, z: f32) -> Vec3 {
        let s = size as f32;
        let u = ((x / patch).rem_euclid(1.0) * s - 0.5).rem_euclid(s);
        let v = ((z / patch).rem_euclid(1.0) * s - 0.5).rem_euclid(s);
        let x0 = u.floor() as usize % size;
        let z0 = v.floor() as usize % size;
        let x1 = (x0 + 1) % size;
        let z1 = (z0 + 1) % size;
        let fx = u - u.floor();
        let fz = v - v.floor();
        let d00 = grid[z0 * size + x0];
        let d10 = grid[z0 * size + x1];
        let d01 = grid[z1 * size + x0];
        let d11 = grid[z1 * size + x1];
        let a = d00.lerp(d10, fx);
        let b = d01.lerp(d11, fx);
        a.lerp(b, fz)
    }

    fn sample_combined(&self, use_prev: bool, x: f32, z: f32) -> Vec3 {
        let (g0, g1, g2) = if use_prev {
            (
                &self.prev_disp,
                &self.prev_disp_c12[0],
                &self.prev_disp_c12[1],
            )
        } else {
            (&self.disp, &self.disp_c12[0], &self.disp_c12[1])
        };
        let d0 = Self::sample_bilinear(g0, self.size, self.patch_size_m, x, z);
        let d1 = Self::sample_bilinear(g1, self.size, Self::L_CASCADE[1], x, z);
        let d2 = Self::sample_bilinear(g2, self.size, Self::L_CASCADE[2], x, z);
        (d0 * Self::CASCADE_WEIGHTS[0]
            + d1 * Self::CASCADE_WEIGHTS[1]
            + d2 * Self::CASCADE_WEIGHTS[2])
            * self.weather_boost.clamp(0.2, 2.5)
    }

    fn invert_choppiness(&self, x: f32, z: f32) -> (f32, f32) {
        let mut x0 = x;
        let mut z0 = z;
        for _ in 0..CHOP_INVERT_ITERS {
            let d = self.sample_combined(false, x0, z0);
            x0 = x - self.choppiness * d.x;
            z0 = z - self.choppiness * d.z;
        }
        (x0, z0)
    }
}

/// IEEE-754 binary16 -> binary32 decoder for `R16G16B16A16_SFLOAT` readback buffers.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x3FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

impl WaterSurface for FftDisplacementGrid {
    fn sample(&self, x: f32, z: f32, _time_sec: f32, terrain_y: f32) -> WaterSample {
        let depth = (self.water_level_m - terrain_y).max(0.0);
        // Match water.vert shore_damp = smoothstep(0.0, 5.0, depth_hint).
        let shore_damp = smoothstep(0.0, 5.0, depth);
        let (x0, z0) = self.invert_choppiness(x, z);
        let d = self.sample_combined(false, x0, z0);
        let d_prev = self.sample_combined(true, x0, z0);
        let vel_raw = (d - d_prev) / self.dt_sec;
        let lat = self.readback_latency_sec.clamp(0.0, 0.035);
        let d_pred = (d + vel_raw * lat).clamp(Vec3::splat(-2.5), Vec3::splat(2.5));
        let height_m = self.water_level_m + d_pred.y * shore_damp;
        let velocity = vel_raw * shore_damp;

        let eps = 0.75;
        let dx = self.sample_combined(false, x0 + eps, z0).y
            - self.sample_combined(false, x0 - eps, z0).y;
        let dz = self.sample_combined(false, x0, z0 + eps).y
            - self.sample_combined(false, x0, z0 - eps).y;
        let normal = Vec3::new(-dx * shore_damp, 2.0 * eps, -dz * shore_damp).normalize_or(Vec3::Y);
        WaterSample {
            height_m,
            velocity,
            normal,
        }
    }
}

/// Deterministic multi-component Gerstner wave for tests and analytic fallback.
#[derive(Clone, Copy, Debug)]
pub struct WaveComponent {
    pub dir_xz: [f32; 2],
    pub amplitude_m: f32,
    pub wavelength_m: f32,
    pub speed_m_s: f32,
}

#[derive(Clone, Debug)]
pub struct AnalyticWaterSurface {
    pub water_level_m: f32,
    pub choppiness: f32,
    pub waves: Vec<WaveComponent>,
}

impl AnalyticWaterSurface {
    pub fn calm_lake(water_level_m: f32) -> Self {
        Self {
            water_level_m,
            choppiness: 0.45,
            waves: vec![
                WaveComponent {
                    dir_xz: [0.85, 0.52],
                    amplitude_m: 0.14,
                    wavelength_m: 18.0,
                    speed_m_s: 2.1,
                },
                WaveComponent {
                    dir_xz: [-0.38, 0.92],
                    amplitude_m: 0.08,
                    wavelength_m: 10.5,
                    speed_m_s: 1.5,
                },
                WaveComponent {
                    dir_xz: [0.62, -0.78],
                    amplitude_m: 0.04,
                    wavelength_m: 5.5,
                    speed_m_s: 1.1,
                },
            ],
        }
    }

    pub fn raw_displacement(&self, x0: f32, z0: f32, t: f32) -> Vec3 {
        let mut disp = Vec3::ZERO;
        for w in &self.waves {
            let k = std::f32::consts::TAU / w.wavelength_m.max(0.5);
            let dir = Vec3::new(w.dir_xz[0], 0.0, w.dir_xz[1]).normalize_or(Vec3::X);
            let phase = k * (dir.x * x0 + dir.z * z0) - (k * w.speed_m_s) * t;
            let s = phase.sin();
            let c = phase.cos();
            disp.x += dir.x * w.amplitude_m * c;
            disp.y += w.amplitude_m * s;
            disp.z += dir.z * w.amplitude_m * c;
        }
        disp
    }

    fn invert_choppiness(&self, x: f32, z: f32, t: f32) -> (f32, f32) {
        let mut x0 = x;
        let mut z0 = z;
        for _ in 0..CHOP_INVERT_ITERS {
            let d = self.raw_displacement(x0, z0, t);
            x0 = x - self.choppiness * d.x;
            z0 = z - self.choppiness * d.z;
        }
        (x0, z0)
    }
}

impl WaterSurface for AnalyticWaterSurface {
    fn sample(&self, x: f32, z: f32, time_sec: f32, terrain_y: f32) -> WaterSample {
        let depth = (self.water_level_m - terrain_y).max(0.0);
        let shore_damp = smoothstep(0.0, 4.0, depth);
        let (x0, z0) = self.invert_choppiness(x, z, time_sec);
        let d = self.raw_displacement(x0, z0, time_sec);
        let dt = 1.0 / 120.0;
        let d_next = self.raw_displacement(x0, z0, time_sec + dt);
        let eps = 0.25;
        let dx = self.raw_displacement(x0 + eps, z0, time_sec).y
            - self.raw_displacement(x0 - eps, z0, time_sec).y;
        let dz = self.raw_displacement(x0, z0 + eps, time_sec).y
            - self.raw_displacement(x0, z0 - eps, time_sec).y;
        WaterSample {
            height_m: self.water_level_m + d.y * shore_damp,
            velocity: ((d_next - d) / dt) * shore_damp,
            normal: Vec3::new(-dx * shore_damp, 2.0 * eps, -dz * shore_damp).normalize_or(Vec3::Y),
        }
    }
}

/// One pontoon / volume integration sample point attached in local body coordinates.
#[derive(Clone, Copy, Debug)]
pub struct BuoyancyPoint {
    pub local_pos: Vec3,
    pub volume_m3: f32,
    pub area_m2: f32,
    pub point_height_m: f32,
    pub was_submerged: bool,
}

/// Rigid body simulated with multi-point Archimedes buoyancy, drag/lift, and seabed grounding.
#[derive(Clone, Debug)]
pub struct FloatingBody {
    pub position: Vec3,
    pub orientation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub mass_kg: f32,
    pub density_kg_m3: f32,
    pub half_extents: Vec3,
    pub inv_inertia_local: Vec3,
    pub drag_coeff: f32,
    pub lift_coeff: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub slope_gain: f32,
    pub righting_stiffness: f32,
    pub sleep_linear_thresh: f32,
    pub sleep_angular_thresh: f32,
    pub sample_points: Vec<BuoyancyPoint>,
    pub sleeping: bool,
    pub sleep_timer: f32,
}

impl FloatingBody {
    pub fn from_box_preset(
        position: Vec3,
        half_extents: Vec3,
        density_kg_m3: f32,
        drag_coeff: f32,
        lift_coeff: f32,
        angular_damping: f32,
    ) -> Self {
        let sx = (half_extents.x * 2.0).max(0.05);
        let sy = (half_extents.y * 2.0).max(0.05);
        let sz = (half_extents.z * 2.0).max(0.05);
        let total_vol = sx * sy * sz;
        let mass_kg = (total_vol * density_kg_m3).max(0.1);
        let ix = (mass_kg / 12.0) * (sy * sy + sz * sz);
        let iy = (mass_kg / 12.0) * (sx * sx + sz * sz);
        let iz = (mass_kg / 12.0) * (sx * sx + sy * sy);
        let inv_inertia_local =
            Vec3::new(1.0 / ix.max(1e-4), 1.0 / iy.max(1e-4), 1.0 / iz.max(1e-4));

        // 8-point corner distribution matching half extents (wider lever arm for crisp wave pitch/roll).
        let pt_vol = total_vol / 8.0;
        let pt_area = (2.0 * (sx * sy + sy * sz + sz * sx)) / 8.0;
        let mut sample_points = Vec::with_capacity(8);
        for &ox in &[-0.78_f32, 0.78_f32] {
            for &oy in &[-0.5_f32, 0.5_f32] {
                for &oz in &[-0.78_f32, 0.78_f32] {
                    sample_points.push(BuoyancyPoint {
                        local_pos: Vec3::new(
                            ox * half_extents.x,
                            oy * half_extents.y,
                            oz * half_extents.z,
                        ),
                        volume_m3: pt_vol,
                        area_m2: pt_area,
                        point_height_m: sy * 0.45,
                        was_submerged: false,
                    });
                }
            }
        }

        Self {
            position,
            orientation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass_kg,
            density_kg_m3,
            half_extents,
            inv_inertia_local,
            drag_coeff,
            lift_coeff,
            linear_damping: 0.35,
            angular_damping,
            slope_gain: std::env::var("VERUGENG_SLOPE_GAIN")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .map(|v| v.clamp(0.0, 2.0))
                .unwrap_or(0.75),
            righting_stiffness: 0.0,
            sleep_linear_thresh: SLEEP_LINEAR_THRESH,
            sleep_angular_thresh: SLEEP_ANGULAR_THRESH,
            sample_points,
            sleeping: false,
            sleep_timer: 0.0,
        }
    }

    pub fn wood_log(position: Vec3, length_m: f32, radius_m: f32) -> Self {
        let he = Vec3::new(length_m * 0.5, radius_m, radius_m);
        let mut body = Self::from_box_preset(position, he, 600.0, 0.85, 0.25, 0.22);
        body.righting_stiffness = 0.45;
        body
    }

    pub fn hollow_crate(position: Vec3, half_extents: Vec3) -> Self {
        let mut body = Self::from_box_preset(position, half_extents, 320.0, 1.05, 0.15, 0.65);
        body.slope_gain = body.slope_gain.min(0.50);
        body.righting_stiffness = 1.8;
        body
    }

    pub fn granite_rock(position: Vec3, half_extents: Vec3) -> Self {
        Self::from_box_preset(position, half_extents, 2400.0, 0.80, 0.05, 0.45)
    }

    fn world_inv_inertia(&self) -> Mat3 {
        let r = Mat3::from_quat(self.orientation);
        r * Mat3::from_diagonal(self.inv_inertia_local) * r.transpose()
    }

    /// Recomputes mass and box inertia when density is edited live in the inspector.
    pub fn set_density_kg_m3(&mut self, density: f32) {
        let d = density.clamp(50.0, 10_000.0);
        let sx = (self.half_extents.x * 2.0).max(0.05);
        let sy = (self.half_extents.y * 2.0).max(0.05);
        let sz = (self.half_extents.z * 2.0).max(0.05);
        let total_vol = sx * sy * sz;
        self.density_kg_m3 = d;
        self.mass_kg = (total_vol * d).max(0.1);
        let ix = (self.mass_kg / 12.0) * (sy * sy + sz * sz);
        let iy = (self.mass_kg / 12.0) * (sx * sx + sz * sz);
        let iz = (self.mass_kg / 12.0) * (sx * sx + sy * sy);
        self.inv_inertia_local =
            Vec3::new(1.0 / ix.max(1e-4), 1.0 / iy.max(1e-4), 1.0 / iz.max(1e-4));
        self.sleeping = false;
        self.sleep_timer = 0.0;
    }

    /// Returns `(world_pos, is_submerged)` for debug overlay rendering (only called when enabled).
    pub fn world_sample_points(&self) -> Vec<(Vec3, bool)> {
        self.sample_points
            .iter()
            .map(|pt| {
                (
                    self.position + self.orientation * pt.local_pos,
                    pt.was_submerged,
                )
            })
            .collect()
    }
}

/// Advances one rigid body across `substeps` Semi-Implicit Euler steps and returns emitted ripples.
pub fn step_body<W, H>(
    body: &mut FloatingBody,
    water: &W,
    terrain_y_fn: H,
    time_sec: f32,
    dt_sec: f32,
    substeps: usize,
) -> Vec<WaterImpulse>
where
    W: WaterSurface,
    H: Fn(f32, f32) -> f32,
{
    let mut impulses = Vec::new();
    let steps = substeps.max(1);
    let dt = (dt_sec.clamp(1e-5, 0.05)) / steps as f32;
    let max_force = body.mass_kg * GRAVITY_M_S2 * 12.0;
    let max_torque = max_force * body.half_extents.length().max(0.5);

    if body.sleeping {
        return impulses;
    }

    let point_count = body.sample_points.len().max(1) as f32;
    let mut max_wave_speed = 0.0_f32;
    for s in 0..steps {
        let t = time_sec + s as f32 * dt;
        let mut total_force = Vec3::new(0.0, -body.mass_kg * GRAVITY_M_S2, 0.0);
        let mut total_torque = Vec3::ZERO;
        let mut any_contact = false;
        let mut avg_fluid_vel = Vec3::ZERO;
        let mut submerged_pts = 0usize;

        for pt in &mut body.sample_points {
            let r = body.orientation * pt.local_pos;
            let p_world = body.position + r;
            let v_pt = body.linear_velocity + body.angular_velocity.cross(r);
            let terrain_y = terrain_y_fn(p_world.x, p_world.z);
            let sample = water.sample(p_world.x, p_world.z, t, terrain_y);

            // Offset by half the local point height so the box centers at equilibrium.
            let bottom_y = p_world.y - pt.point_height_m * 0.5;
            let sub_depth = (sample.height_m - bottom_y).clamp(0.0, pt.point_height_m);
            let sub_ratio = sub_depth / pt.point_height_m.max(1e-4);

            if sub_ratio > 0.0 {
                any_contact = true;
                submerged_pts += 1;
                avg_fluid_vel += sample.velocity;
                max_wave_speed = max_wave_speed.max(sample.velocity.length());

                // Archimedes buoyancy + damped lateral wave-slope pressure gradient.
                let v_sub = pt.volume_m3 * sub_ratio;
                let f_buoy_y = WATER_DENSITY_KG_M3 * GRAVITY_M_S2 * v_sub;
                let f_buoy_vert = Vec3::Y * f_buoy_y;
                let f_slope = Vec3::new(
                    sample.normal.x * f_buoy_y * body.slope_gain,
                    0.0,
                    sample.normal.z * f_buoy_y * body.slope_gain,
                );
                total_force += f_buoy_vert + f_slope;
                total_torque += r.cross(f_buoy_vert) + r.cross(f_slope) * 0.35;

                // Pressure drag & lift against relative fluid velocity.
                let u_rel = v_pt - sample.velocity;
                let u_mag = u_rel.length();
                if u_mag > 1e-4 {
                    let eff_area = pt.area_m2 * sub_ratio;
                    let mut f_drag =
                        -0.5 * WATER_DENSITY_KG_M3 * body.drag_coeff * eff_area * u_mag * u_rel;
                    // Prevent drag from reversing velocity within a single substep.
                    let pt_mass = (body.mass_kg / point_count).max(0.05);
                    let max_drag = pt_mass * u_mag / dt * 0.65;
                    if f_drag.length() > max_drag {
                        f_drag = f_drag.normalize() * max_drag;
                    }
                    total_force += f_drag;
                    total_torque += r.cross(f_drag);

                    let nxu = sample.normal.cross(u_rel);
                    let nxu_len = nxu.length();
                    if nxu_len > 1e-4 && body.lift_coeff > 0.0 {
                        let lift_dir = u_rel.cross(nxu) / nxu_len;
                        let f_lift = (-0.5
                            * WATER_DENSITY_KG_M3
                            * body.lift_coeff
                            * eff_area
                            * u_mag
                            * lift_dir)
                            .clamp_length_max(max_drag * 0.5);
                        total_force += f_lift;
                        total_torque += r.cross(f_lift);
                    }
                }

                // Emit ripple impulse on first substep only, using fluid-relative vertical velocity.
                if s == 0 {
                    let v_rel_y = v_pt.y - sample.velocity.y;
                    if (!pt.was_submerged && v_rel_y < -0.65)
                        || (pt.was_submerged
                            && sub_ratio > 0.08
                            && sub_ratio < 0.88
                            && v_rel_y.abs() > 0.85)
                    {
                        let scale = if !pt.was_submerged { 0.045 } else { 0.015 };
                        let impact = v_rel_y.abs().min(6.0) * pt.area_m2 * scale;
                        impulses.push(WaterImpulse {
                            world_xz: [p_world.x, p_world.z],
                            radius_m: pt.point_height_m.clamp(0.25, 1.6),
                            delta_h: -impact.min(0.18),
                        });
                    } else if pt.was_submerged && sub_ratio > 0.08 && sub_ratio < 0.88 {
                        let u_horiz =
                            Vec3::new(v_pt.x - sample.velocity.x, 0.0, v_pt.z - sample.velocity.z)
                                .length();
                        if u_horiz > 1.4 {
                            let wake = (u_horiz * pt.area_m2 * 0.010).min(0.10);
                            impulses.push(WaterImpulse {
                                world_xz: [p_world.x, p_world.z],
                                radius_m: pt.point_height_m.clamp(0.25, 1.6),
                                delta_h: -wake,
                            });
                        }
                    }
                }
                pt.was_submerged = true;
            } else {
                pt.was_submerged = false;
            }

            // Shallow-water / seabed contact with near-critical spring-damper + Coulomb horizontal friction.
            let pt_bottom = p_world.y - pt.point_height_m * 0.5;
            if pt_bottom < terrain_y {
                any_contact = true;
                let pen = (terrain_y - pt_bottom).min(1.0);
                let k_spring = body.mass_kg * GRAVITY_M_S2 * 18.0 / point_count;
                let k_damp = body.mass_kg * 18.0 / point_count;
                let f_n_mag = (k_spring * pen - k_damp * v_pt.y).max(0.0);
                let f_n = Vec3::Y * f_n_mag;
                let v_horiz = Vec3::new(v_pt.x, 0.0, v_pt.z);
                let f_fric = if v_horiz.length() > 1e-4 {
                    -v_horiz.normalize()
                        * (f_n_mag * SEABED_FRICTION_MU)
                            .min(v_horiz.length() * (body.mass_kg / point_count) / dt * 0.5)
                } else {
                    Vec3::ZERO
                };
                total_force += f_n + f_fric;
                total_torque += r.cross(f_n + f_fric);
            }
        }

        // Metacentric righting torque keeps light box presets upright on steep waves.
        if submerged_pts > 0 && body.righting_stiffness > 0.0 {
            let sub_frac = submerged_pts as f32 / point_count;
            let local_up = body.orientation * Vec3::Y;
            let righting_axis = local_up.cross(Vec3::Y);
            let scale = body.mass_kg
                * GRAVITY_M_S2
                * body.half_extents.y
                * body.righting_stiffness
                * sub_frac;
            total_torque += righting_axis * scale;
            let tilt_damp = body.mass_kg * body.half_extents.y * 0.45 * sub_frac;
            total_torque -=
                Vec3::new(body.angular_velocity.x, 0.0, body.angular_velocity.z) * tilt_damp;
        }

        // Force / torque clamping and NaN guard.
        total_force = total_force.clamp_length_max(max_force);
        total_torque = total_torque.clamp_length_max(max_torque);
        if !total_force.is_finite() || !total_torque.is_finite() {
            body.linear_velocity = Vec3::ZERO;
            body.angular_velocity = Vec3::ZERO;
            return impulses;
        }

        // Semi-Implicit Euler integration.
        body.linear_velocity += (total_force / body.mass_kg) * dt;
        let inv_i = body.world_inv_inertia();
        body.angular_velocity += (inv_i * total_torque) * dt;

        // Fluid-relative linear damping preserves wave orbital drift while settling calmly.
        let damp = if any_contact {
            (1.0 - body.angular_damping * dt).clamp(0.0, 1.0)
        } else {
            (1.0 - 0.04 * dt).clamp(0.0, 1.0)
        };
        if submerged_pts > 0 {
            let v_fluid = avg_fluid_vel / submerged_pts as f32;
            let lin_k = (1.0 - body.linear_damping * dt).clamp(0.0, 1.0);
            body.linear_velocity = v_fluid + (body.linear_velocity - v_fluid) * lin_k;
        } else if any_contact {
            body.linear_velocity *= (1.0 - body.linear_damping * dt).clamp(0.0, 1.0);
        }
        body.angular_velocity = (body.angular_velocity * damp).clamp_length_max(3.5);

        body.position += body.linear_velocity * dt;
        let w = body.angular_velocity;
        let dq = Quat::from_xyzw(w.x, w.y, w.z, 0.0) * body.orientation * (0.5 * dt);
        body.orientation = (body.orientation + dq).normalize();
    }

    // Sleep only when grounded and either denser than water or on calm water (never lock floating bodies on waves).
    let v_len = body.linear_velocity.length();
    let w_len = body.angular_velocity.length();
    let lowest_y = body
        .sample_points
        .iter()
        .map(|pt| (body.position + body.orientation * pt.local_pos).y - pt.point_height_m * 0.5)
        .fold(f32::MAX, f32::min);
    let ground_y = terrain_y_fn(body.position.x, body.position.z);
    let grounded = lowest_y <= ground_y + 0.08;
    let can_sleep =
        grounded && (body.density_kg_m3 >= WATER_DENSITY_KG_M3 || max_wave_speed < 0.04);
    if can_sleep && v_len < body.sleep_linear_thresh && w_len < body.sleep_angular_thresh {
        body.sleep_timer += dt_sec;
        if body.sleep_timer >= SLEEP_TIME_SEC {
            body.linear_velocity = Vec3::ZERO;
            body.angular_velocity = Vec3::ZERO;
            body.sleeping = true;
        }
    } else {
        body.sleep_timer = 0.0;
    }

    if impulses.len() > 2 {
        impulses.sort_by(|a, b| {
            b.delta_h
                .abs()
                .partial_cmp(&a.delta_h.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        impulses.truncate(2);
    }

    impulses
}

fn obb_projected_radius(body: &FloatingBody, dir: Vec3) -> f32 {
    (body.orientation * Vec3::X).dot(dir).abs() * body.half_extents.x
        + (body.orientation * Vec3::Y).dot(dir).abs() * body.half_extents.y
        + (body.orientation * Vec3::Z).dot(dir).abs() * body.half_extents.z
}

/// Pairwise rigid-body collision solver with positional separation, impulse transfer, and friction.
pub fn resolve_body_collisions(bodies: &mut [FloatingBody]) {
    let n_bodies = bodies.len();
    if n_bodies < 2 {
        return;
    }
    for i in 0..n_bodies {
        for j in (i + 1)..n_bodies {
            let (left, right) = bodies.split_at_mut(j);
            resolve_body_pair(&mut left[i], &mut right[0]);
        }
    }
}

/// Resolves a single colliding pair in place. Split out so callers that store bodies alongside
/// other fields (scene entity tables) can iterate with `split_at_mut` instead of cloning the
/// whole list every tick.
pub fn resolve_body_pair(a: &mut FloatingBody, b: &mut FloatingBody) {
    if a.sleeping && b.sleeping {
        return;
    }
    let delta = b.position - a.position;
    let dist = delta.length();
    let normal = if dist > 1e-4 { delta / dist } else { Vec3::X };
    let r_a = obb_projected_radius(a, normal);
    let r_b = obb_projected_radius(b, normal);
    let min_dist = r_a + r_b;
    if dist >= min_dist {
        return;
    }

    let inv_ma = 1.0 / a.mass_kg.max(0.1);
    let inv_mb = 1.0 / b.mass_kg.max(0.1);
    let inv_sum = inv_ma + inv_mb;
    let pen = (min_dist - dist).min(1.0);
    let corr = ((pen - 0.01).max(0.0) * 0.8) / inv_sum;
    a.position -= normal * (corr * inv_ma);
    b.position += normal * (corr * inv_mb);
    a.sleeping = false;
    a.sleep_timer = 0.0;
    b.sleeping = false;
    b.sleep_timer = 0.0;

    let rel_v = b.linear_velocity - a.linear_velocity;
    let vn = rel_v.dot(normal);
    if vn < 0.0 {
        let jn = -(1.0 + 0.2) * vn / inv_sum;
        let imp_n = normal * jn;
        a.linear_velocity -= imp_n * inv_ma;
        b.linear_velocity += imp_n * inv_mb;

        let tangent_v = rel_v - normal * vn;
        let t_len = tangent_v.length();
        if t_len > 1e-4 {
            let t_dir = tangent_v / t_len;
            let jt = (-t_len / inv_sum).clamp(-jn * 0.35, jn * 0.35);
            let imp_t = t_dir * jt;
            a.linear_velocity -= imp_t * inv_ma;
            b.linear_velocity += imp_t * inv_mb;

            let r_ac = normal * r_a;
            let r_bc = -normal * r_b;
            let da = a.world_inv_inertia() * r_ac.cross(-imp_t);
            let db = b.world_inv_inertia() * r_bc.cross(imp_t);
            if da.is_finite() {
                a.angular_velocity += da.clamp_length_max(2.0);
            }
            if db.is_finite() {
                b.angular_velocity += db.clamp_length_max(2.0);
            }
        }
    }
}

/// Fixed-capacity ring-buffer spray particle pool (zero runtime heap allocations).
pub const MAX_SPLASH_PARTICLES: usize = 128;

#[derive(Clone, Copy, Debug)]
pub struct SplashParticle {
    pub pos: Vec3,
    pub vel: Vec3,
    pub age: f32,
    pub max_age: f32,
    pub radius: f32,
}

#[derive(Clone, Debug)]
pub struct SplashPool {
    pub particles: Vec<SplashParticle>,
    cursor: usize,
}

impl Default for SplashPool {
    fn default() -> Self {
        Self::new()
    }
}

impl SplashPool {
    pub fn new() -> Self {
        Self {
            particles: Vec::with_capacity(MAX_SPLASH_PARTICLES),
            cursor: 0,
        }
    }

    pub fn spawn_burst(&mut self, origin: Vec3, impact_speed: f32, count: usize, seed: u32) {
        let mut s = seed.wrapping_add(0x9E37_79B9);
        let next_u01 = |st: &mut u32| -> f32 {
            *st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*st >> 8) as f32 / ((1u32 << 24) as f32)
        };
        for _ in 0..count {
            let angle = next_u01(&mut s) * std::f32::consts::TAU;
            let rad_spd = (0.6 + next_u01(&mut s) * 1.4) * impact_speed.clamp(1.0, 6.0) * 0.5;
            let up_spd = (0.8 + next_u01(&mut s) * 0.9) * impact_speed.clamp(1.5, 6.5);
            let p = SplashParticle {
                pos: origin + Vec3::new(angle.cos() * 0.25, 0.05, angle.sin() * 0.25),
                vel: Vec3::new(angle.cos() * rad_spd, up_spd, angle.sin() * rad_spd),
                age: 0.0,
                max_age: 0.45 + next_u01(&mut s) * 0.45,
                radius: 0.08 + next_u01(&mut s) * 0.10,
            };
            if self.particles.len() < MAX_SPLASH_PARTICLES {
                self.particles.push(p);
            } else {
                self.particles[self.cursor] = p;
                self.cursor = (self.cursor + 1) % MAX_SPLASH_PARTICLES;
            }
        }
    }

    pub fn active_splash_count(&self) -> usize {
        self.particles.iter().filter(|p| p.age < p.max_age).count()
    }

    pub fn step(&mut self, dt_sec: f32, water_level: f32) {
        let dt = dt_sec.clamp(0.0, 0.05);
        for p in &mut self.particles {
            if p.age >= p.max_age {
                continue;
            }
            p.age += dt;
            p.vel.y -= GRAVITY_M_S2 * dt;
            p.vel *= (1.0 - 0.8 * dt).clamp(0.0, 1.0);
            p.pos += p.vel * dt;
            if p.pos.y < water_level - 0.1 {
                p.age = p.max_age;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_solver_matches_slice_solver() {
        let make = || {
            let mut bodies = vec![
                FloatingBody::from_box_preset(
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec3::splat(0.5),
                    600.0,
                    0.5,
                    0.2,
                    0.4,
                ),
                FloatingBody::from_box_preset(
                    Vec3::new(0.6, 1.05, 0.0),
                    Vec3::splat(0.5),
                    700.0,
                    0.5,
                    0.2,
                    0.4,
                ),
                FloatingBody::from_box_preset(
                    Vec3::new(0.3, 1.0, 0.55),
                    Vec3::splat(0.5),
                    400.0,
                    0.5,
                    0.2,
                    0.4,
                ),
            ];
            bodies[0].linear_velocity = Vec3::new(1.2, 0.0, 0.0);
            bodies[1].linear_velocity = Vec3::new(-0.8, 0.0, 0.3);
            bodies
        };
        let mut slice_solved = make();
        resolve_body_collisions(&mut slice_solved);

        let mut pair_solved = make();
        for i in 0..pair_solved.len() {
            let (head, tail) = pair_solved.split_at_mut(i + 1);
            let a = &mut head[i];
            for other in tail.iter_mut() {
                resolve_body_pair(a, other);
            }
        }

        for (s, p) in slice_solved.iter().zip(pair_solved.iter()) {
            assert!((s.position - p.position).length() < 1e-6);
            assert!((s.linear_velocity - p.linear_velocity).length() < 1e-6);
            assert!((s.angular_velocity - p.angular_velocity).length() < 1e-6);
        }
    }

    #[test]
    fn choppiness_inversion_recovers_exact_surface_height() {
        let surface = AnalyticWaterSurface::calm_lake(10.0);
        let t = 1.7;
        let x0 = 12.3;
        let z0 = -7.8;
        let d = surface.raw_displacement(x0, z0, t);
        let x_world = x0 + surface.choppiness * d.x;
        let z_world = z0 + surface.choppiness * d.z;
        let expected_y = surface.water_level_m + d.y;

        let sample = surface.sample(x_world, z_world, t, 0.0);
        assert!(
            (sample.height_m - expected_y).abs() < 1e-3,
            "expected {expected_y}, got {}",
            sample.height_m
        );
    }

    #[test]
    fn wood_log_floats_near_equilibrium_and_emits_ripple() {
        let water = AnalyticWaterSurface {
            water_level_m: 10.0,
            choppiness: 0.0,
            waves: Vec::new(),
        };
        let mut log = FloatingBody::wood_log(Vec3::new(0.0, 13.0, 0.0), 4.0, 0.35);
        let mut total_impulses = 0usize;
        for i in 0..600 {
            let imp = step_body(&mut log, &water, |_, _| 0.0, i as f32 / 60.0, 1.0 / 60.0, 4);
            total_impulses += imp.len();
            assert!(log.position.is_finite());
        }
        assert!(total_impulses > 0, "expected water entry ripple impulse");
        // For rho = 600 kg/m3 on 1000 kg/m3 water, center sits near water_level - 0.1 * height.
        assert!(
            (log.position.y - 9.93).abs() < 0.25,
            "log did not settle near equilibrium: y={}",
            log.position.y
        );
    }

    #[test]
    fn granite_rock_sinks_to_seabed_and_sleeps() {
        let water = AnalyticWaterSurface {
            water_level_m: 10.0,
            choppiness: 0.0,
            waves: Vec::new(),
        };
        let mut rock = FloatingBody::granite_rock(Vec3::new(0.0, 9.0, 0.0), Vec3::splat(0.4));
        for i in 0..600 {
            let _ = step_body(
                &mut rock,
                &water,
                |_, _| 4.0,
                i as f32 / 60.0,
                1.0 / 60.0,
                4,
            );
            assert!(rock.position.is_finite());
        }
        assert!(
            rock.position.y >= 4.2 && rock.position.y <= 4.7,
            "rock should rest on seabed y=4.0 (+0.4 half extent), got {}",
            rock.position.y
        );
        assert!(rock.sleeping, "rock should enter sleep state on seabed");
    }

    #[test]
    fn shallow_shore_grounding_has_no_jitter() {
        let water = AnalyticWaterSurface::calm_lake(10.0);
        let mut log = FloatingBody::wood_log(Vec3::new(0.0, 10.5, 0.0), 3.0, 0.3);
        let slope = |x: f32, _z: f32| 9.8 + x * 0.08;
        for i in 0..300 {
            let _ = step_body(&mut log, &water, slope, i as f32 / 60.0, 1.0 / 60.0, 4);
            assert!(log.position.is_finite());
            assert!(log.linear_velocity.length() < 5.0);
        }
    }

    #[test]
    fn fft_grid_texel_center_and_latency_prediction() {
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0xC000) + 2.0).abs() < 1e-6);
        let mut grid = FftDisplacementGrid::new_flat(128, 240.0, 10.0, 1.0);
        let mut next = vec![Vec3::ZERO; 128 * 128];
        for v in &mut next {
            *v = Vec3::new(0.0, 0.25, 0.0);
        }
        grid.update_displacement(next, 1.0 / 60.0);
        let s = grid.sample(-240.0, 480.0, 0.0, 0.0);
        // Latency prediction: 0.25 + (0.25 / dt) * dt = 0.50 above water_level 10.0.
        assert!((s.height_m - 10.5).abs() < 1e-3, "got {}", s.height_m);
        // Shallow depth damping matches water.vert smoothstep(0.0, 5.0, depth).
        let s_shore = grid.sample(0.0, 0.0, 0.0, 10.0);
        assert!((s_shore.height_m - 10.0).abs() < 1e-4);
    }

    #[test]
    fn live_density_change_recomputes_mass_and_inertia() {
        let mut body = FloatingBody::hollow_crate(Vec3::ZERO, Vec3::splat(0.5));
        let old_mass = body.mass_kg;
        let old_inv_i = body.inv_inertia_local.x;
        body.sleeping = true;
        body.set_density_kg_m3(2400.0);
        assert!(body.mass_kg > old_mass * 5.0);
        assert!(body.inv_inertia_local.x < old_inv_i);
        assert!(!body.sleeping);
    }

    #[test]
    fn wave_orbital_drift_and_pitch_roll_response() {
        let water = AnalyticWaterSurface::calm_lake(10.0);
        let mut log = FloatingBody::wood_log(Vec3::new(0.0, 10.2, 0.0), 4.0, 0.35);
        let mut crate_body =
            FloatingBody::hollow_crate(Vec3::new(5.0, 10.2, 0.0), Vec3::splat(0.5));
        let start_log = log.position;
        let start_crate = crate_body.position;
        let mut max_tilt_log = 0.0_f32;
        let mut max_tilt_crate = 0.0_f32;
        for i in 0..300 {
            let t = i as f32 / 60.0;
            let _ = step_body(&mut log, &water, |_, _| 0.0, t, 1.0 / 60.0, 4);
            let _ = step_body(&mut crate_body, &water, |_, _| 0.0, t, 1.0 / 60.0, 4);
            assert!(log.position.is_finite() && crate_body.position.is_finite());
            assert!(!log.sleeping && !crate_body.sleeping);
            max_tilt_log = max_tilt_log.max((log.orientation * Vec3::Y).y.acos());
            max_tilt_crate = max_tilt_crate.max((crate_body.orientation * Vec3::Y).y.acos());
        }
        let drift_log = Vec3::new(
            log.position.x - start_log.x,
            0.0,
            log.position.z - start_log.z,
        )
        .length();
        let drift_crate = Vec3::new(
            crate_body.position.x - start_crate.x,
            0.0,
            crate_body.position.z - start_crate.z,
        )
        .length();
        assert!(
            drift_log > 0.02,
            "expected log drift > 0.02m, got {drift_log}"
        );
        assert!(
            drift_crate > 0.02,
            "expected crate drift > 0.02m, got {drift_crate}"
        );
        assert!(
            max_tilt_log > 0.005,
            "expected log pitch/roll tilt, got {max_tilt_log}"
        );
        assert!(
            max_tilt_crate > 0.005,
            "expected crate pitch/roll tilt, got {max_tilt_crate}"
        );
    }

    #[test]
    fn body_body_collision_separates_and_transfers_momentum() {
        let mut log = FloatingBody::wood_log(Vec3::new(0.0, 10.0, 0.0), 3.0, 0.4);
        log.sleeping = true;
        let mut crate_body =
            FloatingBody::hollow_crate(Vec3::new(1.2, 10.0, 0.0), Vec3::splat(0.5));
        crate_body.linear_velocity = Vec3::new(-2.5, 0.0, 0.0);
        let mut bodies = vec![log, crate_body];
        resolve_body_collisions(&mut bodies);
        assert!(bodies[0].linear_velocity.is_finite() && bodies[1].linear_velocity.is_finite());
        assert!(!bodies[0].sleeping, "collision should wake sleeping body");
        assert!(
            bodies[0].linear_velocity.x < -0.05,
            "expected momentum transfer to log, got {}",
            bodies[0].linear_velocity.x
        );
        assert!(
            (bodies[1].position.x - bodies[0].position.x) > 1.2,
            "expected separation"
        );
    }
}
