//! Reference 2D Shallow Water Equations (SWE) solver for mass conservation & CFL tests.

pub struct SweRefGrid {
    pub width: usize,
    pub height: usize,
    pub cell_size: f32,
    pub depth: Vec<f32>,
    pub vx: Vec<f32>,
    pub vz: Vec<f32>,
}

impl SweRefGrid {
    pub fn new(width: usize, height: usize, cell_size: f32, base_depth: f32) -> Self {
        let count = width * height;
        Self {
            width,
            height,
            cell_size: cell_size.max(0.1),
            depth: vec![base_depth.max(0.0); count],
            vx: vec![0.0; count],
            vz: vec![0.0; count],
        }
    }

    pub fn add_impulse(&mut self, cx: usize, cz: usize, radius: usize, amount: f32) {
        for z in 0..self.height {
            for x in 0..self.width {
                let dx = x as isize - cx as isize;
                let dz = z as isize - cz as isize;
                if (dx * dx + dz * dz) as usize <= radius * radius {
                    self.depth[z * self.width + x] += amount;
                }
            }
        }
    }

    pub fn total_mass(&self) -> f64 {
        self.depth.iter().map(|&d| d as f64).sum()
    }

    /// Performs one conservative symmetric height-flux update step.
    pub fn step(&mut self, dt: f32) {
        let g = 9.81_f32;
        let mut next_d = self.depth.clone();
        let mut next_vx = self.vx.clone();
        let mut next_vz = self.vz.clone();
        let inv_dx = 1.0 / self.cell_size;
        let cfl_dt = dt.clamp(0.0, 0.04);

        for z in 1..(self.height - 1) {
            for x in 1..(self.width - 1) {
                let i = z * self.width + x;
                let dh_dx = (self.depth[i + 1] - self.depth[i - 1]) * 0.5 * inv_dx;
                let dh_dz =
                    (self.depth[i + self.width] - self.depth[i - self.width]) * 0.5 * inv_dx;
                next_vx[i] = (self.vx[i] - g * dh_dx * cfl_dt) * 0.992;
                next_vz[i] = (self.vz[i] - g * dh_dz * cfl_dt) * 0.992;
            }
        }

        // Conservative pairwise exchange guarantees exact discrete mass conservation.
        let alpha = (cfl_dt * 0.35 * inv_dx).min(0.2);
        for z in 0..self.height {
            for x in 0..self.width {
                let i = z * self.width + x;
                if x + 1 < self.width {
                    let j = i + 1;
                    let flux = (self.depth[i] - self.depth[j]) * alpha;
                    next_d[i] -= flux;
                    next_d[j] += flux;
                }
                if z + 1 < self.height {
                    let j = i + self.width;
                    let flux = (self.depth[i] - self.depth[j]) * alpha;
                    next_d[i] -= flux;
                    next_d[j] += flux;
                }
            }
        }

        self.depth = next_d;
        self.vx = next_vx;
        self.vz = next_vz;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swe_conserves_mass_and_stays_finite_for_500_steps() {
        let mut grid = SweRefGrid::new(32, 32, 2.0, 4.0);
        grid.add_impulse(16, 16, 3, 2.5);
        let initial_mass = grid.total_mass();

        for _ in 0..500 {
            grid.step(1.0 / 60.0);
        }

        let final_mass = grid.total_mass();
        assert!(
            (final_mass - initial_mass).abs() < 1e-2,
            "mass drift: {initial_mass} -> {final_mass}"
        );
        assert!(grid.depth.iter().all(|d| d.is_finite() && *d >= 0.0));
    }
}
