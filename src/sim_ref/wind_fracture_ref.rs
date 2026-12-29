//! Reference wind-stress accumulation and branch/tree fracture model.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FractureState {
    pub stress: f32,
    pub broken: bool,
    pub fall_angle_rad: f32,
    pub angular_vel: f32,
}

impl Default for FractureState {
    fn default() -> Self {
        Self {
            stress: 0.0,
            broken: false,
            fall_angle_rad: 0.0,
            angular_vel: 0.0,
        }
    }
}

impl FractureState {
    pub fn step(&mut self, wind_speed: f32, threshold: f32, dt: f32) {
        let dt = dt.clamp(0.0, 0.25);
        if !self.broken {
            let load = (wind_speed - threshold * 0.5).max(0.0) * 0.06;
            self.stress = (self.stress + load * dt - 0.12 * dt).clamp(0.0, 2.0);
            if self.stress >= 1.0 {
                self.broken = true;
                self.angular_vel = 0.25;
            }
        } else {
            // Gravity-assisted falling rotation clamped flat on ground (~86 deg).
            let max_angle = 86.0_f32.to_radians();
            self.angular_vel += 2.6 * self.fall_angle_rad.max(0.15).sin() * dt;
            self.fall_angle_rad = (self.fall_angle_rad + self.angular_vel * dt).min(max_angle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calm_wind_never_breaks_tree_and_storm_fractures_deterministically() {
        let mut calm = FractureState::default();
        for _ in 0..300 {
            calm.step(6.0, 20.0, 1.0 / 60.0);
        }
        assert!(!calm.broken);

        let mut storm = FractureState::default();
        for _ in 0..600 {
            storm.step(38.0, 20.0, 1.0 / 60.0);
        }
        assert!(storm.broken);
        assert!(storm.fall_angle_rad > 1.0);
    }
}
