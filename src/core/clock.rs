//! Fixed-timestep simulation clock with spiral-of-death clamping.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepResult {
    pub steps: u32,
    pub alpha: f32,
    pub clamped: bool,
}

#[derive(Debug, Clone)]
pub struct FixedStepClock {
    fixed_dt: f64,
    max_frame_dt: f64,
    max_steps_per_frame: u32,
    accumulator: f64,
    total_sim_time: f64,
    tick_count: u64,
}

impl Default for FixedStepClock {
    fn default() -> Self {
        Self::new(1.0 / 60.0, 0.25, 4)
    }
}

impl FixedStepClock {
    pub fn new(fixed_dt: f64, max_frame_dt: f64, max_steps_per_frame: u32) -> Self {
        Self {
            fixed_dt: fixed_dt.max(1e-6),
            max_frame_dt: max_frame_dt.max(fixed_dt),
            max_steps_per_frame: max_steps_per_frame.max(1),
            accumulator: 0.0,
            total_sim_time: 0.0,
            tick_count: 0,
        }
    }

    pub fn fixed_dt(&self) -> f64 {
        self.fixed_dt
    }

    pub fn total_sim_time(&self) -> f64 {
        self.total_sim_time
    }

    pub fn tick_count(&self) -> u64 {
        self.tick_count
    }

    pub fn advance(&mut self, frame_dt: f64) -> StepResult {
        let mut clamped = false;
        let sanitized_dt = if frame_dt.is_finite() && frame_dt > 0.0 {
            if frame_dt > self.max_frame_dt {
                clamped = true;
                self.max_frame_dt
            } else {
                frame_dt
            }
        } else {
            if frame_dt != 0.0 {
                clamped = true;
            }
            0.0
        };

        self.accumulator += sanitized_dt;

        let mut steps = 0;
        while self.accumulator >= self.fixed_dt && steps < self.max_steps_per_frame {
            self.accumulator -= self.fixed_dt;
            self.total_sim_time += self.fixed_dt;
            self.tick_count += 1;
            steps += 1;
        }

        if steps == self.max_steps_per_frame && self.accumulator >= self.fixed_dt {
            // Drop excess backlog to prevent permanent catch-up spiral.
            self.accumulator = 0.0;
            clamped = true;
        }

        let alpha = (self.accumulator / self.fixed_dt).clamp(0.0, 0.999_999) as f32;
        StepResult {
            steps,
            alpha,
            clamped,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_frame_advances_expected_steps() {
        let mut clock = FixedStepClock::default();
        let res = clock.advance(1.0 / 30.0);
        assert_eq!(res.steps, 2);
        assert!(!res.clamped);
        assert!((0.0..1.0).contains(&res.alpha));
        assert_eq!(clock.tick_count(), 2);
    }

    #[test]
    fn huge_frame_dt_clamps_to_prevent_spiral() {
        let mut clock = FixedStepClock::default();
        let res = clock.advance(5.0);
        assert_eq!(res.steps, 4);
        assert!(res.clamped);
        assert!((0.0..1.0).contains(&res.alpha));
    }

    #[test]
    fn negative_or_nan_dt_is_safely_ignored() {
        let mut clock = FixedStepClock::default();
        let r1 = clock.advance(-1.0);
        let r2 = clock.advance(f64::NAN);
        assert_eq!(r1.steps, 0);
        assert_eq!(r2.steps, 0);
        assert!(r1.clamped);
        assert!(r2.clamped);
        assert_eq!(clock.tick_count(), 0);
    }
}
