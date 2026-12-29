//! Deterministic SplitMix64 pseudo-random number generator.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeededRng {
    state: u64,
}

impl SeededRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniformly distributed value in `[0.0, 1.0)`.
    pub fn next_f32_01(&mut self) -> f32 {
        let upper = (self.next_u64() >> 40) as u32;
        (upper as f32) / ((1u32 << 24) as f32)
    }

    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32_01()
    }

    /// Derives an independent deterministic stream from the current seed state.
    pub fn fork(&self, salt: u64) -> Self {
        let mixed = self.state ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self::new(mixed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_produces_identical_sequence() {
        let mut a = SeededRng::new(42);
        let mut b = SeededRng::new(42);
        for _ in 0..16 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn fork_produces_distinct_stream() {
        let base = SeededRng::new(1337);
        let mut a = base.fork(1);
        let mut b = base.fork(2);
        assert_ne!(a.next_u64(), b.next_u64());
    }

    #[test]
    fn unit_floats_stay_in_half_open_interval() {
        let mut rng = SeededRng::new(99);
        for _ in 0..1024 {
            let v = rng.next_f32_01();
            assert!((0.0..1.0).contains(&v));
        }
    }
}
