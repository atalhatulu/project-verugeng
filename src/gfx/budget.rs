//! Category-based VRAM budget tracker for the 4 GB RX 5500 XT envelope.

use crate::core::config::VramBudgetConfig;
use crate::core::error::EngineError;

const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum VramCategory {
    HdrTargets = 0,
    ShadowMaps = 1,
    Terrain = 2,
    AtmosphereAndClouds = 3,
    Geometry = 4,
    Misc = 5,
}

const CATEGORY_COUNT: usize = 6;

#[derive(Debug, Clone)]
pub struct VramBudgetTracker {
    budget_bytes: u64,
    soft_limit_ratio: f32,
    used_by_category: [u64; CATEGORY_COUNT],
}

impl VramBudgetTracker {
    pub fn from_config(config: &VramBudgetConfig) -> Self {
        Self {
            budget_bytes: config.usable_budget_mib * MIB,
            soft_limit_ratio: config.soft_limit_ratio,
            used_by_category: [0; CATEGORY_COUNT],
        }
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn soft_limit_bytes(&self) -> u64 {
        (self.budget_bytes as f64 * self.soft_limit_ratio as f64) as u64
    }

    pub fn total_used_bytes(&self) -> u64 {
        self.used_by_category.iter().sum()
    }

    pub fn category_used_bytes(&self, category: VramCategory) -> u64 {
        self.used_by_category[category as usize]
    }

    pub fn utilization_ratio(&self) -> f32 {
        if self.budget_bytes == 0 {
            return 1.0;
        }
        (self.total_used_bytes() as f64 / self.budget_bytes as f64) as f32
    }

    pub fn is_over_soft_limit(&self) -> bool {
        self.total_used_bytes() > self.soft_limit_bytes()
    }

    pub fn allocate(&mut self, category: VramCategory, bytes: u64) -> Result<(), EngineError> {
        let projected = self.total_used_bytes().saturating_add(bytes);
        if projected > self.budget_bytes {
            return Err(EngineError::VramBudgetExceeded {
                requested_mib: projected.div_ceil(MIB),
                budget_mib: self.budget_bytes / MIB,
            });
        }
        let crossed_soft_limit = projected > self.soft_limit_bytes()
            && self.total_used_bytes() <= self.soft_limit_bytes();
        self.used_by_category[category as usize] += bytes;
        if crossed_soft_limit {
            log::warn!(
                "VRAM usage passed the {:.0}% soft limit: {:.1} / {:.1} MiB",
                self.soft_limit_ratio * 100.0,
                projected as f64 / MIB as f64,
                self.budget_bytes as f64 / MIB as f64
            );
        }
        Ok(())
    }

    pub fn release(&mut self, category: VramCategory, bytes: u64) {
        let slot = &mut self.used_by_category[category as usize];
        *slot = slot.saturating_sub(bytes);
    }

    /// Updates budget dynamically from `VK_EXT_memory_budget` starting in Phase 1a.
    pub fn update_driver_budget(&mut self, new_budget_bytes: u64) {
        self.budget_bytes = new_budget_bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_and_release_track_total() {
        let cfg = VramBudgetConfig {
            total_vram_mib: 100,
            usable_budget_mib: 100,
            soft_limit_ratio: 0.8,
        };
        let mut tracker = VramBudgetTracker::from_config(&cfg);
        tracker
            .allocate(VramCategory::HdrTargets, 50 * MIB)
            .expect("fits");
        assert_eq!(tracker.total_used_bytes(), 50 * MIB);
        assert!(!tracker.is_over_soft_limit());

        tracker
            .allocate(VramCategory::Terrain, 35 * MIB)
            .expect("fits under hard cap");
        assert!(tracker.is_over_soft_limit());

        tracker.release(VramCategory::Terrain, 35 * MIB);
        assert!(!tracker.is_over_soft_limit());
    }

    #[test]
    fn exceeding_hard_budget_returns_error() {
        let cfg = VramBudgetConfig {
            total_vram_mib: 64,
            usable_budget_mib: 64,
            soft_limit_ratio: 0.8,
        };
        let mut tracker = VramBudgetTracker::from_config(&cfg);
        let err = tracker
            .allocate(VramCategory::AtmosphereAndClouds, 65 * MIB)
            .unwrap_err();
        assert!(matches!(err, EngineError::VramBudgetExceeded { .. }));
    }
}
