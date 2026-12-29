//! Engine configuration tailored to the verified RX 5500 XT 4 GB VRAM budget.

use crate::core::error::EngineError;

#[derive(Debug, Clone)]
pub struct WindowConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub vsync: bool,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "Project Verugeng".to_string(),
            width: 1920,
            height: 1080,
            vsync: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RenderQualityConfig {
    pub enable_validation: bool,
    pub hdr_enabled: bool,
    pub reversed_z: bool,
    pub target_fps: u32,
}

impl Default for RenderQualityConfig {
    fn default() -> Self {
        Self {
            enable_validation: cfg!(debug_assertions),
            hdr_enabled: true,
            reversed_z: true,
            target_fps: 60,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VramBudgetConfig {
    /// Verified RX 5500 XT DEVICE_LOCAL heap (`3.75 GiB` = `3840 MiB`).
    pub total_vram_mib: u64,
    /// Verified driver-reported usable budget (`3.02 GiB` = `3092 MiB`).
    pub usable_budget_mib: u64,
    /// Ratio of `usable_budget_mib` above which pressure warnings trigger.
    pub soft_limit_ratio: f32,
}

impl Default for VramBudgetConfig {
    fn default() -> Self {
        Self {
            total_vram_mib: 3840,
            usable_budget_mib: 3092,
            soft_limit_ratio: 0.85,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub window: WindowConfig,
    pub render: RenderQualityConfig,
    pub vram: VramBudgetConfig,
    pub world_seed: u64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            window: WindowConfig::default(),
            render: RenderQualityConfig::default(),
            vram: VramBudgetConfig::default(),
            world_seed: 2026_1229,
        }
    }
}

impl EngineConfig {
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.window.width == 0 || self.window.height == 0 {
            return Err(EngineError::InvalidConfig(
                "window dimensions must be greater than zero".to_string(),
            ));
        }
        if self.render.target_fps == 0 {
            return Err(EngineError::InvalidConfig(
                "target_fps must be greater than zero".to_string(),
            ));
        }
        if self.vram.usable_budget_mib == 0
            || self.vram.usable_budget_mib > self.vram.total_vram_mib
        {
            return Err(EngineError::InvalidConfig(
                "usable_budget_mib must be in 1..=total_vram_mib".to_string(),
            ));
        }
        if !(0.1..=1.0).contains(&self.vram.soft_limit_ratio) {
            return Err(EngineError::InvalidConfig(
                "soft_limit_ratio must be in 0.1..=1.0".to_string(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        EngineConfig::default().validate().expect("default valid");
    }

    #[test]
    fn zero_window_dimensions_are_rejected() {
        let mut cfg = EngineConfig::default();
        cfg.window.width = 0;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn budget_above_total_vram_is_rejected() {
        let mut cfg = EngineConfig::default();
        cfg.vram.usable_budget_mib = cfg.vram.total_vram_mib + 1;
        assert!(cfg.validate().is_err());
    }
}
