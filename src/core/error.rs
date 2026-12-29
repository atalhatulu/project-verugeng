//! Shared error type for engine configuration and resource limits.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("VRAM budget exceeded: requested {requested_mib} MiB, budget {budget_mib} MiB")]
    VramBudgetExceeded { requested_mib: u64, budget_mib: u64 },

    #[error("Vulkan error: {0}")]
    Vulkan(String),

    #[error("window error: {0}")]
    Window(String),

    #[error("Vulkan validation failed: {errors} error(s), {warnings} warning(s)")]
    ValidationFailed { errors: u64, warnings: u64 },
}
