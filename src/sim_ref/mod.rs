//! Headless deterministic reference simulations for Phase 3 numerical verification.
//!
//! Zero GPU or windowing dependencies; used strictly in unit tests to verify
//! mass conservation, CFL stability, and deterministic fracture behavior.

pub mod erosion_ref;
pub mod water_ref;
pub mod wind_fracture_ref;
