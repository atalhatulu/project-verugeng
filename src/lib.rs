//! Project Verugeng — layered photorealistic nature rendering engine.
//!
//! Strict one-way dependency DAG (enforced by `tests/architecture_boundaries.rs`):
//! `main -> app -> { gfx, scene, core }`, `gfx -> { scene, core }`, `scene -> core`.

pub mod app;
pub mod core;
pub mod gfx;
pub mod scene;
pub mod sim_ref;
