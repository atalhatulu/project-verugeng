//! Project Verugeng — layered photorealistic nature rendering engine.
//!
//! Strict one-way dependency DAG (enforced by `tests/architecture_boundaries.rs`):
//! `main -> app -> { gfx, scene, core }`, `gfx -> { scene, core }`, `scene -> core`.

// Lets `#[derive(Reflect)]` expand to `::verugeng::reflect::…` inside this crate itself.
extern crate self as verugeng;

pub mod app;
pub mod core;
pub mod gfx;
pub mod scene;
pub mod sim_ref;

/// Reflection runtime + `#[derive(Reflect)]` re-export (`verugeng::reflect::Reflect`).
pub use crate::core::reflect;
