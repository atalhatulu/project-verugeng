//! Graphics contracts, VRAM budget tracking, and render target planning.
//!
//! All future Vulkan (`ash` / `gpu-allocator`) backend code will live inside this layer.

pub mod budget;
pub mod frame;
pub mod gpu_types;
pub mod shader_manifest;
