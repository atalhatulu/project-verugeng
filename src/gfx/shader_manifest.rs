//! Shader stage definitions and manifest entry contract for Phase 1 hot-reload.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderEntry {
    pub name: &'static str,
    pub stage: ShaderStage,
    pub relative_path: &'static str,
}
