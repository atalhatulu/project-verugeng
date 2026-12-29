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

pub const PHASE1A_SHADERS: &[ShaderEntry] = &[
    ShaderEntry {
        name: "sky_transmittance",
        stage: ShaderStage::Compute,
        relative_path: "sky/transmittance.comp",
    },
    ShaderEntry {
        name: "sky_multiscatter",
        stage: ShaderStage::Compute,
        relative_path: "sky/multiscatter.comp",
    },
    ShaderEntry {
        name: "sky_view",
        stage: ShaderStage::Compute,
        relative_path: "sky/sky_view.comp",
    },
    ShaderEntry {
        name: "fullscreen_vert",
        stage: ShaderStage::Vertex,
        relative_path: "sky/fullscreen.vert",
    },
    ShaderEntry {
        name: "sky_hdr",
        stage: ShaderStage::Fragment,
        relative_path: "sky/sky_hdr.frag",
    },
    ShaderEntry {
        name: "tonemap_agx",
        stage: ShaderStage::Fragment,
        relative_path: "post/tonemap_agx.frag",
    },
];
