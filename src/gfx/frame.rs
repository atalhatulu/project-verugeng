//! Baseline render target formats and VRAM footprint estimation.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HdrFormat {
    /// Packed 32-bit HDR color target (half the memory of RGBA16F).
    R11G11B10Ufloat,
}

impl HdrFormat {
    pub fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::R11G11B10Ufloat => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthFormat {
    /// 32-bit floating-point reversed-Z depth buffer.
    D32SfloatReversedZ,
}

impl DepthFormat {
    pub fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::D32SfloatReversedZ => 4,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RenderTargetPlan {
    pub width: u32,
    pub height: u32,
    pub hdr_format: HdrFormat,
    pub depth_format: DepthFormat,
    pub frames_in_flight: u32,
}

impl RenderTargetPlan {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            hdr_format: HdrFormat::R11G11B10Ufloat,
            depth_format: DepthFormat::D32SfloatReversedZ,
            frames_in_flight: 2,
        }
    }

    /// Rough VRAM estimate for HDR color, reversed-Z depth, TAA history, and swapchain images.
    pub fn estimated_base_vram_bytes(&self) -> u64 {
        let pixels = self.width as u64 * self.height as u64;
        let hdr_and_taa = pixels * self.hdr_format.bytes_per_pixel() * 2;
        let depth = pixels * self.depth_format.bytes_per_pixel();
        let swapchain = pixels * 4 * (self.frames_in_flight as u64 + 1);
        hdr_and_taa + depth + swapchain
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_1080p_targets_stay_compact_for_4gb_card() {
        let plan = RenderTargetPlan::new(1920, 1080);
        let mib = plan.estimated_base_vram_bytes() / (1024 * 1024);
        assert!(mib > 0 && mib < 80, "unexpected base footprint: {mib} MiB");
    }
}
