//! Safe runtime GLSL-to-SPIR-V compilation for F5 manual shader hot-reload.

use std::fs;
use std::path::Path;
use std::process::Command;

pub fn compile_glsl_to_spv(relative_path: &str) -> Result<Vec<u8>, String> {
    let src_path = Path::new("shaders").join(relative_path);
    if !src_path.exists() {
        return Err(format!("shader source not found: {}", src_path.display()));
    }

    let safe_name = relative_path.replace(['/', '\\'], "_");
    let out_path = std::env::temp_dir().join(format!(
        "verugeng_reload_{}_{}.spv",
        std::process::id(),
        safe_name
    ));

    let output = Command::new("glslc")
        .arg("--target-env=vulkan1.3")
        .arg("-I")
        .arg("shaders/common")
        .arg("-O")
        .arg(&src_path)
        .arg("-o")
        .arg(&out_path)
        .output()
        .map_err(|e| format!("failed to run glslc: {e}"))?;

    if !output.status.success() {
        let _ = fs::remove_file(&out_path);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "glslc failed for {}:\n{}",
            src_path.display(),
            stderr.trim()
        ));
    }

    let bytes = fs::read(&out_path).map_err(|e| format!("failed to read SPV output: {e}"));
    let _ = fs::remove_file(&out_path);
    bytes
}
