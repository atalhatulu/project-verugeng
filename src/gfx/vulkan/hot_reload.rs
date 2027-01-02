//! Safe runtime GLSL-to-SPIR-V compilation for F5 manual shader hot-reload.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

/// Compiles `shaders/<relative_path>` to SPIR-V in memory.
///
/// glslc writes the module to its standard output (`-o -`) so no temporary file is created or
/// left behind, and the result is optionally validated with `spirv-val` so a malformed module
/// never reaches `vkCreateShaderModule`.
pub fn compile_glsl_to_spv(relative_path: &str) -> Result<Vec<u8>, String> {
    let src_path = Path::new("shaders").join(relative_path);
    if !src_path.exists() {
        return Err(format!("shader source not found: {}", src_path.display()));
    }

    let output = Command::new("glslc")
        .arg("--target-env=vulkan1.3")
        .arg("-I")
        .arg("shaders/common")
        .arg("-O")
        .arg(&src_path)
        .arg("-o")
        .arg("-")
        .output()
        .map_err(|e| format!("failed to run glslc: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "glslc failed for {}:\n{}",
            src_path.display(),
            stderr.trim()
        ));
    }

    let bytes = output.stdout;
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(format!(
            "glslc produced {} byte(s) for {}, which is not a SPIR-V module",
            bytes.len(),
            src_path.display()
        ));
    }

    validate_spirv(relative_path, &bytes)?;
    Ok(bytes)
}

/// Runs `spirv-val` when the tool is installed; a missing validator is not an error.
fn validate_spirv(relative_path: &str, bytes: &[u8]) -> Result<(), String> {
    let mut child = match Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(_) => return Ok(()),
    };

    if let Some(mut stdin) = child.stdin.take() {
        // A validation failure closes the pipe early; that error is reported through stderr below.
        let _ = stdin.write_all(bytes);
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed to run spirv-val: {e}"))?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "spirv-val rejected {relative_path}:\n{}",
        String::from_utf8_lossy(&output.stderr).trim()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_source_is_an_error() {
        assert!(compile_glsl_to_spv("does/not/exist.vert").is_err());
    }

    #[test]
    fn compiles_a_real_shader_through_stdout() {
        let bytes = compile_glsl_to_spv("sky/fullscreen.vert").expect("shader compiles");
        assert_eq!(bytes.len() % 4, 0, "SPIR-V must be a whole number of words");
        assert_eq!(&bytes[0..4], &[0x03, 0x02, 0x23, 0x07], "SPIR-V magic");
    }

    #[test]
    fn compiles_post_and_sim_hot_reload_shaders() {
        let shaders = [
            "post/gtao.comp",
            "post/gtao_blur.comp",
            "post/froxel_inject.comp",
            "post/froxel_integrate.comp",
            "post/taa.comp",
            "post/bloom_down.comp",
            "post/bloom_up.comp",
            "sim/wind_field.comp",
            "sim/swe_step.comp",
            "sim/branch_fracture.comp",
        ];
        for path in shaders {
            let bytes =
                compile_glsl_to_spv(path).unwrap_or_else(|e| panic!("{path} failed: {e}"));
            assert_eq!(bytes.len() % 4, 0, "{path}: SPIR-V word alignment");
            assert_eq!(&bytes[0..4], &[0x03, 0x02, 0x23, 0x07], "{path}: SPIR-V magic");
        }
    }
}
