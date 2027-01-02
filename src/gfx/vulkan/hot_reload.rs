//! Safe runtime GLSL-to-SPIR-V compilation for F5 manual shader hot-reload.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::gfx::terrain_variant_table::TerrainVariant;

/// Compiles `shaders/<relative_path>` to SPIR-V in memory, with optional `-D<define>` flags
/// (terrain variants from `shaders/terrain/clipmap.variants`).
///
/// glslc writes the module to its standard output (`-o -`) so no temporary file is created or
/// left behind, and the result is optionally validated with `spirv-val` so a malformed module
/// never reaches `vkCreateShaderModule`.
pub fn compile_glsl_to_spv(relative_path: &str, defines: &[&str]) -> Result<Vec<u8>, String> {
    let src_path = Path::new("shaders").join(relative_path);
    if !src_path.exists() {
        return Err(format!("shader source not found: {}", src_path.display()));
    }

    let mut cmd = Command::new("glslc");
    cmd.arg("--target-env=vulkan1.3")
        .arg("-I")
        .arg("shaders/common")
        .arg("-O");
    for define in defines {
        cmd.arg(format!("-D{define}"));
    }
    let output = cmd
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

/// Reads the variant table from disk and resolves the active variant's define list, so a
/// hot reload compiles the exact same fragment code the baked pipeline uses.
pub fn terrain_frag_defines(variant: TerrainVariant) -> Result<Vec<String>, String> {
    let path = Path::new("shaders/terrain/clipmap.variants");
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    crate::gfx::terrain_variant_table::effective_defines(&text, variant.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_source_is_an_error() {
        assert!(compile_glsl_to_spv("does/not/exist.vert", &[]).is_err());
    }

    #[test]
    fn compiles_a_real_shader_through_stdout() {
        let bytes = compile_glsl_to_spv("sky/fullscreen.vert", &[]).expect("shader compiles");
        assert_eq!(bytes.len() % 4, 0, "SPIR-V must be a whole number of words");
        assert_eq!(&bytes[0..4], &[0x03, 0x02, 0x23, 0x07], "SPIR-V magic");
    }

    #[test]
    fn compiles_every_terrain_variant_row() {
        let table = include_str!("../../../shaders/terrain/clipmap.variants");
        let rows = crate::gfx::terrain_variant_table::parse_variant_table(table)
            .expect("variant table parses");
        assert_eq!(rows.len(), 4);
        for row in rows {
            let defines: Vec<&str> = row.defines.iter().map(String::as_str).collect();
            let bytes = compile_glsl_to_spv("terrain/clipmap.frag", &defines)
                .unwrap_or_else(|e| panic!("terrain variant {} failed: {e}", row.name));
            assert_eq!(bytes.len() % 4, 0, "{}: SPIR-V word alignment", row.name);
            assert_eq!(
                &bytes[0..4],
                &[0x03, 0x02, 0x23, 0x07],
                "{}: SPIR-V magic",
                row.name
            );
        }
        // The table read back at reload time resolves the same define set for every variant.
        for variant in TerrainVariant::ALL {
            let resolved = terrain_frag_defines(variant).expect("table readable");
            assert_eq!(
                resolved.len(),
                crate::gfx::terrain_variant_table::SHADER_DEFINE_DEFAULTS.len(),
                "{} must resolve a complete define set",
                variant.as_str()
            );
        }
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
                compile_glsl_to_spv(path, &[]).unwrap_or_else(|e| panic!("{path} failed: {e}"));
            assert_eq!(bytes.len() % 4, 0, "{path}: SPIR-V word alignment");
            assert_eq!(
                &bytes[0..4],
                &[0x03, 0x02, 0x23, 0x07],
                "{path}: SPIR-V magic"
            );
        }
    }
}
