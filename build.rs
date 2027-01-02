use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

#[path = "src/gfx/terrain_variant_table.rs"]
#[allow(dead_code)]
mod terrain_variant_table;

const SHADER_ROOT: &str = "shaders";
const INCLUDE_DIR: &str = "shaders/common";
const TERRAIN_FRAG_REL: &str = "terrain/clipmap.frag";
const TERRAIN_VARIANTS_REL: &str = "terrain/clipmap.variants";

fn main() {
    println!("cargo:rerun-if-changed={SHADER_ROOT}");

    let shader_root = Path::new(SHADER_ROOT);
    if !shader_root.exists() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let spv_root = out_dir.join("shaders");

    let mut stage_files = Vec::new();
    collect_shader_stages(shader_root, &mut stage_files);
    stage_files.sort();

    // Every file Cargo should watch: each stage source plus whatever `#include`s the
    // dependency files recorded, so editing a shared header re-runs this script.
    let mut watched: BTreeSet<PathBuf> = BTreeSet::new();
    let mut failures: Vec<String> = Vec::new();

    let variants_path = shader_root.join(TERRAIN_VARIANTS_REL);
    let terrain_rows = if variants_path.exists() {
        println!("cargo:rerun-if-changed={}", variants_path.display());
        let text = fs::read_to_string(&variants_path).expect("read terrain variant table");
        match terrain_variant_table::parse_variant_table(&text) {
            Ok(rows) => rows,
            Err(err) => panic!("invalid {}: {err}", variants_path.display()),
        }
    } else {
        Vec::new()
    };
    let extra_deps: Vec<PathBuf> = if variants_path.exists() {
        vec![variants_path.clone()]
    } else {
        Vec::new()
    };

    for src_path in &stage_files {
        let rel = src_path
            .strip_prefix(shader_root)
            .expect("shader path must be under shaders/");
        let file_name = rel
            .file_name()
            .and_then(|n| n.to_str())
            .expect("valid shader filename");

        if rel == Path::new(TERRAIN_FRAG_REL) && !terrain_rows.is_empty() {
            // One SPIR-V per table row plus the legacy unsuffixed output (= default row)
            // so existing include paths keep working. Each output gets its own depfile.
            let default_row = terrain_rows
                .iter()
                .find(|row| row.name == "default")
                .unwrap_or(&terrain_rows[0]);
            for row in &terrain_rows {
                let mut out_path = spv_root.join(rel);
                out_path.set_file_name(format!("{file_name}.{}.spv", row.name));
                compile_stage(
                    src_path,
                    &out_path,
                    &row.defines,
                    &extra_deps,
                    &mut watched,
                    &mut failures,
                );
            }
            let mut out_path = spv_root.join(rel);
            out_path.set_file_name(format!("{file_name}.spv"));
            compile_stage(
                src_path,
                &out_path,
                &default_row.defines,
                &extra_deps,
                &mut watched,
                &mut failures,
            );
            continue;
        }

        let mut out_path = spv_root.join(rel);
        out_path.set_file_name(format!("{file_name}.spv"));
        compile_stage(src_path, &out_path, &[], &[], &mut watched, &mut failures);
    }

    if !failures.is_empty() {
        panic!(
            "glslc failed for {} shader stage(s):\n\n{}",
            failures.len(),
            failures.join("\n\n")
        );
    }
}

fn compile_stage(
    src_path: &Path,
    out_path: &Path,
    defines: &[String],
    extra_deps: &[PathBuf],
    watched: &mut BTreeSet<PathBuf>,
    failures: &mut Vec<String>,
) {
    // glslc writes the dependency list next to the SPIR-V: `foo.vert.spv.d`.
    let dep_path = out_path.with_extension("spv.d");

    // Re-emit dependencies even when the stage is skipped so Cargo keeps watching the
    // headers this shader pulled in last time.
    let previous_deps = parse_depfile(&dep_path);
    if let Some(deps) = previous_deps.as_ref() {
        for dep in deps {
            if watched.insert(dep.clone()) {
                println!("cargo:rerun-if-changed={}", dep.display());
            }
        }
    }

    if is_up_to_date(out_path, previous_deps.as_deref(), src_path, extra_deps) {
        return;
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create shader output directory");
    }

    let mut cmd = Command::new("glslc");
    cmd.arg("--target-env=vulkan1.3")
        .arg("-I")
        .arg(INCLUDE_DIR)
        .arg("-O")
        .arg("-MD")
        .arg("-MF")
        .arg(&dep_path);
    for define in defines {
        cmd.arg(format!("-D{define}"));
    }
    let output = cmd
        .arg(src_path)
        .arg("-o")
        .arg(out_path)
        .output()
        .expect("failed to execute glslc; ensure shaderc is installed");

    if !output.status.success() {
        // Keep going so one run reports every broken stage instead of only the first.
        failures.push(format!(
            "{} (defines: {}):\n{}",
            src_path.display(),
            defines.join(" "),
            String::from_utf8_lossy(&output.stderr).trim_end()
        ));
        return;
    }

    // The fresh depfile lists the includes for this compile; watch them too.
    if let Some(deps) = parse_depfile(&dep_path) {
        for dep in deps {
            if watched.insert(dep.clone()) {
                println!("cargo:rerun-if-changed={}", dep.display());
            }
        }
    }
}

/// Reads a gcc-style depfile (`target: dep dep ...`) produced by `glslc -MD -MF`.
fn parse_depfile(path: &Path) -> Option<Vec<PathBuf>> {
    let raw = fs::read_to_string(path).ok()?;
    let joined = raw.replace("\\\r\n", " ").replace("\\\n", " ");
    let (_, rest) = joined.split_once(':')?;
    let deps: Vec<PathBuf> = rest
        .split_whitespace()
        .filter(|t| !t.is_empty())
        .map(PathBuf::from)
        .collect();
    if deps.is_empty() { None } else { Some(deps) }
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok()?.modified().ok()
}

/// A stage can be reused when its SPIR-V is at least as new as the source, every header the
/// previous compile recorded, and any extra inputs (e.g. the variant table).
fn is_up_to_date(
    out_path: &Path,
    deps: Option<&[PathBuf]>,
    src_path: &Path,
    extra_deps: &[PathBuf],
) -> bool {
    let Some(out_time) = file_mtime(out_path) else {
        return false;
    };
    let Some(deps) = deps else {
        return false;
    };
    if !deps.iter().any(|dep| dep == src_path) {
        return false;
    }
    deps.iter()
        .chain(extra_deps.iter())
        .all(|dep| file_mtime(dep).is_some_and(|t| t <= out_time))
}

fn collect_shader_stages(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).expect("read shaders directory");
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_shader_stages(&path, out);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str())
            && matches!(ext, "vert" | "frag" | "comp")
        {
            out.push(path);
        }
    }
}
