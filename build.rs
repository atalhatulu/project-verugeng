use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

const SHADER_ROOT: &str = "shaders";
const INCLUDE_DIR: &str = "shaders/common";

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

    for src_path in &stage_files {
        let rel = src_path
            .strip_prefix(shader_root)
            .expect("shader path must be under shaders/");
        let mut out_path = spv_root.join(rel);
        let file_name = out_path
            .file_name()
            .and_then(|n| n.to_str())
            .expect("valid shader filename");
        out_path.set_file_name(format!("{file_name}.spv"));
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

        if is_up_to_date(&out_path, previous_deps.as_deref(), src_path) {
            continue;
        }

        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).expect("create shader output directory");
        }

        let output = Command::new("glslc")
            .arg("--target-env=vulkan1.3")
            .arg("-I")
            .arg(INCLUDE_DIR)
            .arg("-O")
            .arg("-MD")
            .arg("-MF")
            .arg(&dep_path)
            .arg(src_path)
            .arg("-o")
            .arg(&out_path)
            .output()
            .expect("failed to execute glslc; ensure shaderc is installed");

        if !output.status.success() {
            // Keep going so one run reports every broken stage instead of only the first.
            failures.push(format!(
                "{}:\n{}",
                src_path.display(),
                String::from_utf8_lossy(&output.stderr).trim_end()
            ));
            continue;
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

    if !failures.is_empty() {
        panic!(
            "glslc failed for {} shader stage(s):\n\n{}",
            failures.len(),
            failures.join("\n\n")
        );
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

/// A stage can be reused when its SPIR-V is at least as new as the source and every header the
/// previous compile recorded, and the depfile still covers the current source.
fn is_up_to_date(out_path: &Path, deps: Option<&[PathBuf]>, src_path: &Path) -> bool {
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
