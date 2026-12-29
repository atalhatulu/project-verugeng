use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders");

    let shader_root = Path::new("shaders");
    if !shader_root.exists() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let spv_root = out_dir.join("shaders");

    let mut stage_files = Vec::new();
    collect_shader_stages(shader_root, &mut stage_files);
    stage_files.sort();

    for src_path in stage_files {
        let rel = src_path
            .strip_prefix(shader_root)
            .expect("shader path must be under shaders/");
        let mut out_path = spv_root.join(rel);
        let file_name = out_path
            .file_name()
            .and_then(|n| n.to_str())
            .expect("valid shader filename");
        out_path.set_file_name(format!("{file_name}.spv"));

        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).expect("create shader output directory");
        }

        let output = Command::new("glslc")
            .arg("--target-env=vulkan1.3")
            .arg("-I")
            .arg("shaders/common")
            .arg("-O")
            .arg(&src_path)
            .arg("-o")
            .arg(&out_path)
            .output()
            .expect("failed to execute glslc; ensure shaderc is installed");

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            panic!("glslc failed compiling {}:\n{}", src_path.display(), stderr);
        }
    }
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
