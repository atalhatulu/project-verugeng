//! Automated enforcement of one-way layer dependencies across `src/`.

use std::fs;
use std::path::{Path, PathBuf};

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).expect("read source directory");
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn assert_no_forbidden_imports(dir: &str, forbidden: &[&str]) {
    let mut files = Vec::new();
    collect_rs_files(Path::new(dir), &mut files);
    assert!(!files.is_empty(), "expected Rust files in {dir}");

    for file in files {
        let content = fs::read_to_string(&file).expect("read source file");
        for needle in forbidden {
            assert!(
                !content.contains(needle),
                "architecture violation in {}: forbidden reference `{needle}`",
                file.display()
            );
        }
    }
}

#[test]
fn core_layer_has_no_upper_or_platform_dependencies() {
    assert_no_forbidden_imports(
        "src/core",
        &[
            "crate::scene",
            "crate::gfx",
            "crate::app",
            "ash::",
            "winit::",
            "gpu_allocator::",
        ],
    );
}

#[test]
fn scene_layer_stays_gpu_and_app_independent() {
    assert_no_forbidden_imports(
        "src/scene",
        &[
            "crate::gfx",
            "crate::app",
            "ash::",
            "winit::",
            "gpu_allocator::",
        ],
    );
}

#[test]
fn gfx_layer_does_not_depend_on_app_layer() {
    assert_no_forbidden_imports("src/gfx", &["crate::app"]);
}

#[test]
fn sim_ref_layer_stays_gpu_and_app_independent() {
    assert_no_forbidden_imports(
        "src/sim_ref",
        &[
            "crate::gfx",
            "crate::app",
            "ash::",
            "winit::",
            "gpu_allocator::",
        ],
    );
}
