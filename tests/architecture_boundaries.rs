//! Automated enforcement of one-way layer dependencies across `src/`.
//!
//! The scan ignores comments and string literals, so a doc comment that merely
//! *mentions* `crate::gfx` (or a log message quoting an identifier) no longer
//! fails the test, while real `use`/path references - including aliased ones
//! like `use crate::gfx as g;` - still do.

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

/// Removes line comments, (nested) block comments and plain/raw string literals.
/// Character literals are kept as-is; they cannot contain an import path.
fn strip_non_code(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if block_depth > 0 {
            if bytes[i..].starts_with(b"/*") {
                block_depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"*/") {
                block_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i..].starts_with(b"//") {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i..].starts_with(b"/*") {
            block_depth = 1;
            i += 2;
            continue;
        }
        // Raw string: r"..." / r#"..."# with any number of `#`.
        if b == b'r' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] == b'#' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                let hashes = j - i - 1;
                j += 1;
                loop {
                    if j >= bytes.len() {
                        break;
                    }
                    if bytes[j] == b'"' {
                        let mut k = j + 1;
                        let mut seen = 0;
                        while k < bytes.len() && bytes[k] == b'#' && seen < hashes {
                            seen += 1;
                            k += 1;
                        }
                        if seen == hashes {
                            j = k;
                            break;
                        }
                    }
                    j += 1;
                }
                out.push(' ');
                i = j;
                continue;
            }
        }
        if b == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push(' ');
            continue;
        }
        // Preserve UTF-8 characters whole.
        let ch_len = utf8_len(b);
        out.push_str(&src[i..i + ch_len]);
        i += ch_len;
    }
    out
}

fn utf8_len(first_byte: u8) -> usize {
    match first_byte {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        _ => 4,
    }
}

fn assert_no_forbidden_imports(dir: &str, forbidden: &[&str]) {
    let mut files = Vec::new();
    collect_rs_files(Path::new(dir), &mut files);
    assert!(!files.is_empty(), "expected Rust files in {dir}");

    for file in files {
        let content = fs::read_to_string(&file).expect("read source file");
        let code = strip_non_code(&content);
        for needle in forbidden {
            assert!(
                !code.contains(needle),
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

/// The render graph is the only frame path: the `VERUGENG_RENDER_GRAPH` escape hatch and the
/// legacy hand-barrier code behind it were deleted. This guard keeps them from coming back.
///
/// Unlike the layering tests above this one scans the raw file contents (the env var name
/// lived in a string literal), so a comment is enough to fail it.
#[test]
fn render_graph_escape_hatch_is_gone() {
    let mut files = Vec::new();
    collect_rs_files(Path::new("src"), &mut files);
    assert!(!files.is_empty(), "expected Rust files in src");
    for file in files {
        let content = fs::read_to_string(&file).expect("read source file");
        assert!(
            !content.contains("VERUGENG_RENDER_GRAPH"),
            "render-graph escape hatch reintroduced in {}: `VERUGENG_RENDER_GRAPH` must stay gone",
            file.display()
        );
    }
}

#[test]
fn strip_non_code_ignores_comments_and_strings() {
    let sample = r##"
// crate::gfx in a line comment
/* crate::app in a /* nested */ block comment */
const S: &str = "crate::scene::World";
const R: &str = r#"crate::gfx::Renderer"#;
use crate::gfx::Renderer; // real reference survives
"##;
    let code = strip_non_code(sample);
    assert!(!code.contains("crate::scene"));
    assert!(!code.contains("crate::app"));
    assert_eq!(code.matches("crate::gfx").count(), 1);
    assert!(code.contains("use crate::gfx::Renderer;"));
}
