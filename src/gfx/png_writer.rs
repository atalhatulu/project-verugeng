//! Compressed RGBA PNG writer for automated visual inspection.
//!
//! Encoding goes through the `image` crate (already a dependency for texture
//! loading) instead of the previous hand-rolled `zlib` *stored* stream: a
//! 1920x1046 frame used to take ~8 MB on disk, which pushed `screenshots/` past
//! 2 GB for a few hundred frames.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};

use crate::core::error::EngineError;

#[cfg(test)]
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, EngineError> {
    let expected = (width as usize) * (height as usize) * 4;
    if width == 0 || height == 0 || rgba.len() != expected {
        return Err(EngineError::InvalidConfig(format!(
            "invalid PNG buffer: {width}x{height}, got {} bytes (expected {expected})",
            rgba.len()
        )));
    }

    let mut out = Vec::with_capacity(expected / 4);
    let encoder = PngEncoder::new_with_quality(
        &mut out,
        CompressionType::Best,
        FilterType::Adaptive,
    );
    encoder
        .write_image(rgba, width, height, ExtendedColorType::Rgba8)
        .map_err(|e| EngineError::Vulkan(format!("encode PNG failed: {e}")))?;
    Ok(out)
}

pub fn write_rgba_png(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), EngineError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| EngineError::Vulkan(format!("create screenshot dir failed: {e}")))?;
    }
    let png = encode_rgba_png(width, height, rgba)?;
    std::fs::write(path, png)
        .map_err(|e| EngineError::Vulkan(format!("write screenshot file failed: {e}")))?;
    Ok(())
}

/// Copies an encoded PNG image to the system clipboard on a background thread.
/// Uses `wl-copy` on Wayland and falls back to `xclip` on X11.
pub fn copy_png_to_clipboard(png_bytes: Vec<u8>) {
    std::thread::spawn(move || {
        let mut child = Command::new("wl-copy")
            .args(["--type", "image/png"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .or_else(|_| {
                Command::new("xclip")
                    .args(["-selection", "clipboard", "-t", "image/png"])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
            });

        match child.as_mut() {
            Ok(proc) => {
                if let Some(mut stdin) = proc.stdin.take()
                    && let Err(err) = stdin.write_all(&png_bytes)
                {
                    log::warn!("clipboard write failed: {err}");
                    return;
                }
                match proc.wait() {
                    Ok(status) if status.success() => {
                        log::info!("Screenshot copied to clipboard ({} bytes)", png_bytes.len());
                    }
                    Ok(status) => {
                        log::warn!("clipboard helper exited with status: {status}");
                    }
                    Err(err) => {
                        log::warn!("clipboard helper wait failed: {err}");
                    }
                }
            }
            Err(err) => {
                log::warn!("no clipboard tool available (install wl-copy or xclip): {err}");
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_valid_png_signature_for_2x2_image() {
        let path = std::env::temp_dir().join("verugeng_test_2x2.png");
        let rgba = [
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ];
        write_rgba_png(&path, 2, 2, &rgba).expect("write png");
        let bytes = std::fs::read(&path).expect("read png");
        let _ = std::fs::remove_file(&path);
        assert_eq!(&bytes[..8], PNG_SIGNATURE);
        assert!(bytes.len() > 40);
    }

    #[test]
    fn flat_image_encodes_much_smaller_than_raw() {
        let (w, h) = (256u32, 256u32);
        let raw = vec![0x80u8; (w * h * 4) as usize];
        let png = encode_rgba_png(w, h, &raw).expect("encode png");
        assert!(
            png.len() < raw.len() / 20,
            "expected compressed PNG well under raw size, got {} bytes for {} raw",
            png.len(),
            raw.len()
        );
    }

    #[test]
    fn rejects_mismatched_buffer() {
        let err = encode_rgba_png(4, 4, &[0u8; 8]);
        assert!(err.is_err());
    }
}
