//! Zero-dependency uncompressed RGBA PNG writer for automated visual inspection.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::core::error::EngineError;

const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

pub fn write_rgba_png(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), EngineError> {
    let expected = (width as usize) * (height as usize) * 4;
    if width == 0 || height == 0 || rgba.len() != expected {
        return Err(EngineError::InvalidConfig(format!(
            "invalid PNG buffer: {width}x{height}, got {} bytes (expected {expected})",
            rgba.len()
        )));
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| EngineError::Vulkan(format!("create screenshot dir failed: {e}")))?;
    }

    let file = File::create(path)
        .map_err(|e| EngineError::Vulkan(format!("create screenshot file failed: {e}")))?;
    let mut out = BufWriter::new(file);

    let write_err = |e: std::io::Error| EngineError::Vulkan(format!("write PNG failed: {e}"));

    out.write_all(PNG_SIGNATURE).map_err(write_err)?;

    // IHDR chunk (8-bit RGBA, non-interlaced).
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // color type RGBA
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_chunk(&mut out, b"IHDR", &ihdr).map_err(write_err)?;

    // Raw filtered scanlines (filter byte 0 per row).
    let stride = (width as usize) * 4;
    let mut raw = Vec::with_capacity((stride + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw.push(0u8);
        let row_start = y * stride;
        raw.extend_from_slice(&rgba[row_start..row_start + stride]);
    }

    let zlib = wrap_zlib_stored(&raw);
    write_chunk(&mut out, b"IDAT", &zlib).map_err(write_err)?;
    write_chunk(&mut out, b"IEND", &[]).map_err(write_err)?;
    out.flush().map_err(write_err)?;
    Ok(())
}

fn write_chunk<W: Write>(out: &mut W, tag: &[u8; 4], data: &[u8]) -> std::io::Result<()> {
    out.write_all(&(data.len() as u32).to_be_bytes())?;
    out.write_all(tag)?;
    out.write_all(data)?;
    let mut crc = crc32_update(0xFFFF_FFFF, tag);
    crc = crc32_update(crc, data);
    out.write_all(&(!crc).to_be_bytes())?;
    Ok(())
}

fn wrap_zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    out.push(0x78);
    out.push(0x01);

    let mut offset = 0usize;
    while offset < raw.len() {
        let len = (raw.len() - offset).min(65_535);
        let is_final = if offset + len == raw.len() { 1u8 } else { 0u8 };
        out.push(is_final);
        let len_u16 = len as u16;
        out.extend_from_slice(&len_u16.to_le_bytes());
        out.extend_from_slice(&(!len_u16).to_le_bytes());
        out.extend_from_slice(&raw[offset..offset + len]);
        offset += len;
    }

    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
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
}
