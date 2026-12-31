//! Minimal glTF 2.0 / GLB loader for static mesh experiments (positions, normals, UVs, base color).

use std::path::Path;

use bytemuck::{Pod, Zeroable};

use crate::core::error::EngineError;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GltfVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

pub struct GltfPrimitiveData {
    pub vertices: Vec<GltfVertex>,
    pub indices: Vec<u32>,
    pub material_index: usize,
}

pub struct GltfMaterialData {
    pub name: String,
    pub base_color_factor: [f32; 4],
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub base_color_rgba: Vec<u8>,
    pub tex_width: u32,
    pub tex_height: u32,
}

pub struct GltfModelData {
    pub primitives: Vec<GltfPrimitiveData>,
    pub materials: Vec<GltfMaterialData>,
    pub min_bounds: [f32; 3],
    pub max_bounds: [f32; 3],
    pub triangle_count: u32,
}

impl GltfModelData {
    pub fn height(&self) -> f32 {
        (self.max_bounds[1] - self.min_bounds[1]).max(1e-4)
    }
}

/// Loads a `.gltf` or `.glb` file. When `node_index` is `Some(i)`, loads only that single node.
pub fn load_gltf_node(
    path: &Path,
    node_index: Option<usize>,
) -> Result<GltfModelData, EngineError> {
    let (doc, buffers, images) = gltf::import(path)
        .map_err(|e| EngineError::Vulkan(format!("glTF import {}: {e}", path.display())))?;

    let mut materials = Vec::with_capacity(doc.materials().len().max(1));
    for mat in doc.materials() {
        let pbr = mat.pbr_metallic_roughness();
        let base_color_factor = pbr.base_color_factor();
        let alpha_cutoff = match mat.alpha_mode() {
            gltf::material::AlphaMode::Mask => mat.alpha_cutoff().unwrap_or(0.5),
            _ => 0.0,
        };
        let (base_color_rgba, tex_width, tex_height) = if let Some(info) = pbr.base_color_texture()
        {
            let img_idx = info.texture().source().index();
            if let Some(img) = images.get(img_idx) {
                image_data_to_rgba8(img)
            } else {
                (vec![255, 255, 255, 255], 1, 1)
            }
        } else {
            (vec![255, 255, 255, 255], 1, 1)
        };

        materials.push(GltfMaterialData {
            name: mat.name().unwrap_or("unnamed").to_string(),
            base_color_factor,
            alpha_cutoff,
            double_sided: mat.double_sided(),
            base_color_rgba,
            tex_width,
            tex_height,
        });
    }
    if materials.is_empty() {
        materials.push(GltfMaterialData {
            name: "default".to_string(),
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            alpha_cutoff: 0.0,
            double_sided: true,
            base_color_rgba: vec![255, 255, 255, 255],
            tex_width: 1,
            tex_height: 1,
        });
    }

    let mut primitives = Vec::new();
    let mut min_b = [f32::MAX; 3];
    let mut max_b = [f32::MIN; 3];
    let mut triangle_count: u32 = 0;

    let nodes: Vec<gltf::Node<'_>> = match node_index {
        Some(idx) => doc.nodes().nth(idx).into_iter().collect(),
        None => doc.nodes().filter(|n| n.mesh().is_some()).collect(),
    };
    if nodes.is_empty() {
        return Err(EngineError::Vulkan(format!(
            "glTF {} has no matching mesh node for index {:?}",
            path.display(),
            node_index
        )));
    }

    for node in nodes {
        let Some(mesh) = node.mesh() else {
            continue;
        };
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|buf| Some(&buffers[buf.index()]));
            let positions: Vec<[f32; 3]> = match reader.read_positions() {
                Some(it) => it.collect(),
                None => continue,
            };
            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
            let indices: Vec<u32> = reader
                .read_indices()
                .map(|it| it.into_u32().collect())
                .unwrap_or_else(|| (0..positions.len() as u32).collect());

            let mut vertices = Vec::with_capacity(positions.len());
            for i in 0..positions.len() {
                let p = positions[i];
                for c in 0..3 {
                    min_b[c] = min_b[c].min(p[c]);
                    max_b[c] = max_b[c].max(p[c]);
                }
                vertices.push(GltfVertex {
                    pos: p,
                    normal: normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                    uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                });
            }

            triangle_count += (indices.len() / 3) as u32;
            let mat_idx = prim.material().index().unwrap_or(0);
            primitives.push(GltfPrimitiveData {
                vertices,
                indices,
                material_index: mat_idx,
            });
        }
    }

    if primitives.is_empty() {
        return Err(EngineError::Vulkan(format!(
            "glTF {} yielded 0 triangle primitives",
            path.display()
        )));
    }

    let raw_h = (max_b[1] - min_b[1]).max(0.0);
    log::info!(
        "Loaded glTF {} (node={:?}): {} prim(s), {} mat(s), {} tris, raw_height={:.3}m, bbox_y=[{:.3}, {:.3}]",
        path.display(),
        node_index,
        primitives.len(),
        materials.len(),
        triangle_count,
        raw_h,
        min_b[1],
        max_b[1],
    );

    Ok(GltfModelData {
        primitives,
        materials,
        min_bounds: min_b,
        max_bounds: max_b,
        triangle_count,
    })
}

fn image_data_to_rgba8(img: &gltf::image::Data) -> (Vec<u8>, u32, u32) {
    let w = img.width;
    let h = img.height;
    let px = (w * h) as usize;
    let rgba = match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => {
            let mut out = Vec::with_capacity(px * 4);
            for chunk in img.pixels.chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        gltf::image::Format::R8G8 => {
            let mut out = Vec::with_capacity(px * 4);
            for chunk in img.pixels.chunks_exact(2) {
                out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
            out
        }
        gltf::image::Format::R8 => {
            let mut out = Vec::with_capacity(px * 4);
            for &v in &img.pixels {
                out.extend_from_slice(&[v, v, v, 255]);
            }
            out
        }
        _ => vec![255; px * 4],
    };
    (rgba, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_fir_sapling_node0_exact_tris_when_present() {
        let p = Path::new("assets/models/fir_sapling/fir_sapling_1k.gltf");
        if !p.exists() {
            return;
        }
        let model = load_gltf_node(p, Some(0)).expect("fir_sapling_1k.gltf should load");
        assert_eq!(model.triangle_count, 157_402);
        let h = model.height();
        assert!((1.2..=1.4).contains(&h), "unexpected height: {h}");
    }
}
