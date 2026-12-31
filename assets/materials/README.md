# Custom PBR Material Overrides

Place PNG or JPEG texture maps inside any of the 8 layer folders below to override the startup procedural `bake_pbr.comp` materials. Missing maps automatically fall back to the GPU procedural baker (and layers with only Albedo + Height still receive GPU Scharr normals and 16-ray AO).

## Layer Folders

- `0_granite/` — Fractured Nordic granite
- `1_tundra/` — Alpine tundra turf
- `2_scree/` — Shoreline shingle & talus scree
- `3_bark/` — Scaly spruce bark
- `4_forest_floor/` — Conifer forest floor (fallen needles & twigs)
- `5_snow/` — Wind-sculpted alpine snow & glacier
- `6_slate/` — Wet coastal slate
- `7_heather/` — Alpine heather & dry sedge

## Accepted Filenames (case-insensitive, `.png` / `.jpg` / `.jpeg`)

- **Albedo:** `albedo`, `basecolor`, `base_color`, `color`, `diffuse`, `diff`
- **Height:** `height`, `displacement`, `disp`, `bump`
- **Normal:** `normal_gl`, `nor_gl`, `normalmap`, `normal_dx`, `nor_dx`, `normal` (`flip_y = true` automatically when stem contains `dx` or `directx`)
- **AO:** `ambient_occlusion`, `ambientocclusion`, `occlusion`, `ao`
- **Roughness:** `roughness`, `rough`

All textures are automatically resized to `1024x1024` (triangle filter) with 11 mip levels generated at startup.
