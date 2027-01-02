//! Terrain fragment shader variant table (`shaders/terrain/clipmap.variants`).
//!
//! Pure std (no crate imports) so `build.rs` can `#[path]`-include the exact same parser
//! the library uses: the build script, `TerrainSystem` pipeline creation and the shader
//! hot-reload path all agree on one source of truth.

/// The four fragment shader variants from docs/TERRAIN_VARIANTS_PLAN.md.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerrainVariant {
    Default,
    Balanced,
    Low,
    Compat,
}

impl TerrainVariant {
    pub const ALL: [TerrainVariant; 4] = [
        TerrainVariant::Default,
        TerrainVariant::Balanced,
        TerrainVariant::Low,
        TerrainVariant::Compat,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            TerrainVariant::Default => "default",
            TerrainVariant::Balanced => "balanced",
            TerrainVariant::Low => "low",
            TerrainVariant::Compat => "compat",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "default" => Some(TerrainVariant::Default),
            "balanced" => Some(TerrainVariant::Balanced),
            "low" => Some(TerrainVariant::Low),
            "compat" => Some(TerrainVariant::Compat),
            _ => None,
        }
    }
}

/// Every define key the shader understands, with the `#ifndef` default used when a row
/// does not override it. Order is the table's canonical define order.
pub const SHADER_DEFINE_DEFAULTS: &[(&str, &str)] = &[
    ("TERRAIN_USE_RUNTIME_FLAGS", "1"),
    ("TERRAIN_FIX_TRIPLANAR", "0"),
    ("TERRAIN_RAW_MAT", "0"),
    ("TERRAIN_FIX_SKY_SH", "1"),
    ("TERRAIN_HEX_MODE", "2"),
    ("TERRAIN_MACRO_AXES", "3"),
    ("TERRAIN_LOW_ANISO", "0"),
    ("TERRAIN_POM", "1"),
    ("TERRAIN_MACRO_ROCK", "1"),
    ("TERRAIN_PCSS", "1"),
    ("TERRAIN_HORIZON_TAPS", "12"),
    ("TERRAIN_SEASONS", "1"),
    ("TERRAIN_UNDERWATER", "1"),
    ("TERRAIN_POINT_LIGHTS", "1"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantRow {
    pub name: String,
    /// Raw `KEY=VALUE` define strings from the table row, in file order.
    pub defines: Vec<String>,
}

/// Parses the variant table: blank lines and `#` comments are ignored, every other line is
/// `<name> <KEY=VALUE>...`. Rejects duplicate names, unknown define keys, duplicate keys
/// and non-integer values so a typo fails `cargo test` instead of at runtime.
pub fn parse_variant_table(text: &str) -> Result<Vec<VariantRow>, String> {
    let mut rows: Vec<VariantRow> = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let name = parts
            .next()
            .ok_or_else(|| format!("line {line_no}: missing variant name"))?
            .to_string();
        if !name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        {
            return Err(format!(
                "line {line_no}: invalid variant name `{name}` (lowercase/ascii/digits/_ only)"
            ));
        }
        if rows.iter().any(|row| row.name == name) {
            return Err(format!("line {line_no}: duplicate variant `{name}`"));
        }
        let mut defines: Vec<String> = Vec::new();
        let mut seen_keys: Vec<String> = Vec::new();
        for token in parts {
            let Some((key, value)) = token.split_once('=') else {
                return Err(format!(
                    "line {line_no}: define `{token}` must be KEY=VALUE"
                ));
            };
            if !SHADER_DEFINE_DEFAULTS.iter().any(|(k, _)| *k == key) {
                return Err(format!("line {line_no}: unknown define key `{key}`"));
            }
            if seen_keys.iter().any(|k| k == key) {
                return Err(format!("line {line_no}: duplicate define key `{key}`"));
            }
            if value.is_empty() || value.parse::<i32>().is_err() {
                return Err(format!(
                    "line {line_no}: define `{key}` has non-integer value `{value}`"
                ));
            }
            seen_keys.push(key.to_string());
            defines.push(token.to_string());
        }
        if defines.is_empty() {
            return Err(format!(
                "line {line_no}: variant `{name}` has an empty define set"
            ));
        }
        rows.push(VariantRow { name, defines });
    }
    if rows.is_empty() {
        return Err("variant table is empty".to_string());
    }
    Ok(rows)
}

/// Resolves the full define set for `name`: the row's overrides merged over the shader's
/// `#ifndef` defaults, in canonical key order. Every variant therefore has a complete set.
pub fn effective_defines(text: &str, name: &str) -> Result<Vec<String>, String> {
    let rows = parse_variant_table(text)?;
    let row = rows
        .iter()
        .find(|row| row.name == name)
        .ok_or_else(|| format!("variant `{name}` missing from table"))?;
    let mut resolved: Vec<String> = Vec::with_capacity(SHADER_DEFINE_DEFAULTS.len());
    for (key, default) in SHADER_DEFINE_DEFAULTS {
        let value = row
            .defines
            .iter()
            .find_map(|d| d.split_once('=').filter(|(k, _)| k == key).map(|(_, v)| v))
            .unwrap_or(default);
        resolved.push(format!("{key}={value}"));
    }
    Ok(resolved)
}

/// Startup selection (docs §2 plumbing item 2): the compat path is mandatory when any of
/// `--raw-materials`, `--fix-triplanar` or `--no-fix-sky-sh` is active, otherwise the
/// requested preset (default preset when none was passed). Runtime debug views never
/// change the variant.
pub fn select_variant(
    raw_materials: bool,
    fix_triplanar: bool,
    fix_sky_sh: bool,
    requested: Option<TerrainVariant>,
) -> TerrainVariant {
    if raw_materials || fix_triplanar || !fix_sky_sh {
        TerrainVariant::Compat
    } else {
        requested.unwrap_or(TerrainVariant::Default)
    }
}

/// CLI/env resolution for `--terrain-variant`: an explicit CLI value wins over
/// `VERUGENG_TERRAIN_VARIANT`; an unknown non-empty value is an error.
pub fn parse_requested_variant(
    cli_value: Option<&str>,
    env_value: Option<&str>,
) -> Result<Option<TerrainVariant>, String> {
    let raw = cli_value
        .filter(|v| !v.trim().is_empty())
        .or_else(|| env_value.filter(|v| !v.trim().is_empty()));
    match raw {
        None => Ok(None),
        Some(value) => TerrainVariant::parse(value.trim())
            .map(Some)
            .ok_or_else(|| {
                format!("unknown terrain variant `{value}` (expected default|balanced|low|compat)")
            }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLE: &str = include_str!("../../shaders/terrain/clipmap.variants");

    #[test]
    fn variant_table_parses_and_matches_the_plan() {
        let rows = parse_variant_table(TABLE).expect("variant table parses");
        let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, ["default", "balanced", "low", "compat"]);

        let lookup = |name: &str, key: &str| -> String {
            effective_defines(TABLE, name)
                .unwrap()
                .into_iter()
                .filter_map(|d| {
                    d.split_once('=')
                        .map(|(k, v)| (k.to_string(), v.to_string()))
                })
                .find(|(k, _)| k == key)
                .map(|(_, v)| v)
                .unwrap_or_else(|| panic!("{name} missing {key}"))
        };

        for variant in ["default", "balanced", "low"] {
            assert_eq!(lookup(variant, "TERRAIN_USE_RUNTIME_FLAGS"), "0");
            assert_eq!(lookup(variant, "TERRAIN_FIX_TRIPLANAR"), "0");
            assert_eq!(lookup(variant, "TERRAIN_RAW_MAT"), "0");
            assert_eq!(lookup(variant, "TERRAIN_FIX_SKY_SH"), "1");
        }
        assert_eq!(lookup("default", "TERRAIN_HEX_MODE"), "2");
        assert_eq!(lookup("default", "TERRAIN_MACRO_AXES"), "3");
        assert_eq!(lookup("default", "TERRAIN_LOW_ANISO"), "0");
        assert_eq!(lookup("default", "TERRAIN_POM"), "1");

        assert_eq!(lookup("balanced", "TERRAIN_HEX_MODE"), "1");
        assert_eq!(lookup("balanced", "TERRAIN_MACRO_AXES"), "2");
        assert_eq!(lookup("balanced", "TERRAIN_LOW_ANISO"), "1");
        assert_eq!(lookup("balanced", "TERRAIN_POM"), "1");

        assert_eq!(lookup("low", "TERRAIN_HEX_MODE"), "0");
        assert_eq!(lookup("low", "TERRAIN_POM"), "0");
        assert_eq!(lookup("low", "TERRAIN_MACRO_ROCK"), "0");
        assert_eq!(lookup("low", "TERRAIN_PCSS"), "0");
        assert_eq!(lookup("low", "TERRAIN_HORIZON_TAPS"), "6");
        assert_eq!(lookup("low", "TERRAIN_SEASONS"), "0");
        assert_eq!(lookup("low", "TERRAIN_UNDERWATER"), "0");
        assert_eq!(lookup("low", "TERRAIN_POINT_LIGHTS"), "0");
        assert_eq!(lookup("low", "TERRAIN_LOW_ANISO"), "1");

        assert_eq!(lookup("compat", "TERRAIN_USE_RUNTIME_FLAGS"), "1");
    }

    #[test]
    fn every_variant_has_a_complete_define_set() {
        let rows = parse_variant_table(TABLE).expect("variant table parses");
        for row in &rows {
            let resolved = effective_defines(TABLE, &row.name).expect("row resolves");
            assert_eq!(
                resolved.len(),
                SHADER_DEFINE_DEFAULTS.len(),
                "{} must resolve every known define",
                row.name
            );
            for (key, default) in SHADER_DEFINE_DEFAULTS {
                let value = resolved
                    .iter()
                    .filter_map(|d| d.split_once('='))
                    .find(|(k, _)| k == key);
                assert!(
                    value.is_some(),
                    "{} missing resolved define {key} (default {default})",
                    row.name
                );
            }
        }
    }

    #[test]
    fn variant_table_rejects_bad_rows() {
        assert!(parse_variant_table("Default TERRAIN_POM=1\n").is_err());
        assert!(parse_variant_table("default TERRAIN_POM=1\n").is_ok());
        assert!(parse_variant_table("default BOGUS_KEY=1\n").is_err());
        assert!(parse_variant_table("default TERRAIN_POM\n").is_err());
        assert!(parse_variant_table("default TERRAIN_POM=x\n").is_err());
        assert!(parse_variant_table("default TERRAIN_POM=1\ndefault TERRAIN_POM=0\n").is_err());
        assert!(parse_variant_table("default TERRAIN_POM=1 TERRAIN_POM=0\n").is_err());
        assert!(parse_variant_table("# only a comment\n").is_err());
        assert!(parse_variant_table("default\n").is_err());
    }

    #[test]
    fn flag_selection_maps_to_variants() {
        assert_eq!(
            select_variant(false, false, true, None),
            TerrainVariant::Default
        );
        assert_eq!(
            select_variant(false, false, true, Some(TerrainVariant::Balanced)),
            TerrainVariant::Balanced
        );
        assert_eq!(
            select_variant(false, false, true, Some(TerrainVariant::Low)),
            TerrainVariant::Low
        );
        assert_eq!(
            select_variant(true, false, true, Some(TerrainVariant::Low)),
            TerrainVariant::Compat
        );
        assert_eq!(
            select_variant(false, true, true, Some(TerrainVariant::Balanced)),
            TerrainVariant::Compat
        );
        assert_eq!(
            select_variant(false, false, false, Some(TerrainVariant::Default)),
            TerrainVariant::Compat
        );
    }

    #[test]
    fn cli_and_env_variant_resolution() {
        assert_eq!(parse_requested_variant(None, None), Ok(None));
        assert_eq!(
            parse_requested_variant(Some("balanced"), None),
            Ok(Some(TerrainVariant::Balanced))
        );
        assert_eq!(
            parse_requested_variant(Some("low"), Some("compat")),
            Ok(Some(TerrainVariant::Low))
        );
        assert_eq!(
            parse_requested_variant(None, Some("compat")),
            Ok(Some(TerrainVariant::Compat))
        );
        assert_eq!(
            parse_requested_variant(Some(""), Some("low")),
            Ok(Some(TerrainVariant::Low))
        );
        assert!(parse_requested_variant(Some("ultra"), None).is_err());
        assert!(parse_requested_variant(None, Some("ultra")).is_err());
    }
}
