use std::path::PathBuf;
use std::process::ExitCode;

use verugeng::app::run_bootstrap_check;
use verugeng::app::window_app::run_windowed;
use verugeng::core::config::EngineConfig;

fn main() -> ExitCode {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,calloop::loop_logic=error"),
    )
    .init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut config = EngineConfig::default();
    if let Some((w, h)) = parse_window_size(&args) {
        config.window.width = w;
        config.window.height = h;
    }
    if args.iter().any(|a| a == "--no-vsync") {
        config.window.vsync = false;
    }

    if args.iter().any(|a| a == "--bootstrap-only") {
        return match run_bootstrap_check(config) {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                log::error!("bootstrap failed: {err}");
                ExitCode::FAILURE
            }
        };
    }

    let smoke_frames = parse_smoke_frames(&args);
    let screenshot_path = parse_screenshot_path(&args);
    let initial_time_hours = parse_time_hours(&args);
    let camera_override = parse_camera_override(&args);
    let tree_lab = args.iter().any(|a| a == "--tree-lab");
    let enable_dof = args.iter().any(|a| a == "--dof");
    let walk_mode = args.iter().any(|a| a == "--walk");
    let no_crosshair = args.iter().any(|a| a == "--no-crosshair");
    let no_hud = args.iter().any(|a| a == "--no-hud");
    let no_lights = args.iter().any(|a| a == "--no-lights");
    let open_menu = args.iter().any(|a| a == "--menu" || a == "--open-menu");
    let open_editor = args.iter().any(|a| a == "--editor");
    let start_play = args.iter().any(|a| a == "--play" || a == "--game");
    let debug_view = parse_debug_view(&args);
    let raw_materials = args.iter().any(|a| a == "--raw-materials");
    let fix_triplanar = args.iter().any(|a| a == "--fix-triplanar");
    let fix_sky_sh = parse_fix_sky_sh(&args);
    let initial_season = parse_season(&args);
    let initial_weather = parse_weather(&args);
    let dump_heightmap_path = parse_dump_heightmap_path(&args);
    let terrain_variant = match parse_terrain_variant(&args) {
        Ok(v) => v,
        Err(err) => {
            log::error!("{err}");
            return ExitCode::FAILURE;
        }
    };
    match run_windowed(
        config,
        smoke_frames,
        screenshot_path,
        initial_time_hours,
        camera_override,
        tree_lab,
        enable_dof,
        walk_mode,
        no_crosshair,
        no_hud,
        no_lights,
        open_menu,
        open_editor,
        start_play,
        debug_view,
        raw_materials,
        fix_triplanar,
        fix_sky_sh,
        initial_season,
        initial_weather,
        dump_heightmap_path,
        terrain_variant,
    ) {
        Ok(outcome) => {
            log::info!(
                "Exited cleanly after {} frame(s) (validation: {} error(s), {} warning(s))",
                outcome.frames_rendered,
                outcome.validation_errors,
                outcome.validation_warnings
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            log::error!("engine failed: {err}");
            ExitCode::FAILURE
        }
    }
}

fn parse_fix_sky_sh(args: &[String]) -> bool {
    let mut enabled = true;
    for arg in args {
        if arg == "--fix-sky-sh" {
            enabled = true;
        } else if arg == "--no-fix-sky-sh" {
            enabled = false;
        }
    }
    enabled
}

/// Startup-only terrain shader variant: `--terrain-variant <name>` / `--terrain-variant=<name>`
/// wins over `VERUGENG_TERRAIN_VARIANT`; unset means the default variant (or compat when the
/// legacy flag switches are active, resolved in VulkanRenderer::new).
fn parse_terrain_variant(
    args: &[String],
) -> Result<Option<verugeng::gfx::terrain_variant_table::TerrainVariant>, String> {
    let mut cli_value: Option<&str> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--terrain-variant" {
            cli_value = iter.next().map(String::as_str);
        } else if let Some(rest) = arg.strip_prefix("--terrain-variant=") {
            cli_value = Some(rest);
        }
    }
    let env_value = std::env::var("VERUGENG_TERRAIN_VARIANT").ok();
    verugeng::gfx::terrain_variant_table::parse_requested_variant(cli_value, env_value.as_deref())
}

fn parse_debug_view(args: &[String]) -> Option<verugeng::scene::world::DebugViewMode> {
    use verugeng::scene::world::DebugViewMode;
    let mut iter = args.iter();
    let raw = loop {
        let arg = iter.next()?;
        if arg == "--debug-view" {
            break iter.next()?.as_str();
        }
        if let Some(rest) = arg.strip_prefix("--debug-view=") {
            break rest;
        }
    };
    match raw.to_ascii_lowercase().as_str() {
        "off" => Some(DebugViewMode::Off),
        "albedo" => Some(DebugViewMode::Albedo),
        "normal" => Some(DebugViewMode::Normal),
        "rough" | "roughness" => Some(DebugViewMode::Roughness),
        "ao" => Some(DebugViewMode::Ao),
        "wear" | "erosion" => Some(DebugViewMode::Wear),
        _ => None,
    }
}

fn parse_season(args: &[String]) -> Option<verugeng::scene::world::Season> {
    use verugeng::scene::world::Season;
    let mut iter = args.iter();
    let raw = loop {
        let arg = iter.next()?;
        if arg == "--season" {
            break iter.next()?.as_str();
        }
        if let Some(rest) = arg.strip_prefix("--season=") {
            break rest;
        }
    };
    match raw.to_ascii_lowercase().as_str() {
        "spring" => Some(Season::Spring),
        "summer" => Some(Season::Summer),
        "autumn" | "fall" => Some(Season::Autumn),
        "winter" => Some(Season::Winter),
        _ => None,
    }
}

fn parse_weather(args: &[String]) -> Option<verugeng::scene::world::WeatherPreset> {
    use verugeng::scene::world::WeatherPreset;
    let mut iter = args.iter();
    let raw = loop {
        let arg = iter.next()?;
        if arg == "--weather" {
            break iter.next()?.as_str();
        }
        if let Some(rest) = arg.strip_prefix("--weather=") {
            break rest;
        }
    };
    match raw.to_ascii_lowercase().as_str() {
        "clear" => Some(WeatherPreset::Clear),
        "rain" => Some(WeatherPreset::Rain),
        "snow" => Some(WeatherPreset::Snow),
        "storm" => Some(WeatherPreset::Storm),
        _ => None,
    }
}

fn parse_dump_heightmap_path(args: &[String]) -> Option<PathBuf> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--dump-heightmap" {
            return iter.next().map(PathBuf::from);
        }
        if let Some(rest) = arg.strip_prefix("--dump-heightmap=") {
            return Some(PathBuf::from(rest));
        }
    }
    None
}

fn parse_window_size(args: &[String]) -> Option<(u32, u32)> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let raw = if arg == "--size" {
            iter.next().map(String::as_str)
        } else {
            arg.strip_prefix("--size=")
        };
        if let Some(val) = raw
            && let Some((w_s, h_s)) = val.split_once('x')
            && let (Ok(w), Ok(h)) = (w_s.parse::<u32>(), h_s.parse::<u32>())
            && w >= 640
            && h >= 480
        {
            return Some((w, h));
        }
    }
    None
}

fn parse_smoke_frames(args: &[String]) -> Option<u32> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--smoke-frames" {
            return iter.next().and_then(|v| v.parse::<u32>().ok());
        }
        if let Some(rest) = arg.strip_prefix("--smoke-frames=") {
            return rest.parse::<u32>().ok();
        }
    }
    None
}

fn parse_screenshot_path(args: &[String]) -> Option<PathBuf> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--screenshot" {
            return iter.next().map(PathBuf::from);
        }
        if let Some(rest) = arg.strip_prefix("--screenshot=") {
            return Some(PathBuf::from(rest));
        }
    }
    None
}

fn parse_time_hours(args: &[String]) -> Option<f64> {
    let mut iter = args.iter();
    let raw = loop {
        let arg = iter.next()?;
        if arg == "--time" {
            break iter.next()?.as_str();
        }
        if let Some(rest) = arg.strip_prefix("--time=") {
            break rest;
        }
    };

    if let Some((hh_str, mm_str)) = raw.split_once(':') {
        let hh = hh_str.parse::<f64>().ok()?;
        let mm = mm_str.parse::<f64>().ok()?;
        if hh.is_finite() && mm.is_finite() && (0.0..60.0).contains(&mm) {
            return Some(hh + mm / 60.0);
        }
        return None;
    }

    let hours = raw.parse::<f64>().ok()?;
    hours.is_finite().then_some(hours)
}

fn parse_camera_override(args: &[String]) -> Option<([f32; 3], f32, f32)> {
    let mut iter = args.iter();
    let raw = loop {
        let arg = iter.next()?;
        if arg == "--cam" {
            break iter.next()?.as_str();
        }
        if let Some(rest) = arg.strip_prefix("--cam=") {
            break rest;
        }
    };

    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 5 {
        return None;
    }
    let vals: Vec<f32> = parts
        .iter()
        .map(|s| s.parse::<f32>().ok().filter(|v| v.is_finite()))
        .collect::<Option<Vec<f32>>>()?;

    Some(([vals[0], vals[1], vals[2]], vals[3], vals[4]))
}

#[cfg(test)]
mod tests {
    use super::{parse_camera_override, parse_terrain_variant, parse_time_hours};
    use verugeng::gfx::terrain_variant_table::TerrainVariant;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_terrain_variant_flag() {
        assert_eq!(
            parse_terrain_variant(&args(&["--terrain-variant=balanced"])),
            Ok(Some(TerrainVariant::Balanced))
        );
        assert_eq!(
            parse_terrain_variant(&args(&["--terrain-variant", "low"])),
            Ok(Some(TerrainVariant::Low))
        );
        assert_eq!(parse_terrain_variant(&args(&[])), Ok(None));
        assert!(parse_terrain_variant(&args(&["--terrain-variant=ultra"])).is_err());
    }

    #[test]
    fn parses_time_in_hhmm_and_decimal_formats() {
        assert_eq!(parse_time_hours(&args(&["--time=18:30"])), Some(18.5));
        assert_eq!(parse_time_hours(&args(&["--time", "00:00"])), Some(0.0));
        assert_eq!(parse_time_hours(&args(&["--time=7.5"])), Some(7.5));
        assert_eq!(parse_time_hours(&args(&["--time=18:60"])), None);
        assert_eq!(parse_time_hours(&args(&["--time=abc"])), None);
        assert_eq!(parse_time_hours(&args(&["--smoke-frames=10"])), None);
    }

    #[test]
    fn parses_camera_override() {
        assert_eq!(
            parse_camera_override(&args(&["--cam=1,2,3,45,-10"])),
            Some(([1.0, 2.0, 3.0], 45.0, -10.0))
        );
        assert_eq!(
            parse_camera_override(&args(&["--cam", "1,2,3,45,-10"])),
            Some(([1.0, 2.0, 3.0], 45.0, -10.0))
        );
        assert_eq!(parse_camera_override(&args(&["--cam=1,2,3,45"])), None);
        assert_eq!(parse_camera_override(&args(&["--cam=1,2,3,45,NaN"])), None);
        assert_eq!(parse_camera_override(&args(&["--cam=a,2,3,45,-10"])), None);
        assert_eq!(parse_camera_override(&args(&["--smoke-frames=10"])), None);
    }
}
