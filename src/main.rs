use std::process::ExitCode;

use verugeng::app::run_bootstrap_check;
use verugeng::app::window_app::run_windowed;
use verugeng::core::config::EngineConfig;

fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let config = EngineConfig::default();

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
    match run_windowed(config, smoke_frames) {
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
