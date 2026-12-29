use std::process::ExitCode;

use verugeng::app::run_bootstrap_check;
use verugeng::core::config::EngineConfig;

fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    match run_bootstrap_check(EngineConfig::default()) {
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            log::error!("bootstrap failed: {err}");
            ExitCode::FAILURE
        }
    }
}
