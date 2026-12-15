//! Runnable binary entry point for the `WaterUI` Monel browser app.

use std::path::PathBuf;
use std::process::ExitCode;

use monel_browser_app::{app_with_options, default_store_path};
use tracing::info;
use tracing_subscriber::EnvFilter;
use waterui::Environment;

fn main() -> ExitCode {
    init_tracing();

    let mut initial_url: Option<String> = None;
    let mut store_path: PathBuf = default_store_path();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--store" => {
                if let Some(path) = args.next() {
                    store_path = PathBuf::from(path);
                }
            }
            "--url" => {
                initial_url = args.next();
            }
            other if !other.starts_with('-') && initial_url.is_none() => {
                initial_url = Some(other.to_owned());
            }
            _ => {}
        }
    }

    let env = Environment::new();
    let _app = app_with_options(env, store_path.clone(), initial_url.as_deref());
    info!(
        store = %store_path.display(),
        initial_url = initial_url.as_deref().unwrap_or("monel://newtab"),
        "initialized Monel WaterUI App (launch full window via `water run`)"
    );
    ExitCode::SUCCESS
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}
