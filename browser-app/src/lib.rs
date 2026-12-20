//! Production `WaterUI` 0.6.1 browser application built on `monel-waterui`.

pub mod omnibox;
pub mod state;
pub mod store;
pub mod ui;

use std::path::PathBuf;
use std::sync::Once;

use tracing_subscriber::EnvFilter;
use waterui::app::{App, AppMenuBar, Windows};
use waterui::prelude::*;

pub use omnibox::{SearchEngine, normalize_omnibox_input};
pub use state::{BrowserState, BrowserTab, ClosedTabRecord};
pub use store::{
    BookmarkEntry, BrowserSettings, BrowserStoreData, DownloadEntry, DownloadStatus, HistoryEntry,
    PersistedSandboxMode, StoreError, default_store_path,
};

/// Builds the `WaterUI` Monel browser application with default profile storage.
pub fn app(env: Environment) -> App<impl Windows, impl AppMenuBar> {
    let initial_url = std::env::var("MONEL_INITIAL_URL")
        .ok()
        .filter(|url| !url.trim().is_empty());
    app_with_options(env, default_store_path(), initial_url.as_deref())
}

/// Builds the `WaterUI` Monel browser application with an explicit profile store
/// path and optional initial URL.
pub fn app_with_options(
    mut env: Environment,
    store_path: PathBuf,
    initial_url: Option<&str>,
) -> App<impl Windows + use<>, impl AppMenuBar + use<>> {
    static TRACING_INIT: Once = Once::new();
    TRACING_INIT.call_once(|| {
        let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(true)
            .try_init();
    });

    let state = BrowserState::load_with_store(store_path, initial_url);

    let scheme = state
        .dark_mode
        .select(ColorScheme::Dark, ColorScheme::Light);
    env.insert(Theme::new().color_scheme(scheme));

    let window_state = state.clone();
    let menu_state = state.clone();

    App::new(env)
        .state(&state)
        .window(
            Window::new("Monel", move || ui::browser_window_content(&window_state))
                .state(&state.window_state)
                .default_size(waterui::layout::Size::new(1280.0, 840.0)),
        )
        .menu_bar(ui::browser_menu_bar(&menu_state))
        .on_terminate(|state: BrowserState| async move {
            state.persist();
        })
}
