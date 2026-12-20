//! Integration tests for `monel-browser-app`: omnibox normalization,
//! multi-tab lifecycle, crash isolation, and persistent JSON store round-trip.

use std::sync::Arc;
use std::time::Duration;

use monel_browser_app::{
    BrowserState, BrowserStoreData, DownloadStatus, SearchEngine, app_with_options,
    normalize_omnibox_input,
};
use monel_waterui::{EngineStatus, LocalSceneBackend, MonelProxy, MonelView, SandboxMode};
use tempfile::tempdir;
use tokio::time::timeout;
use waterui::prelude::*;
use waterui::window::WindowState;

#[test]
fn omnibox_normalizes_urls_localhost_bare_domains_and_search_queries() {
    assert_eq!(
        normalize_omnibox_input("", SearchEngine::Google, ""),
        "monel://newtab"
    );
    assert_eq!(
        normalize_omnibox_input("   ", SearchEngine::Google, ""),
        "monel://newtab"
    );
    assert_eq!(
        normalize_omnibox_input("https://github.com/lexoliu/monel", SearchEngine::Google, ""),
        "https://github.com/lexoliu/monel"
    );
    assert_eq!(
        normalize_omnibox_input("http://example.com", SearchEngine::Google, ""),
        "http://example.com/"
    );
    assert_eq!(
        normalize_omnibox_input("github.com", SearchEngine::Google, ""),
        "https://github.com/"
    );
    assert_eq!(
        normalize_omnibox_input("docs.rs/waterui", SearchEngine::Google, ""),
        "https://docs.rs/waterui"
    );
    assert_eq!(
        normalize_omnibox_input("localhost:3000/api", SearchEngine::Google, ""),
        "http://localhost:3000/api"
    );
    assert_eq!(
        normalize_omnibox_input("127.0.0.1:8080", SearchEngine::Google, ""),
        "http://127.0.0.1:8080/"
    );
    assert_eq!(
        normalize_omnibox_input("[::1]:9000", SearchEngine::Google, ""),
        "http://[::1]:9000/"
    );
    assert_eq!(
        normalize_omnibox_input("rust wgpu cherenkov", SearchEngine::Google, ""),
        "https://www.google.com/search?q=rust+wgpu+cherenkov"
    );
    assert_eq!(
        normalize_omnibox_input("weather", SearchEngine::DuckDuckGo, ""),
        "https://duckduckgo.com/?q=weather"
    );
    assert_eq!(
        normalize_omnibox_input("monel browser", SearchEngine::Kagi, ""),
        "https://kagi.com/search?q=monel+browser"
    );
    assert_eq!(
        normalize_omnibox_input(
            "waterui",
            SearchEngine::Custom,
            "https://search.internal/?term={query}"
        ),
        "https://search.internal/?term=waterui"
    );
}

#[test]
fn tab_lifecycle_open_switch_pin_duplicate_close_and_reopen() {
    let dir = tempdir().expect("tempdir");
    let store_path = dir.path().join("browser_state.json");
    let state = BrowserState::load_with_store_local(store_path, Some("https://example.com/"));

    assert_eq!(state.tabs.len(), 1);
    let first_id = state.active_tab_id.snapshot();
    assert_eq!(state.active_url.snapshot().as_str(), "https://example.com/");

    let second_id = state.new_tab(Some("https://github.com/"));
    assert_eq!(state.tabs.len(), 2);
    assert_eq!(state.active_tab_id.snapshot(), second_id);
    assert_eq!(state.active_url.snapshot().as_str(), "https://github.com/");

    // Pinning the second tab moves it before the unpinned first tab.
    state.toggle_pin_tab(second_id);
    assert_eq!(state.tabs.id(0), Some(second_id));
    assert_eq!(state.tabs.id(1), Some(first_id));

    // Duplicate the pinned tab.
    let dup_id = state.duplicate_tab(second_id).expect("duplicated tab id");
    assert_eq!(state.tabs.len(), 3);
    assert_eq!(state.active_tab_id.snapshot(), dup_id);

    // Close the pinned tab, then reopen it via Cmd/Ctrl+Shift+T.
    state.close_tab(second_id);
    assert_eq!(state.tabs.len(), 2);

    let reopened_id = state.reopen_closed_tab().expect("reopened closed tab");
    assert_eq!(state.tabs.len(), 3);
    let reopened_idx = state
        .tabs
        .position(&reopened_id)
        .expect("reopened tab index");
    let reopened_tab = state.tabs.get(reopened_idx).expect("reopened tab");
    assert_eq!(
        reopened_tab.proxy.url().snapshot().as_str(),
        "https://github.com/"
    );
    assert!(reopened_tab.is_pinned.snapshot());

    // Closing every tab closes the window instead of spawning a replacement.
    state.close_tab(reopened_id);
    state.close_tab(dup_id);
    state.close_tab(first_id);
    assert_eq!(state.tabs.len(), 0);
    assert!(state.active_tab().is_none());
    assert_eq!(state.window_state.snapshot(), WindowState::Closed);
}

#[test]
fn closing_the_last_tab_closes_the_window_without_a_replacement() {
    let dir = tempdir().expect("tempdir");
    let store_path = dir.path().join("tabs.json");
    let state = BrowserState::load_with_store_local(store_path, Some("monel://newtab"));

    // The browser starts on the New Tab page.
    assert_eq!(state.tabs.len(), 1);
    let start_id = state.active_tab_id.snapshot();

    let background = state.new_tab(Some("https://example.com/"));
    let current = state.new_tab(Some("https://example.org/"));

    // Closing a background tab keeps the active web page and the window open.
    state.close_tab(background);
    assert_eq!(state.tabs.len(), 2);
    assert_eq!(state.active_tab_id.snapshot(), current);
    assert_eq!(state.window_state.snapshot(), WindowState::Normal);

    // An active close with an adjacent survivor falls back to the start page.
    state.close_active_tab();
    assert_eq!(state.tabs.len(), 1);
    assert_eq!(state.active_tab_id.snapshot(), start_id);
    assert_eq!(state.active_url.snapshot().as_str(), "monel://newtab");
    assert_eq!(state.window_state.snapshot(), WindowState::Normal);

    // Closing the last start-page tab writes Closed; no replacement spawns.
    state.close_active_tab();
    assert_eq!(state.tabs.len(), 0);
    assert!(state.active_tab().is_none());
    assert_eq!(state.window_state.snapshot(), WindowState::Closed);
}

#[test]
fn tab_crash_is_isolated_to_that_tab_and_recovers() {
    let dir = tempdir().expect("tempdir");
    let store_path = dir.path().join("browser_state.json");
    let state = BrowserState::load_with_store_local(store_path, Some("https://healthy.example/"));

    let crashed_backend = Arc::new(LocalSceneBackend::new());
    let (surface, proxy) = MonelView::open("https://tab2.example/")
        .shared_backend(Arc::clone(&crashed_backend) as Arc<dyn monel_waterui::MonelEngineBackend>)
        .build_parts();
    let crashed_tab = monel_browser_app::BrowserTab {
        id: 9001,
        proxy,
        surface,
        is_pinned: Binding::bool(false),
    };
    let mut tabs = state.tabs.clone();
    tabs.push(crashed_tab);
    state.switch_tab(9001);

    crashed_backend.simulate_crash("WebContent process exited with signal 11");
    if let Some(p) = state.active_proxy() {
        p.pump_updates();
        assert_eq!(
            p.engine_status().snapshot(),
            EngineStatus::Crashed(Str::from_static("WebContent process exited with signal 11"))
        );
    }
    state.sync_active_tab_signals();
    assert!(state.active_is_crashed.snapshot());

    // Healthy tab 1 remains completely unaffected.
    let first_tab = state.tabs.get(0).expect("first tab");
    assert_eq!(
        first_tab.proxy.engine_status().snapshot(),
        EngineStatus::Running
    );
    assert!(!first_tab.is_crashed().snapshot());

    // Recover crashed tab.
    state.active_proxy().expect("active proxy").restart_engine();
    state.sync_active_tab_signals();
    assert!(!state.active_is_crashed.snapshot());
    assert_eq!(
        state
            .active_proxy()
            .expect("active proxy")
            .engine_status()
            .snapshot(),
        EngineStatus::Running
    );
}

#[test]
fn bookmarks_history_downloads_and_settings_persist_round_trip() {
    let dir = tempdir().expect("tempdir");
    let store_path = dir.path().join("profile").join("browser_state.json");

    {
        let state = BrowserState::load_with_store_local(
            store_path.clone(),
            Some("https://docs.rs/waterui"),
        );
        state.toggle_bookmark_active();
        state.record_history("https://docs.rs/waterui", "Docs.rs WaterUI");
        let _ = state.add_download(
            "monel-linux.tar.zst",
            "https://releases.monel.dev/monel-linux.tar.zst",
            1024,
            1024,
            DownloadStatus::Completed,
            "/tmp/monel-linux.tar.zst",
        );
        state.search_engine.set(SearchEngine::Kagi);
        state.sandbox_mode.set(SandboxMode::SharedEngine);
        state.homepage.set(Str::from_static("https://github.com/"));
        state.dark_mode.set(false);
        state.apply_zoom_from_settings(1.5);
    }

    let reloaded = BrowserStoreData::load_from(&store_path).expect("reload store json");
    assert!(
        reloaded
            .bookmarks
            .iter()
            .any(|b| b.url == "https://docs.rs/waterui")
    );
    assert!(
        reloaded
            .history
            .iter()
            .any(|h| h.url == "https://docs.rs/waterui" && h.title == "Docs.rs WaterUI")
    );
    assert_eq!(reloaded.downloads.len(), 1);
    assert_eq!(reloaded.downloads[0].file_name, "monel-linux.tar.zst");
    assert_eq!(reloaded.settings.search_engine, SearchEngine::Kagi);
    assert_eq!(reloaded.settings.homepage, "https://github.com/");
    assert_eq!(reloaded.settings.dark_mode, Some(false));
    assert!((reloaded.settings.default_zoom - 1.5).abs() < 1e-4);

    let state2 = BrowserState::load_with_store_local(store_path.clone(), None);
    assert_eq!(state2.search_engine.snapshot(), SearchEngine::Kagi);
    assert_eq!(state2.sandbox_mode.snapshot(), SandboxMode::SharedEngine);
    assert!(!state2.dark_mode.snapshot());
    state2.clear_browsing_data();

    let after_clear = BrowserStoreData::load_from(&store_path).expect("reload after clear");
    assert_eq!(after_clear.history.len(), 0);
    assert_eq!(after_clear.downloads.len(), 0);
}

#[test]
fn app_builder_constructs_windows_and_menu_bar() {
    let dir = tempdir().expect("tempdir");
    let store_path = dir.path().join("browser_state.json");
    let _app = app_with_options(Environment::new(), store_path, Some("monel://newtab"));
}

/// Pumps the proxy until `ready` holds or 10s elapse; `wait_and_pump` parks
/// on the engine update channel, so readiness is driven by delivery itself.
async fn wait_for_page(proxy: &MonelProxy, ready: impl Fn() -> bool) {
    timeout(Duration::from_secs(10), async {
        while !ready() {
            assert!(
                proxy.wait_and_pump().await,
                "engine update channel closed before page was ready"
            );
        }
    })
    .await
    .expect("page did not reach the expected state within 10s");
}

#[tokio::test(flavor = "current_thread")]
async fn browser_state_renders_html_in_real_heel_sandbox_when_webcore_present() {
    if monel_engine::discover_webcore_executable().is_err() {
        return;
    }
    let dir = tempdir().expect("tempdir");
    let store_path = dir.path().join("sandboxed_state.json");
    let state = BrowserState::load_with_store(store_path, Some("about:blank"));
    let favicon = state.active_tab().expect("active tab").favicon();
    let proxy = state.active_proxy().expect("active proxy");
    proxy.load_html(
        include_str!("fixtures/site_icon.html"),
        "https://monel.local/",
    );

    wait_for_page(&proxy, || {
        proxy.title().snapshot().as_str() == "Monel App Live" && favicon.snapshot().is_some()
    })
    .await;
    assert_eq!(proxy.title().snapshot().as_str(), "Monel App Live");
    assert!(
        favicon.snapshot().is_some(),
        "real WebCore delivered the page favicon"
    );
    assert_eq!(proxy.engine_status().snapshot(), EngineStatus::Running);

    proxy.navigate("about:blank");
    wait_for_page(&proxy, || {
        proxy.url().snapshot().as_str() == "about:blank"
            && !proxy.is_loading().snapshot()
            && favicon.snapshot().is_none()
    })
    .await;
    assert_eq!(proxy.url().snapshot().as_str(), "about:blank");
    assert!(
        favicon.snapshot().is_none(),
        "navigation to about:blank clears the previous favicon"
    );
    assert_eq!(proxy.engine_status().snapshot(), EngineStatus::Running);
    proxy.shutdown();
}
