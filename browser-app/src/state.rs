//! Reactive multi-tab browser state, tab lifecycle, and store synchronization.

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use monel_engine::{SandboxedEngineConfig, SandboxedWebCoreBackend};
use monel_waterui::{
    EngineStatus, MonelConfig, MonelEngineBackend, MonelEvent, MonelProxy, MonelSurfaceView,
    MonelView, SandboxMode, clamp_zoom,
};
use tracing::{info, warn};
use waterui::graphics::canvas::ImageSource;
use waterui::prelude::*;
use waterui::window::WindowState;
use waterui::{Binding, Computed, Identifiable, Str, binding};

use crate::omnibox::{DEFAULT_HOMEPAGE_URL, NEWTAB_URL, SearchEngine, normalize_omnibox_input};
use crate::store::{
    BookmarkEntry, BrowserSettings, BrowserStoreData, DownloadEntry, DownloadStatus, HistoryEntry,
    PersistedSandboxMode, unix_now_secs,
};

/// A single open browser tab owning its [`MonelProxy`] and GPU surface view.
#[derive(Clone, Identifiable)]
pub struct BrowserTab {
    /// Stable tab identifier.
    #[id]
    pub id: u64,
    /// Reactive engine proxy for this tab.
    pub proxy: MonelProxy,
    /// Reusable GPU surface view + crash overlay for this tab.
    pub surface: MonelSurfaceView,
    /// Whether this tab is pinned to the leading edge of the tab strip.
    pub is_pinned: Binding<bool>,
}

impl PartialEq for BrowserTab {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl std::fmt::Debug for BrowserTab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BrowserTab")
            .field("id", &self.id)
            .field("url", &self.proxy.url().snapshot())
            .field("title", &self.proxy.title().snapshot())
            .field("pinned", &self.is_pinned.snapshot())
            .finish_non_exhaustive()
    }
}

impl BrowserTab {
    /// Reactive document title.
    #[must_use]
    pub fn title(&self) -> Computed<Str> {
        self.proxy.title()
    }

    /// Reactive document URL.
    #[must_use]
    pub fn url(&self) -> Computed<Str> {
        self.proxy.url()
    }

    /// Reactive loading flag.
    #[must_use]
    pub fn is_loading(&self) -> Computed<bool> {
        self.proxy.is_loading()
    }

    /// Reactive crashed flag derived from `engine_status`.
    #[must_use]
    pub fn is_crashed(&self) -> Computed<bool> {
        self.proxy
            .engine_status()
            .map(|status| status.is_crashed())
            .computed()
    }

    /// Reactive favicon rasterized by the engine, `None` until published.
    #[must_use]
    pub fn favicon(&self) -> Computed<Option<ImageSource>> {
        self.proxy.favicon()
    }
}

/// Snapshot of a closed tab kept for `Cmd/Ctrl+Shift+T` restoration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClosedTabRecord {
    /// Last URL open in the closed tab.
    pub url: String,
    /// Last title open in the closed tab.
    pub title: String,
    /// Whether the tab was pinned when closed.
    pub is_pinned: bool,
}

/// Root reactive state for the Monel browser window.
///
/// Decorated with `#[waterui::state]` so every button, menu command, shortcut,
/// and sheet action extracts `state: BrowserState` directly.
#[waterui::state]
#[derive(Clone)]
pub struct BrowserState {
    /// Open browser tabs.
    pub tabs: BindingList<BrowserTab>,
    /// Currently selected tab id.
    pub active_tab_id: Binding<u64>,
    /// LIFO stack of recently closed tabs (`Cmd/Ctrl+Shift+T`).
    pub closed_tabs: Binding<Vec<ClosedTabRecord>>,
    /// Editable text inside the Omnibox `TextField`.
    pub omnibox_text: Binding<Str>,
    /// Whether the Find-in-Page bar is visible.
    pub find_open: Binding<bool>,
    /// Current Find-in-Page query string.
    pub find_query: Binding<Str>,

    // Active tab mirrored reactive signals (keeps toolbar free of `watch`).
    /// Active tab's committed URL.
    pub active_url: Binding<Str>,
    /// Active tab's title.
    pub active_title: Binding<Str>,
    /// Active tab's load progress (`0.0..=1.0`).
    pub active_progress: Binding<f64>,
    /// Whether active tab can navigate backward.
    pub active_can_go_back: Binding<bool>,
    /// Whether active tab can navigate forward.
    pub active_can_go_forward: Binding<bool>,
    /// Whether active tab is currently loading.
    pub active_is_loading: Binding<bool>,
    /// Whether active tab uses HTTPS.
    pub active_is_secure: Binding<bool>,
    /// Active tab's find-in-page `(active, total)` counter.
    pub active_find_matches: Binding<(u32, u32)>,
    /// Active tab's zoom factor (`0.5..=3.0`).
    pub active_zoom: Binding<f64>,
    /// Whether active tab's engine is crashed.
    pub active_is_crashed: Binding<bool>,
    /// The app window's lifecycle state; written `Closed` when the last tab
    /// closes so the platform window tears down.
    pub window_state: Binding<WindowState>,

    // Persistent library collections.
    /// Saved bookmarks (reactive vector for `SignalCollection` filtering).
    pub bookmarks: Binding<Vec<BookmarkEntry>>,
    /// Search filter inside Bookmarks sheet.
    pub bookmark_filter: Binding<Str>,
    /// Visited history entries (newest first, reactive vector for filtering).
    pub history: Binding<Vec<HistoryEntry>>,
    /// Search filter inside History sheet.
    pub history_filter: Binding<Str>,
    /// Tracked downloads (newest first).
    pub downloads: BindingList<DownloadEntry>,

    // Settings bindings.
    /// Configured homepage URL.
    pub homepage: Binding<Str>,
    /// Selected omnibox search engine.
    pub search_engine: Binding<SearchEngine>,
    /// Custom search engine template containing `{query}`.
    pub custom_search_template: Binding<Str>,
    /// Sandbox isolation mode (`PerTab` vs `SharedEngine`).
    pub sandbox_mode: Binding<SandboxMode>,
    /// Default zoom for newly opened tabs.
    pub default_zoom: Binding<f64>,
    /// Whether dark mode is active.
    pub dark_mode: Binding<bool>,

    // Sheet presentation bindings.
    /// Presents Bookmarks sheet.
    pub show_bookmarks: Binding<bool>,
    /// Presents History sheet.
    pub show_history: Binding<bool>,
    /// Presents Downloads sheet.
    pub show_downloads: Binding<bool>,
    /// Presents Settings sheet.
    pub show_settings: Binding<bool>,

    next_id: Rc<Cell<u64>>,
    store_path: Rc<PathBuf>,
    use_sandboxed_engine: bool,
}

impl std::fmt::Debug for BrowserState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BrowserState")
            .field("tab_count", &self.tabs.len())
            .field("active_tab_id", &self.active_tab_id.snapshot())
            .field("store_path", &self.store_path)
            .finish_non_exhaustive()
    }
}

impl BrowserState {
    /// Initializes [`BrowserState`] by loading persisted bookmarks, history,
    /// downloads, and settings from `store_path`, then opens `initial_url` (or
    /// `monel://newtab` when `None`).
    ///
    /// Automatically attaches [`SandboxedWebCoreBackend`] (`heel::Sandbox` `DenyAll`,
    /// `MonelWebCore`, Zenwave, and Cherenkov) whenever the `MonelWebCore` executable
    /// is discovered (unless `MONEL_USE_LOCAL_BACKEND=1` is explicitly set).
    #[must_use]
    pub fn load_with_store(store_path: PathBuf, initial_url: Option<&str>) -> Self {
        let prefer_local = std::env::var_os("MONEL_USE_LOCAL_BACKEND")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self::load_with_store_mode(store_path, initial_url, !prefer_local)
    }

    /// Initializes [`BrowserState`] using the in-process deterministic `LocalSceneBackend`
    /// (for fast headless UI unit testing without spawning `MonelWebCore`).
    #[must_use]
    pub fn load_with_store_local(store_path: PathBuf, initial_url: Option<&str>) -> Self {
        Self::load_with_store_mode(store_path, initial_url, false)
    }

    fn load_with_store_mode(
        store_path: PathBuf,
        initial_url: Option<&str>,
        use_sandboxed_engine: bool,
    ) -> Self {
        let store = match BrowserStoreData::load_from(&store_path) {
            Ok(data) => data,
            Err(err) => {
                warn!(path = %store_path.display(), error = %err, "failed to load browser store; using defaults");
                BrowserStoreData::default()
            }
        };

        let max_id = store
            .bookmarks
            .iter()
            .map(|b| b.id)
            .chain(store.history.iter().map(|h| h.id))
            .chain(store.downloads.iter().map(|d| d.id))
            .max()
            .unwrap_or(0);

        let dark_mode = store.settings.dark_mode.unwrap_or(true);
        let default_zoom = f64::from(clamp_zoom(store.settings.default_zoom));

        let state = Self {
            tabs: BindingList::new(),
            active_tab_id: Binding::u64(0),
            closed_tabs: Binding::container(Vec::new()),
            omnibox_text: Binding::container(Str::from_static("")),
            find_open: Binding::bool(false),
            find_query: Binding::container(Str::from_static("")),
            active_url: Binding::container(Str::from_static("")),
            active_title: Binding::container(Str::from_static("New Tab")),
            active_progress: Binding::f64(0.0),
            active_can_go_back: Binding::bool(false),
            active_can_go_forward: Binding::bool(false),
            active_is_loading: Binding::bool(false),
            active_is_secure: Binding::bool(false),
            active_find_matches: binding((0_u32, 0_u32)),
            active_zoom: Binding::f64(default_zoom),
            active_is_crashed: Binding::bool(false),
            window_state: binding(WindowState::Normal),
            bookmarks: Binding::container(store.bookmarks),
            bookmark_filter: Binding::container(Str::from_static("")),
            history: Binding::container(store.history),
            history_filter: Binding::container(Str::from_static("")),
            downloads: BindingList::from(store.downloads),
            homepage: Binding::container(Str::from(store.settings.homepage)),
            search_engine: binding(store.settings.search_engine),
            custom_search_template: Binding::container(Str::from(
                store.settings.custom_search_template,
            )),
            sandbox_mode: binding(SandboxMode::from(store.settings.sandbox_mode)),
            default_zoom: Binding::f64(default_zoom),
            dark_mode: Binding::bool(dark_mode),
            show_bookmarks: Binding::bool(false),
            show_history: Binding::bool(false),
            show_downloads: Binding::bool(false),
            show_settings: Binding::bool(false),
            next_id: Rc::new(Cell::new(max_id.saturating_add(1))),
            store_path: Rc::new(store_path),
            use_sandboxed_engine,
        };

        let start_url = initial_url.unwrap_or(NEWTAB_URL);
        let _ = state.new_tab(Some(start_url));
        state
    }

    fn allocate_id(&self) -> u64 {
        let id = self.next_id.get();
        self.next_id.set(id.saturating_add(1));
        id
    }

    fn try_build_sandboxed_backend() -> Option<Arc<dyn MonelEngineBackend>> {
        match SandboxedEngineConfig::discover() {
            Ok(engine_config) => Some(Arc::new(SandboxedWebCoreBackend::new(engine_config))),
            Err(err) => {
                tracing::debug!(error = %err, "MonelWebCore executable not found; using local scene backend");
                None
            }
        }
    }

    /// Returns the currently active [`BrowserTab`], if any.
    #[must_use]
    pub fn active_tab(&self) -> Option<BrowserTab> {
        let active_id = self.active_tab_id.snapshot();
        self.tabs
            .position(&active_id)
            .and_then(|idx| self.tabs.get(idx))
    }

    /// Returns the active tab's [`MonelProxy`], if any.
    #[must_use]
    pub fn active_proxy(&self) -> Option<MonelProxy> {
        self.active_tab().map(|t| t.proxy)
    }

    /// Returns `true` when the active tab's URL is already bookmarked.
    #[must_use]
    pub fn is_active_bookmarked(&self) -> Computed<bool> {
        let bookmarks = self.bookmarks.clone();
        self.active_url
            .zip(&bookmarks)
            .map(|(url, list)| list.iter().any(|b| b.url == url.as_str()))
            .computed()
    }

    /// Opens a new tab at `url` (or `monel://newtab` when `None`), switches
    /// focus to it, and returns its new tab id.
    pub fn new_tab(&self, url: Option<&str>) -> u64 {
        let tab_id = self.allocate_id();
        let target_url = url.unwrap_or(NEWTAB_URL);
        #[allow(clippy::cast_possible_truncation)]
        let zoom = clamp_zoom(self.default_zoom.snapshot() as f32);
        let config = MonelConfig::new(target_url)
            .initial_zoom(zoom)
            .sandbox_mode(self.sandbox_mode.snapshot());

        let state_for_events = self.clone();
        let mut view = MonelView::with_config(config).on_event(move |event| {
            state_for_events.handle_tab_event(tab_id, &event);
        });
        if self.use_sandboxed_engine
            && let Some(backend) = Self::try_build_sandboxed_backend()
        {
            view = view.shared_backend(backend);
        }
        let (surface, proxy) = view.build_parts();

        let tab = BrowserTab {
            id: tab_id,
            proxy,
            surface,
            is_pinned: Binding::bool(false),
        };

        let mut tabs = self.tabs.clone();
        tabs.push(tab);
        self.sort_tabs_pinned_first();
        self.switch_tab(tab_id);
        info!(tab_id, url = target_url, "opened browser tab");
        tab_id
    }

    /// Switches active focus to `tab_id` and syncs toolbar/omnibox signals.
    pub fn switch_tab(&self, tab_id: u64) {
        if self.tabs.position(&tab_id).is_some() {
            self.active_tab_id.set(tab_id);
            self.sync_active_tab_signals();
        }
    }

    /// Closes tab `tab_id`, pushes it onto the closed-tab stack for
    /// `Cmd/Ctrl+Shift+T`, selects an adjacent tab, or closes the browser
    /// window when it was the last remaining tab.
    pub fn close_tab(&self, tab_id: u64) {
        let Some(index) = self.tabs.position(&tab_id) else {
            return;
        };
        let mut tabs = self.tabs.clone();
        let removed = tabs.remove(index);
        let url = removed.proxy.url().snapshot().to_string();
        let title = removed.proxy.title().snapshot().to_string();
        let is_pinned = removed.is_pinned.snapshot();
        removed.proxy.shutdown();

        self.closed_tabs.with_mut(|stack| {
            stack.push(ClosedTabRecord {
                url,
                title,
                is_pinned,
            });
            if stack.len() > 32 {
                stack.remove(0);
            }
        });

        if self.tabs.is_empty() {
            // The last tab closing closes the browser: the window's default
            // last-window policy quits the app on `Closed`.
            self.active_tab_id.set(0);
            self.window_state.set(WindowState::Closed);
            return;
        }

        if self.active_tab_id.snapshot() == tab_id {
            let next_index = index.min(self.tabs.len().saturating_sub(1));
            if let Some(next_id) = self.tabs.id(next_index) {
                self.switch_tab(next_id);
            }
        }
    }

    /// Closes the currently active tab.
    pub fn close_active_tab(&self) {
        let active_id = self.active_tab_id.snapshot();
        self.close_tab(active_id);
    }

    /// Duplicates `tab_id` right next to it and returns the new tab id.
    pub fn duplicate_tab(&self, tab_id: u64) -> Option<u64> {
        let idx = self.tabs.position(&tab_id)?;
        let source = self.tabs.get(idx)?;
        let url = source.proxy.url().snapshot().to_string();
        let new_id = self.new_tab(Some(&url));
        Some(new_id)
    }

    /// Toggles pinned status on `tab_id` and keeps pinned tabs grouped first.
    pub fn toggle_pin_tab(&self, tab_id: u64) {
        let Some(idx) = self.tabs.position(&tab_id) else {
            return;
        };
        if let Some(tab) = self.tabs.get(idx) {
            tab.is_pinned.toggle();
            self.sort_tabs_pinned_first();
        }
    }

    fn sort_tabs_pinned_first(&self) {
        let mut tabs = self.tabs.clone();
        tabs.sort_by_key(|tab| (!tab.is_pinned.snapshot(), tab.id));
    }

    /// Reopens the most recently closed tab (`Cmd/Ctrl+Shift+T`).
    pub fn reopen_closed_tab(&self) -> Option<u64> {
        let mut popped = None;
        self.closed_tabs.with_mut(|stack| {
            popped = stack.pop();
        });
        let record = popped?;
        let id = self.new_tab(Some(&record.url));
        if record.is_pinned
            && let Some(idx) = self.tabs.position(&id)
            && let Some(tab) = self.tabs.get(idx)
        {
            tab.is_pinned.set(true);
            self.sort_tabs_pinned_first();
        }
        Some(id)
    }

    /// Normalizes `self.omnibox_text` and navigates the active tab.
    pub fn submit_omnibox(&self) {
        let raw = self.omnibox_text.snapshot();
        let normalized = normalize_omnibox_input(
            raw.as_str(),
            self.search_engine.snapshot(),
            self.custom_search_template.snapshot().as_str(),
        );
        self.navigate_active(&normalized);
    }

    /// Navigates the active tab directly to `url`.
    pub fn navigate_active(&self, url: &str) {
        if let Some(proxy) = self.active_proxy() {
            proxy.navigate(Str::from(url.to_owned()));
            self.sync_active_tab_signals();
        }
    }

    /// Navigates the active tab to the configured homepage.
    pub fn go_home(&self) {
        let home = self.homepage.snapshot();
        let target = if home.as_str().trim().is_empty() {
            DEFAULT_HOMEPAGE_URL.to_owned()
        } else {
            normalize_omnibox_input(
                home.as_str(),
                self.search_engine.snapshot(),
                self.custom_search_template.snapshot().as_str(),
            )
        };
        self.navigate_active(&target);
    }

    /// Navigates the active tab backward.
    pub fn go_back(&self) {
        if let Some(proxy) = self.active_proxy() {
            proxy.go_back();
            self.sync_active_tab_signals();
        }
    }

    /// Navigates the active tab forward.
    pub fn go_forward(&self) {
        if let Some(proxy) = self.active_proxy() {
            proxy.go_forward();
            self.sync_active_tab_signals();
        }
    }

    /// Reloads or stops the active tab depending on `is_loading`.
    pub fn reload_or_stop(&self) {
        if let Some(proxy) = self.active_proxy() {
            if proxy.is_loading().snapshot() {
                proxy.stop();
            } else {
                proxy.reload();
            }
            self.sync_active_tab_signals();
        }
    }

    /// Zooms in the active tab by +10%.
    pub fn zoom_in(&self) {
        if let Some(proxy) = self.active_proxy() {
            let next = clamp_zoom(proxy.zoom().snapshot() + 0.1);
            proxy.set_zoom(next);
            self.sync_active_tab_signals();
        }
    }

    /// Zooms out the active tab by -10%.
    pub fn zoom_out(&self) {
        if let Some(proxy) = self.active_proxy() {
            let next = clamp_zoom(proxy.zoom().snapshot() - 0.1);
            proxy.set_zoom(next);
            self.sync_active_tab_signals();
        }
    }

    /// Resets the active tab's zoom to 100%.
    pub fn zoom_reset(&self) {
        if let Some(proxy) = self.active_proxy() {
            proxy.reset_zoom();
            self.sync_active_tab_signals();
        }
    }

    /// Updates zoom on the active tab and stores it as `default_zoom`.
    pub fn apply_zoom_from_settings(&self, zoom: f64) {
        #[allow(clippy::cast_possible_truncation)]
        let clamped = clamp_zoom(zoom as f32);
        self.default_zoom.set(f64::from(clamped));
        if let Some(proxy) = self.active_proxy() {
            proxy.set_zoom(clamped);
            self.sync_active_tab_signals();
        }
        self.persist();
    }

    /// Opens the Find-in-Page bar.
    pub fn open_find(&self) {
        self.find_open.set(true);
    }

    /// Closes the Find-in-Page bar and clears match highlights.
    pub fn close_find(&self) {
        self.find_open.set(false);
        if let Some(proxy) = self.active_proxy() {
            proxy.find_in_page("", true);
            self.sync_active_tab_signals();
        }
    }

    /// Searches forward or backward for `self.find_query` in the active tab.
    pub fn find_in_active(&self, forward: bool) {
        let query = self.find_query.snapshot();
        if let Some(proxy) = self.active_proxy() {
            proxy.find_in_page(query, forward);
            self.sync_active_tab_signals();
        }
    }

    /// Toggles bookmark state for the active tab's URL and persists.
    pub fn toggle_bookmark_active(&self) {
        let Some(proxy) = self.active_proxy() else {
            return;
        };
        let url = proxy.url().snapshot().to_string();
        let title = proxy.title().snapshot().to_string();
        let new_id = self.allocate_id();
        self.bookmarks.with_mut(|list| {
            if let Some(idx) = list.iter().position(|b| b.url == url) {
                list.remove(idx);
            } else {
                list.insert(
                    0,
                    BookmarkEntry {
                        id: new_id,
                        title: if title.is_empty() { url.clone() } else { title },
                        url,
                        pinned: false,
                        created_at_secs: unix_now_secs(),
                    },
                );
            }
        });
        self.persist();
    }

    /// Removes a bookmark by id and persists.
    pub fn remove_bookmark(&self, id: u64) {
        let mut removed = false;
        self.bookmarks.with_mut(|list| {
            if let Some(idx) = list.iter().position(|b| b.id == id) {
                list.remove(idx);
                removed = true;
            }
        });
        if removed {
            self.persist();
        }
    }

    /// Records a visited page in history (ignoring `monel://newtab`) and persists.
    pub fn record_history(&self, url: &str, title: &str) {
        if url == NEWTAB_URL || url.trim().is_empty() {
            return;
        }
        let id = self.allocate_id();
        let entry = HistoryEntry {
            id,
            title: if title.trim().is_empty() {
                url.to_owned()
            } else {
                title.to_owned()
            },
            url: url.to_owned(),
            visited_at_secs: unix_now_secs(),
        };
        self.history.with_mut(|list| {
            list.insert(0, entry);
            list.truncate(500);
        });
        self.persist();
    }

    /// Clears all recorded browsing history and persists.
    pub fn clear_history(&self) {
        self.history.with_mut(Vec::clear);
        self.persist();
    }

    /// Records a new download entry and persists.
    pub fn add_download(
        &self,
        file_name: impl Into<String>,
        url: impl Into<String>,
        total_bytes: u64,
        received_bytes: u64,
        status: DownloadStatus,
        local_path: impl Into<String>,
    ) -> u64 {
        let id = self.allocate_id();
        let mut downloads = self.downloads.clone();
        downloads.insert(
            0,
            DownloadEntry {
                id,
                file_name: file_name.into(),
                url: url.into(),
                total_bytes,
                received_bytes,
                status,
                local_path: local_path.into(),
            },
        );
        self.persist();
        id
    }

    /// Removes completed and failed downloads from the Downloads manager.
    pub fn clear_completed_downloads(&self) {
        let mut downloads = self.downloads.clone();
        downloads.retain(|entry| matches!(entry.status, DownloadStatus::InProgress));
        self.persist();
    }

    /// Clears history and non-active downloads, then persists.
    pub fn clear_browsing_data(&self) {
        self.clear_history();
        self.clear_completed_downloads();
    }

    /// Syncs the active tab's [`MonelProxy`] signals into top-level bindings.
    pub fn sync_active_tab_signals(&self) {
        let active_id = self.active_tab_id.snapshot();
        for idx in 0..self.tabs.len() {
            if let Some(tab) = self.tabs.get(idx) {
                let is_active_web =
                    tab.id == active_id && tab.url().snapshot().as_str() != NEWTAB_URL;
                tab.proxy.set_input_active(is_active_web);
            }
        }
        let Some(proxy) = self.active_proxy() else {
            return;
        };
        let url = proxy.url().snapshot();
        let title = proxy.title().snapshot();
        let progress = f64::from(proxy.progress().snapshot());
        let can_back = proxy.can_go_back().snapshot();
        let can_fwd = proxy.can_go_forward().snapshot();
        let loading = proxy.is_loading().snapshot();
        let secure = proxy.is_secure().snapshot();
        let find_matches = proxy.find_matches().snapshot();
        let zoom = f64::from(proxy.zoom().snapshot());
        let crashed = matches!(proxy.engine_status().snapshot(), EngineStatus::Crashed(_));

        if self.active_url.snapshot() != url {
            self.active_url.set(url.clone());
        }
        let omnibox_display = if url.as_str() == NEWTAB_URL {
            Str::from_static("")
        } else {
            url
        };
        if self.omnibox_text.snapshot() != omnibox_display {
            self.omnibox_text.set(omnibox_display);
        }
        if self.active_title.snapshot() != title {
            self.active_title.set(title);
        }
        if (self.active_progress.snapshot() - progress).abs() > 1e-4 {
            self.active_progress.set(progress);
        }
        if self.active_can_go_back.snapshot() != can_back {
            self.active_can_go_back.set(can_back);
        }
        if self.active_can_go_forward.snapshot() != can_fwd {
            self.active_can_go_forward.set(can_fwd);
        }
        if self.active_is_loading.snapshot() != loading {
            self.active_is_loading.set(loading);
        }
        if self.active_is_secure.snapshot() != secure {
            self.active_is_secure.set(secure);
        }
        if self.active_find_matches.snapshot() != find_matches {
            self.active_find_matches.set(find_matches);
        }
        if (self.active_zoom.snapshot() - zoom).abs() > 1e-4 {
            self.active_zoom.set(zoom);
        }
        if self.active_is_crashed.snapshot() != crashed {
            self.active_is_crashed.set(crashed);
        }
    }

    fn handle_tab_event(&self, tab_id: u64, event: &MonelEvent) {
        match event {
            MonelEvent::Loaded { url, title } => {
                self.record_history(url.as_str(), title.as_str());
            }
            MonelEvent::NewTabRequested { url } => {
                if !url.is_empty() {
                    self.new_tab(Some(url.as_str()));
                }
            }
            MonelEvent::DownloadRequested {
                url,
                suggested_filename,
            } => {
                let name = suggested_filename
                    .as_ref()
                    .map_or_else(|| "download.bin".to_owned(), ToString::to_string);
                let _ = self.add_download(
                    name.clone(),
                    url.as_str(),
                    0,
                    0,
                    DownloadStatus::InProgress,
                    name,
                );
                self.show_downloads.set(true);
            }
            _ => {}
        }
        if self.active_tab_id.snapshot() == tab_id {
            self.sync_active_tab_signals();
        }
    }

    /// Exports current bookmarks, history, downloads, and settings as a
    /// serializable [`BrowserStoreData`].
    #[must_use]
    pub fn snapshot_store(&self) -> BrowserStoreData {
        #[allow(clippy::cast_possible_truncation)]
        let default_zoom = clamp_zoom(self.default_zoom.snapshot() as f32);
        BrowserStoreData {
            schema_version: 1,
            bookmarks: self.bookmarks.snapshot(),
            history: self.history.snapshot(),
            downloads: self.downloads.snapshot(),
            settings: BrowserSettings {
                homepage: self.homepage.snapshot().to_string(),
                search_engine: self.search_engine.snapshot(),
                custom_search_template: self.custom_search_template.snapshot().to_string(),
                sandbox_mode: PersistedSandboxMode::from(self.sandbox_mode.snapshot()),
                default_zoom,
                dark_mode: Some(self.dark_mode.snapshot()),
            },
        }
    }

    /// Persists the current state to disk.
    pub fn persist(&self) {
        let data = self.snapshot_store();
        if let Err(err) = data.save_to(&self.store_path) {
            warn!(path = %self.store_path.display(), error = %err, "failed to persist browser store");
        }
    }
}
