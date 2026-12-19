//! Engine backend trait, state-update sink, and local Cherenkov scene backend.

use std::sync::{Arc, Mutex};

use async_channel::Sender;
use kurbo::{Rect, RoundedRect, RoundedRectRadii};
use monel_gpu_process::scene::{CherenkovScene, PageExtent, Rgba8};
use tracing::{info, warn};
use url::Url;

use crate::surface::SceneReplaySink;
use crate::types::{
    EngineStatus, MonelConfig, MonelError, MonelEvent, MonelInputEvent, MonelScrollUnit, clamp_zoom,
};

/// Thread-safe (`Send + Sync`) engine status pushed across backend channels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendEngineStatus {
    /// Auxiliary process is starting.
    Starting,
    /// Auxiliary process is running.
    Running,
    /// Auxiliary process crashed with a diagnostic string.
    Crashed(String),
}

impl From<BackendEngineStatus> for EngineStatus {
    fn from(value: BackendEngineStatus) -> Self {
        match value {
            BackendEngineStatus::Starting => Self::Starting,
            BackendEngineStatus::Running => Self::Running,
            BackendEngineStatus::Crashed(reason) => Self::Crashed(reason.into()),
        }
    }
}

/// Thread-safe (`Send + Sync`) lifecycle event pushed across backend channels.
#[derive(Debug, Clone, PartialEq)]
pub enum BackendEvent {
    /// A navigation is about to start for `url`.
    WillNavigate {
        /// Destination URL.
        url: String,
    },
    /// Load progress updated (`0.0..=1.0`).
    Loading {
        /// Current load progress fraction.
        progress: f32,
    },
    /// The active document finished loading.
    Loaded {
        /// Final committed URL.
        url: String,
        /// Final document title.
        title: String,
    },
    /// The document title changed.
    TitleChanged(String),
    /// A navigation or page error occurred.
    Error(String),
    /// The auxiliary engine process crashed and was contained.
    EngineCrashed(String),
    /// The auxiliary engine process restarted after a crash.
    EngineRestarted,
    /// A navigation committed (including HTTP redirects and SPA history updates).
    Committed {
        /// Final committed URL.
        url: String,
        /// Whether this URL change keeps the current document alive.
        same_document: bool,
    },
    /// The page requested opening a URL in a new tab/window.
    NewTabRequested {
        /// Target URL.
        url: String,
    },
    /// A download was requested by the page.
    DownloadRequested {
        /// Download URL.
        url: String,
        /// Suggested filename, if known.
        suggested_filename: Option<String>,
    },
}

impl From<BackendEvent> for MonelEvent {
    fn from(value: BackendEvent) -> Self {
        match value {
            BackendEvent::WillNavigate { url } => Self::WillNavigate { url: url.into() },
            BackendEvent::Loading { progress } => Self::Loading { progress },
            BackendEvent::Loaded { url, title } => Self::Loaded {
                url: url.into(),
                title: title.into(),
            },
            BackendEvent::TitleChanged(title) => Self::TitleChanged(title.into()),
            BackendEvent::Error(err) => Self::Error(err.into()),
            BackendEvent::EngineCrashed(reason) => Self::EngineCrashed(reason.into()),
            BackendEvent::EngineRestarted => Self::EngineRestarted,
            BackendEvent::Committed { url, .. } => Self::Committed { url: url.into() },
            BackendEvent::NewTabRequested { url } => Self::NewTabRequested { url: url.into() },
            BackendEvent::DownloadRequested {
                url,
                suggested_filename,
            } => Self::DownloadRequested {
                url: url.into(),
                suggested_filename: suggested_filename.map(Into::into),
            },
        }
    }
}

/// State mutation messages emitted by a [`MonelEngineBackend`] toward the UI
/// thread's [`crate::MonelProxy`] bindings.
#[derive(Debug, Clone)]
pub enum BackendUpdate {
    /// Active URL changed.
    Url(String),
    /// Document title changed.
    Title(String),
    /// Load progress changed (`0.0..=1.0`).
    Progress(f32),
    /// Navigation stack availability changed.
    NavigationState {
        /// Whether backward navigation is possible.
        can_go_back: bool,
        /// Whether forward navigation is possible.
        can_go_forward: bool,
    },
    /// Loading indicator state changed.
    IsLoading(bool),
    /// Transport security indicator changed.
    IsSecure(bool),
    /// Auxiliary engine process lifecycle status changed.
    EngineStatus(BackendEngineStatus),
    /// Active zoom factor changed.
    Zoom(f32),
    /// Find-in-page `(active_match_1_based, total_matches)` changed.
    FindMatches(u32, u32),
    /// Active text-editing IME caret rect in logical viewport points (`None` when not editing).
    ImeCaret(Option<(f32, f32, f32, f32)>),
    /// Site favicon rasterized by the engine for the active document.
    Favicon {
        /// Square edge of `rgba` in pixels.
        side: u32,
        /// Straight-alpha RGBA8 pixels, `side * side * 4` bytes.
        rgba: Vec<u8>,
    },
    /// High-level lifecycle event for `.on_event` listeners.
    Event(BackendEvent),
}

/// One-shot reply channel for [`MonelEngineBackend::eval_js`].
#[derive(Debug)]
pub struct JsEvalReply {
    sender: Sender<Result<String, MonelError>>,
}

impl JsEvalReply {
    /// Creates a new `(reply_handle, receiver)` pair.
    #[must_use]
    pub fn channel() -> (Self, async_channel::Receiver<Result<String, MonelError>>) {
        let (sender, receiver) = async_channel::bounded(1);
        (Self { sender }, receiver)
    }

    /// Completes the evaluation request with `result`.
    pub fn resolve(self, result: Result<String, MonelError>) {
        let _ = self.sender.try_send(result);
    }
}

/// Thread-safe sink allowing any [`MonelEngineBackend`] (including Wave 2 IPC
/// auxiliary process receivers) to push reactive updates and Cherenkov scenes
/// to the UI view and GPU surface without holding UI-thread `Binding`s.
#[derive(Clone, Debug)]
pub struct MonelEngineSink {
    updates_tx: Sender<BackendUpdate>,
    scene_sink: SceneReplaySink,
}

impl MonelEngineSink {
    /// Creates a sink backed by `updates_tx` and `scene_sink`.
    #[must_use]
    pub const fn new(updates_tx: Sender<BackendUpdate>, scene_sink: SceneReplaySink) -> Self {
        Self {
            updates_tx,
            scene_sink,
        }
    }

    /// Returns the [`SceneReplaySink`] for submitting Cherenkov scenes, fonts,
    /// images, and smooth scroll targets.
    #[must_use]
    pub const fn scene_sink(&self) -> &SceneReplaySink {
        &self.scene_sink
    }

    fn send_update(&self, update: BackendUpdate) {
        if let Err(err) = self.updates_tx.try_send(update) {
            warn!(error = %err, "dropped Monel backend state update (channel full or closed)");
        }
    }

    /// Publishes an updated page URL.
    pub fn set_url(&self, url: impl Into<String>) {
        self.send_update(BackendUpdate::Url(url.into()));
    }

    /// Publishes an updated document title.
    pub fn set_title(&self, title: impl Into<String>) {
        let title = title.into();
        self.send_update(BackendUpdate::Title(title.clone()));
        self.send_update(BackendUpdate::Event(BackendEvent::TitleChanged(title)));
    }

    /// Publishes load progress (`0.0..=1.0`).
    pub fn set_progress(&self, progress: f32) {
        let clamped = if progress.is_finite() {
            progress.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.send_update(BackendUpdate::Progress(clamped));
        self.send_update(BackendUpdate::Event(BackendEvent::Loading {
            progress: clamped,
        }));
    }

    /// Publishes back/forward history availability.
    pub fn set_navigation_state(&self, can_go_back: bool, can_go_forward: bool) {
        self.send_update(BackendUpdate::NavigationState {
            can_go_back,
            can_go_forward,
        });
    }

    /// Publishes whether a navigation is actively loading.
    pub fn set_loading(&self, is_loading: bool) {
        self.send_update(BackendUpdate::IsLoading(is_loading));
    }

    /// Publishes whether the current page uses a secure transport (`https://`).
    pub fn set_secure(&self, is_secure: bool) {
        self.send_update(BackendUpdate::IsSecure(is_secure));
    }

    /// Publishes the auxiliary engine process lifecycle state.
    pub fn set_engine_status(&self, status: BackendEngineStatus) {
        match &status {
            BackendEngineStatus::Crashed(reason) => {
                self.send_update(BackendUpdate::Event(BackendEvent::EngineCrashed(
                    reason.clone(),
                )));
            }
            BackendEngineStatus::Running | BackendEngineStatus::Starting => {}
        }
        self.send_update(BackendUpdate::EngineStatus(status));
    }

    /// Publishes an updated zoom factor.
    pub fn set_zoom(&self, zoom: f32) {
        self.send_update(BackendUpdate::Zoom(clamp_zoom(zoom)));
    }

    /// Publishes find-in-page `(active_match, total_matches)`.
    pub fn set_find_matches(&self, active: u32, total: u32) {
        self.send_update(BackendUpdate::FindMatches(active, total));
    }

    /// Publishes the active editable text caret rect in logical viewport points,
    /// or `None` when no text field / editable element is focused.
    pub fn set_ime_caret(&self, caret: Option<(f32, f32, f32, f32)>) {
        self.send_update(BackendUpdate::ImeCaret(caret));
    }

    /// Publishes the site favicon rasterized for the active document as
    /// straight-alpha `RGBA8` pixels on a square `side` edge.
    pub fn set_favicon(&self, side: u32, rgba: Vec<u8>) {
        self.send_update(BackendUpdate::Favicon { side, rgba });
    }

    /// Emits a lifecycle [`BackendEvent`] to `.on_event` listeners.
    pub fn emit_event(&self, event: BackendEvent) {
        self.send_update(BackendUpdate::Event(event));
    }
}

/// Typed engine backend abstraction bridging [`crate::MonelView`] to either
/// the in-crate [`LocalSceneBackend`] or Wave 2's sandboxed auxiliary IPC
/// engine (`monel-ipc` + `monel-sandbox` + `monel-webcore` + Zenwave).
pub trait MonelEngineBackend: Send + Sync + 'static {
    /// Starts or attaches the engine session with `config` and `sink`.
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if engine initialization fails.
    fn start(&self, config: &MonelConfig, sink: MonelEngineSink) -> Result<(), MonelError>;

    /// Navigates the active frame to `url`.
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if `url` is invalid or the engine is crashed.
    fn navigate(&self, url: &str) -> Result<(), MonelError>;

    /// Loads inline HTML into the active frame under `base_url`.
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if the engine is crashed or `base_url` is invalid.
    fn load_html(&self, html: &str, base_url: &str) -> Result<(), MonelError>;

    /// Navigates backward in session history.
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if the engine is crashed.
    fn go_back(&self) -> Result<(), MonelError>;

    /// Navigates forward in session history.
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if the engine is crashed.
    fn go_forward(&self) -> Result<(), MonelError>;

    /// Reloads the active document.
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if the engine is crashed.
    fn reload(&self) -> Result<(), MonelError>;

    /// Stops any in-flight navigation.
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if the engine is crashed.
    fn stop(&self) -> Result<(), MonelError>;

    /// Sets the page zoom factor.
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if the engine is crashed.
    fn set_zoom(&self, zoom: f32) -> Result<(), MonelError>;

    /// Finds `query` in the active document (`forward` = true for next match).
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if the engine is crashed.
    fn find_in_page(&self, query: &str, forward: bool) -> Result<(), MonelError>;

    /// Restarts the auxiliary engine process after a crash.
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if restart fails.
    fn restart(&self) -> Result<(), MonelError>;

    /// Evaluates JavaScript in the active frame and sends the JSON result to `reply`.
    fn eval_js(&self, script: &str, reply: JsEvalReply);

    /// Dispatches a translated surface input event to the engine.
    fn dispatch_input(&self, event: MonelInputEvent);

    /// Shuts down the backend session cleanly.
    fn shutdown(&self) {}
}

#[derive(Debug, Clone)]
struct HistoryEntry {
    url: String,
    title: String,
    body_text: String,
    is_secure: bool,
}

#[derive(Debug)]
struct LocalEngineState {
    config: MonelConfig,
    sink: Option<MonelEngineSink>,
    status: BackendEngineStatus,
    history: Vec<HistoryEntry>,
    history_index: usize,
    zoom: f32,
    last_find_query: String,
    active_match: u32,
    total_matches: u32,
    logical_size: (f64, f64),
    scale: f32,
}

impl Default for LocalEngineState {
    fn default() -> Self {
        Self {
            config: MonelConfig::default(),
            sink: None,
            status: BackendEngineStatus::Starting,
            history: Vec::new(),
            history_index: 0,
            zoom: 1.0,
            last_find_query: String::new(),
            active_match: 0,
            total_matches: 0,
            logical_size: (1280.0, 800.0),
            scale: 1.0,
        }
    }
}

/// In-crate [`MonelEngineBackend`] with session history, find-in-page,
/// crash/restart lifecycle, input handling, and Cherenkov scene submission.
///
/// Serves as the default backend for standalone `MonelView` usage and unit
/// tests, and can receive direct [`CherenkovScene`] submissions through
/// [`SceneReplaySink`].
#[derive(Debug, Default, Clone)]
pub struct LocalSceneBackend {
    state: Arc<Mutex<LocalEngineState>>,
}

impl LocalSceneBackend {
    /// Creates a new [`LocalSceneBackend`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Simulates an auxiliary engine process crash with `reason` for crash
    /// recovery testing and containment verification.
    pub fn simulate_crash(&self, reason: impl Into<String>) {
        let reason = reason.into();
        let sink = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            state.status = BackendEngineStatus::Crashed(reason.clone());
            state.sink.clone()
        };
        if let Some(sink) = sink {
            sink.set_loading(false);
            sink.set_engine_status(BackendEngineStatus::Crashed(reason));
        }
    }

    fn validate_url(raw: &str) -> Result<Url, MonelError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(MonelError::InvalidUrl {
                url: raw.to_owned(),
                reason: "URL must not be empty".to_owned(),
            });
        }
        let parsed = Url::parse(trimmed).map_err(|err| MonelError::InvalidUrl {
            url: raw.to_owned(),
            reason: err.to_string(),
        })?;
        match parsed.scheme() {
            "http" | "https" => {
                if !parsed.has_host() {
                    return Err(MonelError::InvalidUrl {
                        url: raw.to_owned(),
                        reason: "HTTP(S) URL must include a host".to_owned(),
                    });
                }
            }
            "monel" | "about" | "file" | "data" => {}
            other => {
                return Err(MonelError::InvalidUrl {
                    url: raw.to_owned(),
                    reason: format!("unsupported URL scheme '{other}'"),
                });
            }
        }
        Ok(parsed)
    }

    fn derive_title(url: &Url) -> String {
        if url.scheme() == "monel" && url.host_str() == Some("newtab") {
            return "New Tab".to_owned();
        }
        if let Some(host) = url.host_str() {
            return host.to_owned();
        }
        url.as_str().to_owned()
    }

    fn extract_html_title(html: &str) -> Option<String> {
        let lower = html.to_ascii_lowercase();
        let start = lower.find("<title>")? + "<title>".len();
        let end = lower[start..].find("</title>")? + start;
        let title = html[start..end].trim();
        if title.is_empty() {
            None
        } else {
            Some(title.to_owned())
        }
    }

    fn commit_entry(state: &mut LocalEngineState, entry: HistoryEntry, push_history: bool) {
        if push_history {
            if !state.history.is_empty() && state.history_index + 1 < state.history.len() {
                state.history.truncate(state.history_index + 1);
            }
            state.history.push(entry.clone());
            state.history_index = state.history.len().saturating_sub(1);
        }

        let can_back = state.history_index > 0;
        let can_forward = state.history_index + 1 < state.history.len();
        let sink = state.sink.clone();
        let scene = build_page_scene(&entry, state.logical_size, state.scale, state.zoom);

        if let Some(sink) = sink {
            sink.emit_event(BackendEvent::WillNavigate {
                url: entry.url.clone(),
            });
            sink.set_loading(true);
            sink.set_progress(0.25);
            sink.set_url(entry.url.clone());
            sink.set_secure(entry.is_secure);
            sink.set_navigation_state(can_back, can_forward);
            sink.set_title(entry.title.clone());
            sink.set_find_matches(0, 0);
            if let Some(submission) = scene {
                sink.scene_sink().submit_scene(submission);
            }
            sink.scene_sink().set_scroll_immediate(0.0, 0.0);
            sink.set_progress(1.0);
            sink.set_loading(false);
            sink.emit_event(BackendEvent::Loaded {
                url: entry.url,
                title: entry.title,
            });
        }
    }

    fn ensure_running(state: &LocalEngineState) -> Result<(), MonelError> {
        if let BackendEngineStatus::Crashed(reason) = &state.status {
            return Err(MonelError::EngineCrashed(reason.clone()));
        }
        Ok(())
    }
}

impl MonelEngineBackend for LocalSceneBackend {
    fn start(&self, config: &MonelConfig, sink: MonelEngineSink) -> Result<(), MonelError> {
        let parsed = Self::validate_url(&config.initial_url)?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| MonelError::BackendDisconnected("local engine mutex poisoned".into()))?;
        state.config = config.clone();
        state.zoom = clamp_zoom(config.initial_zoom);
        state.sink = Some(sink.clone());
        state.status = BackendEngineStatus::Running;

        sink.set_zoom(state.zoom);
        sink.set_engine_status(BackendEngineStatus::Running);

        let entry = HistoryEntry {
            url: parsed.as_str().to_owned(),
            title: Self::derive_title(&parsed),
            body_text: format!("Monel Document {}", parsed.as_str()),
            is_secure: parsed.scheme() == "https",
        };
        Self::commit_entry(&mut state, entry, true);
        info!(url = %parsed, sandbox = ?config.sandbox_mode, "LocalSceneBackend started");
        Ok(())
    }

    fn navigate(&self, url: &str) -> Result<(), MonelError> {
        let parsed = Self::validate_url(url)?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| MonelError::BackendDisconnected("local engine mutex poisoned".into()))?;
        Self::ensure_running(&state)?;
        let entry = HistoryEntry {
            url: parsed.as_str().to_owned(),
            title: Self::derive_title(&parsed),
            body_text: format!("Monel Document {}", parsed.as_str()),
            is_secure: parsed.scheme() == "https",
        };
        Self::commit_entry(&mut state, entry, true);
        Ok(())
    }

    fn load_html(&self, html: &str, base_url: &str) -> Result<(), MonelError> {
        let parsed = Self::validate_url(base_url)?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| MonelError::BackendDisconnected("local engine mutex poisoned".into()))?;
        Self::ensure_running(&state)?;
        let title = Self::extract_html_title(html).unwrap_or_else(|| Self::derive_title(&parsed));
        let entry = HistoryEntry {
            url: parsed.as_str().to_owned(),
            title,
            body_text: html.to_owned(),
            is_secure: parsed.scheme() == "https",
        };
        Self::commit_entry(&mut state, entry, true);
        Ok(())
    }

    fn go_back(&self) -> Result<(), MonelError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| MonelError::BackendDisconnected("local engine mutex poisoned".into()))?;
        Self::ensure_running(&state)?;
        if state.history_index > 0 {
            state.history_index -= 1;
            let entry = state.history[state.history_index].clone();
            Self::commit_entry(&mut state, entry, false);
        }
        Ok(())
    }

    fn go_forward(&self) -> Result<(), MonelError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| MonelError::BackendDisconnected("local engine mutex poisoned".into()))?;
        Self::ensure_running(&state)?;
        if state.history_index + 1 < state.history.len() {
            state.history_index += 1;
            let entry = state.history[state.history_index].clone();
            Self::commit_entry(&mut state, entry, false);
        }
        Ok(())
    }

    fn reload(&self) -> Result<(), MonelError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| MonelError::BackendDisconnected("local engine mutex poisoned".into()))?;
        Self::ensure_running(&state)?;
        if let Some(entry) = state.history.get(state.history_index).cloned() {
            Self::commit_entry(&mut state, entry, false);
        }
        Ok(())
    }

    fn stop(&self) -> Result<(), MonelError> {
        let state = self
            .state
            .lock()
            .map_err(|_| MonelError::BackendDisconnected("local engine mutex poisoned".into()))?;
        if let Some(sink) = &state.sink {
            sink.set_loading(false);
        }
        Ok(())
    }

    fn set_zoom(&self, zoom: f32) -> Result<(), MonelError> {
        let clamped = clamp_zoom(zoom);
        let mut state = self
            .state
            .lock()
            .map_err(|_| MonelError::BackendDisconnected("local engine mutex poisoned".into()))?;
        Self::ensure_running(&state)?;
        state.zoom = clamped;
        if let Some(sink) = state.sink.clone() {
            sink.set_zoom(clamped);
            if let Some(entry) = state.history.get(state.history_index).cloned()
                && let Some(submission) =
                    build_page_scene(&entry, state.logical_size, state.scale, state.zoom)
            {
                sink.scene_sink().submit_scene(submission);
            }
        }
        Ok(())
    }

    fn find_in_page(&self, query: &str, forward: bool) -> Result<(), MonelError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| MonelError::BackendDisconnected("local engine mutex poisoned".into()))?;
        Self::ensure_running(&state)?;

        let trimmed = query.trim();
        if trimmed.is_empty() {
            state.last_find_query.clear();
            state.active_match = 0;
            state.total_matches = 0;
            if let Some(sink) = &state.sink {
                sink.set_find_matches(0, 0);
            }
            return Ok(());
        }

        let needle = trimmed.to_ascii_lowercase();
        let total = state.history.get(state.history_index).map_or(0, |entry| {
            let haystack = format!(
                "{}\n{}\n{}",
                entry.title.to_ascii_lowercase(),
                entry.url.to_ascii_lowercase(),
                entry.body_text.to_ascii_lowercase()
            );
            u32::try_from(haystack.match_indices(&needle).count()).unwrap_or(u32::MAX)
        });

        let active = if total == 0 {
            0
        } else if state.last_find_query != needle || state.total_matches != total {
            1
        } else if forward {
            if state.active_match >= total {
                1
            } else {
                state.active_match + 1
            }
        } else if state.active_match <= 1 {
            total
        } else {
            state.active_match - 1
        };

        state.last_find_query = needle;
        state.active_match = active;
        state.total_matches = total;
        if let Some(sink) = &state.sink {
            sink.set_find_matches(active, total);
        }
        Ok(())
    }

    fn restart(&self) -> Result<(), MonelError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| MonelError::BackendDisconnected("local engine mutex poisoned".into()))?;
        if let Some(sink) = state.sink.clone() {
            sink.set_engine_status(BackendEngineStatus::Starting);
            state.status = BackendEngineStatus::Running;
            sink.set_engine_status(BackendEngineStatus::Running);
            sink.emit_event(BackendEvent::EngineRestarted);
            if let Some(entry) = state.history.get(state.history_index).cloned() {
                Self::commit_entry(&mut state, entry, false);
            }
        } else {
            state.status = BackendEngineStatus::Running;
        }
        Ok(())
    }

    fn eval_js(&self, script: &str, reply: JsEvalReply) {
        let Ok(state) = self.state.lock() else {
            reply.resolve(Err(MonelError::BackendDisconnected(
                "local engine mutex poisoned".into(),
            )));
            return;
        };
        if let Err(err) = Self::ensure_running(&state) {
            reply.resolve(Err(err));
            return;
        }
        if !state.config.javascript_enabled {
            reply.resolve(Err(MonelError::JsEvalFailed(
                "JavaScript is disabled in MonelConfig".to_owned(),
            )));
            return;
        }
        let current = state.history.get(state.history_index);
        let trimmed = script.trim();
        let output = match trimmed {
            "document.title" => current.map_or_else(
                || "\"\"".to_owned(),
                |entry| format!("\"{}\"", escape_json(&entry.title)),
            ),
            "window.location.href" | "location.href" => current.map_or_else(
                || "\"\"".to_owned(),
                |entry| format!("\"{}\"", escape_json(&entry.url)),
            ),
            _ => "null".to_owned(),
        };
        reply.resolve(Ok(output));
    }

    fn dispatch_input(&self, event: MonelInputEvent) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        if matches!(state.status, BackendEngineStatus::Crashed(_)) {
            return;
        }
        match event {
            MonelInputEvent::Resize {
                width,
                height,
                scale,
            } => {
                if width > 0.0 && height > 0.0 && scale > 0.0 {
                    state.logical_size = (width, height);
                    state.scale = scale;
                    if let (Some(sink), Some(entry)) = (
                        state.sink.clone(),
                        state.history.get(state.history_index).cloned(),
                    ) && let Some(submission) =
                        build_page_scene(&entry, state.logical_size, state.scale, state.zoom)
                    {
                        sink.scene_sink().submit_scene(submission);
                    }
                }
            }
            MonelInputEvent::Scroll {
                delta_x,
                delta_y,
                unit,
                ..
            } => {
                if let Some(sink) = &state.sink {
                    let step = match unit {
                        MonelScrollUnit::Line => 40.0,
                        MonelScrollUnit::Pixel => 1.0,
                    };
                    #[allow(clippy::cast_possible_truncation)]
                    sink.scene_sink()
                        .add_scroll_delta((delta_x * step) as f32, (delta_y * step) as f32);
                }
            }
            _ => {}
        }
    }
}

fn escape_json(raw: &str) -> String {
    raw.replace('\\', "\\\\").replace('"', "\\\"")
}

fn build_page_scene(
    entry: &HistoryEntry,
    logical_size: (f64, f64),
    scale: f32,
    zoom: f32,
) -> Option<monel_gpu_process::scene::SceneSubmission> {
    let px_w = (logical_size.0 * f64::from(scale)).max(1.0);
    let px_h = (logical_size.1 * f64::from(scale)).max(1.0);
    let extent = PageExtent::new(px_w, px_h).ok()?;
    let mut scene = CherenkovScene::new(extent);

    // Base page canvas.
    let bg = if entry.url.starts_with("monel://") {
        Rgba8 {
            red: 20,
            green: 23,
            blue: 31,
            alpha: 255,
        }
    } else {
        Rgba8 {
            red: 248,
            green: 250,
            blue: 252,
            alpha: 255,
        }
    };
    scene.fill_rect_with_color(Rect::new(0.0, 0.0, px_w, px_h), bg);

    let zoom_scale = f64::from(scale) * f64::from(zoom);
    scene.scale(zoom_scale, zoom_scale);

    // Header banner strip tinted by URL security state.
    let accent = if entry.is_secure {
        Rgba8 {
            red: 34,
            green: 139,
            blue: 230,
            alpha: 255,
        }
    } else if entry.url.starts_with("monel://") {
        Rgba8 {
            red: 99,
            green: 102,
            blue: 241,
            alpha: 255,
        }
    } else {
        Rgba8 {
            red: 234,
            green: 179,
            blue: 8,
            alpha: 255,
        }
    };

    let logical_w = (px_w / zoom_scale).max(64.0);
    let card_w = (logical_w - 64.0).clamp(48.0, 960.0);
    let card_x = ((logical_w - card_w) * 0.5).max(16.0);

    scene.set_fill_color(accent);
    scene.fill_rect(Rect::new(0.0, 0.0, logical_w, 6.0));

    let card_bg = if entry.url.starts_with("monel://") {
        Rgba8 {
            red: 30,
            green: 35,
            blue: 48,
            alpha: 255,
        }
    } else {
        Rgba8 {
            red: 255,
            green: 255,
            blue: 255,
            alpha: 255,
        }
    };
    scene.save();
    let card_rect = RoundedRect::from_rect(
        Rect::new(card_x, 40.0, card_x + card_w, 260.0),
        RoundedRectRadii::from_single_radius(14.0),
    );
    scene.clip_rounded_rect(card_rect.rect(), card_rect.radii());
    scene.fill_rect_with_color(card_rect.rect(), card_bg);
    scene.fill_rect_with_color(Rect::new(card_x, 40.0, card_x + card_w, 52.0), accent);
    scene.restore();

    Some(scene.finish_submission())
}
