//! Reactive proxy handle (`MonelProxy`) for inspecting and driving a [`crate::MonelView`].

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use async_channel::{Receiver, Sender};
use tracing::warn;
use waterui::graphics::canvas::{ImageSource, PixelBuffer, PixelFormat};
use waterui::prelude::*;
use waterui::{Binding, Computed, Str, binding};

use crate::backend::{
    BackendEvent, BackendUpdate, JsEvalReply, MonelEngineBackend, MonelEngineSink,
};
use crate::surface::SceneReplaySink;
use crate::types::{
    DEFAULT_ZOOM, EngineStatus, MonelConfig, MonelError, MonelEvent, MonelInputEvent, clamp_zoom,
};

type EventListener = Rc<dyn Fn(MonelEvent)>;
type ImeCaretRect = (f32, f32, f32, f32);
type ImeCaretCell = Rc<std::cell::Cell<Option<ImeCaretRect>>>;

/// Reactive control and state proxy for a [`crate::MonelView`] instance.
///
/// `MonelProxy` is `#[state]`-marked and `Clone`, so any handler inside
/// [`crate::MonelView::proxy_scope`] can extract `proxy: MonelProxy` directly.
#[waterui::state]
#[derive(Clone)]
pub struct MonelProxy {
    backend: Arc<dyn MonelEngineBackend>,
    scene_sink: SceneReplaySink,
    updates_rx: Receiver<BackendUpdate>,
    updates_tx: Sender<BackendUpdate>,
    url: Binding<Str>,
    title: Binding<Str>,
    favicon: Binding<Option<ImageSource>>,
    progress: Binding<f32>,
    can_go_back: Binding<bool>,
    can_go_forward: Binding<bool>,
    is_loading: Binding<bool>,
    is_secure: Binding<bool>,
    engine_status: Binding<EngineStatus>,
    zoom: Binding<f32>,
    find_matches: Binding<(u32, u32)>,
    ime_caret: ImeCaretCell,
    input_active: Rc<std::cell::Cell<bool>>,
    event_listeners: Rc<RefCell<Vec<EventListener>>>,
}

impl std::fmt::Debug for MonelProxy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MonelProxy")
            .field("url", &self.url.snapshot())
            .field("title", &self.title.snapshot())
            .field("engine_status", &self.engine_status.snapshot())
            .finish_non_exhaustive()
    }
}

impl MonelProxy {
    /// Creates a new [`MonelProxy`] bound to `backend` and `config`, starting
    /// the backend immediately and draining initial state updates.
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if [`MonelEngineBackend::start`] fails.
    pub fn start(
        config: &MonelConfig,
        backend: &Arc<dyn MonelEngineBackend>,
    ) -> Result<Self, MonelError> {
        let (updates_tx, updates_rx) = async_channel::bounded(2048);
        let scene_sink = SceneReplaySink::new();
        let sink = MonelEngineSink::new(updates_tx.clone(), scene_sink.clone());

        let proxy = Self {
            backend: Arc::clone(backend),
            scene_sink,
            updates_rx,
            updates_tx,
            url: binding(Str::from(config.initial_url.clone())),
            title: binding(Str::from_static("New Tab")),
            favicon: binding(None::<ImageSource>),
            progress: Binding::f32(0.0),
            can_go_back: Binding::bool(false),
            can_go_forward: Binding::bool(false),
            is_loading: Binding::bool(false),
            is_secure: Binding::bool(config.initial_url.starts_with("https://")),
            engine_status: binding(EngineStatus::Starting),
            zoom: Binding::f32(clamp_zoom(config.initial_zoom)),
            find_matches: binding((0_u32, 0_u32)),
            ime_caret: Rc::new(std::cell::Cell::new(None)),
            input_active: Rc::new(std::cell::Cell::new(true)),
            event_listeners: Rc::new(RefCell::new(Vec::new())),
        };

        if let Err(err) = backend.start(config, sink) {
            proxy
                .engine_status
                .set(EngineStatus::Crashed(Str::from(err.to_string())));
            return Err(err);
        }

        proxy.pump_updates();
        Ok(proxy)
    }

    /// Creates a detached [`MonelProxy`] without failing on initial startup error,
    /// placing any startup error into `engine_status` as [`EngineStatus::Crashed`].
    #[must_use]
    pub fn start_resilient(config: &MonelConfig, backend: &Arc<dyn MonelEngineBackend>) -> Self {
        let (updates_tx, updates_rx) = async_channel::bounded(2048);
        let scene_sink = SceneReplaySink::new();
        let sink = MonelEngineSink::new(updates_tx.clone(), scene_sink.clone());

        let proxy = Self {
            backend: Arc::clone(backend),
            scene_sink,
            updates_rx,
            updates_tx,
            url: binding(Str::from(config.initial_url.clone())),
            title: binding(Str::from_static("New Tab")),
            favicon: binding(None::<ImageSource>),
            progress: Binding::f32(0.0),
            can_go_back: Binding::bool(false),
            can_go_forward: Binding::bool(false),
            is_loading: Binding::bool(false),
            is_secure: Binding::bool(config.initial_url.starts_with("https://")),
            engine_status: binding(EngineStatus::Starting),
            zoom: Binding::f32(clamp_zoom(config.initial_zoom)),
            find_matches: binding((0_u32, 0_u32)),
            ime_caret: Rc::new(std::cell::Cell::new(None)),
            input_active: Rc::new(std::cell::Cell::new(true)),
            event_listeners: Rc::new(RefCell::new(Vec::new())),
        };

        if let Err(err) = backend.start(config, sink) {
            let reason = Str::from(err.to_string());
            proxy
                .engine_status
                .set(EngineStatus::Crashed(reason.clone()));
            proxy.dispatch_event(&MonelEvent::EngineCrashed(reason));
        }

        proxy.pump_updates();
        proxy
    }

    /// Registers a listener invoked whenever the engine emits a [`MonelEvent`].
    pub fn add_event_listener(&self, listener: impl Fn(MonelEvent) + 'static) {
        self.event_listeners.borrow_mut().push(Rc::new(listener));
    }

    /// Controls whether this surface accepts interactive keyboard, IME, pointer,
    /// and scroll input (used by multi-tab hosts to prevent inactive hidden tabs
    /// from retaining native first-responder input focus).
    pub fn set_input_active(&self, active: bool) {
        let prev = self.input_active.replace(active);
        if prev && !active {
            self.send_input(MonelInputEvent::Focus(false));
        }
    }

    /// Returns whether this surface currently accepts interactive input events.
    #[must_use]
    pub fn is_input_active(&self) -> bool {
        self.input_active.get()
    }

    /// Reactive URL of the active document.
    #[must_use]
    pub fn url(&self) -> Computed<Str> {
        self.url.clone().computed()
    }

    /// Reactive title of the active document.
    #[must_use]
    pub fn title(&self) -> Computed<Str> {
        self.title.clone().computed()
    }

    /// Reactive favicon of the active document, `None` until the engine
    /// publishes one (or after navigation clears it).
    #[must_use]
    pub fn favicon(&self) -> Computed<Option<ImageSource>> {
        self.favicon.clone().computed()
    }

    /// Reactive page load progress in `0.0..=1.0`.
    #[must_use]
    pub fn progress(&self) -> Computed<f32> {
        self.progress.clone().computed()
    }

    /// Reactive flag indicating whether session history can navigate backward.
    #[must_use]
    pub fn can_go_back(&self) -> Computed<bool> {
        self.can_go_back.clone().computed()
    }

    /// Reactive flag indicating whether session history can navigate forward.
    #[must_use]
    pub fn can_go_forward(&self) -> Computed<bool> {
        self.can_go_forward.clone().computed()
    }

    /// Reactive flag indicating whether a load is currently in flight.
    #[must_use]
    pub fn is_loading(&self) -> Computed<bool> {
        self.is_loading.clone().computed()
    }

    /// Reactive flag indicating whether the active page uses HTTPS.
    #[must_use]
    pub fn is_secure(&self) -> Computed<bool> {
        self.is_secure.clone().computed()
    }

    /// Reactive auxiliary engine process lifecycle status.
    #[must_use]
    pub fn engine_status(&self) -> Computed<EngineStatus> {
        self.engine_status.clone().computed()
    }

    /// Two-way reactive page zoom binding (`0.5..=3.0`).
    #[must_use]
    pub fn zoom(&self) -> Binding<f32> {
        self.zoom.clone()
    }

    /// Reactive `(active_match_1_based, total_matches)` find-in-page counter.
    #[must_use]
    pub fn find_matches(&self) -> Computed<(u32, u32)> {
        self.find_matches.clone().computed()
    }

    /// Returns the active editable text caret rectangle in logical viewport
    /// coordinates for platform IME candidate positioning (`None` when no text
    /// input is focused).
    #[must_use]
    pub fn ime_caret(&self) -> Option<waterui::graphics::gpu::Rect> {
        self.ime_caret.get().map(|(x, y, w, h)| {
            waterui::graphics::gpu::Rect::new(
                f64::from(x),
                f64::from(y),
                f64::from(x + w.max(2.0)),
                f64::from(y + h.max(16.0)),
            )
        })
    }

    /// Returns the [`SceneReplaySink`] attached to the underlying GPU surface.
    #[must_use]
    pub const fn scene_replay(&self) -> &SceneReplaySink {
        &self.scene_sink
    }

    /// Creates a fresh [`MonelEngineSink`] targeting this proxy.
    #[must_use]
    pub fn engine_sink(&self) -> MonelEngineSink {
        MonelEngineSink::new(self.updates_tx.clone(), self.scene_sink.clone())
    }

    /// Navigates the active tab to `url`.
    pub fn navigate(&self, url: impl Into<Str>) {
        let url = url.into();
        if let Err(err) = self.backend.navigate(url.as_str()) {
            warn!(url = %url, error = %err, "Monel navigate command failed");
            self.dispatch_event(&MonelEvent::Error(Str::from(err.to_string())));
        }
        self.pump_updates();
    }

    /// Loads inline HTML into the active tab under `base_url`.
    pub fn load_html(&self, html: impl Into<Str>, base_url: impl Into<Str>) {
        let html = html.into();
        let base_url = base_url.into();
        if let Err(err) = self.backend.load_html(html.as_str(), base_url.as_str()) {
            warn!(base_url = %base_url, error = %err, "Monel load_html command failed");
            self.dispatch_event(&MonelEvent::Error(Str::from(err.to_string())));
        }
        self.pump_updates();
    }

    /// Navigates backward in history.
    pub fn go_back(&self) {
        if let Err(err) = self.backend.go_back() {
            warn!(error = %err, "Monel go_back command failed");
            self.dispatch_event(&MonelEvent::Error(Str::from(err.to_string())));
        }
        self.pump_updates();
    }

    /// Navigates forward in history.
    pub fn go_forward(&self) {
        if let Err(err) = self.backend.go_forward() {
            warn!(error = %err, "Monel go_forward command failed");
            self.dispatch_event(&MonelEvent::Error(Str::from(err.to_string())));
        }
        self.pump_updates();
    }

    /// Reloads the active page.
    pub fn reload(&self) {
        if let Err(err) = self.backend.reload() {
            warn!(error = %err, "Monel reload command failed");
            self.dispatch_event(&MonelEvent::Error(Str::from(err.to_string())));
        }
        self.pump_updates();
    }

    /// Stops any active load.
    pub fn stop(&self) {
        if let Err(err) = self.backend.stop() {
            warn!(error = %err, "Monel stop command failed");
        }
        self.pump_updates();
    }

    /// Updates the page zoom factor (clamped to `0.5..=3.0`).
    pub fn set_zoom(&self, zoom: f32) {
        let clamped = clamp_zoom(zoom);
        if (self.zoom.snapshot() - clamped).abs() > 1e-4 {
            self.zoom.set(clamped);
        }
        if let Err(err) = self.backend.set_zoom(clamped) {
            warn!(zoom = clamped, error = %err, "Monel set_zoom command failed");
        }
        self.pump_updates();
    }

    /// Resets page zoom to 100% (`1.0`).
    pub fn reset_zoom(&self) {
        self.set_zoom(DEFAULT_ZOOM);
    }

    /// Searches for `query` in the active document (`forward = true` for next).
    pub fn find_in_page(&self, query: impl Into<Str>, forward: bool) {
        let query = query.into();
        if let Err(err) = self.backend.find_in_page(query.as_str(), forward) {
            warn!(query = %query, error = %err, "Monel find_in_page command failed");
        }
        self.pump_updates();
    }

    /// Restarts the underlying auxiliary engine process after a crash.
    pub fn restart_engine(&self) {
        if let Err(err) = self.backend.restart() {
            let reason = Str::from(err.to_string());
            self.engine_status
                .set(EngineStatus::Crashed(reason.clone()));
            self.dispatch_event(&MonelEvent::EngineCrashed(reason));
        }
        self.pump_updates();
    }

    /// Evaluates JavaScript in the active document and resolves with JSON output.
    ///
    /// # Errors
    ///
    /// Returns [`MonelError`] if the engine is crashed, JS is disabled, or the
    /// reply channel closes.
    pub async fn eval_js(&self, script: impl Into<Str>) -> Result<Str, MonelError> {
        let script = script.into();
        let (reply, rx) = JsEvalReply::channel();
        self.backend.eval_js(script.as_str(), reply);
        let value = rx.recv().await.map_err(|_| {
            MonelError::BackendDisconnected("JavaScript reply channel closed".to_owned())
        })??;
        Ok(Str::from(value))
    }

    /// Dispatches a translated surface input event to the backend.
    pub fn send_input(&self, event: MonelInputEvent) {
        self.backend.dispatch_input(event);
    }

    /// Reads plain text from the host system clipboard on a background thread
    /// (via `waterkit-clipboard`) and dispatches it to the sandboxed engine as
    /// [`MonelInputEvent::Paste`] so Process 2 never requires pasteboard access.
    pub fn paste_from_clipboard(&self) {
        let backend = Arc::clone(&self.backend);
        std::thread::spawn(move || {
            let Ok(clipboard) = waterkit_clipboard::Clipboard::new() else {
                return;
            };
            if let Ok(Some(text)) = pollster::block_on(clipboard.text())
                && !text.is_empty()
            {
                backend.dispatch_input(MonelInputEvent::Paste(text));
            }
        });
    }

    /// Shuts down the backend session cleanly.
    pub fn shutdown(&self) {
        self.favicon.set(None);
        self.backend.shutdown();
    }

    /// Drains all pending [`BackendUpdate`] messages onto the UI-thread
    /// reactive `Binding`s. Returns the number of processed updates.
    pub fn pump_updates(&self) -> usize {
        let mut count = 0;
        while let Ok(update) = self.updates_rx.try_recv() {
            self.apply_update(update);
            count += 1;
        }
        count
    }

    /// Awaits the next update batch from the backend and applies it on the UI
    /// thread. Returns `false` when the channel is closed.
    pub async fn wait_and_pump(&self) -> bool {
        let Ok(first) = self.updates_rx.recv().await else {
            return false;
        };
        self.apply_update(first);
        self.pump_updates();
        true
    }

    fn apply_update(&self, update: BackendUpdate) {
        match update {
            BackendUpdate::Url(url) => {
                let url = Str::from(url);
                if self.url.snapshot() != url {
                    self.url.set(url);
                }
            }
            BackendUpdate::Title(title) => {
                let title = Str::from(title);
                if self.title.snapshot() != title {
                    self.title.set(title);
                }
            }
            BackendUpdate::Progress(progress) => {
                if (self.progress.snapshot() - progress).abs() > 1e-4 {
                    self.progress.set(progress);
                }
            }
            BackendUpdate::NavigationState {
                can_go_back,
                can_go_forward,
            } => {
                if self.can_go_back.snapshot() != can_go_back {
                    self.can_go_back.set(can_go_back);
                }
                if self.can_go_forward.snapshot() != can_go_forward {
                    self.can_go_forward.set(can_go_forward);
                }
            }
            BackendUpdate::IsLoading(loading) => {
                if self.is_loading.snapshot() != loading {
                    self.is_loading.set(loading);
                }
            }
            BackendUpdate::IsSecure(secure) => {
                if self.is_secure.snapshot() != secure {
                    self.is_secure.set(secure);
                }
            }
            BackendUpdate::EngineStatus(status) => {
                let status = EngineStatus::from(status);
                if self.engine_status.snapshot() != status {
                    self.engine_status.set(status);
                }
            }
            BackendUpdate::Zoom(zoom) => {
                let clamped = clamp_zoom(zoom);
                if (self.zoom.snapshot() - clamped).abs() > 1e-4 {
                    self.zoom.set(clamped);
                }
            }
            BackendUpdate::FindMatches(active, total) => {
                if self.find_matches.snapshot() != (active, total) {
                    self.find_matches.set((active, total));
                }
            }
            BackendUpdate::ImeCaret(caret) => {
                self.ime_caret.set(caret);
            }
            BackendUpdate::Favicon { side, rgba } => {
                self.set_favicon_image(side, rgba);
            }
            BackendUpdate::Event(event) => {
                // A new document (including a same-URL reload) or an engine
                // crash invalidates the previous document's icon; an SPA
                // same-document URL update keeps it.
                if matches!(
                    event,
                    BackendEvent::WillNavigate { .. }
                        | BackendEvent::Committed {
                            same_document: false,
                            ..
                        }
                        | BackendEvent::EngineCrashed(_)
                ) {
                    self.favicon.set(None);
                }
                self.dispatch_event(&event.into());
            }
        }
    }

    fn set_favicon_image(&self, side: u32, rgba: Vec<u8>) {
        let Some(expected) = (side as usize)
            .checked_mul(side as usize)
            .and_then(|px| px.checked_mul(4))
        else {
            warn!(side, "dropped favicon with overflowing pixel dimensions");
            return;
        };
        if rgba.len() != expected {
            warn!(
                side,
                expected,
                actual = rgba.len(),
                "dropped favicon with malformed pixel data"
            );
            return;
        }
        match ImageSource::new(PixelBuffer::new(side, side, PixelFormat::Rgba8, rgba)) {
            Ok(image) => self.favicon.set(Some(image)),
            Err(err) => warn!(%err, "dropped favicon the image pipeline rejected"),
        }
    }

    fn dispatch_event(&self, event: &MonelEvent) {
        let listeners = self.event_listeners.borrow().clone();
        for listener in listeners {
            listener(event.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use crate::backend::{JsEvalReply, MonelEngineBackend, MonelEngineSink};
    use crate::proxy::MonelProxy;
    use crate::types::{MonelConfig, MonelError, MonelInputEvent};

    struct RecordingBackend {
        inputs: Arc<Mutex<Vec<MonelInputEvent>>>,
    }

    impl MonelEngineBackend for RecordingBackend {
        fn start(&self, _config: &MonelConfig, _sink: MonelEngineSink) -> Result<(), MonelError> {
            Ok(())
        }
        fn navigate(&self, _url: &str) -> Result<(), MonelError> {
            Ok(())
        }
        fn load_html(&self, _html: &str, _base_url: &str) -> Result<(), MonelError> {
            Ok(())
        }
        fn go_back(&self) -> Result<(), MonelError> {
            Ok(())
        }
        fn go_forward(&self) -> Result<(), MonelError> {
            Ok(())
        }
        fn reload(&self) -> Result<(), MonelError> {
            Ok(())
        }
        fn stop(&self) -> Result<(), MonelError> {
            Ok(())
        }
        fn set_zoom(&self, _zoom: f32) -> Result<(), MonelError> {
            Ok(())
        }
        fn find_in_page(&self, _query: &str, _forward: bool) -> Result<(), MonelError> {
            Ok(())
        }
        fn restart(&self) -> Result<(), MonelError> {
            Ok(())
        }
        fn eval_js(&self, _script: &str, reply: JsEvalReply) {
            reply.resolve(Ok(String::new()));
        }
        fn dispatch_input(&self, event: MonelInputEvent) {
            self.inputs.lock().expect("lock").push(event);
        }
    }

    #[test]
    fn set_input_active_toggles_flag_and_blurs_on_deactivation() {
        let inputs = Arc::new(Mutex::new(Vec::new()));
        let backend: Arc<dyn MonelEngineBackend> = Arc::new(RecordingBackend {
            inputs: Arc::clone(&inputs),
        });
        let proxy = MonelProxy::start_resilient(&MonelConfig::new("about:blank"), &backend);
        assert!(proxy.is_input_active());

        proxy.set_input_active(false);
        assert!(!proxy.is_input_active());
        assert_eq!(
            *inputs.lock().expect("lock"),
            vec![MonelInputEvent::Focus(false)]
        );

        // Idempotent deactivation must not spam Focus(false).
        proxy.set_input_active(false);
        assert_eq!(inputs.lock().expect("lock").len(), 1);

        proxy.set_input_active(true);
        assert!(proxy.is_input_active());
    }
}
