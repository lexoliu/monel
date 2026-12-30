//! Embeddable [`MonelView`] `WaterUI` component, `.proxy_scope(...)` builder,
//! input event wiring, and crash-recovery overlay.

use std::rc::Rc;
use std::sync::Arc;

use waterui::border::Border as ViewBorder;
use waterui::graphics::GpuView;
use waterui::graphics::input::{SurfaceInputEvent, SurfaceInputHandling};
use waterui::prelude::*;
use waterui::theme::color::{
    Border as BorderColor, Error as ErrorColor, Foreground, MutedForeground, Surface,
};
use waterui::widget::condition::when;

use crate::backend::{LocalSceneBackend, MonelEngineBackend};
use crate::proxy::MonelProxy;
use crate::surface::{DisplayClock, MonelGpuSurface};
use crate::types::{
    EngineStatus, MonelConfig, MonelEvent, is_host_shortcut_candidate, is_paste_shortcut,
    translate_surface_input,
};

type EventHandler = Rc<dyn Fn(MonelEvent)>;

/// Embeddable `WaterUI` web-content component backed by Monel's GPU surface and
/// sandboxed engine backend.
///
/// Mirrors `WaterUI`'s `WebView` API:
/// - `MonelView::open(url)` / `MonelView::with_config(config)`
/// - `.on_event(|event: MonelEvent| ...)`
/// - `.proxy_scope(|page, proxy: MonelProxy| ...)`
pub struct MonelView {
    config: MonelConfig,
    backend: Option<Arc<dyn MonelEngineBackend>>,
    event_handlers: Vec<EventHandler>,
}

impl std::fmt::Debug for MonelView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MonelView")
            .field("config", &self.config)
            .field("has_custom_backend", &self.backend.is_some())
            .finish_non_exhaustive()
    }
}

impl MonelView {
    /// Opens `url` in a new [`MonelView`] with default configuration.
    #[must_use]
    pub fn open(url: impl Into<String>) -> Self {
        Self::with_config(MonelConfig::new(url))
    }

    /// Creates a [`MonelView`] from an explicit [`MonelConfig`].
    #[must_use]
    pub fn with_config(config: MonelConfig) -> Self {
        Self {
            config,
            backend: None,
            event_handlers: Vec::new(),
        }
    }

    /// Attaches a custom [`MonelEngineBackend`] (such as the Wave 2 auxiliary
    /// IPC engine client). Defaults to [`LocalSceneBackend`] when omitted.
    #[must_use]
    pub fn backend(mut self, backend: impl MonelEngineBackend) -> Self {
        self.backend = Some(Arc::new(backend));
        self
    }

    /// Attaches a shared [`MonelEngineBackend`] trait object.
    #[must_use]
    pub fn shared_backend(mut self, backend: Arc<dyn MonelEngineBackend>) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Sets the initial page zoom factor.
    #[must_use]
    pub fn zoom(mut self, zoom: f32) -> Self {
        self.config = self.config.initial_zoom(zoom);
        self
    }

    /// Overrides the User-Agent string.
    #[must_use]
    pub fn user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.config = self.config.user_agent(user_agent);
        self
    }

    /// Subscribes to high-level lifecycle [`MonelEvent`]s emitted by the engine.
    #[must_use]
    pub fn on_event(mut self, handler: impl Fn(MonelEvent) + 'static) -> Self {
        self.event_handlers.push(Rc::new(handler));
        self
    }

    /// Consumes this builder, initializes its [`MonelProxy`] and GPU surface,
    /// and passes `(page, proxy)` to `scope` while also injecting `proxy` into
    /// the returned view's environment via `.state(&proxy)`.
    pub fn proxy_scope<F, V>(self, scope: F) -> MonelProxyScope<F>
    where
        F: FnOnce(MonelSurfaceView, MonelProxy) -> V + 'static,
        V: View,
    {
        let (surface, proxy) = self.build_parts();
        MonelProxyScope {
            surface,
            proxy,
            scope,
        }
    }

    /// Builds the live [`MonelSurfaceView`] and its paired [`MonelProxy`]
    /// directly for container-managed multi-tab workspaces.
    #[must_use]
    pub fn build_parts(self) -> (MonelSurfaceView, MonelProxy) {
        let backend = self
            .backend
            .unwrap_or_else(|| Arc::new(LocalSceneBackend::new()));
        let proxy = MonelProxy::start_resilient(&self.config, &backend);
        for handler in self.event_handlers {
            proxy.add_event_listener(move |event| handler(event));
        }
        let surface = MonelSurfaceView {
            proxy: proxy.clone(),
        };
        (surface, proxy)
    }
}

impl View for MonelView {
    fn body(self, _env: &Environment) -> impl View {
        let (surface, proxy) = self.build_parts();
        surface.state(&proxy)
    }
}

/// View produced by [`MonelView::proxy_scope`], injecting [`MonelProxy`] via
/// `.state(&proxy)` around the caller-provided layout.
#[derive(Debug)]
pub struct MonelProxyScope<F> {
    surface: MonelSurfaceView,
    proxy: MonelProxy,
    scope: F,
}

impl<F, V> View for MonelProxyScope<F>
where
    F: FnOnce(MonelSurfaceView, MonelProxy) -> V + 'static,
    V: View,
{
    fn body(self, _env: &Environment) -> impl View {
        let proxy = self.proxy;
        (self.scope)(self.surface, proxy.clone()).state(&proxy)
    }
}

/// The live GPU-backed web surface view plus native `WaterUI` crash-recovery
/// overlay.
#[derive(Debug, Clone)]
pub struct MonelSurfaceView {
    proxy: MonelProxy,
}

impl MonelSurfaceView {
    /// Returns the [`MonelProxy`] controlling this surface.
    #[must_use]
    pub const fn proxy(&self) -> &MonelProxy {
        &self.proxy
    }
}

impl View for MonelSurfaceView {
    fn body(self, _env: &Environment) -> impl View {
        let proxy = self.proxy;
        let sink = proxy.scene_replay();
        let gpu_surface = MonelGpuSurface::new(sink.clone());
        let mut clock = DisplayClock::new(sink.clone());
        let (active, demand) = match sink.subscribe_display() {
            Ok(subscription) => subscription,
            Err(message) => {
                tracing::error!("{message}");
                return Err(text(message));
            }
        };
        let ticking = Binding::bool(active);

        let input_proxy = proxy.clone();
        let frame_proxy = proxy.clone();
        let caret_proxy = proxy.clone();
        let title_label = proxy.title().map(Some);
        let url_value = proxy.url().map(Some);

        let gpu_view = GpuView::new(gpu_surface)
            .offered_label(title_label)
            .offered_value(url_value)
            .on_ime_caret(move || {
                caret_proxy.pump_updates();
                caret_proxy.ime_caret()
            })
            .on_frame(move || {
                frame_proxy.pump_updates();
            })
            .on_input(move |event: &SurfaceInputEvent| {
                if !input_proxy.is_input_active()
                    && !matches!(event, SurfaceInputEvent::Resize { .. })
                {
                    return SurfaceInputHandling::Ignored;
                }
                if let SurfaceInputEvent::Key {
                    pressed: true,
                    code,
                    modifiers,
                    ..
                } = event
                    && is_paste_shortcut(*code, *modifiers)
                {
                    input_proxy.paste_from_clipboard();
                    return SurfaceInputHandling::Handled;
                }
                let translated = translate_surface_input(event);
                input_proxy.send_input(translated);
                match event {
                    SurfaceInputEvent::Key {
                        code, modifiers, ..
                    } if is_host_shortcut_candidate(*code, *modifiers, false) => {
                        SurfaceInputHandling::Ignored
                    }
                    SurfaceInputEvent::Key { .. }
                    | SurfaceInputEvent::PointerButton { .. }
                    | SurfaceInputEvent::Scroll { .. }
                    | SurfaceInputEvent::TextInput(_)
                    | SurfaceInputEvent::Paste(_)
                    | SurfaceInputEvent::CompositionStart
                    | SurfaceInputEvent::CompositionUpdate { .. }
                    | SurfaceInputEvent::CompositionCommit(_)
                    | SurfaceInputEvent::CompositionCancel => SurfaceInputHandling::Handled,
                    _ => SurfaceInputHandling::Ignored,
                }
            })
            .on_animation_frame(ticking.clone(), move |frame: AnimationFrame| {
                clock.tick(frame.presentation_time(), frame.delta());
            })
            .task(move || async move {
                while let Ok(active) = demand.recv().await {
                    ticking.set(active);
                }
            })
            .a11y_id("monel.web_surface");

        let status_signal = proxy.engine_status();
        let is_crashed = status_signal.map(|status| status.is_crashed());
        let crash_reason = status_signal
            .map(|status| match status {
                EngineStatus::Crashed(reason) => reason,
                EngineStatus::Starting | EngineStatus::Running => Str::from_static(""),
            })
            .computed();

        let task_proxy = proxy.clone();
        let zoom_binding = proxy.zoom();

        Ok(zstack((
            gpu_view,
            when(is_crashed, move || crash_recovery_overlay(&crash_reason)).otherwise(|| ()),
        ))
        .on_change(&zoom_binding, |next_zoom: f32, p: MonelProxy| {
            p.set_zoom(next_zoom);
        })
        .task(move || async move { while task_proxy.wait_and_pump().await {} })
        .state(&proxy))
    }
}

fn summarize_crash_reason(raw: &str) -> Str {
    const MAX_CHARS: usize = 520;
    let trimmed = raw.trim();
    if trimmed.chars().count() <= MAX_CHARS {
        return Str::from(trimmed.to_owned());
    }
    let first_line = trimmed.lines().next().unwrap_or("");
    let prefix: String = first_line.chars().take(220).collect();
    let tail_budget = MAX_CHARS.saturating_sub(prefix.chars().count() + 12);
    let tail_chars: Vec<char> = trimmed.chars().collect();
    let tail: String = tail_chars[tail_chars.len().saturating_sub(tail_budget)..]
        .iter()
        .collect();
    Str::from(format!("{prefix}\n...\n{tail}"))
}

fn crash_recovery_overlay(reason: &Computed<Str>) -> impl View + use<> {
    let summary = reason.map(|raw| summarize_crash_reason(raw.as_str()));
    zstack((
        Surface.opacity(0.96),
        vstack((
            text("Aw, Snap! This tab's engine process stopped.")
                .headline()
                .foreground(Foreground),
            scroll(
                text!("{summary}")
                    .caption()
                    .foreground(MutedForeground)
                    .a11y_id("monel.crash.reason"),
            )
            .max_height(150.0)
            .max_width(440.0),
            button("Reload Tab")
                .bordered_prominent()
                .action(|proxy: MonelProxy| {
                    proxy.restart_engine();
                })
                .tint(ErrorColor)
                .a11y_id("monel.crash.reload"),
        ))
        .spacing(12.0)
        .padding_with(20.0)
        .background(Surface)
        .border_with(ViewBorder::new(BorderColor, 1.0).corner_radius(12.0))
        .max_width(480.0)
        .max_height(300.0),
    ))
    .max_width(f32::INFINITY)
    .max_height(f32::INFINITY)
    .a11y_id("monel.crash.overlay")
}
