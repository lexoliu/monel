//! Core configuration, status, event, error, and input types for `monel-waterui`.

use thiserror::Error;
use waterui::Str;
use waterui::graphics::input::{
    Code, GesturePhase, Key, Modifiers, NamedKey, ScrollPhase, ScrollUnit, SurfaceInputEvent,
    SurfacePointerButton,
};

/// Default zoom factor (100%).
pub const DEFAULT_ZOOM: f32 = 1.0;
/// Minimum supported zoom factor (50%).
pub const MIN_ZOOM: f32 = 0.5;
/// Maximum supported zoom factor (300%).
pub const MAX_ZOOM: f32 = 3.0;

/// Process isolation policy for an embedded Monel engine instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum SandboxMode {
    /// Each tab or `MonelView` runs in an isolated sandboxed auxiliary engine process.
    #[default]
    PerTab,
    /// Tabs within the same profile share a sandboxed auxiliary engine process.
    SharedEngine,
}

/// Lifecycle state of the underlying Monel engine process.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum EngineStatus {
    /// The auxiliary engine process is launching and initializing.
    #[default]
    Starting,
    /// The engine process is healthy and rendering frames.
    Running,
    /// The engine process crashed or terminated unexpectedly with an exact diagnostic.
    Crashed(Str),
}

impl EngineStatus {
    /// Returns `true` when the engine has crashed.
    #[must_use]
    pub const fn is_crashed(&self) -> bool {
        matches!(self, Self::Crashed(_))
    }

    /// Returns the crash diagnostic message when in [`EngineStatus::Crashed`].
    #[must_use]
    pub fn crash_reason(&self) -> Option<&str> {
        match self {
            Self::Crashed(reason) => Some(reason.as_str()),
            Self::Starting | Self::Running => None,
        }
    }
}

/// Configuration used when constructing a [`crate::MonelView`].
#[derive(Debug, Clone, PartialEq)]
pub struct MonelConfig {
    /// Initial URL loaded when the view starts.
    pub initial_url: String,
    /// Optional custom User-Agent header override.
    pub user_agent: Option<String>,
    /// Initial page zoom factor (clamped to [`MIN_ZOOM..=MAX_ZOOM`]).
    pub initial_zoom: f32,
    /// Sandbox isolation mode for the auxiliary engine process.
    pub sandbox_mode: SandboxMode,
    /// Whether JavaScript execution is enabled in the `WebContent` process.
    pub javascript_enabled: bool,
}

impl Default for MonelConfig {
    fn default() -> Self {
        Self {
            initial_url: "monel://newtab".to_owned(),
            user_agent: None,
            initial_zoom: DEFAULT_ZOOM,
            sandbox_mode: SandboxMode::PerTab,
            javascript_enabled: true,
        }
    }
}

impl MonelConfig {
    /// Creates a configuration targeting `initial_url`.
    #[must_use]
    pub fn new(initial_url: impl Into<String>) -> Self {
        Self {
            initial_url: initial_url.into(),
            ..Self::default()
        }
    }

    /// Overrides the User-Agent string.
    #[must_use]
    pub fn user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = Some(user_agent.into());
        self
    }

    /// Sets the initial zoom factor, clamped to [`MIN_ZOOM..=MAX_ZOOM`].
    #[must_use]
    pub fn initial_zoom(mut self, zoom: f32) -> Self {
        self.initial_zoom = clamp_zoom(zoom);
        self
    }

    /// Selects the sandbox isolation mode.
    #[must_use]
    pub const fn sandbox_mode(mut self, mode: SandboxMode) -> Self {
        self.sandbox_mode = mode;
        self
    }

    /// Enables or disables JavaScript execution.
    #[must_use]
    pub const fn javascript_enabled(mut self, enabled: bool) -> Self {
        self.javascript_enabled = enabled;
        self
    }
}

/// Clamps a requested zoom factor to valid finite bounds.
#[must_use]
pub fn clamp_zoom(zoom: f32) -> f32 {
    if zoom.is_finite() {
        zoom.clamp(MIN_ZOOM, MAX_ZOOM)
    } else {
        DEFAULT_ZOOM
    }
}

/// High-level browser lifecycle and navigation events emitted by [`crate::MonelView`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum MonelEvent {
    /// A navigation is about to start for `url`.
    WillNavigate {
        /// Destination URL.
        url: Str,
    },
    /// Load progress updated (`0.0..=1.0`).
    Loading {
        /// Current load progress fraction.
        progress: f32,
    },
    /// The active document finished loading.
    Loaded {
        /// Final committed URL.
        url: Str,
        /// Final document title.
        title: Str,
    },
    /// The document title changed.
    TitleChanged(Str),
    /// A navigation or page error occurred.
    Error(Str),
    /// The auxiliary engine process crashed and was contained.
    EngineCrashed(Str),
    /// The auxiliary engine process restarted after a crash.
    EngineRestarted,
    /// A navigation committed (including HTTP redirects and SPA history updates).
    Committed {
        /// Final committed URL.
        url: Str,
    },
    /// The page requested opening a URL in a new tab/window.
    NewTabRequested {
        /// Target URL.
        url: Str,
    },
    /// A download was requested by the page.
    DownloadRequested {
        /// Download URL.
        url: Str,
        /// Suggested filename, if known.
        suggested_filename: Option<Str>,
    },
}

/// Errors produced by `monel-waterui` commands and backend operations.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum MonelError {
    /// The provided URL was empty or invalid.
    #[error("invalid URL '{url}': {reason}")]
    InvalidUrl {
        /// Input string that failed validation.
        url: String,
        /// Exact validation diagnostic.
        reason: String,
    },
    /// The engine is currently crashed and must be restarted first.
    #[error("engine is crashed: {0}")]
    EngineCrashed(String),
    /// JavaScript evaluation failed or timed out.
    #[error("JavaScript evaluation failed: {0}")]
    JsEvalFailed(String),
    /// Backend command dispatch failed because the engine channel closed.
    #[error("engine backend disconnected: {0}")]
    BackendDisconnected(String),
    /// The backend failed to initialize or execute a command.
    #[error("engine backend error: {0}")]
    Backend(String),
}

/// Pointer button identity forwarded across the IPC boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MonelPointerButton {
    /// Primary mouse button or touch tap.
    Primary,
    /// Secondary (context) mouse button.
    Secondary,
    /// Middle mouse button.
    Middle,
    /// Browser history back button.
    Back,
    /// Browser history forward button.
    Forward,
}

impl From<SurfacePointerButton> for MonelPointerButton {
    fn from(value: SurfacePointerButton) -> Self {
        match value {
            SurfacePointerButton::Primary => Self::Primary,
            SurfacePointerButton::Secondary => Self::Secondary,
            SurfacePointerButton::Middle => Self::Middle,
            SurfacePointerButton::Back => Self::Back,
            SurfacePointerButton::Forward => Self::Forward,
        }
    }
}

/// Scroll delta unit forwarded to the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MonelScrollUnit {
    /// Discrete wheel notches (lines).
    Line,
    /// Pixel-precise deltas (trackpad / touch).
    Pixel,
}

impl From<ScrollUnit> for MonelScrollUnit {
    fn from(value: ScrollUnit) -> Self {
        match value {
            ScrollUnit::Line => Self::Line,
            ScrollUnit::Pixel => Self::Pixel,
        }
    }
}

/// Continuous gesture phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MonelGesturePhase {
    /// Gesture started.
    Started,
    /// Gesture moved.
    Moved,
    /// Gesture ended normally.
    Ended,
    /// Gesture cancelled.
    Cancelled,
}

impl From<GesturePhase> for MonelGesturePhase {
    fn from(value: GesturePhase) -> Self {
        match value {
            GesturePhase::Started => Self::Started,
            GesturePhase::Moved => Self::Moved,
            GesturePhase::Ended => Self::Ended,
            GesturePhase::Cancelled => Self::Cancelled,
        }
    }
}

/// Scroll gesture phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MonelScrollPhase {
    /// Single discrete wheel delta.
    Discrete,
    /// Active finger contact on trackpad/touchscreen.
    Contact(MonelGesturePhase),
    /// Kinetic momentum after lift-off.
    Momentum(MonelGesturePhase),
}

impl From<ScrollPhase> for MonelScrollPhase {
    fn from(value: ScrollPhase) -> Self {
        match value {
            ScrollPhase::Discrete => Self::Discrete,
            ScrollPhase::Contact(phase) => Self::Contact(phase.into()),
            ScrollPhase::Momentum(phase) => Self::Momentum(phase.into()),
        }
    }
}

/// Portable modifier bitmask translated from [`Modifiers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct MonelKeyModifiers {
    /// Shift modifier held.
    pub shift: bool,
    /// Control modifier held.
    pub control: bool,
    /// Alt / Option modifier held.
    pub alt: bool,
    /// Meta / Command / Super modifier held.
    pub meta: bool,
}

impl From<Modifiers> for MonelKeyModifiers {
    fn from(modifiers: Modifiers) -> Self {
        Self {
            shift: modifiers.contains(Modifiers::SHIFT),
            control: modifiers.contains(Modifiers::CONTROL),
            alt: modifiers.contains(Modifiers::ALT),
            meta: modifiers.contains(Modifiers::META),
        }
    }
}

/// Typed input event translated from `WaterUI`'s [`SurfaceInputEvent`] for IPC
/// dispatch to the Monel engine backend.
#[derive(Debug, Clone, PartialEq)]
pub enum MonelInputEvent {
    /// Viewport resized in logical points with display scale factor.
    Resize {
        /// Logical width in points.
        width: f64,
        /// Logical height in points.
        height: f64,
        /// Physical pixels per logical point.
        scale: f32,
    },
    /// Keyboard focus changed.
    Focus(bool),
    /// Modifier key state changed outside a key event.
    Modifiers(MonelKeyModifiers),
    /// Pointer moved in surface-local logical coordinates.
    PointerMove {
        /// Horizontal offset in logical points.
        x: f64,
        /// Vertical offset in logical points.
        y: f64,
    },
    /// Pointer button pressed or released.
    PointerButton {
        /// `true` for press, `false` for release.
        pressed: bool,
        /// Button identity.
        button: MonelPointerButton,
        /// Horizontal offset in logical points.
        x: f64,
        /// Vertical offset in logical points.
        y: f64,
        /// Multi-click count (1, 2, 3, ...).
        click_count: u32,
    },
    /// Scroll wheel or trackpad glide.
    Scroll {
        /// Pointer horizontal offset in logical points.
        x: f64,
        /// Pointer vertical offset in logical points.
        y: f64,
        /// Horizontal scroll delta.
        delta_x: f64,
        /// Vertical scroll delta.
        delta_y: f64,
        /// Line or pixel unit.
        unit: MonelScrollUnit,
        /// Discrete, contact, or momentum phase.
        phase: MonelScrollPhase,
    },
    /// Physical + logical key press or release.
    Key {
        /// `true` for key down, `false` for key up.
        pressed: bool,
        /// Logical W3C key name/character.
        key: String,
        /// Physical W3C keyboard code.
        code: String,
        /// Whether the logical key is a named key.
        is_named_key: bool,
        /// Active modifier keys.
        modifiers: MonelKeyModifiers,
        /// Whether generated by key auto-repeat.
        repeat: bool,
    },
    /// Committed text insertion.
    TextInput(String),
    /// Pasted clipboard text.
    Paste(String),
    /// IME composition started.
    CompositionStart,
    /// IME pre-edit composition updated.
    CompositionUpdate {
        /// Current pre-edit text.
        text: String,
        /// Byte caret offset inside `text`, if known.
        caret: Option<usize>,
    },
    /// IME composition committed.
    CompositionCommit(String),
    /// IME composition cancelled.
    CompositionCancel,
}

/// Translates every variant of `WaterUI`'s [`SurfaceInputEvent`] into a typed
/// [`MonelInputEvent`] ready for IPC or engine dispatch.
#[must_use]
pub fn translate_surface_input(event: &SurfaceInputEvent) -> MonelInputEvent {
    match event {
        SurfaceInputEvent::Resize { size, scale } => MonelInputEvent::Resize {
            width: size.width,
            height: size.height,
            scale: *scale,
        },
        SurfaceInputEvent::Focus(focused) => MonelInputEvent::Focus(*focused),
        SurfaceInputEvent::Modifiers(modifiers) => MonelInputEvent::Modifiers((*modifiers).into()),
        SurfaceInputEvent::PointerMove { position } => MonelInputEvent::PointerMove {
            x: position.x,
            y: position.y,
        },
        SurfaceInputEvent::PointerButton {
            pressed,
            button,
            position,
            click_count,
        } => MonelInputEvent::PointerButton {
            pressed: *pressed,
            button: (*button).into(),
            x: position.x,
            y: position.y,
            click_count: click_count.get(),
        },
        SurfaceInputEvent::Scroll {
            position,
            delta_x,
            delta_y,
            unit,
            phase,
        } => MonelInputEvent::Scroll {
            x: position.x,
            y: position.y,
            delta_x: *delta_x,
            delta_y: *delta_y,
            unit: (*unit).into(),
            phase: (*phase).into(),
        },
        SurfaceInputEvent::Key {
            pressed,
            key,
            code,
            modifiers,
            repeat,
        } => {
            let (key_str, is_named_key) = format_key(key);
            MonelInputEvent::Key {
                pressed: *pressed,
                key: key_str,
                code: format!("{code:?}"),
                is_named_key,
                modifiers: (*modifiers).into(),
                repeat: *repeat,
            }
        }
        SurfaceInputEvent::TextInput(text) => MonelInputEvent::TextInput(text.to_string()),
        SurfaceInputEvent::Paste(text) => MonelInputEvent::Paste(text.to_string()),
        SurfaceInputEvent::CompositionStart => MonelInputEvent::CompositionStart,
        SurfaceInputEvent::CompositionUpdate { text, caret } => {
            MonelInputEvent::CompositionUpdate {
                text: text.to_string(),
                caret: *caret,
            }
        }
        SurfaceInputEvent::CompositionCommit(text) => {
            MonelInputEvent::CompositionCommit(text.to_string())
        }
        SurfaceInputEvent::CompositionCancel => MonelInputEvent::CompositionCancel,
    }
}

fn format_key(key: &Key) -> (String, bool) {
    match key {
        Key::Named(named) => (format_named_key(*named), true),
        Key::Character(ch) => (ch.clone(), false),
    }
}

fn format_named_key(named: NamedKey) -> String {
    format!("{named:?}")
}

/// Returns `true` if `code` represents a standard browser shortcut key that
/// should bubble to host menus when `Meta`/`Control` is held.
#[must_use]
pub const fn is_host_shortcut_candidate(
    code: Code,
    modifiers: Modifiers,
    is_editable_focused: bool,
) -> bool {
    if is_editable_focused {
        return false;
    }
    let has_command = modifiers.contains(Modifiers::CONTROL) || modifiers.contains(Modifiers::META);
    has_command
        && matches!(
            code,
            Code::KeyT
                | Code::KeyW
                | Code::KeyF
                | Code::KeyL
                | Code::KeyR
                | Code::KeyQ
                | Code::BracketLeft
                | Code::BracketRight
                | Code::Equal
                | Code::Minus
                | Code::Digit0
                | Code::KeyD
                | Code::KeyJ
                | Code::KeyY
                | Code::Comma
        )
}

/// Returns `true` if a key-press event represents a platform Paste shortcut
/// (`Cmd+V` on Apple platforms, `Ctrl+V` elsewhere) without `Alt`.
#[must_use]
pub const fn is_paste_shortcut(code: Code, modifiers: Modifiers) -> bool {
    if !matches!(code, Code::KeyV) || modifiers.contains(Modifiers::ALT) {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        modifiers.contains(Modifiers::META)
    }
    #[cfg(not(target_os = "macos"))]
    {
        modifiers.contains(Modifiers::CONTROL)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_shortcuts_bubble_navigation_and_paste_shortcut_matches_platform() {
        assert!(is_host_shortcut_candidate(
            Code::BracketLeft,
            Modifiers::META,
            false
        ));
        assert!(is_host_shortcut_candidate(
            Code::BracketRight,
            Modifiers::META,
            false
        ));
        assert!(!is_host_shortcut_candidate(
            Code::KeyV,
            Modifiers::META,
            false
        ));
        #[cfg(target_os = "macos")]
        {
            assert!(is_paste_shortcut(Code::KeyV, Modifiers::META));
            assert!(!is_paste_shortcut(
                Code::KeyV,
                Modifiers::META | Modifiers::ALT
            ));
        }
        #[cfg(not(target_os = "macos"))]
        {
            assert!(is_paste_shortcut(Code::KeyV, Modifiers::CONTROL));
            assert!(!is_paste_shortcut(
                Code::KeyV,
                Modifiers::CONTROL | Modifiers::ALT
            ));
        }
    }
}
