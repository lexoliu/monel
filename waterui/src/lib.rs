//! Reusable `WaterUI` 0.6.1 embeddable browser component (`MonelView`) backed
//! by Cherenkov zero-copy GPU rendering and a typed engine backend boundary.

pub mod backend;
pub mod proxy;
pub mod surface;
pub mod types;
pub mod view;

pub use backend::{
    BackendEngineStatus, BackendEvent, BackendUpdate, JsEvalReply, LocalSceneBackend,
    MonelEngineBackend, MonelEngineSink,
};
pub use proxy::MonelProxy;
pub use surface::{
    DrainedFrame, MonelGpuSurface, RetainedScrollRoot, SceneReplaySink, step_smooth_scroll,
};
pub use types::{
    DEFAULT_ZOOM, EngineStatus, MAX_ZOOM, MIN_ZOOM, MonelConfig, MonelError, MonelEvent,
    MonelGesturePhase, MonelInputEvent, MonelKeyModifiers, MonelPointerButton, MonelScrollPhase,
    MonelScrollUnit, SandboxMode, clamp_zoom, is_host_shortcut_candidate, translate_surface_input,
};
pub use view::{MonelProxyScope, MonelSurfaceView, MonelView};
