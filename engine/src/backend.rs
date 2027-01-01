//! `SandboxedWebCoreBackend`: Process-1 `MonelEngineBackend` implementation
//! supervising a `heel` `DenyAll`-sandboxed `MonelWebCore` daemon over framed
//! `monel-ipc` pipes, brokering all network traffic through Zenwave, and
//! translating validated display lists into Cherenkov scenes.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use monel_gpu_process::scene::{
    ColorSpace as GpuColorSpace, RetainedLayerCommit, RetainedLayerContent, RetainedLayerOp,
};
use monel_ipc::phase2::{Gpu3dReply, Phase2EngineToHost, Phase2HostToEngine, StorageOriginKey};
use monel_ipc::{
    AsyncFrameReader, CrashRevocationReport, CursorKind, EngineToHost, HostToEngine,
    ImagePixelFormat, IpcEnvelope, IpcError, LayerContentKind, LayerMutation, MAX_MESSAGE_BYTES,
    MAX_SCALE, MAX_VIEWPORT_DIM, MODIFIER_ALT, MODIFIER_CONTROL, MODIFIER_META, MODIFIER_REPEAT,
    MODIFIER_SHIFT, PROTOCOL_VERSION, PointerButtonKind, ProtocolSession, ScrollRoot,
    canvas_2d_image_id, write_frame_async_with_limit,
};
use monel_sandbox::{
    EngineSupervisor, SandboxMode as HeelSandboxMode, TabId, TokioEngineStdin, TokioEngineStdout,
    WebCoreSandboxConfig,
};
use monel_waterui::{
    BackendEngineStatus, BackendEvent, JsEvalReply, MonelConfig, MonelEngineBackend,
    MonelEngineSink, MonelError, MonelGesturePhase, MonelInputEvent, MonelKeyModifiers,
    MonelPointerButton, MonelScrollPhase, MonelScrollUnit, RetainedScrollRoot,
    SandboxMode as UiSandboxMode, clamp_zoom,
};
use tokio::sync::{mpsc, oneshot, watch};
use tracing::{debug, error, info, trace, warn};
use url::Url;

use crate::EngineError;
use crate::media_broker::{MediaBroker, MediaBrokerEvent, MediaBrokerOutput, MediaCapabilities};
use crate::network_broker::{FetchRequestInput, NetworkBroker, NetworkBrokerConfig};
use crate::phase2_adapters::{Gpu3dBridgeAdapter, WebRtcBrokerAdapter, gpu3d_image_id_for_context};
use crate::phase2_broker::{Phase2Broker, Phase2BrokerConfig, ZenwaveFallbackSwInterceptor};
use crate::scene_translate::{
    SceneResourceTable, ipc_color_space_to_gpu, ipc_pixel_format_to_gpu, ipc_sampling_to_gpu,
    translate_layer_properties, translate_prevalidated_frame, translate_prevalidated_packed_frame,
};
use crate::ws_broker::WebSocketBroker;

/// Environment variable overriding automatic `MonelWebCore` executable discovery.
pub const MONEL_WEBCORE_BIN_ENV: &str = "MONEL_WEBCORE_BIN";

const DEFAULT_VIEWPORT_WIDTH: u32 = 1280;
const DEFAULT_VIEWPORT_HEIGHT: u32 = 800;
const DEFAULT_VIEWPORT_SCALE: f32 = 1.0;
const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
const CANVAS_2D_READBACK_TIMEOUT: Duration = Duration::from_secs(5);
const PRIMARY_PAGE_ID: u64 = 1;
const PRIMARY_TAB_ID: TabId = TabId::new(NonZeroU64::MIN);

/// Optional host callback fulfilling `EngineToHost::CanvasReadbackRequest`
/// with tightly packed RGBA8 pixels (`width * height * 4` bytes).
pub type CanvasReadbackHandler =
    Arc<dyn Fn(u64, u32, u32, u32, u32) -> Result<Vec<u8>, String> + Send + Sync>;

/// Discovers the standalone `MonelWebCore` / `monel-webcore` executable.
///
/// Search order:
/// 1. `MONEL_WEBCORE_BIN` environment variable (fails fast if set to a missing/invalid path).
/// 2. Sibling binary next to `std::env::current_exe()` (and its parent directory for Cargo `deps/`).
/// 3. Standard Monel/WebKit build directories relative to `current_dir()` and `current_exe()`.
///
/// # Errors
///
/// Returns [`EngineError::InvalidConfiguredExecutable`] when `MONEL_WEBCORE_BIN` is set
/// to a non-file path, or [`EngineError::ExecutableNotFound`] when no candidate exists.
pub fn discover_webcore_executable() -> Result<PathBuf, EngineError> {
    if let Some(configured) = std::env::var_os(MONEL_WEBCORE_BIN_ENV)
        && !configured.is_empty()
    {
        let path = PathBuf::from(configured);
        let meta =
            std::fs::metadata(&path).map_err(|err| EngineError::InvalidConfiguredExecutable {
                path: path.clone(),
                reason: err.to_string(),
            })?;
        if !meta.is_file() {
            return Err(EngineError::InvalidConfiguredExecutable {
                path,
                reason: "path is not a regular file".to_owned(),
            });
        }
        return Ok(path);
    }

    let exe_suffix = std::env::consts::EXE_SUFFIX;
    let names = [
        format!("MonelWebCore{exe_suffix}"),
        format!("monel-webcore{exe_suffix}"),
    ];

    let mut searched = Vec::new();
    let mut push_candidate = |candidate: PathBuf| {
        if !searched.contains(&candidate) {
            searched.push(candidate);
        }
    };

    if let Ok(current_exe) = std::env::current_exe()
        && let Some(exe_dir) = current_exe.parent()
    {
        for name in &names {
            push_candidate(exe_dir.join(name));
        }
        if let Some(parent) = exe_dir.parent() {
            for name in &names {
                push_candidate(parent.join(name));
                push_candidate(parent.join("Resources").join(name));
                push_candidate(parent.join("Helpers").join(name));
            }
        }
    }

    let relative_dirs = [
        "build-webkit-linux/bin",
        "build-webkit-macos/bin",
        "build-webkit-windows/bin",
        "build/bin",
        "build",
        "WebKit/WebKitBuild/Release/bin",
        "WebKit/WebKitBuild/Release",
        "WebKit/WebKitBuild/Debug/bin",
        "WebKit/WebKitBuild/Debug",
        "target/release",
        "target/debug",
    ];

    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        if let Some(parent) = cwd.parent() {
            roots.push(parent.to_path_buf());
        }
    }
    if let Ok(current_exe) = std::env::current_exe() {
        for ancestor in current_exe.ancestors().take(6) {
            let p = ancestor.to_path_buf();
            if !roots.contains(&p) {
                roots.push(p);
            }
        }
    }

    for root in &roots {
        for rel in relative_dirs {
            for name in &names {
                push_candidate(root.join(rel).join(name));
            }
        }
    }

    for candidate in &searched {
        if std::fs::metadata(candidate).is_ok_and(|meta| meta.is_file()) {
            return Ok(candidate.clone());
        }
    }

    Err(EngineError::ExecutableNotFound { searched })
}

/// Configuration for [`SandboxedWebCoreBackend`].
#[derive(Clone)]
pub struct SandboxedEngineConfig {
    /// Base `heel::Sandbox` configuration (`DenyAll`, strict filesystem, no GPU/home access).
    pub sandbox: WebCoreSandboxConfig,
    /// Zenwave network broker configuration.
    pub network: NetworkBrokerConfig,
    /// Initial logical viewport `(width, height, scale)` sent in `CreatePage`.
    pub initial_viewport: (u32, u32, f32),
    /// Maximum duration to wait for the `Hello -> Ready` IPC handshake.
    pub handshake_timeout: Duration,
    /// Optional handler for `EngineToHost::CanvasReadbackRequest`.
    pub readback_handler: Option<CanvasReadbackHandler>,
    /// Optional persistence directory for Process-1 Phase 2 storage
    /// (`localStorage`, `IndexedDB`, and `ServiceWorker` registrations).
    pub phase2_data_dir: Option<PathBuf>,
}

impl std::fmt::Debug for SandboxedEngineConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SandboxedEngineConfig")
            .field("sandbox", &self.sandbox)
            .field("network", &self.network)
            .field("initial_viewport", &self.initial_viewport)
            .field("handshake_timeout", &self.handshake_timeout)
            .field("has_readback_handler", &self.readback_handler.is_some())
            .field("phase2_data_dir", &self.phase2_data_dir)
            .finish()
    }
}

impl SandboxedEngineConfig {
    /// Discovers the `MonelWebCore` executable and constructs a default sandboxed configuration.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if executable discovery fails.
    pub fn discover() -> Result<Self, EngineError> {
        let executable = discover_webcore_executable()?;
        Ok(Self::from_executable(executable))
    }

    /// Creates a configuration targeting `executable` with strict `DenyAll` sandbox defaults.
    pub fn from_executable(executable: impl Into<PathBuf>) -> Self {
        Self::from_sandbox_config(WebCoreSandboxConfig::builder(executable).build())
    }

    /// Creates a configuration from an explicit [`WebCoreSandboxConfig`].
    pub fn from_sandbox_config(sandbox: WebCoreSandboxConfig) -> Self {
        Self {
            sandbox,
            network: NetworkBrokerConfig::default(),
            initial_viewport: (
                DEFAULT_VIEWPORT_WIDTH,
                DEFAULT_VIEWPORT_HEIGHT,
                DEFAULT_VIEWPORT_SCALE,
            ),
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
            readback_handler: None,
            phase2_data_dir: None,
        }
    }

    /// Overrides the Zenwave [`NetworkBrokerConfig`].
    #[must_use]
    pub fn network_config(mut self, network: NetworkBrokerConfig) -> Self {
        self.network = network;
        self
    }

    /// Overrides the initial logical viewport `(width, height, scale)`.
    #[must_use]
    pub fn initial_viewport(mut self, width: u32, height: u32, scale: f32) -> Self {
        self.initial_viewport = (
            width.clamp(1, MAX_VIEWPORT_DIM),
            height.clamp(1, MAX_VIEWPORT_DIM),
            if scale.is_finite() && scale > 0.0 {
                scale.min(MAX_SCALE)
            } else {
                DEFAULT_VIEWPORT_SCALE
            },
        );
        self
    }

    /// Overrides the `Hello -> Ready` handshake timeout.
    #[must_use]
    pub const fn handshake_timeout(mut self, timeout: Duration) -> Self {
        self.handshake_timeout = timeout;
        self
    }

    /// Installs an optional GPU canvas readback handler.
    #[must_use]
    pub fn readback_handler(mut self, handler: CanvasReadbackHandler) -> Self {
        self.readback_handler = Some(handler);
        self
    }

    /// Overrides the Process-1 persistence directory for Phase 2 origin-scoped
    /// `localStorage`, `IndexedDB`, and `ServiceWorker` state.
    #[must_use]
    pub fn phase2_data_dir(mut self, data_dir: impl Into<PathBuf>) -> Self {
        self.phase2_data_dir = Some(data_dir.into());
        self
    }
}

#[derive(Debug)]
enum HostCommand {
    Navigate(String),
    LoadHtml { html: String, base_url: String },
    GoBack,
    GoForward,
    Reload,
    Stop,
    SetZoom(f32),
    FindInPage { query: String, forward: bool },
    EvalJs { script: String, reply: JsEvalReply },
    Input(MonelInputEvent),
    UnregisterFont(u64),
    UnregisterImage(u64),
    Restart,
    Shutdown,
}

#[derive(Debug)]
struct SharedState {
    status: BackendEngineStatus,
    cursor: CursorKind,
    engine_pid: Option<u32>,
    active_lease_count: usize,
    registered_font_count: usize,
    registered_image_count: usize,
    last_crash_report: Option<CrashRevocationReport>,
    command_tx: Option<mpsc::UnboundedSender<HostCommand>>,
    javascript_enabled: bool,
    generation: u64,
}

impl Default for SharedState {
    fn default() -> Self {
        Self {
            status: BackendEngineStatus::Starting,
            cursor: CursorKind::Default,
            engine_pid: None,
            active_lease_count: 0,
            registered_font_count: 0,
            registered_image_count: 0,
            last_crash_report: None,
            command_tx: None,
            javascript_enabled: true,
            generation: 0,
        }
    }
}

/// Process-1 [`MonelEngineBackend`] running `MonelWebCore` inside a `heel::Sandbox`
/// (`DenyAll`) and bridging IPC frames, Zenwave HTTP/H2/H3 fetches, and Cherenkov
/// scene submissions to [`MonelEngineSink`].
pub struct SandboxedWebCoreBackend {
    engine_config: SandboxedEngineConfig,
    runtime_handle: Option<tokio::runtime::Handle>,
    shared: Arc<Mutex<SharedState>>,
}

impl std::fmt::Debug for SandboxedWebCoreBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let status = self.status();
        f.debug_struct("SandboxedWebCoreBackend")
            .field("engine_config", &self.engine_config)
            .field("status", &status)
            .field("engine_pid", &self.engine_pid())
            .field("active_lease_count", &self.active_lease_count())
            .finish_non_exhaustive()
    }
}

impl SandboxedWebCoreBackend {
    /// Creates a backend with explicit [`SandboxedEngineConfig`].
    pub fn new(engine_config: SandboxedEngineConfig) -> Self {
        Self {
            engine_config,
            runtime_handle: None,
            shared: Arc::new(Mutex::new(SharedState::default())),
        }
    }

    /// Creates a backend by discovering `MonelWebCore` automatically.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if no `MonelWebCore` executable can be located.
    pub fn discover() -> Result<Self, EngineError> {
        Ok(Self::new(SandboxedEngineConfig::discover()?))
    }

    /// Creates a backend targeting a specific executable path.
    pub fn with_executable(executable: impl Into<PathBuf>) -> Self {
        Self::new(SandboxedEngineConfig::from_executable(executable))
    }

    /// Creates a backend from an explicit [`WebCoreSandboxConfig`].
    pub fn with_sandbox_config(sandbox: WebCoreSandboxConfig) -> Self {
        Self::new(SandboxedEngineConfig::from_sandbox_config(sandbox))
    }

    /// Pins this backend to an explicit Tokio runtime handle.
    #[must_use]
    pub fn with_runtime_handle(mut self, handle: tokio::runtime::Handle) -> Self {
        self.runtime_handle = Some(handle);
        self
    }

    /// Returns the latest engine lifecycle status.
    pub fn status(&self) -> BackendEngineStatus {
        self.shared
            .lock()
            .map_or(BackendEngineStatus::Starting, |s| s.status.clone())
    }

    /// Returns the most recent cursor icon requested by `WebCore`.
    pub fn current_cursor(&self) -> CursorKind {
        self.shared.lock().map_or(CursorKind::Default, |s| s.cursor)
    }

    /// Returns the host PID of the currently running sandboxed engine process, if alive.
    pub fn engine_pid(&self) -> Option<u32> {
        self.shared.lock().ok().and_then(|s| s.engine_pid)
    }

    /// Returns the number of currently active IPC resource leases in `LeaseTable`.
    pub fn active_lease_count(&self) -> usize {
        self.shared.lock().map_or(0, |s| s.active_lease_count)
    }

    /// Returns the number of currently registered fonts.
    pub fn registered_font_count(&self) -> usize {
        self.shared.lock().map_or(0, |s| s.registered_font_count)
    }

    /// Returns the number of currently registered images.
    pub fn registered_image_count(&self) -> usize {
        self.shared.lock().map_or(0, |s| s.registered_image_count)
    }

    /// Returns the most recent [`CrashRevocationReport`] recorded on engine crash.
    pub fn last_crash_report(&self) -> Option<CrashRevocationReport> {
        self.shared
            .lock()
            .ok()
            .and_then(|s| s.last_crash_report.clone())
    }

    /// Unregisters a previously registered font from the scene table and GPU sink.
    pub fn unregister_font(&self, font_id: u64) {
        if let Ok(state) = self.shared.lock()
            && let Some(tx) = &state.command_tx
        {
            let _ = tx.send(HostCommand::UnregisterFont(font_id));
        }
    }

    /// Unregisters a previously registered image from the scene table and GPU sink.
    pub fn unregister_image(&self, image_id: u64) {
        if let Ok(state) = self.shared.lock()
            && let Some(tx) = &state.command_tx
        {
            let _ = tx.send(HostCommand::UnregisterImage(image_id));
        }
    }

    fn send_command_checked(&self, command: HostCommand) -> Result<(), MonelError> {
        let state = self.shared.lock().map_err(|_| {
            MonelError::BackendDisconnected("engine host mutex poisoned".to_owned())
        })?;
        if let BackendEngineStatus::Crashed(reason) = &state.status {
            return Err(MonelError::EngineCrashed(reason.clone()));
        }
        let Some(tx) = &state.command_tx else {
            return Err(MonelError::BackendDisconnected(
                "engine host has not been started".to_owned(),
            ));
        };
        tx.send(command).map_err(|_| {
            MonelError::BackendDisconnected("engine host actor channel closed".to_owned())
        })
    }
}

impl Drop for SandboxedWebCoreBackend {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// The actor must finish closing its child before its private executor stops.
// Dropping a Runtime directly on one of its own workers would block that worker.
struct HostRuntime(Option<tokio::runtime::Runtime>);

impl Drop for HostRuntime {
    fn drop(&mut self) {
        if let Some(runtime) = self.0.take() {
            runtime.shutdown_background();
        }
    }
}

impl MonelEngineBackend for SandboxedWebCoreBackend {
    #[allow(clippy::too_many_lines)]
    fn start(&self, config: &MonelConfig, sink: MonelEngineSink) -> Result<(), MonelError> {
        let parsed_url = validate_navigation_url(&config.initial_url)?;
        let sandbox_mode = map_sandbox_mode(config.sandbox_mode);
        let sandbox_config = apply_sandbox_mode(&self.engine_config.sandbox, sandbox_mode);

        // Fail fast before spawning background actor if executable or sandbox policy is invalid.
        sandbox_config
            .resolve()
            .map_err(|err| MonelError::Backend(format!("sandbox configuration invalid: {err}")))?;

        let mut net_config = self.engine_config.network.clone();
        if net_config.user_agent.is_none() {
            net_config.user_agent.clone_from(&config.user_agent);
        }

        let (handle, owned_runtime) = resolve_tokio_handle(self.runtime_handle.as_ref())
            .map_err(|err| MonelError::Backend(err.to_string()))?;

        let runtime = HostRuntime(owned_runtime);
        let network_broker = NetworkBroker::new(&handle, net_config)
            .map_err(|err| MonelError::Backend(format!("network broker init failed: {err}")))?;

        let (command_tx, command_rx) = mpsc::unbounded_channel();
        // Presentation cadence flows through a watch channel, not the command
        // queue: the view replaces the latest fps each window tick and the
        // actor consumes only the freshest tick, so frames can never flood it.
        let (presentation_tx, presentation_rx) = watch::channel(None::<u32>);
        {
            let tick_tx = presentation_tx.clone();
            sink.scene_sink()
                .set_vsync_callback(Arc::new(move |nominal_fps| {
                    tick_tx.send_replace(Some(nominal_fps));
                }));
        }
        sink.scene_sink().set_detach_callback(Arc::new(move || {
            // Detaching the presentation surface clears the fps; no tick is
            // forwarded while headless.
            presentation_tx.send_replace(None);
        }));
        let zoom = clamp_zoom(config.initial_zoom);

        let generation = {
            let mut state = self.shared.lock().map_err(|_| {
                MonelError::BackendDisconnected("engine host mutex poisoned".to_owned())
            })?;
            if let Some(old_tx) = state.command_tx.take() {
                let _ = old_tx.send(HostCommand::Shutdown);
            }
            state.status = BackendEngineStatus::Starting;
            state.cursor = CursorKind::Default;
            state.engine_pid = None;
            state.active_lease_count = 0;
            state.registered_font_count = 0;
            state.registered_image_count = 0;
            state.last_crash_report = None;
            state.javascript_enabled = config.javascript_enabled;
            state.command_tx = Some(command_tx);
            state.generation = state.generation.wrapping_add(1);
            state.generation
        };

        sink.set_zoom(zoom);
        sink.set_url(parsed_url.as_str());
        sink.set_secure(parsed_url.scheme() == "https");
        sink.set_engine_status(BackendEngineStatus::Starting);

        let phase2_data_dir = self
            .engine_config
            .phase2_data_dir
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().join("monel-phase2-storage"));
        let phase2_broker = Phase2Broker::with_executors(
            Phase2BrokerConfig::new(phase2_data_dir),
            Arc::new(Gpu3dBridgeAdapter::new()),
            Arc::new(ZenwaveFallbackSwInterceptor),
            Arc::new(WebRtcBrokerAdapter::new()),
        )
        .map_err(|err| MonelError::Backend(format!("phase2 broker init failed: {err}")))?;
        let phase2_req_tx = spawn_phase2_worker(&handle, phase2_broker.clone());

        let (media_broker, media_event_rx) = MediaBroker::spawn();
        let ws_broker = WebSocketBroker::new(handle.clone());
        let actor = HostActor {
            generation,
            supervisor: EngineSupervisor::new(sandbox_config),
            network_broker,
            media_broker,
            media_event_rx,
            phase2_broker,
            phase2_req_tx,
            active_gpu3d_image_ids: BTreeSet::new(),
            active_canvas2d: BTreeMap::new(),
            deferred_video_unregisters: DeferredVideoUnregisters::default(),
            ws_broker,
            sink,
            shared: Arc::clone(&self.shared),
            command_rx,
            presentation_rx,
            current_url: parsed_url.as_str().to_owned(),
            current_html: None,
            current_title: String::new(),
            viewport: self.engine_config.initial_viewport,
            zoom,
            handshake_timeout: self.engine_config.handshake_timeout,
            readback_handler: self.engine_config.readback_handler.clone(),
            next_js_request_id: 1,
            pending_js: BTreeMap::new(),
            resources: SceneResourceTable::new(),
            pictures: RetainedPictures::default(),
            active_frame_lease: None,
            vsync_pages: BTreeSet::new(),
        };

        handle.spawn(async move {
            actor.run().await;
            drop(runtime);
        });
        info!(
            url = %parsed_url,
            sandbox_mode = %sandbox_mode,
            executable = %self.engine_config.sandbox.executable().display(),
            "SandboxedWebCoreBackend started"
        );
        Ok(())
    }

    fn navigate(&self, url: &str) -> Result<(), MonelError> {
        let parsed = validate_navigation_url(url)?;
        self.send_command_checked(HostCommand::Navigate(parsed.as_str().to_owned()))
    }

    fn load_html(&self, html: &str, base_url: &str) -> Result<(), MonelError> {
        let parsed = validate_navigation_url(base_url)?;
        self.send_command_checked(HostCommand::LoadHtml {
            html: html.to_owned(),
            base_url: parsed.as_str().to_owned(),
        })
    }

    fn go_back(&self) -> Result<(), MonelError> {
        self.send_command_checked(HostCommand::GoBack)
    }

    fn go_forward(&self) -> Result<(), MonelError> {
        self.send_command_checked(HostCommand::GoForward)
    }

    fn reload(&self) -> Result<(), MonelError> {
        self.send_command_checked(HostCommand::Reload)
    }

    fn stop(&self) -> Result<(), MonelError> {
        self.send_command_checked(HostCommand::Stop)
    }

    fn set_zoom(&self, zoom: f32) -> Result<(), MonelError> {
        let clamped = clamp_zoom(zoom);
        self.send_command_checked(HostCommand::SetZoom(clamped))
    }

    fn find_in_page(&self, query: &str, forward: bool) -> Result<(), MonelError> {
        self.send_command_checked(HostCommand::FindInPage {
            query: query.to_owned(),
            forward,
        })
    }

    fn restart(&self) -> Result<(), MonelError> {
        let state = self.shared.lock().map_err(|_| {
            MonelError::BackendDisconnected("engine host mutex poisoned".to_owned())
        })?;
        let Some(tx) = &state.command_tx else {
            return Err(MonelError::BackendDisconnected(
                "engine host has not been started".to_owned(),
            ));
        };
        tx.send(HostCommand::Restart).map_err(|_| {
            MonelError::BackendDisconnected("engine host actor channel closed".to_owned())
        })
    }

    fn eval_js(&self, script: &str, reply: JsEvalReply) {
        let Ok(state) = self.shared.lock() else {
            reply.resolve(Err(MonelError::BackendDisconnected(
                "engine host mutex poisoned".to_owned(),
            )));
            return;
        };
        if let BackendEngineStatus::Crashed(reason) = &state.status {
            reply.resolve(Err(MonelError::EngineCrashed(reason.clone())));
            return;
        }
        if !state.javascript_enabled {
            reply.resolve(Err(MonelError::JsEvalFailed(
                "JavaScript is disabled in MonelConfig".to_owned(),
            )));
            return;
        }
        let Some(tx) = &state.command_tx else {
            reply.resolve(Err(MonelError::BackendDisconnected(
                "engine host has not been started".to_owned(),
            )));
            return;
        };
        if tx
            .send(HostCommand::EvalJs {
                script: script.to_owned(),
                reply,
            })
            .is_err()
        {
            warn!("failed to dispatch EvalJs: host actor channel closed");
        }
    }

    fn dispatch_input(&self, event: MonelInputEvent) {
        let Ok(state) = self.shared.lock() else {
            return;
        };
        if matches!(state.status, BackendEngineStatus::Crashed(_))
            && !matches!(event, MonelInputEvent::Resize { .. })
        {
            return;
        }
        if let Some(tx) = &state.command_tx {
            let _ = tx.send(HostCommand::Input(event));
        }
    }

    fn shutdown(&self) {
        if let Ok(mut state) = self.shared.lock()
            && let Some(tx) = state.command_tx.take()
        {
            let _ = tx.send(HostCommand::Shutdown);
        }
    }
}

struct ActiveSession {
    session: ProtocolSession,
    stdin: TokioEngineStdin,
    engine_rx: mpsc::Receiver<Result<IpcEnvelope<EngineToHost>, monel_ipc::IpcError>>,
    deferred_envelope: Option<Result<IpcEnvelope<EngineToHost>, monel_ipc::IpcError>>,
    reader_task: tokio::task::JoinHandle<()>,
    next_host_seq: u64,
    /// Host envelope sequence of the most recent scroll-invalidating command
    /// (navigation, resize, zoom). Commits whose `processed_seq` predates it
    /// must not arm the async scroll grant.
    scroll_barrier_seq: u64,
    max_message_bytes: usize,
    active_fetch_ids: BTreeSet<u64>,
    fetch_reply_tx: mpsc::UnboundedSender<HostToEngine>,
    fetch_reply_rx: mpsc::UnboundedReceiver<HostToEngine>,
    phase2_reply_tx: mpsc::UnboundedSender<Phase2HostToEngine>,
    phase2_reply_rx: mpsc::UnboundedReceiver<Phase2HostToEngine>,
    ws_reply_tx: mpsc::UnboundedSender<HostToEngine>,
    ws_reply_rx: mpsc::UnboundedReceiver<HostToEngine>,
}

impl Drop for ActiveSession {
    fn drop(&mut self) {
        self.reader_task.abort();
    }
}

impl ActiveSession {
    fn new(stdin: TokioEngineStdin, stdout: TokioEngineStdout) -> Self {
        let (fetch_reply_tx, fetch_reply_rx) = mpsc::unbounded_channel();
        let (phase2_reply_tx, phase2_reply_rx) = mpsc::unbounded_channel();
        let (ws_reply_tx, ws_reply_rx) = mpsc::unbounded_channel();
        let (engine_tx, engine_rx) = mpsc::channel(64);
        let reader_task = tokio::spawn(async move {
            let mut reader = AsyncFrameReader::new(stdout);
            loop {
                match reader.read_frame::<EngineToHost>().await {
                    Ok(envelope) => {
                        if engine_tx.send(Ok(envelope)).await.is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = engine_tx.send(Err(err)).await;
                        break;
                    }
                }
            }
        });
        Self {
            session: ProtocolSession::new(),
            stdin,
            engine_rx,
            deferred_envelope: None,
            reader_task,
            next_host_seq: 1,
            scroll_barrier_seq: 0,
            max_message_bytes: MAX_MESSAGE_BYTES,
            active_fetch_ids: BTreeSet::new(),
            fetch_reply_tx,
            fetch_reply_rx,
            phase2_reply_tx,
            phase2_reply_rx,
            ws_reply_tx,
            ws_reply_rx,
        }
    }

    fn outgoing(&mut self, payload: HostToEngine) -> Result<IpcEnvelope<HostToEngine>, String> {
        let envelope = IpcEnvelope::new(self.next_host_seq, payload);
        self.session
            .on_host_envelope(&envelope)
            .map_err(|err| format!("host IPC session error: {err}"))?;
        self.next_host_seq = self.next_host_seq.saturating_add(1);
        Ok(envelope)
    }

    async fn send(&mut self, payload: HostToEngine) -> Result<(), String> {
        let envelope = self.outgoing(payload)?;
        write_frame_async_with_limit(&mut self.stdin, &envelope, self.max_message_bytes)
            .await
            .map_err(|err| format!("host IPC write error: {err}"))
    }

    async fn close(&mut self, supervisor: &mut EngineSupervisor) -> Result<(), String> {
        let terminal = [
            self.outgoing(HostToEngine::ClosePage {
                page_id: PRIMARY_PAGE_ID,
            })?,
            self.outgoing(HostToEngine::Shutdown)?,
        ];
        // A full output pipe must not prevent WebCore from reading the terminal
        // commands. No frame received after this point may acquire new resources.
        let send = async {
            for envelope in &terminal {
                write_frame_async_with_limit(&mut self.stdin, envelope, self.max_message_bytes)
                    .await
                    .map_err(|err| format!("terminal IPC write error: {err}"))?;
            }
            Ok::<(), String>(())
        };
        let drain = async {
            while self.engine_rx.recv().await.is_some() {}
            Ok(())
        };
        tokio::try_join!(send, drain)?;

        // EOF can precede process exit. heel::Child::wait moves the child out
        // across an await, so only use try_wait while a deadline can cancel us.
        let process = supervisor
            .engine_mut(PRIMARY_TAB_ID)
            .ok_or_else(|| "missing WebCore process during close".to_owned())?;
        while process.try_wait().map_err(|err| err.to_string())?.is_none() {
            // Tokio timers have millisecond granularity.
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        Ok(())
    }
}

enum Phase2WorkerCommand {
    Request {
        payload: Box<Phase2EngineToHost>,
        reply_tx: mpsc::UnboundedSender<Phase2HostToEngine>,
    },
    RevokeAll {
        done: Option<oneshot::Sender<()>>,
    },
}

fn spawn_phase2_worker(
    handle: &tokio::runtime::Handle,
    broker: Phase2Broker,
) -> mpsc::UnboundedSender<Phase2WorkerCommand> {
    let (tx, mut rx) = mpsc::unbounded_channel::<Phase2WorkerCommand>();
    handle.spawn_blocking(move || {
        while let Some(cmd) = rx.blocking_recv() {
            match cmd {
                Phase2WorkerCommand::Request { payload, reply_tx } => {
                    let reply = broker.handle_message(&payload);
                    let _ = reply_tx.send(reply);
                }
                Phase2WorkerCommand::RevokeAll { done } => {
                    let report = broker.revoke_all_pages();
                    debug!(
                        revoked_pages = report.revoked_pages.len(),
                        revoked_gpu3d_contexts = report.revoked_gpu3d_contexts.len(),
                        revoked_rtc_peers = report.revoked_rtc_peers.len(),
                        "revoked Phase 2 broker resources"
                    );
                    if let Some(done_tx) = done {
                        let _ = done_tx.send(());
                    }
                }
            }
        }
    });
    tx
}

struct HostActor {
    generation: u64,
    supervisor: EngineSupervisor,
    network_broker: NetworkBroker,
    media_broker: MediaBroker,
    media_event_rx: mpsc::UnboundedReceiver<MediaBrokerEvent>,
    phase2_broker: Phase2Broker,
    phase2_req_tx: mpsc::UnboundedSender<Phase2WorkerCommand>,
    active_gpu3d_image_ids: BTreeSet<u64>,
    active_canvas2d: BTreeMap<u64, (u32, u32, ImagePixelFormat)>,
    deferred_video_unregisters: DeferredVideoUnregisters,
    ws_broker: WebSocketBroker,
    sink: MonelEngineSink,
    shared: Arc<Mutex<SharedState>>,
    command_rx: mpsc::UnboundedReceiver<HostCommand>,
    /// Latest presentation fps from the attached `WaterUI` surface (`None` while
    /// headless or detached); coalesced so the actor sees only the freshest.
    presentation_rx: watch::Receiver<Option<u32>>,
    current_url: String,
    current_html: Option<(String, String)>,
    current_title: String,
    viewport: (u32, u32, f32),
    zoom: f32,
    handshake_timeout: Duration,
    readback_handler: Option<CanvasReadbackHandler>,
    next_js_request_id: u64,
    pending_js: BTreeMap<u64, JsEvalReply>,
    resources: SceneResourceTable,
    pictures: RetainedPictures,
    active_frame_lease: Option<u64>,
    /// Pages with an active `SetVsyncActive` demand; drives the explicit
    /// headless clock while no `WaterUI` presentation surface is attached.
    vsync_pages: BTreeSet<u64>,
}

/// Exact wire data for the current picture of each retained layer. Geometry
/// and scroll-only commits leave this content in place. The aggregate payload
/// is bounded by the same budget as one IPC message.
#[derive(Default)]
struct RetainedPictures {
    layers: BTreeMap<u64, PackedPicture>,
    bytes: usize,
}

#[derive(PartialEq)]
struct PackedPicture {
    packed_ops: Vec<u8>,
    op_count: u32,
    content_size: [u32; 2],
}

impl RetainedPictures {
    fn clear(&mut self) {
        self.layers.clear();
        self.bytes = 0;
    }

    fn remove(&mut self, layer_id: u64) {
        if let Some(old) = self.layers.remove(&layer_id) {
            self.bytes -= old.packed_ops.len();
        }
    }

    fn update_picture(
        &mut self,
        layer_id: u64,
        picture: PackedPicture,
        resources: &SceneResourceTable,
    ) -> Result<Option<RetainedLayerContent>, String> {
        if self.layers.get(&layer_id) == Some(&picture) {
            return Ok(None);
        }
        let content_size = picture.content_size;
        let submission = translate_prevalidated_packed_frame(
            content_size[0],
            content_size[1],
            1.0,
            &picture.packed_ops,
            picture.op_count,
            resources,
        )
        .map_err(|err| format!("CommitLayerTree(layer={layer_id}) translation failed: {err}"))?;
        self.insert(layer_id, picture);
        Ok(Some(RetainedLayerContent::Picture {
            submission: Arc::new(submission),
            content_size,
        }))
    }

    fn insert(&mut self, layer_id: u64, picture: PackedPicture) {
        self.remove(layer_id);
        if self.bytes + picture.packed_ops.len() > MAX_MESSAGE_BYTES {
            self.clear();
        }
        self.bytes += picture.packed_ops.len();
        self.layers.insert(layer_id, picture);
    }

    // ProtocolSession has already validated every command and resource. Only
    // omit unchanged content, never the commit carrying the scroll acknowledgement.
    fn translate(
        &mut self,
        resources: &mut SceneResourceTable,
        mutations: Vec<LayerMutation>,
    ) -> Result<Vec<RetainedLayerOp>, String> {
        if resources.take_binding_invalidation() {
            self.clear();
        }
        let mut translated = Vec::with_capacity(mutations.len());
        for mutation in mutations {
            let op = match mutation {
                LayerMutation::Create {
                    layer_id,
                    parent_id,
                    properties,
                } => {
                    self.remove(layer_id);
                    RetainedLayerOp::Create {
                        layer_id,
                        parent_id,
                        properties: translate_layer_properties(&properties),
                    }
                }
                LayerMutation::SetChildren {
                    parent_id,
                    children,
                } => RetainedLayerOp::SetChildren {
                    parent_id,
                    children,
                },
                LayerMutation::UpdateProperties {
                    layer_id,
                    properties,
                } => RetainedLayerOp::UpdateProperties {
                    layer_id,
                    properties: translate_layer_properties(&properties),
                },
                LayerMutation::UpdateContent { layer_id, content } => {
                    let gpu_content = match content {
                        LayerContentKind::None => {
                            self.remove(layer_id);
                            RetainedLayerContent::None
                        }
                        LayerContentKind::PicturePacked {
                            packed_ops,
                            op_count,
                            content_size,
                        } => {
                            let picture = PackedPicture {
                                packed_ops,
                                op_count,
                                content_size,
                            };
                            let Some(content) =
                                self.update_picture(layer_id, picture, resources)?
                            else {
                                continue;
                            };
                            content
                        }
                        LayerContentKind::ExternalSlot {
                            image_id,
                            src_size,
                            sampling,
                        } => {
                            self.remove(layer_id);
                            RetainedLayerContent::ExternalSlot {
                                image_id,
                                src_size,
                                sampling: ipc_sampling_to_gpu(sampling),
                            }
                        }
                    };
                    RetainedLayerOp::UpdateContent {
                        layer_id,
                        content: gpu_content,
                    }
                }
                LayerMutation::Destroy { layer_id } => {
                    self.remove(layer_id);
                    RetainedLayerOp::Destroy { layer_id }
                }
            };
            translated.push(op);
        }
        Ok(translated)
    }
}

enum LoopAction {
    Restart,
    Shutdown,
    Failed { reason: String, kill_child: bool },
}

impl HostActor {
    // A new start can replace this actor while the old process is closing.
    // Its late cleanup must not clear the successor's PID or resource counts.
    fn current_state(&self) -> Option<std::sync::MutexGuard<'_, SharedState>> {
        self.shared
            .lock()
            .ok()
            .filter(|state| state.generation == self.generation)
    }

    async fn run(mut self) {
        let mut active = match self.launch_session(false).await {
            Ok(live) => Some(live),
            Err(reason) => {
                self.record_crash_without_session(reason);
                None
            }
        };

        loop {
            if let Some(mut live) = active.take() {
                let action = self.run_active_session(&mut live).await;
                match action {
                    LoopAction::Shutdown => {
                        self.finish_session(Some(live), "engine shutting down")
                            .await;
                        break;
                    }
                    LoopAction::Restart => {
                        self.finish_session(Some(live), "engine restarting").await;
                        active = match self.launch_session(true).await {
                            Ok(fresh) => Some(fresh),
                            Err(reason) => {
                                self.record_crash_without_session(reason);
                                None
                            }
                        };
                    }
                    LoopAction::Failed { reason, kill_child } => {
                        self.handle_crash(live, reason, kill_child).await;
                        active = None;
                    }
                }
            } else {
                // Crashed state: wait for Restart or Shutdown while preserving Resize updates.
                match self.command_rx.recv().await {
                    None | Some(HostCommand::Shutdown) => {
                        self.finish_session(None, "engine shutting down").await;
                        break;
                    }
                    Some(HostCommand::Restart) => {
                        active = match self.launch_session(true).await {
                            Ok(fresh) => Some(fresh),
                            Err(reason) => {
                                self.record_crash_without_session(reason);
                                None
                            }
                        };
                    }
                    Some(HostCommand::EvalJs { reply, .. }) => {
                        let reason = self.current_crash_reason();
                        reply.resolve(Err(MonelError::EngineCrashed(reason)));
                    }
                    Some(HostCommand::Input(MonelInputEvent::Resize {
                        width,
                        height,
                        scale,
                    })) => {
                        self.update_viewport(width, height, scale);
                    }
                    Some(_) => {}
                }
            }
        }
    }

    async fn launch_session(&mut self, is_restart: bool) -> Result<ActiveSession, String> {
        self.set_status(BackendEngineStatus::Starting);
        self.sink.set_engine_status(BackendEngineStatus::Starting);

        let engine_id = if is_restart {
            let (_, id) = self
                .supervisor
                .respawn_for_tab(PRIMARY_TAB_ID)
                .await
                .map_err(|err| format!("failed to respawn sandboxed engine: {err}"))?;
            id
        } else {
            self.supervisor
                .spawn_for_tab(PRIMARY_TAB_ID)
                .await
                .map_err(|err| format!("failed to spawn sandboxed engine: {err}"))?
        };

        let pid = self
            .supervisor
            .engine(PRIMARY_TAB_ID)
            .map(monel_sandbox::SandboxedEngineProcess::pid);
        if let Some(mut state) = self.current_state() {
            state.engine_pid = pid;
            state.active_lease_count = 0;
        }
        // Scroll grants are owned by the live engine process identity.
        self.sink
            .scene_sink()
            .set_scroll_process_id(u64::from(pid.unwrap_or(0)));

        let channels = self
            .supervisor
            .take_ipc_channels(PRIMARY_TAB_ID)
            .map_err(|err| format!("failed to take IPC channels: {err}"))?;
        let (stdin, stdout) = channels
            .into_tokio()
            .map_err(|err| format!("failed to register IPC pipes with Tokio: {err}"))?;

        let mut live = ActiveSession::new(stdin, stdout);
        self.perform_handshake(&mut live, engine_id, pid).await?;
        self.initialize_primary_page(&mut live, is_restart).await?;

        Ok(live)
    }

    async fn perform_handshake(
        &mut self,
        live: &mut ActiveSession,
        engine_id: monel_sandbox::EngineId,
        pid: Option<u32>,
    ) -> Result<(), String> {
        let max_bytes = u32::try_from(MAX_MESSAGE_BYTES).unwrap_or(u32::MAX);
        if let Err(err) = live
            .send(HostToEngine::Hello {
                protocol_version: PROTOCOL_VERSION,
                max_message_bytes: max_bytes,
            })
            .await
        {
            return Err(self.terminate_and_format_stderr(&err).await);
        }

        let ready_result =
            tokio::time::timeout(self.handshake_timeout, live.engine_rx.recv()).await;
        let ready_envelope = match ready_result {
            Ok(Some(Ok(env))) => env,
            Ok(Some(Err(ipc_err))) => {
                let reason = format!("IPC handshake failed: {ipc_err}");
                return Err(self
                    .reap_or_terminate_stderr(&reason, !is_disconnect(&ipc_err))
                    .await);
            }
            Ok(None) => {
                let reason = "IPC handshake failed: engine reader channel closed".to_owned();
                return Err(self.reap_or_terminate_stderr(&reason, false).await);
            }
            Err(_) => {
                let reason = format!(
                    "IPC handshake timed out after {}ms waiting for Ready",
                    self.handshake_timeout.as_millis()
                );
                return Err(self.terminate_and_format_stderr(&reason).await);
            }
        };

        if let Err(session_err) = live.session.on_engine_envelope(&ready_envelope) {
            let reason = format!("IPC handshake rejected by ProtocolSession: {session_err}");
            return Err(self.terminate_and_format_stderr(&reason).await);
        }

        match &ready_envelope.payload {
            EngineToHost::Ready { engine_name, .. } => {
                info!(
                    engine_id = %engine_id,
                    pid = ?pid,
                    %engine_name,
                    "completed Hello/Ready IPC handshake with sandboxed WebCore"
                );
                Ok(())
            }
            other => {
                let reason = format!(
                    "expected EngineToHost::Ready during handshake, received {}",
                    other.variant_name()
                );
                Err(self.terminate_and_format_stderr(&reason).await)
            }
        }
    }

    async fn initialize_primary_page(
        &mut self,
        live: &mut ActiveSession,
        is_restart: bool,
    ) -> Result<(), String> {
        let media_caps = MediaCapabilities::probe();
        if let Err(err) = live.send(media_caps.into_ipc()).await {
            return Err(self.terminate_and_format_stderr(&err).await);
        }

        let (width, height, scale) = self.viewport;
        if let Err(err) = live
            .send(HostToEngine::CreatePage {
                page_id: PRIMARY_PAGE_ID,
                width,
                height,
                scale,
            })
            .await
        {
            return Err(self.terminate_and_format_stderr(&err).await);
        }

        if (self.zoom - 1.0).abs() > 1e-4
            && let Err(err) = live
                .send(HostToEngine::SetZoom {
                    page_id: PRIMARY_PAGE_ID,
                    zoom: self.zoom,
                })
                .await
        {
            return Err(self.terminate_and_format_stderr(&err).await);
        }

        self.set_status(BackendEngineStatus::Running);
        self.sink.set_engine_status(BackendEngineStatus::Running);
        if is_restart {
            self.sink.emit_event(BackendEvent::EngineRestarted);
        }

        let load_cmd = if let Some((html, base_url)) = self.current_html.clone() {
            self.bind_page_origin_from_url(PRIMARY_PAGE_ID, &base_url);
            HostToEngine::LoadHtml {
                page_id: PRIMARY_PAGE_ID,
                html,
                base_url,
            }
        } else {
            self.bind_page_origin_from_url(PRIMARY_PAGE_ID, &self.current_url);
            HostToEngine::Navigate {
                page_id: PRIMARY_PAGE_ID,
                url: self.current_url.clone(),
            }
        };
        if let Err(err) = live.send(load_cmd).await {
            return Err(self.terminate_and_format_stderr(&err).await);
        }

        Ok(())
    }

    /// Dispatches one `VsyncTick` at `nominal_fps` to every page demanding
    /// display ticks. Shared by the window presentation clock and the
    /// headless interval clock; a send failure ends the session.
    async fn send_vsync_ticks(
        &self,
        live: &mut ActiveSession,
        nominal_fps: u32,
    ) -> Result<(), String> {
        for &page_id in &self.vsync_pages {
            live.send(HostToEngine::VsyncTick {
                page_id,
                nominal_fps,
            })
            .await?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    async fn run_active_session(&mut self, live: &mut ActiveSession) -> LoopAction {
        // Explicit headless clock: while any page demands display ticks and no
        // WaterUI presentation surface is attached, pace `VsyncTick` on a
        // `MissedTickBehavior::Skip` interval so stalled intervals never burst.
        let mut headless_vsync: Option<tokio::time::Interval> = None;
        // While attached, presentation frames drive ticks instead - never both.
        let mut presentation_open = true;
        loop {
            if let Some(frame) = live.deferred_envelope.take() {
                if let Some(action) = self.process_engine_rx_item(live, Some(frame)).await {
                    return action;
                }
                continue;
            }
            let headless_pacing =
                !self.vsync_pages.is_empty() && !self.sink.scene_sink().has_redraw_handle();
            match (headless_pacing, headless_vsync.is_some()) {
                (true, false) => {
                    let mut interval = tokio::time::interval(Duration::from_secs_f64(1.0 / 60.0));
                    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                    headless_vsync = Some(interval);
                }
                (false, true) => headless_vsync = None,
                _ => {}
            }
            tokio::select! {
                biased;
                // Window presentation ticks: only while a redraw handle is
                // attached, consume the freshest fps (coalesced by the watch
                // channel). A closed channel is sticky - never spin on it.
                changed = self.presentation_rx.changed(), if presentation_open => {
                    if changed.is_err() {
                        presentation_open = false;
                        continue;
                    }
                    let latest = *self.presentation_rx.borrow_and_update();
                    if let Some(nominal_fps) = latest
                        && !self.vsync_pages.is_empty()
                        && self.sink.scene_sink().has_redraw_handle()
                        && let Err(reason) = self.send_vsync_ticks(live, nominal_fps).await
                    {
                        return LoopAction::Failed {
                            reason,
                            kill_child: true,
                        };
                    }
                }
                _ = async {
                    match headless_vsync.as_mut() {
                        Some(interval) => interval.tick().await,
                        None => std::future::pending().await,
                    }
                } => {
                    // A redraw handle may have attached while this tick was
                    // in flight; a stale headless tick must not fire beside
                    // the presentation clock.
                    if !self.sink.scene_sink().has_redraw_handle()
                        && let Err(reason) = self.send_vsync_ticks(live, 60).await
                    {
                        return LoopAction::Failed {
                            reason,
                            kill_child: true,
                        };
                    }
                }
                cmd = self.command_rx.recv() => {
                    match cmd {
                        None | Some(HostCommand::Shutdown) => return LoopAction::Shutdown,
                        Some(HostCommand::Restart) => return LoopAction::Restart,
                        Some(other) => {
                            if let Err(reason) = self.dispatch_host_command(live, other).await {
                                return LoopAction::Failed {
                                    reason,
                                    kill_child: true,
                                };
                            }
                        }
                    }
                }
                // Present due frames before a burst of response chunks can starve the media queue.
                media_event = self.media_event_rx.recv() => {
                    if let Some(event) = media_event
                        && let Err(reason) = self.handle_media_broker_event(live, event).await
                    {
                        return LoopAction::Failed {
                            reason,
                            kill_child: true,
                        };
                    }
                }
                fetch_msg = live.fetch_reply_rx.recv() => {
                    if let Some(msg) = fetch_msg
                        && let Err(reason) = self.forward_fetch_reply(live, msg).await
                    {
                        return LoopAction::Failed {
                            reason,
                            kill_child: true,
                        };
                    }
                }
                phase2_reply = live.phase2_reply_rx.recv() => {
                    if let Some(reply) = phase2_reply
                        && let Err(reason) = self.apply_phase2_reply(live, reply).await
                    {
                        return LoopAction::Failed {
                            reason,
                            kill_child: true,
                        };
                    }
                }
                ws_msg = live.ws_reply_rx.recv() => {
                    if let Some(msg) = ws_msg
                        && let Err(reason) = live.send(msg).await
                    {
                        return LoopAction::Failed {
                            reason,
                            kill_child: true,
                        };
                    }
                }
                frame = live.engine_rx.recv() => {
                    if let Some(action) = self.process_engine_rx_item(live, frame).await {
                        return action;
                    }
                }
            }
        }
    }

    async fn process_engine_rx_item(
        &mut self,
        live: &mut ActiveSession,
        frame: Option<Result<IpcEnvelope<EngineToHost>, monel_ipc::IpcError>>,
    ) -> Option<LoopAction> {
        match frame {
            Some(Ok(envelope)) => {
                if let Err(reason) = self.handle_engine_envelope(live, envelope).await {
                    return Some(LoopAction::Failed {
                        reason,
                        kill_child: true,
                    });
                }
                None
            }
            Some(Err(ipc_err)) => {
                let kill_child = !is_disconnect(&ipc_err);
                let reason = if kill_child {
                    format!("malformed or oversized IPC frame from engine: {ipc_err}")
                } else {
                    format!("engine IPC pipe closed unexpectedly: {ipc_err}")
                };
                Some(LoopAction::Failed { reason, kill_child })
            }
            None => Some(LoopAction::Failed {
                reason: "engine IPC pipe closed unexpectedly".to_owned(),
                kill_child: false,
            }),
        }
    }

    /// Revokes the host-side async scroll grant and records the envelope
    /// sequence of the invalidating command; commits the engine produced
    /// before processing it (`processed_seq < barrier`) must not re-arm the
    /// grant.
    fn invalidate_scroll_grant(&self, live: &mut ActiveSession) {
        self.sink.scene_sink().clear_scroll_grant();
        live.scroll_barrier_seq = live.next_host_seq;
    }

    async fn dispatch_host_command(
        &mut self,
        live: &mut ActiveSession,
        cmd: HostCommand,
    ) -> Result<(), String> {
        match cmd {
            HostCommand::Navigate(url) => {
                self.current_url.clone_from(&url);
                self.current_html = None;
                self.bind_page_origin_from_url(PRIMARY_PAGE_ID, &url);
                self.invalidate_scroll_grant(live);
                live.send(HostToEngine::Navigate {
                    page_id: PRIMARY_PAGE_ID,
                    url,
                })
                .await?;
            }
            HostCommand::LoadHtml { html, base_url } => {
                self.current_url.clone_from(&base_url);
                self.current_html = Some((html.clone(), base_url.clone()));
                self.bind_page_origin_from_url(PRIMARY_PAGE_ID, &base_url);
                self.invalidate_scroll_grant(live);
                live.send(HostToEngine::LoadHtml {
                    page_id: PRIMARY_PAGE_ID,
                    html,
                    base_url,
                })
                .await?;
            }
            HostCommand::GoBack => {
                self.invalidate_scroll_grant(live);
                live.send(HostToEngine::GoBack {
                    page_id: PRIMARY_PAGE_ID,
                })
                .await?;
            }
            HostCommand::GoForward => {
                self.invalidate_scroll_grant(live);
                live.send(HostToEngine::GoForward {
                    page_id: PRIMARY_PAGE_ID,
                })
                .await?;
            }
            HostCommand::Reload => {
                self.invalidate_scroll_grant(live);
                live.send(HostToEngine::Reload {
                    page_id: PRIMARY_PAGE_ID,
                })
                .await?;
            }
            HostCommand::Stop => {
                self.invalidate_scroll_grant(live);
                live.send(HostToEngine::Stop {
                    page_id: PRIMARY_PAGE_ID,
                })
                .await?;
                self.sink.set_loading(false);
            }
            HostCommand::SetZoom(zoom) => {
                self.zoom = zoom;
                self.sink.set_zoom(zoom);
                self.invalidate_scroll_grant(live);
                live.send(HostToEngine::SetZoom {
                    page_id: PRIMARY_PAGE_ID,
                    zoom,
                })
                .await?;
            }
            HostCommand::FindInPage { query, forward } => {
                live.send(HostToEngine::FindInPage {
                    page_id: PRIMARY_PAGE_ID,
                    query,
                    forward,
                    case_sensitive: false,
                })
                .await?;
            }
            HostCommand::EvalJs { script, reply } => {
                self.dispatch_eval_js(live, script, reply).await?;
            }
            HostCommand::Input(event) => {
                self.dispatch_input_to_engine(live, event).await?;
            }
            HostCommand::UnregisterFont(font_id) => {
                self.resources.unregister_font(font_id);
                self.sink.scene_sink().unregister_font(font_id);
                self.sync_resource_counts();
            }
            HostCommand::UnregisterImage(image_id) => {
                self.resources.unregister_image(image_id);
                self.sink.scene_sink().unregister_cached_image(image_id);
                self.sync_resource_counts();
            }
            HostCommand::Restart | HostCommand::Shutdown => {}
        }
        Ok(())
    }

    async fn dispatch_eval_js(
        &mut self,
        live: &mut ActiveSession,
        script: String,
        reply: JsEvalReply,
    ) -> Result<(), String> {
        let request_id = self.next_js_request_id;
        self.next_js_request_id = self.next_js_request_id.saturating_add(1).max(1);
        self.pending_js.insert(request_id, reply);
        if let Err(err) = live
            .send(HostToEngine::EvalJs {
                page_id: PRIMARY_PAGE_ID,
                request_id,
                script,
            })
            .await
        {
            if let Some(pending) = self.pending_js.remove(&request_id) {
                pending.resolve(Err(MonelError::Backend(err.clone())));
            }
            return Err(err);
        }
        Ok(())
    }

    async fn dispatch_input_to_engine(
        &mut self,
        live: &mut ActiveSession,
        event: MonelInputEvent,
    ) -> Result<(), String> {
        let is_resize = matches!(event, MonelInputEvent::Resize { .. });
        let message = match event {
            MonelInputEvent::Resize {
                width,
                height,
                scale,
            } => self
                .update_viewport(width, height, scale)
                .map(|(w, h, s)| HostToEngine::Resize {
                    page_id: PRIMARY_PAGE_ID,
                    width: w,
                    height: h,
                    scale: s,
                }),
            other => translate_non_resize_input(other),
        };
        if let Some(msg) = message {
            if is_resize {
                // A viewport change invalidates the async scroll grant until a
                // fresh commit re-exports scroll_root with new geometry.
                self.invalidate_scroll_grant(live);
            }
            if let HostToEngine::Wheel {
                delta_x,
                delta_y,
                precise: true,
                ..
            } = &msg
            {
                // Stage the precise-pixel delta onto the retained scroll layer
                // before the engine consumes the original wheel event.
                self.sink.scene_sink().stage_scroll(
                    live.next_host_seq,
                    [f64::from(*delta_x), f64::from(*delta_y)],
                );
            }
            live.send(msg).await?;
        }
        Ok(())
    }

    async fn forward_fetch_reply(
        &self,
        live: &mut ActiveSession,
        msg: HostToEngine,
    ) -> Result<(), String> {
        let (request_id, is_terminal) = match &msg {
            HostToEngine::FetchResponseHead { request_id, .. }
            | HostToEngine::FetchResponseChunk { request_id, .. } => (*request_id, false),
            HostToEngine::FetchResponseComplete { request_id }
            | HostToEngine::FetchResponseFailed { request_id, .. } => (*request_id, true),
            _ => return Ok(()),
        };

        // Drop stale messages raced with FetchCancel before they touch ProtocolSession.
        if !live.active_fetch_ids.contains(&request_id) {
            return Ok(());
        }
        if is_terminal {
            live.active_fetch_ids.remove(&request_id);
        }
        live.send(msg).await
    }

    async fn handle_engine_envelope(
        &mut self,
        live: &mut ActiveSession,
        envelope: IpcEnvelope<EngineToHost>,
    ) -> Result<(), String> {
        let (summary, decoded_packed_ops) = live
            .session
            .on_engine_envelope_take_ops(&envelope)
            .map_err(|err| format!("IPC protocol violation from engine: {err}"))?;

        self.sync_lease_count(&live.session);

        match envelope.payload {
            EngineToHost::Ready { .. } => {
                Err("unexpected duplicate EngineToHost::Ready".to_owned())
            }
            EngineToHost::NavigationStarted { .. }
            | EngineToHost::NavigationCommitted { .. }
            | EngineToHost::LoadProgress { .. }
            | EngineToHost::TitleChanged { .. }
            | EngineToHost::NavigationFinished { .. }
            | EngineToHost::NavigationFailed { .. }
            | EngineToHost::CursorChanged { .. }
            | EngineToHost::DownloadRequested { .. }
            | EngineToHost::FindResult { .. }
            | EngineToHost::OpenNewTab { .. }
            | EngineToHost::ImeCaretChanged { .. }
            | EngineToHost::JsResult { .. }
            | EngineToHost::Error { .. } => {
                self.handle_engine_ui_event(envelope.payload);
                Ok(())
            }
            EngineToHost::SetVsyncActive { page_id, active } => {
                if active {
                    self.vsync_pages.insert(page_id);
                } else {
                    self.vsync_pages.remove(&page_id);
                }
                self.sink
                    .scene_sink()
                    .set_vsync_active(!self.vsync_pages.is_empty());
                Ok(())
            }
            EngineToHost::FaviconChanged { page_id, rgba } => {
                self.handle_engine_favicon(page_id, rgba);
                Ok(())
            }
            EngineToHost::FetchRequest {
                request_id,
                page_id,
                method,
                url,
                headers,
                body,
            } => {
                live.active_fetch_ids.insert(request_id);
                self.network_broker.start_fetch(
                    FetchRequestInput {
                        request_id,
                        page_id,
                        method,
                        url,
                        headers,
                        body,
                    },
                    live.fetch_reply_tx.clone(),
                );
                Ok(())
            }
            EngineToHost::FetchCancel { request_id } => {
                live.active_fetch_ids.remove(&request_id);
                self.network_broker.cancel(request_id);
                Ok(())
            }
            EngineToHost::MediaCreate { .. }
            | EngineToHost::MediaDestroy { .. }
            | EngineToHost::MediaAppendBytes { .. }
            | EngineToHost::MediaSetTimestampOffset { .. }
            | EngineToHost::MediaSetDuration { .. }
            | EngineToHost::MediaRemoveRange { .. }
            | EngineToHost::MediaAbortBuffer { .. }
            | EngineToHost::MediaEndOfStream { .. }
            | EngineToHost::MediaControl { .. } => {
                self.handle_engine_media_event(envelope.payload);
                Ok(())
            }
            EngineToHost::Phase2 { payload } => {
                let _ = self.phase2_req_tx.send(Phase2WorkerCommand::Request {
                    payload,
                    reply_tx: live.phase2_reply_tx.clone(),
                });
                Ok(())
            }
            EngineToHost::WsConnect { .. }
            | EngineToHost::WsSend { .. }
            | EngineToHost::WsClose { .. } => {
                self.handle_engine_ws_event(live, envelope.payload);
                Ok(())
            }
            other => {
                self.handle_engine_render_event(live, other, summary, decoded_packed_ops)
                    .await
            }
        }
    }

    fn handle_engine_ws_event(&self, live: &ActiveSession, payload: EngineToHost) {
        match payload {
            EngineToHost::WsConnect {
                ws_id,
                page_id,
                url,
                protocols,
            } => {
                self.ws_broker
                    .connect(ws_id, page_id, &url, &protocols, live.ws_reply_tx.clone());
            }
            EngineToHost::WsSend {
                ws_id,
                binary,
                data,
            } => {
                self.ws_broker.send(ws_id, binary, data, &live.ws_reply_tx);
            }
            EngineToHost::WsClose {
                ws_id,
                code,
                reason,
            } => {
                self.ws_broker.close(ws_id, code, reason, &live.ws_reply_tx);
            }
            _ => {}
        }
    }

    fn handle_engine_media_event(&self, payload: EngineToHost) {
        match payload {
            EngineToHost::MediaCreate {
                player_id, page_id, ..
            } => self.media_broker.create_player(player_id, page_id),
            EngineToHost::MediaDestroy { player_id } => self.media_broker.destroy_player(player_id),
            EngineToHost::MediaAppendBytes {
                player_id,
                track_id,
                request_id,
                data,
            } => self
                .media_broker
                .append_bytes(player_id, track_id, request_id, data),
            EngineToHost::MediaSetTimestampOffset {
                player_id,
                track_id,
                offset_s,
            } => self
                .media_broker
                .set_timestamp_offset(player_id, track_id, offset_s),
            EngineToHost::MediaSetDuration {
                player_id,
                duration_s,
            } => self.media_broker.set_duration(player_id, duration_s),
            EngineToHost::MediaRemoveRange {
                player_id,
                track_id,
                start_s,
                end_s,
            } => self
                .media_broker
                .remove_range(player_id, track_id, start_s, end_s),
            EngineToHost::MediaAbortBuffer {
                player_id,
                track_id,
            } => self.media_broker.abort_buffer(player_id, track_id),
            EngineToHost::MediaEndOfStream { player_id } => {
                self.media_broker.end_of_stream(player_id);
            }
            EngineToHost::MediaControl { player_id, action } => {
                self.media_broker.control(player_id, action);
            }
            _ => {}
        }
    }

    fn handle_engine_favicon(&mut self, page_id: u64, rgba: Vec<u8>) {
        if page_id == PRIMARY_PAGE_ID {
            self.sink.set_favicon(monel_ipc::FAVICON_SIDE, rgba);
        }
    }

    fn handle_engine_ui_event(&mut self, payload: EngineToHost) {
        match payload {
            EngineToHost::NavigationStarted { .. }
            | EngineToHost::NavigationCommitted { .. }
            | EngineToHost::LoadProgress { .. }
            | EngineToHost::TitleChanged { .. }
            | EngineToHost::NavigationFinished { .. }
            | EngineToHost::NavigationFailed { .. } => {
                self.handle_engine_navigation_event(payload);
            }
            EngineToHost::CursorChanged { cursor, .. } => {
                if let Some(mut state) = self.current_state() {
                    state.cursor = cursor;
                }
                trace!(?cursor, "WebCore cursor changed");
            }
            EngineToHost::DownloadRequested {
                url,
                suggested_filename,
                ..
            } => {
                let suggested = (!suggested_filename.is_empty()).then_some(suggested_filename);
                self.sink.emit_event(BackendEvent::DownloadRequested {
                    url,
                    suggested_filename: suggested,
                });
            }
            EngineToHost::OpenNewTab { url, .. } => {
                self.sink.emit_event(BackendEvent::NewTabRequested { url });
            }
            EngineToHost::ImeCaretChanged {
                editing,
                x,
                y,
                width,
                height,
                ..
            } => {
                self.sink
                    .set_ime_caret(editing.then_some((x, y, width, height)));
            }
            EngineToHost::JsResult {
                request_id,
                ok,
                value,
            } => {
                if let Some(reply) = self.pending_js.remove(&request_id) {
                    if ok {
                        reply.resolve(Ok(value));
                    } else {
                        reply.resolve(Err(MonelError::JsEvalFailed(value)));
                    }
                }
            }
            EngineToHost::FindResult {
                match_count,
                active_index,
                ..
            } => {
                let active_1_based = if match_count == 0 {
                    0
                } else {
                    active_index.saturating_add(1)
                };
                self.sink.set_find_matches(active_1_based, match_count);
            }
            EngineToHost::Error { code, message } => {
                error!(code, %message, "sandboxed WebCore reported engine error");
                self.sink.emit_event(BackendEvent::Error(format!(
                    "engine error ({code}): {message}"
                )));
            }
            _ => {}
        }
    }

    fn handle_engine_navigation_event(&mut self, payload: EngineToHost) {
        match payload {
            EngineToHost::NavigationStarted { page_id, url } => {
                self.current_url.clone_from(&url);
                self.bind_page_origin_from_url(page_id, &url);
                self.sink
                    .emit_event(BackendEvent::WillNavigate { url: url.clone() });
                self.sink.set_loading(true);
                self.sink.set_url(url.clone());
                self.sink.set_secure(url.starts_with("https://"));
            }
            EngineToHost::NavigationCommitted {
                page_id,
                url,
                can_go_back,
                can_go_forward,
                same_document,
            } => {
                self.current_url.clone_from(&url);
                self.bind_page_origin_from_url(page_id, &url);
                self.sink.set_url(url.clone());
                self.sink.set_secure(url.starts_with("https://"));
                self.sink.set_navigation_state(can_go_back, can_go_forward);
                self.sink
                    .emit_event(BackendEvent::Committed { url, same_document });
            }
            EngineToHost::LoadProgress { progress, .. } => self.sink.set_progress(progress),
            EngineToHost::TitleChanged { title, .. } => {
                self.current_title.clone_from(&title);
                self.sink.set_title(title);
            }
            EngineToHost::NavigationFinished { page_id, url } => {
                self.current_url.clone_from(&url);
                self.bind_page_origin_from_url(page_id, &url);
                self.sink.set_url(url.clone());
                self.sink.set_secure(url.starts_with("https://"));
                self.sink.set_progress(1.0);
                self.sink.set_loading(false);
                self.sink.emit_event(BackendEvent::Loaded {
                    url,
                    title: self.current_title.clone(),
                });
            }
            EngineToHost::NavigationFailed { url, error, .. } => {
                self.sink.set_loading(false);
                self.sink.emit_event(BackendEvent::Error(format!(
                    "navigation failed for {url}: {error}"
                )));
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_lines)]
    async fn handle_engine_render_event(
        &mut self,
        live: &mut ActiveSession,
        payload: EngineToHost,
        summary: Option<monel_ipc::draw::SceneReplaySummary>,
        decoded_packed_ops: Option<Vec<monel_ipc::draw::DrawOp>>,
    ) -> Result<(), String> {
        match payload {
            EngineToHost::RegisterFont { .. } | EngineToHost::RegisterImage { .. } => {
                self.handle_engine_resource_registration(payload)?;
            }
            EngineToHost::CommitFrame {
                generation,
                width,
                height,
                scale,
                ops,
                lease_id,
                ..
            } => {
                let summary = summary.expect("CommitFrame always produces SceneReplaySummary");
                self.coalesce_and_commit_frame(
                    live, generation, width, height, scale, ops, summary, lease_id,
                )
                .await?;
            }
            EngineToHost::CommitFramePacked {
                generation,
                width,
                height,
                scale,
                packed_ops,
                lease_id,
                ..
            } => {
                let ops = match decoded_packed_ops {
                    Some(ops) => ops,
                    None => monel_ipc::decode_packed_draw_ops(&packed_ops)
                        .map_err(|err| format!("CommitFramePacked decode failed: {err}"))?,
                };
                let summary =
                    summary.expect("CommitFramePacked always produces SceneReplaySummary");
                self.coalesce_and_commit_frame(
                    live, generation, width, height, scale, ops, summary, lease_id,
                )
                .await?;
            }
            EngineToHost::CanvasReadbackRequest {
                request_id,
                page_id,
                x,
                y,
                width,
                height,
            } => {
                let Some(handler) = &self.readback_handler else {
                    return Err(format!(
                        "CanvasReadbackRequest({request_id}) received without a configured readback handler"
                    ));
                };
                let rgba = handler(page_id, x, y, width, height)
                    .map_err(|err| format!("canvas readback failed: {err}"))?;
                live.send(HostToEngine::CanvasReadbackReply {
                    request_id,
                    width,
                    height,
                    rgba,
                })
                .await?;
            }
            EngineToHost::CreateCanvas2D { .. }
            | EngineToHost::Canvas2DCommitOps { .. }
            | EngineToHost::Canvas2DPutPixels { .. }
            | EngineToHost::Canvas2DReadbackRequest { .. }
            | EngineToHost::DestroyCanvas2D { .. } => {
                self.handle_engine_canvas2d_event(live, payload).await?;
            }
            EngineToHost::CommitLayerTree {
                generation,
                viewport_width,
                viewport_height,
                scale,
                wheel_ack,
                processed_seq,
                scroll_root,
                root_layers,
                mutations,
                ..
            } => {
                self.handle_commit_layer_tree(
                    live,
                    generation,
                    viewport_width,
                    viewport_height,
                    scale,
                    wheel_ack,
                    processed_seq,
                    scroll_root,
                    root_layers,
                    mutations,
                )
                .await?;
            }
            _ => {}
        }
        Ok(())
    }

    async fn handle_engine_canvas2d_event(
        &mut self,
        live: &mut ActiveSession,
        payload: EngineToHost,
    ) -> Result<(), String> {
        match payload {
            EngineToHost::CreateCanvas2D {
                canvas_id,
                width,
                height,
                format,
                color_space,
                ..
            } => {
                let slot_id = canvas_2d_image_id(canvas_id);
                let premultiplied = !matches!(format, ImagePixelFormat::Rgba8Unpremultiplied);
                self.resources
                    .register_image(slot_id, width, height, format, premultiplied);
                self.active_canvas2d
                    .insert(canvas_id, (width, height, format));
                self.sink.scene_sink().create_canvas_2d(
                    canvas_id,
                    width,
                    height,
                    ipc_pixel_format_to_gpu(format),
                    ipc_color_space_to_gpu(color_space),
                );
                self.sync_resource_counts();
            }
            EngineToHost::Canvas2DCommitOps {
                canvas_id,
                generation,
                reset,
                packed_ops,
                op_count,
                ..
            } => {
                self.coalesce_and_commit_canvas_2d_ops(
                    live, canvas_id, generation, reset, packed_ops, op_count,
                )?;
            }
            EngineToHost::Canvas2DPutPixels {
                canvas_id,
                x,
                y,
                width,
                height,
                format,
                premultiplied,
                pixels,
                ..
            } => {
                self.sink.scene_sink().put_canvas_2d_pixels(
                    canvas_id,
                    x,
                    y,
                    width,
                    height,
                    pixels,
                    ipc_pixel_format_to_gpu(format),
                    premultiplied,
                );
            }
            EngineToHost::Canvas2DReadbackRequest {
                page_id,
                request_id,
                canvas_id,
                x,
                y,
                width,
                height,
                format,
                unpremultiplied,
            } => {
                self.handle_canvas_2d_readback(
                    live,
                    page_id,
                    request_id,
                    canvas_id,
                    x,
                    y,
                    width,
                    height,
                    format,
                    unpremultiplied,
                )
                .await?;
            }
            EngineToHost::DestroyCanvas2D { canvas_id, .. } => {
                self.active_canvas2d.remove(&canvas_id);
                let slot_id = canvas_2d_image_id(canvas_id);
                self.resources.unregister_image(slot_id);
                self.sink.scene_sink().destroy_canvas_2d(canvas_id);
                self.sync_resource_counts();
            }
            _ => {}
        }
        Ok(())
    }

    /// Coalesces back-to-back `Canvas2DCommitOps` envelopes for `canvas_id`
    /// where the newer commit has `reset == true`, validating each superseded
    /// envelope through `ProtocolSession` while skipping redundant `packed_ops`
    /// decoding and scene translation.
    fn coalesce_and_commit_canvas_2d_ops(
        &self,
        live: &mut ActiveSession,
        canvas_id: u64,
        mut generation: u64,
        mut reset: bool,
        mut packed_ops: Vec<u8>,
        mut op_count: u32,
    ) -> Result<(), String> {
        while let Ok(next_item) = live.engine_rx.try_recv() {
            match next_item {
                Ok(next_env)
                    if matches!(
                        next_env.payload,
                        EngineToHost::Canvas2DCommitOps {
                            canvas_id: next_canvas_id,
                            reset: true,
                            ..
                        } if next_canvas_id == canvas_id
                    ) =>
                {
                    let _ = live
                        .session
                        .on_engine_envelope_take_ops(&next_env)
                        .map_err(|err| format!("IPC protocol violation from engine: {err}"))?;
                    self.sync_lease_count(&live.session);
                    if let EngineToHost::Canvas2DCommitOps {
                        generation: next_generation,
                        reset: next_reset,
                        packed_ops: next_packed_ops,
                        op_count: next_op_count,
                        ..
                    } = next_env.payload
                    {
                        generation = next_generation;
                        reset = next_reset;
                        packed_ops = next_packed_ops;
                        op_count = next_op_count;
                    }
                }
                other => {
                    live.deferred_envelope = Some(other);
                    break;
                }
            }
        }
        self.handle_canvas_2d_commit_ops(canvas_id, generation, reset, &packed_ops, op_count)
    }

    fn handle_canvas_2d_commit_ops(
        &self,
        canvas_id: u64,
        generation: u64,
        reset: bool,
        packed_ops: &[u8],
        op_count: u32,
    ) -> Result<(), String> {
        let Some(&(width, height, _)) = self.active_canvas2d.get(&canvas_id) else {
            return Err(format!(
                "Canvas2DCommitOps({canvas_id}) referenced unknown active canvas"
            ));
        };
        let submission = translate_prevalidated_packed_frame(
            width,
            height,
            1.0,
            packed_ops,
            op_count,
            &self.resources,
        )
        .map_err(|err| format!("Canvas2DCommitOps({canvas_id}) translation failed: {err}"))?;
        trace!(
            canvas_id,
            generation,
            reset,
            ops = op_count,
            "committing Remote 2D Canvas draw ops"
        );
        self.sink
            .scene_sink()
            .commit_canvas_2d_ops(canvas_id, submission, reset);
        Ok(())
    }

    fn handle_engine_resource_registration(&mut self, payload: EngineToHost) -> Result<(), String> {
        match payload {
            EngineToHost::RegisterFont {
                font_id,
                content_hash,
                face_index,
                sfnt_bytes,
                shm_lease,
            } => {
                if shm_lease.is_some() {
                    return Err(format!(
                        "RegisterFont({font_id}) requested unattached shm_lease transport"
                    ));
                }
                self.resources
                    .register_font(font_id, content_hash, face_index);
                self.sink.scene_sink().register_font(
                    font_id,
                    Arc::<[u8]>::from(sfnt_bytes),
                    face_index,
                );
                self.sync_resource_counts();
            }
            EngineToHost::RegisterImage {
                image_id,
                width,
                height,
                format,
                premultiplied,
                pixels,
                shm_lease,
            } => {
                if shm_lease.is_some() {
                    return Err(format!(
                        "RegisterImage({image_id}) requested unattached shm_lease transport"
                    ));
                }
                self.resources
                    .register_image(image_id, width, height, format, premultiplied);
                self.sink.scene_sink().register_cached_image(
                    image_id,
                    width,
                    height,
                    pixels,
                    ipc_pixel_format_to_gpu(format),
                    GpuColorSpace::Srgb,
                    premultiplied,
                );
                self.sync_resource_counts();
            }
            _ => {}
        }
        Ok(())
    }

    /// Coalesces immediately queued back-to-back `CommitFrame` / `CommitFramePacked`
    /// envelopes so superseded frames skip redundant scene translation while still
    /// keeping `ProtocolSession`, frame leases, and non-frame message FIFO order exact.
    #[allow(clippy::too_many_arguments)]
    async fn coalesce_and_commit_frame(
        &mut self,
        live: &mut ActiveSession,
        mut generation: u64,
        mut width: u32,
        mut height: u32,
        mut scale: f32,
        mut ops: Vec<monel_ipc::draw::DrawOp>,
        mut summary: monel_ipc::draw::SceneReplaySummary,
        mut lease_id: Option<u64>,
    ) -> Result<(), String> {
        while let Ok(next_item) = live.engine_rx.try_recv() {
            match next_item {
                Ok(next_env)
                    if matches!(
                        next_env.payload,
                        EngineToHost::CommitFrame { .. } | EngineToHost::CommitFramePacked { .. }
                    ) =>
                {
                    // Release the superseded unsubmitted frame's lease before validating the
                    // newer frame, keeping `self.active_frame_lease` alive until the winning
                    // frame is actually submitted to Cherenkov.
                    if let Some(superseded_lease) = lease_id.take() {
                        live.send(HostToEngine::ReleaseLease {
                            lease_id: superseded_lease,
                        })
                        .await?;
                    }

                    let (next_summary, next_packed_ops) = live
                        .session
                        .on_engine_envelope_take_ops(&next_env)
                        .map_err(|err| format!("IPC protocol violation from engine: {err}"))?;
                    self.sync_lease_count(&live.session);

                    match next_env.payload {
                        EngineToHost::CommitFrame {
                            generation: next_generation,
                            width: next_width,
                            height: next_height,
                            scale: next_scale,
                            ops: next_ops,
                            lease_id: next_lease_id,
                            ..
                        } => {
                            generation = next_generation;
                            width = next_width;
                            height = next_height;
                            scale = next_scale;
                            ops = next_ops;
                            summary = next_summary.expect("CommitFrame always produces summary");
                            lease_id = next_lease_id;
                        }
                        EngineToHost::CommitFramePacked {
                            generation: next_generation,
                            width: next_width,
                            height: next_height,
                            scale: next_scale,
                            packed_ops,
                            lease_id: next_lease_id,
                            ..
                        } => {
                            generation = next_generation;
                            width = next_width;
                            height = next_height;
                            scale = next_scale;
                            ops = match next_packed_ops {
                                Some(decoded) => decoded,
                                None => monel_ipc::decode_packed_draw_ops(&packed_ops).map_err(
                                    |err| format!("CommitFramePacked decode failed: {err}"),
                                )?,
                            };
                            summary =
                                next_summary.expect("CommitFramePacked always produces summary");
                            lease_id = next_lease_id;
                        }
                        _ => unreachable!("matched only CommitFrame* above"),
                    }
                }
                other => {
                    live.deferred_envelope = Some(other);
                    break;
                }
            }
        }

        self.handle_commit_frame(
            live, generation, width, height, scale, &ops, summary, lease_id,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_commit_frame(
        &mut self,
        live: &mut ActiveSession,
        generation: u64,
        width: u32,
        height: u32,
        scale: f32,
        ops: &[monel_ipc::draw::DrawOp],
        summary: monel_ipc::draw::SceneReplaySummary,
        lease_id: Option<u64>,
    ) -> Result<(), String> {
        let translated =
            translate_prevalidated_frame(width, height, scale, ops, &self.resources, summary)
                .map_err(|err| format!("CommitFrame translation failed: {err}"))?;
        trace!(
            generation,
            ops = translated.summary.op_count,
            draw_calls = translated.summary.draw_call_count,
            "submitting translated Cherenkov scene to MonelEngineSink"
        );
        self.pictures.clear();
        self.sink.scene_sink().submit_scene(translated.submission);
        self.flush_deferred_video_unregisters(Some(&mut live.session));

        // Hold the active frame lease until superseded by the next frame or crash.
        if let Some(prev_lease) = self.active_frame_lease.take() {
            live.send(HostToEngine::ReleaseLease {
                lease_id: prev_lease,
            })
            .await?;
            self.sync_lease_count(&live.session);
        }
        self.active_frame_lease = lease_id;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_canvas_2d_readback(
        &self,
        live: &mut ActiveSession,
        page_id: u64,
        request_id: u64,
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: ImagePixelFormat,
        unpremultiplied: bool,
    ) -> Result<(), String> {
        let scene_sink = self.sink.scene_sink();
        let reply_rx = scene_sink.request_canvas_2d_readback(
            canvas_id,
            x,
            y,
            width,
            height,
            ipc_pixel_format_to_gpu(format),
            unpremultiplied,
        );
        if scene_sink.has_attached_runtime() {
            let flush_sink = scene_sink.clone();
            drop(tokio::task::spawn_blocking(move || {
                let _ = flush_sink.flush_attached_runtime();
            }));
        }

        // Script can request pixels before the window installs its redraw
        // handle. Setup wakes the pending FIFO, while a rendererless runner
        // explicitly rejects readbacks in discard_pending_resources().
        let timeout = CANVAS_2D_READBACK_TIMEOUT;

        let expected_len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(format.bytes_per_pixel());
        let reply = match tokio::time::timeout(timeout, reply_rx.recv()).await {
            Ok(Ok(Ok(pixels))) if pixels.len() == expected_len => {
                HostToEngine::Canvas2DReadbackReply {
                    page_id,
                    request_id,
                    ok: true,
                    width,
                    height,
                    pixels,
                    error: String::new(),
                }
            }
            Ok(Ok(Ok(pixels))) => HostToEngine::Canvas2DReadbackReply {
                page_id,
                request_id,
                ok: false,
                width: 0,
                height: 0,
                pixels: Vec::new(),
                error: format!(
                    "Remote 2D Canvas readback length mismatch: expected {expected_len}, got {}",
                    pixels.len()
                ),
            },
            Ok(Ok(Err(err))) => HostToEngine::Canvas2DReadbackReply {
                page_id,
                request_id,
                ok: false,
                width: 0,
                height: 0,
                pixels: Vec::new(),
                error: if err.is_empty() {
                    "Remote 2D Canvas readback failed".to_owned()
                } else {
                    err
                },
            },
            Ok(Err(_)) => HostToEngine::Canvas2DReadbackReply {
                page_id,
                request_id,
                ok: false,
                width: 0,
                height: 0,
                pixels: Vec::new(),
                error: "Remote 2D Canvas readback channel closed before GPU completion".to_owned(),
            },
            Err(_) => HostToEngine::Canvas2DReadbackReply {
                page_id,
                request_id,
                ok: false,
                width: 0,
                height: 0,
                pixels: Vec::new(),
                error: format!(
                    "Remote 2D Canvas readback timed out after {}ms waiting for GPU runtime",
                    timeout.as_millis()
                ),
            },
        };
        live.send(reply).await
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_commit_layer_tree(
        &mut self,
        live: &mut ActiveSession,
        generation: u64,
        viewport_width: u32,
        viewport_height: u32,
        scale: f32,
        wheel_ack: u64,
        processed_seq: u64,
        scroll_root: Option<ScrollRoot>,
        root_layers: Vec<u64>,
        mutations: Vec<LayerMutation>,
    ) -> Result<(), String> {
        let mutation_count = mutations.len();
        let translated_mutations = self.pictures.translate(&mut self.resources, mutations)?;

        trace!(
            generation,
            viewport_width,
            viewport_height,
            scale,
            root_count = root_layers.len(),
            mutation_count,
            unchanged_pictures = mutation_count - translated_mutations.len(),
            "submitting retained layer tree commit to MonelEngineSink"
        );
        // A commit the engine produced before it processed the latest
        // lifecycle barrier carries a stale scroll_root; the grant stays
        // revoked until a post-barrier commit re-exports it.
        let scroll_root = if processed_seq >= live.scroll_barrier_seq {
            scroll_root.map(|root| RetainedScrollRoot {
                layer_id: root.layer_id,
                offset: root.offset,
                extent: root.extent,
            })
        } else {
            None
        };
        self.sink
            .scene_sink()
            .submit_retained_layer_commit_with_scroll(
                generation,
                RetainedLayerCommit {
                    viewport_width,
                    viewport_height,
                    scale,
                    root_layers,
                    mutations: translated_mutations,
                },
                wheel_ack,
                scroll_root,
            );
        self.flush_deferred_video_unregisters(Some(&mut live.session));

        // Release any prior flat-frame lease when transitioning to retained layers.
        if let Some(prev_lease) = self.active_frame_lease.take() {
            live.send(HostToEngine::ReleaseLease {
                lease_id: prev_lease,
            })
            .await?;
            self.sync_lease_count(&live.session);
        }
        Ok(())
    }

    async fn handle_media_broker_event(
        &mut self,
        live: &mut ActiveSession,
        event: MediaBrokerEvent,
    ) -> Result<(), String> {
        match event {
            MediaBrokerEvent::Output(output) => self.apply_media_output(live, output).await,
            MediaBrokerEvent::UnregisterImages(image_ids) => {
                // Defer host video-frame unregistration for two committed frames
                // from MonelWebCore so any in-flight retained layer referencing a
                // destroyed player's video slot never triggers an unregistered-image error.
                self.deferred_video_unregisters.schedule(image_ids);
                Ok(())
            }
        }
    }

    fn flush_deferred_video_unregisters(&mut self, mut session: Option<&mut ProtocolSession>) {
        let ready = self.deferred_video_unregisters.advance_commit();
        if ready.is_empty() {
            return;
        }
        for image_id in ready {
            if let Some(sess) = session.as_deref_mut() {
                sess.unregister_host_image(image_id);
            }
            self.resources.unregister_image(image_id);
            self.sink.scene_sink().unregister_cached_image(image_id);
        }
        self.sync_resource_counts();
    }

    async fn apply_media_output(
        &mut self,
        live: &mut ActiveSession,
        output: MediaBrokerOutput,
    ) -> Result<(), String> {
        for upload in output.frame_uploads {
            self.deferred_video_unregisters.cancel(upload.image_id);
            live.session.register_host_image(upload.image_id);
            self.resources.register_image(
                upload.image_id,
                upload.width,
                upload.height,
                monel_ipc::ImagePixelFormat::Bgra8,
                true,
            );
            self.sink.scene_sink().register_cached_image(
                upload.image_id,
                upload.width,
                upload.height,
                upload.bgra,
                ipc_pixel_format_to_gpu(monel_ipc::ImagePixelFormat::Bgra8),
                GpuColorSpace::Srgb,
                true,
            );
            self.sync_resource_counts();
        }
        for msg in output.messages {
            live.send(msg).await?;
        }
        Ok(())
    }

    fn bind_page_origin_from_url(&self, page_id: u64, url: &str) {
        if let Ok(origin) = StorageOriginKey::from_url_str(url)
            && let Err(err) = self.phase2_broker.bind_page_origin(page_id, origin)
        {
            warn!(page_id, %url, error = %err, "failed to bind Phase 2 page origin");
        }
    }

    async fn apply_phase2_reply(
        &mut self,
        live: &mut ActiveSession,
        mut reply: Phase2HostToEngine,
    ) -> Result<(), String> {
        match &mut reply {
            Phase2HostToEngine::Gpu3dReply(Gpu3dReply::FramePresented {
                context_id,
                target_image_id,
                width,
                height,
                rgba8,
                ..
            }) => {
                let image_id = gpu3d_image_id_for_context(*context_id);
                *target_image_id = image_id;
                if !rgba8.is_empty() {
                    let pixels = std::mem::take(rgba8);
                    live.session.register_host_image(image_id);
                    self.resources.register_image(
                        image_id,
                        *width,
                        *height,
                        monel_ipc::ImagePixelFormat::Rgba8,
                        true,
                    );
                    self.sink.scene_sink().register_cached_image(
                        image_id,
                        *width,
                        *height,
                        pixels,
                        ipc_pixel_format_to_gpu(monel_ipc::ImagePixelFormat::Rgba8),
                        GpuColorSpace::Srgb,
                        true,
                    );
                    self.active_gpu3d_image_ids.insert(image_id);
                    self.sync_resource_counts();
                }
            }
            Phase2HostToEngine::Gpu3dReply(Gpu3dReply::ContextDestroyed { context_id, .. }) => {
                let image_id = gpu3d_image_id_for_context(*context_id);
                if self.active_gpu3d_image_ids.remove(&image_id) {
                    live.session.unregister_host_image(image_id);
                    self.resources.unregister_image(image_id);
                    self.sink.scene_sink().unregister_cached_image(image_id);
                    self.sync_resource_counts();
                }
            }
            _ => {}
        }

        live.send(HostToEngine::Phase2 {
            payload: Box::new(reply),
        })
        .await
    }

    async fn revoke_phase2_resources(&mut self, live: Option<&mut ActiveSession>) {
        let gpu3d_ids = std::mem::take(&mut self.active_gpu3d_image_ids);
        if let Some(session) = live {
            for &image_id in &gpu3d_ids {
                session.session.unregister_host_image(image_id);
            }
        }
        for image_id in gpu3d_ids {
            self.resources.unregister_image(image_id);
            self.sink.scene_sink().unregister_cached_image(image_id);
        }
        self.sync_resource_counts();

        let (done_tx, done_rx) = oneshot::channel();
        if self
            .phase2_req_tx
            .send(Phase2WorkerCommand::RevokeAll {
                done: Some(done_tx),
            })
            .is_ok()
        {
            let _ = done_rx.await;
        }
    }

    async fn handle_crash(&mut self, mut live: ActiveSession, reason: String, kill_child: bool) {
        self.network_broker.cancel_all();
        self.ws_broker.cancel_all();
        self.media_broker.revoke_all();
        self.revoke_phase2_resources(Some(&mut live)).await;
        let mut session = ProtocolSession::new();
        std::mem::swap(&mut session, &mut live.session);
        // Dropping `live` aborts the reader task and closes IPC pipe halves so a still-exiting
        // child sees EOF before wait_exit/terminate.
        drop(live);
        let full_reason = self.reap_or_terminate_stderr(&reason, kill_child).await;
        let revocation = session.on_engine_crash(&full_reason);
        self.active_frame_lease = None;
        self.clear_registered_resources();
        self.fail_pending_js(&full_reason);

        error!(
            reason = %full_reason,
            revoked_leases = revocation.revoked_leases.len(),
            closed_pages = revocation.closed_pages.len(),
            aborted_fetches = revocation.aborted_fetches.len(),
            aborted_js = revocation.aborted_js_requests.len(),
            "contained sandboxed WebCore crash and revoked session state"
        );

        if let Some(mut state) = self.current_state() {
            state.status = BackendEngineStatus::Crashed(full_reason.clone());
            state.engine_pid = None;
            state.active_lease_count = session.leases().active_count();
            state.last_crash_report = Some(revocation);
        }

        self.sink.set_loading(false);
        self.sink
            .set_engine_status(BackendEngineStatus::Crashed(full_reason));
    }

    async fn finish_session(&mut self, mut live: Option<ActiveSession>, reason: &str) {
        self.network_broker.cancel_all();
        self.ws_broker.cancel_all();
        self.media_broker.revoke_all();
        self.revoke_phase2_resources(live.as_mut()).await;
        if let Some(mut session) = live {
            // A synchronous canvas readback is the longest outstanding IPC
            // operation that can delay consumption of Shutdown.
            match tokio::time::timeout(
                CANVAS_2D_READBACK_TIMEOUT,
                session.close(&mut self.supervisor),
            )
            .await
            {
                Ok(Ok(())) => {
                    // try_wait cached the exit status. Reaping now only needs
                    // to remove the process and dispose of its sandbox.
                    if let Err(err) = self.supervisor.wait_exit(PRIMARY_TAB_ID).await {
                        warn!(error = %err, "failed to reap WebCore after shutdown");
                    }
                }
                Ok(Err(err)) => warn!(error = %err, "WebCore shutdown failed"),
                Err(_) => warn!("WebCore did not exit before the shutdown deadline"),
            }
        }
        self.active_frame_lease = None;
        self.clear_registered_resources();
        self.fail_pending_js(reason);
        if let Err(err) = self.supervisor.terminate_all().await {
            warn!(error = %err, "failed to terminate remaining WebCore processes");
        }
        if let Some(mut state) = self.current_state() {
            state.engine_pid = None;
            state.active_lease_count = 0;
        }
    }

    async fn reap_or_terminate_stderr(&mut self, base_reason: &str, kill_child: bool) -> String {
        let report = if kill_child {
            self.supervisor
                .terminate_tab(PRIMARY_TAB_ID)
                .await
                .ok()
                .flatten()
        } else {
            self.supervisor.wait_exit(PRIMARY_TAB_ID).await.ok()
        };
        format_crash_diagnostic(base_reason, report.as_ref())
    }

    async fn terminate_and_format_stderr(&mut self, base_reason: &str) -> String {
        self.reap_or_terminate_stderr(base_reason, true).await
    }

    fn record_crash_without_session(&mut self, reason: String) {
        self.network_broker.cancel_all();
        self.ws_broker.cancel_all();
        self.active_gpu3d_image_ids.clear();
        let _ = self
            .phase2_req_tx
            .send(Phase2WorkerCommand::RevokeAll { done: None });
        self.active_frame_lease = None;
        self.clear_registered_resources();
        self.fail_pending_js(&reason);
        if let Some(mut state) = self.current_state() {
            state.status = BackendEngineStatus::Crashed(reason.clone());
            state.engine_pid = None;
            state.active_lease_count = 0;
        }
        self.sink.set_loading(false);
        self.sink
            .set_engine_status(BackendEngineStatus::Crashed(reason));
    }

    fn clear_registered_resources(&mut self) {
        self.deferred_video_unregisters.clear();
        let canvas_ids: Vec<u64> = self.active_canvas2d.keys().copied().collect();
        self.active_canvas2d.clear();
        for canvas_id in canvas_ids {
            self.resources
                .unregister_image(canvas_2d_image_id(canvas_id));
            self.sink.scene_sink().destroy_canvas_2d(canvas_id);
        }
        for font_id in self.resources.font_ids() {
            self.sink.scene_sink().unregister_font(font_id);
        }
        for image_id in self.resources.image_ids() {
            self.sink.scene_sink().unregister_cached_image(image_id);
        }
        self.vsync_pages.clear();
        self.sink.scene_sink().set_vsync_active(false);
        self.sink.scene_sink().clear_retained_layers();
        self.resources.clear();
        self.pictures.clear();
        self.sync_resource_counts();
    }

    fn fail_pending_js(&mut self, reason: &str) {
        let pending = std::mem::take(&mut self.pending_js);
        for (_, reply) in pending {
            reply.resolve(Err(MonelError::EngineCrashed(reason.to_owned())));
        }
    }

    fn set_status(&self, status: BackendEngineStatus) {
        if let Some(mut state) = self.current_state() {
            state.status = status;
        }
    }

    fn current_crash_reason(&self) -> String {
        self.current_state()
            .and_then(|state| match &state.status {
                BackendEngineStatus::Crashed(reason) => Some(reason.clone()),
                _ => None,
            })
            .unwrap_or_else(|| "engine is not running".to_owned())
    }

    fn sync_lease_count(&self, session: &ProtocolSession) {
        if let Some(mut state) = self.current_state() {
            state.active_lease_count = session.leases().active_count();
        }
    }

    fn sync_resource_counts(&self) {
        if let Some(mut state) = self.current_state() {
            (state.registered_font_count, state.registered_image_count) =
                self.resources.resource_counts();
        }
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "values are validated finite and clamped to 1..=MAX_VIEWPORT_DIM"
    )]
    fn update_viewport(&mut self, width: f64, height: f64, scale: f32) -> Option<(u32, u32, f32)> {
        if !width.is_finite()
            || !height.is_finite()
            || !scale.is_finite()
            || width <= 0.0
            || height <= 0.0
            || scale <= 0.0
        {
            return None;
        }
        let max_dim = f64::from(MAX_VIEWPORT_DIM);
        let w = width.round().clamp(1.0, max_dim) as u32;
        let h = height.round().clamp(1.0, max_dim) as u32;
        let s = scale.min(MAX_SCALE);
        self.viewport = (w, h, s);
        Some((w, h, s))
    }
}

fn format_crash_diagnostic(
    base_reason: &str,
    report: Option<&monel_sandbox::EngineExitReport>,
) -> String {
    let Some(report) = report else {
        return base_reason.to_owned();
    };
    let tail = report.stderr_tail.trim();
    if tail.is_empty() {
        format!("{base_reason} ({report})")
    } else {
        format!("{base_reason} ({report}); stderr tail: {tail}")
    }
}

const fn is_disconnect(err: &IpcError) -> bool {
    matches!(
        err,
        IpcError::ConnectionClosed | IpcError::TruncatedFrame | IpcError::Io(_)
    )
}

const fn map_sandbox_mode(mode: UiSandboxMode) -> HeelSandboxMode {
    match mode {
        UiSandboxMode::PerTab => HeelSandboxMode::PerTab,
        UiSandboxMode::SharedEngine => HeelSandboxMode::SharedEngine,
    }
}

fn apply_sandbox_mode(base: &WebCoreSandboxConfig, mode: HeelSandboxMode) -> WebCoreSandboxConfig {
    let perf_log = std::env::var("MONEL_PERF_LOG").ok();
    if base.mode() == mode && perf_log.is_none() {
        return base.clone();
    }
    let mut envs: Vec<(String, String)> = base.envs().to_vec();
    if let Some(val) = perf_log
        && !envs.iter().any(|(k, _)| k == "MONEL_PERF_LOG")
    {
        envs.push(("MONEL_PERF_LOG".to_owned(), val));
    }
    WebCoreSandboxConfig::builder(base.executable())
        .args(base.args().iter().cloned())
        .envs(envs)
        .library_dirs(base.library_dirs().iter().cloned())
        .read_only_paths(base.extra_read_only_paths().iter().cloned())
        .resource_limits(base.limits())
        .mode(mode)
        .process_isolation(base.process_isolation())
        .stderr_tail_limit_bytes(base.stderr_tail_limit_bytes())
        .build()
}

fn resolve_tokio_handle(
    explicit: Option<&tokio::runtime::Handle>,
) -> Result<(tokio::runtime::Handle, Option<tokio::runtime::Runtime>), EngineError> {
    if let Some(handle) = explicit {
        return Ok((handle.clone(), None));
    }
    if let Ok(current) = tokio::runtime::Handle::try_current() {
        return Ok((current, None));
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .thread_name("monel-engine-host")
        .enable_all()
        .build()
        .map_err(EngineError::Runtime)?;
    let handle = runtime.handle().clone();
    Ok((handle, Some(runtime)))
}

fn validate_navigation_url(raw: &str) -> Result<Url, MonelError> {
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
        "monel" | "about" | "data" => {}
        other => {
            return Err(MonelError::InvalidUrl {
                url: raw.to_owned(),
                reason: format!("unsupported URL scheme '{other}'"),
            });
        }
    }
    Ok(parsed)
}

fn translate_non_resize_input(event: MonelInputEvent) -> Option<HostToEngine> {
    match event {
        MonelInputEvent::PointerMove { x, y } if x.is_finite() && y.is_finite() => {
            Some(HostToEngine::PointerMove {
                page_id: PRIMARY_PAGE_ID,
                x,
                y,
            })
        }
        MonelInputEvent::PointerButton {
            pressed,
            button,
            x,
            y,
            click_count,
        } if x.is_finite() && y.is_finite() => Some(HostToEngine::PointerButton {
            page_id: PRIMARY_PAGE_ID,
            x,
            y,
            button: map_pointer_button(button),
            pressed,
            click_count: u8::try_from(click_count).unwrap_or(u8::MAX),
        }),
        MonelInputEvent::Scroll {
            x,
            y,
            delta_x,
            delta_y,
            unit,
            phase,
        } if x.is_finite() && y.is_finite() && delta_x.is_finite() && delta_y.is_finite() => {
            let (step, precise) = match unit {
                MonelScrollUnit::Line => (40.0, false),
                MonelScrollUnit::Pixel => (1.0, true),
            };
            let map_gesture = |g: MonelGesturePhase| -> u8 {
                match g {
                    MonelGesturePhase::Started => 1,
                    MonelGesturePhase::Moved => 2,
                    MonelGesturePhase::Ended => 3,
                    MonelGesturePhase::Cancelled => 4,
                }
            };
            let (contact_phase, momentum_phase) = match phase {
                MonelScrollPhase::Discrete => (0, 0),
                MonelScrollPhase::Contact(g) => (map_gesture(g), 0),
                MonelScrollPhase::Momentum(g) => (0, map_gesture(g)),
            };
            #[allow(clippy::cast_possible_truncation)]
            let dx = (delta_x * step) as f32;
            #[allow(clippy::cast_possible_truncation)]
            let dy = (delta_y * step) as f32;
            Some(HostToEngine::Wheel {
                page_id: PRIMARY_PAGE_ID,
                x,
                y,
                delta_x: dx,
                delta_y: dy,
                precise,
                phase: contact_phase,
                momentum_phase,
            })
        }
        MonelInputEvent::Key {
            pressed,
            key,
            code,
            modifiers,
            repeat,
            ..
        } => Some(HostToEngine::Key {
            page_id: PRIMARY_PAGE_ID,
            key,
            code,
            pressed,
            modifiers: pack_key_modifiers(modifiers, repeat),
        }),
        MonelInputEvent::TextInput(text) | MonelInputEvent::Paste(text) => {
            Some(HostToEngine::TextInput {
                page_id: PRIMARY_PAGE_ID,
                text,
            })
        }
        MonelInputEvent::CompositionUpdate { text, .. } => Some(HostToEngine::CompositionUpdate {
            page_id: PRIMARY_PAGE_ID,
            text,
        }),
        MonelInputEvent::CompositionCommit(text) => Some(HostToEngine::CompositionCommit {
            page_id: PRIMARY_PAGE_ID,
            text,
        }),
        MonelInputEvent::CompositionCancel => Some(HostToEngine::CompositionUpdate {
            page_id: PRIMARY_PAGE_ID,
            text: String::new(),
        }),
        _ => None,
    }
}

const fn map_pointer_button(button: MonelPointerButton) -> PointerButtonKind {
    match button {
        MonelPointerButton::Primary => PointerButtonKind::Primary,
        MonelPointerButton::Secondary => PointerButtonKind::Secondary,
        MonelPointerButton::Middle => PointerButtonKind::Middle,
        MonelPointerButton::Back => PointerButtonKind::Back,
        MonelPointerButton::Forward => PointerButtonKind::Forward,
    }
}

const fn pack_key_modifiers(modifiers: MonelKeyModifiers, repeat: bool) -> u8 {
    let mut mask = 0_u8;
    if modifiers.shift {
        mask |= MODIFIER_SHIFT;
    }
    if modifiers.control {
        mask |= MODIFIER_CONTROL;
    }
    if modifiers.alt {
        mask |= MODIFIER_ALT;
    }
    if modifiers.meta {
        mask |= MODIFIER_META;
    }
    if repeat {
        mask |= MODIFIER_REPEAT;
    }
    mask
}

/// Checks whether a candidate executable path exists and is a regular file.
pub fn is_valid_executable_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.is_file())
}

#[derive(Default)]
struct DeferredVideoUnregisters {
    entries: Vec<(u64, u8)>,
}

impl DeferredVideoUnregisters {
    const GRACE_COMMITS: u8 = 2;

    fn schedule(&mut self, image_ids: impl IntoIterator<Item = u64>) {
        for image_id in image_ids {
            if let Some((_, remaining)) = self.entries.iter_mut().find(|(id, _)| *id == image_id) {
                *remaining = Self::GRACE_COMMITS;
            } else {
                self.entries.push((image_id, Self::GRACE_COMMITS));
            }
        }
    }

    fn cancel(&mut self, image_id: u64) {
        self.entries.retain(|(id, _)| *id != image_id);
    }

    fn advance_commit(&mut self) -> Vec<u64> {
        let mut ready = Vec::new();
        self.entries.retain_mut(|(id, remaining)| {
            if *remaining <= 1 {
                ready.push(*id);
                false
            } else {
                *remaining -= 1;
                true
            }
        });
        ready
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture_update(layer_id: u64, width: u32, x: f64) -> LayerMutation {
        use monel_ipc::draw::{DrawOp, RectF64};
        let packed_ops = monel_ipc::encode_packed_draw_ops(&[DrawOp::FillRect {
            rect: RectF64::new(x, 0.0, 4.0, 4.0),
        }]);
        LayerMutation::UpdateContent {
            layer_id,
            content: LayerContentKind::PicturePacked {
                packed_ops,
                op_count: 1,
                content_size: [width, 16],
            },
        }
    }

    #[test]
    fn identical_pictures_skip_repaint_but_changes_survive_in_order() {
        let mut previous = RetainedPictures::default();
        let mut translate = |ops| {
            previous
                .translate(&mut SceneResourceTable::new(), ops)
                .unwrap()
        };
        let a = picture_update(1, 16, 0.0);
        let b = picture_update(1, 16, 1.0);
        assert_eq!(translate(vec![a.clone()]).len(), 1);
        assert!(translate(vec![a.clone()]).is_empty());
        assert_eq!(translate(vec![a.clone(), b, a.clone()]).len(), 2);
        assert!(translate(vec![a]).is_empty());
        assert_eq!(translate(vec![picture_update(1, 32, 0.0)]).len(), 1);
        assert_eq!(translate(vec![picture_update(2, 32, 0.0)]).len(), 1);
        let scroll = LayerMutation::UpdateProperties {
            layer_id: 1,
            properties: monel_ipc::LayerProperties {
                bounds: monel_ipc::draw::RectF64::new(0.0, 0.0, 32.0, 16.0),
                anchor_point: [0.5, 0.5],
                transform: monel_ipc::draw::Transform2d::IDENTITY,
                scroll_offset: [0.0, 8.0],
                opacity: 1.0,
                blend_mode: monel_ipc::draw::BlendMode::Normal,
                masks_to_bounds: false,
                rounded_clip: None,
                blur_sigma: None,
                backdrop_blur_sigma: None,
                z_order: 0,
                animations: Vec::new(),
            },
        };
        assert!(matches!(
            translate(vec![scroll]).as_slice(),
            [RetainedLayerOp::UpdateProperties { layer_id: 1, .. }]
        ));
        assert!(translate(vec![picture_update(1, 32, 0.0)]).is_empty());
        assert_eq!(previous.layers.len(), 2);
    }

    #[test]
    fn replacing_or_destroying_content_forgets_the_previous_picture() {
        let mut previous = RetainedPictures::default();
        let mut resources = SceneResourceTable::new();
        let picture = picture_update(1, 16, 0.0);
        let clear = LayerMutation::UpdateContent {
            layer_id: 1,
            content: LayerContentKind::None,
        };
        let external = LayerMutation::UpdateContent {
            layer_id: 1,
            content: LayerContentKind::ExternalSlot {
                image_id: 4,
                src_size: [16, 16],
                sampling: monel_ipc::draw::ImageSampling::Linear,
            },
        };
        let destroy = LayerMutation::Destroy { layer_id: 1 };
        previous
            .translate(&mut resources, vec![picture.clone()])
            .unwrap();
        let updates = previous
            .translate(
                &mut resources,
                vec![clear, picture.clone(), external, picture, destroy],
            )
            .unwrap();
        assert_eq!(updates.len(), 5);
        assert!(previous.layers.is_empty());
        assert_eq!(previous.bytes, 0);
    }

    #[test]
    fn only_changed_bindings_invalidate_prior_pictures() {
        let mut cache = RetainedPictures::default();
        let mut resources = SceneResourceTable::new();
        let mut paint = |resources: &mut SceneResourceTable| {
            cache
                .translate(resources, vec![picture_update(1, 16, 0.0)])
                .unwrap()
                .len()
        };
        assert_eq!(paint(&mut resources), 1);
        resources.register_font(7, 1, 0);
        resources.register_image(8, 16, 16, ImagePixelFormat::Rgba8, true);
        assert_eq!(paint(&mut resources), 0);
        resources.register_image(8, 16, 16, ImagePixelFormat::Rgba8, true);
        assert_eq!(paint(&mut resources), 0);
        resources.register_image(8, 16, 16, ImagePixelFormat::Bgrx8, true);
        assert_eq!(paint(&mut resources), 1);
        resources.register_font(7, 2, 0);
        assert_eq!(paint(&mut resources), 1);
        resources.unregister_image(8);
        resources.register_image(8, 16, 16, ImagePixelFormat::Bgrx8, true);
        assert_eq!(paint(&mut resources), 1);
        resources.clear();
        assert_eq!(paint(&mut resources), 1);
    }

    #[test]
    fn packed_picture_budget_reclaims_replaced_and_evicted_bytes() {
        let mut pictures = RetainedPictures::default();
        let picture = |bytes| PackedPicture {
            packed_ops: vec![0; bytes],
            op_count: 1,
            content_size: [16, 16],
        };
        pictures.insert(1, picture(MAX_MESSAGE_BYTES - 1));
        pictures.insert(2, picture(1));
        pictures.insert(2, picture(1));
        assert_eq!(pictures.bytes, MAX_MESSAGE_BYTES);
        assert_eq!(pictures.layers.len(), 2);
        pictures.insert(3, picture(1));
        assert_eq!(pictures.bytes, 1);
        assert_eq!(pictures.layers.len(), 1);
        assert!(pictures.layers.contains_key(&3));
    }

    #[test]
    fn maps_pointer_buttons_and_modifiers_exactly() {
        assert_eq!(
            map_pointer_button(MonelPointerButton::Primary),
            PointerButtonKind::Primary
        );
        assert_eq!(
            map_pointer_button(MonelPointerButton::Secondary),
            PointerButtonKind::Secondary
        );
        assert_eq!(
            map_pointer_button(MonelPointerButton::Middle),
            PointerButtonKind::Middle
        );
        assert_eq!(
            map_pointer_button(MonelPointerButton::Back),
            PointerButtonKind::Back
        );
        assert_eq!(
            map_pointer_button(MonelPointerButton::Forward),
            PointerButtonKind::Forward
        );

        let mask = pack_key_modifiers(
            MonelKeyModifiers {
                shift: true,
                control: true,
                alt: false,
                meta: true,
            },
            true,
        );
        assert_eq!(
            mask,
            MODIFIER_SHIFT | MODIFIER_CONTROL | MODIFIER_META | MODIFIER_REPEAT
        );
    }

    #[test]
    fn rejects_invalid_and_unsupported_navigation_urls() {
        assert!(validate_navigation_url("").is_err());
        assert!(validate_navigation_url("ftp://example.com/file").is_err());
        assert!(validate_navigation_url("http://").is_err());
        assert!(validate_navigation_url("https://example.com/page").is_ok());
        assert!(validate_navigation_url("data:text/html,<h1>hi</h1>").is_ok());
        assert!(validate_navigation_url("about:blank").is_ok());
        assert!(validate_navigation_url("monel://newtab").is_ok());
    }

    #[test]
    fn deferred_video_unregisters_wait_two_commits_and_cancel_on_reuse() {
        let mut pending = DeferredVideoUnregisters::default();
        pending.schedule([0x8000_0000_0000_0001, 0x8000_0000_0000_0002]);
        assert_eq!(pending.advance_commit(), Vec::<u64>::new());

        // Re-uploading a frame for player 2 cancels its pending unregister.
        pending.cancel(0x8000_0000_0000_0002);
        let ready = pending.advance_commit();
        assert_eq!(ready, vec![0x8000_0000_0000_0001]);
        assert_eq!(pending.advance_commit(), Vec::<u64>::new());
    }
}
