//! Compile-time platform service contracts for the Monel `WebKit` port.

use std::{
    future::Future,
    marker::PhantomData,
    process::{Child, Command, ExitStatus},
};

use monel_frame::FrameTransport;
use monel_process::{Identifier, ProcessLaunch, ProcessRole};
use thiserror::Error;

/// A running native child whose process role is known at compile time.
#[derive(Debug)]
pub struct NativeChild<R: ProcessRole> {
    identifier: Identifier<R>,
    child: Child,
}

impl<R: ProcessRole> NativeChild<R> {
    /// Returns the Monel identifier assigned before the native process started.
    pub const fn identifier(&self) -> Identifier<R> {
        self.identifier
    }

    /// Returns the operating-system process identifier.
    pub fn native_identifier(&self) -> u32 {
        self.child.id()
    }

    /// Observes process termination without blocking the owning run loop.
    ///
    /// # Errors
    ///
    /// Returns the native process observation error.
    pub fn try_wait(&mut self) -> Result<Option<ExitStatus>, std::io::Error> {
        self.child.try_wait()
    }

    /// Requests immediate native process termination.
    ///
    /// # Errors
    ///
    /// Returns the native termination error.
    pub fn terminate(&mut self) -> Result<(), std::io::Error> {
        self.child.kill()
    }
}

/// Failure to start the exact requested auxiliary executable.
#[derive(Debug, Error)]
#[error("failed to launch {role} from {executable}: {source}")]
pub struct ProcessLaunchError {
    role: &'static str,
    executable: std::path::PathBuf,
    #[source]
    source: std::io::Error,
}

/// Shared native executable launcher used by desktop and packaged Android
/// auxiliary processes.
#[derive(Debug, Default)]
pub struct NativeProcessLauncher;

impl ProcessLauncher for NativeProcessLauncher {
    type Child<R: ProcessRole> = NativeChild<R>;
    type Error = ProcessLaunchError;

    fn launch<R: ProcessRole>(
        &self,
        request: ProcessLaunch<R>,
    ) -> Result<Self::Child<R>, Self::Error> {
        let executable = request.executable;
        let mut command = Command::new(&executable);
        command.args(request.arguments);
        tracing::debug!(
            role = R::NAME,
            identifier = %request.identifier,
            executable = %executable.display(),
            "launching auxiliary process"
        );
        let child = command.spawn().map_err(|source| ProcessLaunchError {
            role: R::NAME,
            executable,
            source,
        })?;
        Ok(NativeChild {
            identifier: request.identifier,
            child,
        })
    }
}

/// Launches one typed `WebKit` auxiliary process.
pub trait ProcessLauncher: Send + Sync + 'static {
    /// Native child handle retained by the `UIProcess`.
    type Child<R: ProcessRole>: Send;
    /// Launch failure.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Launches the exact executable described by `request`.
    ///
    /// # Errors
    ///
    /// Returns the platform launch error without substituting another process.
    fn launch<R: ProcessRole>(
        &self,
        request: ProcessLaunch<R>,
    ) -> Result<Self::Child<R>, Self::Error>;
}

/// Connects `WebKit` scheduling to a native UI run loop.
pub trait RunLoopBridge: Send + Sync + 'static {
    /// Cloneable cross-thread wake handle.
    type WakeHandle: Clone + Send + Sync;
    /// Native wake failure.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Returns a handle that can wake the owning run loop without blocking.
    fn wake_handle(&self) -> Self::WakeHandle;

    /// Wakes the owning native run loop without blocking the caller.
    ///
    /// # Errors
    ///
    /// Returns the native event-loop signaling error.
    fn wake(&self, handle: &Self::WakeHandle) -> Result<(), Self::Error>;

    /// Returns whether this call is executing on the owning UI thread.
    fn is_owner_thread(&self) -> bool;
}

/// Owns native GPU, surface, and external-frame interoperability.
pub trait GraphicsInterop: Send + Sync + 'static {
    /// Native window whose surface is imported by wgpu.
    type Window;
    /// Native surface accepted by the selected platform.
    type SurfaceTarget;
    /// Native external-frame transport.
    type FrameTransport: FrameTransport;
    /// Native surface import failure.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Produces a typed wgpu surface target for a window from the same platform.
    ///
    /// # Errors
    ///
    /// Returns an error when the native window has no presentable surface.
    fn surface_target(&self, window: &Self::Window) -> Result<Self::SurfaceTarget, Self::Error>;
}

/// Hosts native windows and their lifecycle.
pub trait WindowHost: Send + Sync + 'static {
    /// Typed native window.
    type Window;
    /// Typed native window creation request.
    type Configuration;
    /// Window creation failure.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Creates a real native product window.
    ///
    /// # Errors
    ///
    /// Returns the platform window creation error.
    fn create_window(
        &self,
        configuration: Self::Configuration,
    ) -> Result<Self::Window, Self::Error>;
}

/// Converts native input into `WebKit` input records.
pub trait InputHost: Send + Sync + 'static {
    /// Platform input record consumed by the `UIProcess` adapter.
    type Event;
}

/// Publishes the `WebCore` accessibility tree to the operating system.
pub trait AccessibilityHost: Send + Sync + 'static {
    /// Typed accessibility tree update.
    type Update: Send;
    /// Publication failure.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Publishes one ordered tree update.
    ///
    /// # Errors
    ///
    /// Returns the native publication failure.
    fn publish(&self, update: Self::Update) -> Result<(), Self::Error>;
}

/// Supplies native proxy, trust, and connectivity policy to `NetworkProcess`.
pub trait SystemNetwork: Send + Sync + 'static {
    /// Immutable native network policy snapshot.
    type Policy: Send + Sync;

    /// Obtains the current policy without performing network I/O.
    fn policy(&self) -> Self::Policy;
}

/// Brokers `WebKit` permission requests through the owning `UIProcess`.
pub trait PermissionBroker: Send + Sync + 'static {
    /// Typed request.
    type Request: Send;
    /// Typed response.
    type Response: Send;
    /// Request failure.
    type Error: std::error::Error + Send + Sync + 'static;
    /// Resolves one permission request asynchronously.
    fn request(
        &self,
        request: Self::Request,
    ) -> impl Future<Output = Result<Self::Response, Self::Error>> + Send;
}

/// Owns native media devices and `WaterKit` media services in `GPUProcess`.
pub trait MediaHost: Send + Sync + 'static {
    /// Typed media command.
    type Command: Send;
    /// Typed media response.
    type Response: Send;
    /// Media failure.
    type Error: std::error::Error + Send + Sync + 'static;
    /// Executes one media operation asynchronously.
    fn execute(
        &self,
        command: Self::Command,
    ) -> impl Future<Output = Result<Self::Response, Self::Error>> + Send;
}

/// Applies the native sandbox profile for one auxiliary process.
pub trait SandboxPolicy: Send + Sync + 'static {
    /// Sandbox failure.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Applies the policy before untrusted `WebKit` work begins.
    ///
    /// # Errors
    ///
    /// Returns the native sandbox failure and leaves the process untrusted.
    fn apply<R: ProcessRole>(&self) -> Result<(), Self::Error>;
}

/// A compile-time Monel platform.
pub trait Platform: Send + Sync + Sized + 'static {
    /// Stable target name used in build products and tracing.
    const NAME: &'static str;

    /// Auxiliary-process launcher.
    type ProcessLauncher: ProcessLauncher;
    /// UI run-loop bridge.
    type RunLoopBridge: RunLoopBridge;
    /// Graphics interoperability.
    type GraphicsInterop: GraphicsInterop<Window = <Self::WindowHost as WindowHost>::Window>;
    /// Native window host.
    type WindowHost: WindowHost;
    /// Native input host.
    type InputHost: InputHost;
    /// Native accessibility publisher.
    type AccessibilityHost: AccessibilityHost;
    /// Native network policy provider.
    type SystemNetwork: SystemNetwork;
    /// WaterKit-backed permission broker.
    type PermissionBroker: PermissionBroker;
    /// WaterKit-backed media host.
    type MediaHost: MediaHost;
    /// Native sandbox policy.
    type SandboxPolicy: SandboxPolicy;
}

/// Supplies the compile-time name for one native platform binding.
pub trait PlatformName: Send + Sync + 'static {
    /// Stable target name used in build products and tracing.
    const NAME: &'static str;
}

struct TypeMarker<T>(PhantomData<fn() -> T>);

/// A platform assembled entirely from concrete service types.
///
/// The binding contains no runtime platform discriminator or service state.
/// [`PlatformServices`] owns the service values, while this type proves that
/// every service belongs to one statically selected native platform.
pub struct PlatformBinding<
    Name,
    Launcher,
    RunLoop,
    Graphics,
    Windows,
    Input,
    Accessibility,
    Network,
    Permissions,
    Media,
    Sandbox,
>(
    TypeMarker<Name>,
    TypeMarker<Launcher>,
    TypeMarker<RunLoop>,
    TypeMarker<Graphics>,
    TypeMarker<Windows>,
    TypeMarker<Input>,
    TypeMarker<Accessibility>,
    TypeMarker<Network>,
    TypeMarker<Permissions>,
    TypeMarker<Media>,
    TypeMarker<Sandbox>,
);

impl<
    Name,
    Launcher,
    RunLoop,
    Graphics,
    Windows,
    Input,
    Accessibility,
    Network,
    Permissions,
    Media,
    Sandbox,
> Platform
    for PlatformBinding<
        Name,
        Launcher,
        RunLoop,
        Graphics,
        Windows,
        Input,
        Accessibility,
        Network,
        Permissions,
        Media,
        Sandbox,
    >
where
    Name: PlatformName,
    Launcher: ProcessLauncher,
    RunLoop: RunLoopBridge,
    Windows: WindowHost,
    Graphics: GraphicsInterop<Window = Windows::Window>,
    Input: InputHost,
    Accessibility: AccessibilityHost,
    Network: SystemNetwork,
    Permissions: PermissionBroker,
    Media: MediaHost,
    Sandbox: SandboxPolicy,
{
    const NAME: &'static str = Name::NAME;

    type ProcessLauncher = Launcher;
    type RunLoopBridge = RunLoop;
    type GraphicsInterop = Graphics;
    type WindowHost = Windows;
    type InputHost = Input;
    type AccessibilityHost = Accessibility;
    type SystemNetwork = Network;
    type PermissionBroker = Permissions;
    type MediaHost = Media;
    type SandboxPolicy = Sandbox;
}

/// Owned services for exactly one compile-time platform.
pub struct PlatformServices<P: Platform> {
    /// Auxiliary-process launcher.
    pub process_launcher: P::ProcessLauncher,
    /// UI run-loop bridge.
    pub run_loop: P::RunLoopBridge,
    /// Graphics interoperability.
    pub graphics: P::GraphicsInterop,
    /// Native window host.
    pub windows: P::WindowHost,
    /// Native input host.
    pub input: P::InputHost,
    /// Native accessibility publisher.
    pub accessibility: P::AccessibilityHost,
    /// Native network policy provider.
    pub network: P::SystemNetwork,
    /// WaterKit-backed permission broker.
    pub permissions: P::PermissionBroker,
    /// WaterKit-backed media host.
    pub media: P::MediaHost,
    /// Native sandbox policy.
    pub sandbox: P::SandboxPolicy,
}

/// A native surface target that cannot be mixed across platforms.
pub struct SurfaceTarget<P: Platform> {
    inner: <<P as Platform>::GraphicsInterop as GraphicsInterop>::SurfaceTarget,
    platform: PhantomData<fn() -> P>,
}

impl<P: Platform> SurfaceTarget<P> {
    /// Wraps a native target produced by the matching platform crate.
    pub fn new(
        inner: <<P as Platform>::GraphicsInterop as GraphicsInterop>::SurfaceTarget,
    ) -> Self {
        Self {
            inner,
            platform: PhantomData,
        }
    }

    /// Returns the matching platform-native target to the host.
    pub fn into_inner(
        self,
    ) -> <<P as Platform>::GraphicsInterop as GraphicsInterop>::SurfaceTarget {
        self.inner
    }
}
