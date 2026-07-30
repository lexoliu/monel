//! Compile-time platform service contracts for the Monel `WebKit` port.

use std::{future::Future, marker::PhantomData};

use monel_frame::FrameTransport;
use monel_process::{ProcessLaunch, ProcessRole};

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

    /// Returns a handle that can wake the owning run loop without blocking.
    fn wake_handle(&self) -> Self::WakeHandle;

    /// Returns whether this call is executing on the owning UI thread.
    fn is_owner_thread(&self) -> bool;
}

/// Owns native GPU, surface, and external-frame interoperability.
pub trait GraphicsInterop: Send + Sync + 'static {
    /// Native surface accepted by the selected platform.
    type SurfaceTarget: Send;
    /// Native external-frame transport.
    type FrameTransport: FrameTransport;
}

/// Hosts native windows and their lifecycle.
pub trait WindowHost: Send + Sync + 'static {
    /// Typed native window.
    type Window: Send;
    /// Window creation failure.
    type Error: std::error::Error + Send + Sync + 'static;
}

/// Converts native input into `WebKit` input records.
pub trait InputHost: Send + Sync + 'static {
    /// Platform input record consumed by the `UIProcess` adapter.
    type Event: Send;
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
    /// Sendable permission operation.
    type RequestFuture<'a>: Future<Output = Result<Self::Response, Self::Error>> + Send + 'a
    where
        Self: 'a;

    /// Resolves one permission request asynchronously.
    fn request(&self, request: Self::Request) -> Self::RequestFuture<'_>;
}

/// Owns native media devices and `WaterKit` media services in `GPUProcess`.
pub trait MediaHost: Send + Sync + 'static {
    /// Typed media command.
    type Command: Send;
    /// Typed media response.
    type Response: Send;
    /// Media failure.
    type Error: std::error::Error + Send + Sync + 'static;
    /// Sendable media operation.
    type ExecuteFuture<'a>: Future<Output = Result<Self::Response, Self::Error>> + Send + 'a
    where
        Self: 'a;

    /// Executes one media operation asynchronously.
    fn execute(&self, command: Self::Command) -> Self::ExecuteFuture<'_>;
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
    type GraphicsInterop: GraphicsInterop;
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
