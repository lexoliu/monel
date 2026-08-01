//! Public Rust API foundations for the Monel `WebView`.

mod decision;

pub use decision::{
    AuthenticationChallenge, AuthenticationDecision, AuthenticationResolver, Credential,
    DecisionIdentifier, DownloadDecision, DownloadRequest, DownloadResolver, NavigationDecision,
    NavigationRequest, NavigationResolver, PermissionDecision, PermissionRequest,
    PermissionResolver,
};

#[cfg(target_os = "ios")]
compile_error!("Monel does not support iOS");

#[cfg(target_os = "android")]
pub use monel_android::AndroidPlatform as NativePlatform;
#[cfg(target_os = "linux")]
pub use monel_linux::LinuxPlatform as NativePlatform;
#[cfg(target_os = "macos")]
pub use monel_macos::MacOsPlatform as NativePlatform;
#[cfg(target_os = "windows")]
pub use monel_windows::WindowsPlatform as NativePlatform;

use std::{
    marker::PhantomData,
    num::NonZeroU64,
    path::{Path, PathBuf},
};

use monel_platform::{Platform, PlatformServices, SurfaceTarget};
use monel_process::{IdentifierSource, UiProcess};
use thiserror::Error;
use url::Url;

/// Marker trait for a website-data persistence policy.
pub trait Persistence: persistence::Sealed + Send + Sync + 'static {}

mod persistence {
    pub trait Sealed {}
}

/// Website data exists only for the owning data-store lifetime.
#[derive(Debug)]
pub struct Ephemeral;

/// Website data is persisted in the configured directory.
#[derive(Debug)]
pub struct Persistent;

impl persistence::Sealed for Ephemeral {}
impl persistence::Sealed for Persistent {}
impl Persistence for Ephemeral {}
impl Persistence for Persistent {}

/// A website-data store whose persistence policy is encoded by its type.
#[derive(Debug)]
pub struct WebsiteDataStore<Policy: Persistence> {
    directory: Option<PathBuf>,
    policy: PhantomData<fn() -> Policy>,
}

impl WebsiteDataStore<Ephemeral> {
    /// Creates an in-memory website-data store.
    pub const fn ephemeral() -> Self {
        Self {
            directory: None,
            policy: PhantomData,
        }
    }
}

/// Persistent data-store configuration error.
#[derive(Debug, Error)]
pub enum DataStoreError {
    /// A persistent store must use an absolute path.
    #[error("persistent website data directory must be absolute: {0}")]
    RelativePath(PathBuf),
}

impl WebsiteDataStore<Persistent> {
    /// Creates a persistent store rooted at an absolute path.
    ///
    /// # Errors
    ///
    /// Returns [`DataStoreError::RelativePath`] for a relative directory.
    pub fn persistent(directory: impl Into<PathBuf>) -> Result<Self, DataStoreError> {
        let directory = directory.into();
        if !directory.is_absolute() {
            return Err(DataStoreError::RelativePath(directory));
        }
        Ok(Self {
            directory: Some(directory),
            policy: PhantomData,
        })
    }
}

impl<Policy: Persistence> WebsiteDataStore<Policy> {
    /// Returns the persistent directory, or `None` for an ephemeral store.
    pub fn directory(&self) -> Option<&Path> {
        self.directory.as_deref()
    }
}

/// Domain marker for `WebView` identifiers.
#[derive(Debug)]
struct ViewDomain;

/// Cloneable, platform-independent identity of one `WebView`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WebViewHandle {
    identifier: NonZeroU64,
}

impl WebViewHandle {
    /// Returns the stable identifier used by tracing and IPC.
    pub const fn identifier(self) -> NonZeroU64 {
        self.identifier
    }
}

/// Owns all services and allocation authority for one Monel instance.
pub struct Engine<P: Platform> {
    services: PlatformServices<P>,
    view_ids: IdentifierSource<ViewDomain>,
    ui_process_ids: IdentifierSource<UiProcess>,
}

impl<P: Platform> Engine<P> {
    /// Creates an engine without global process or identifier state.
    pub fn new(services: PlatformServices<P>) -> Self {
        Self {
            services,
            view_ids: IdentifierSource::new(NonZeroU64::MIN, "web-view"),
            ui_process_ids: IdentifierSource::new(NonZeroU64::MIN, "ui-process"),
        }
    }

    /// Returns the exact compile-time platform name.
    pub const fn platform_name(&self) -> &'static str {
        P::NAME
    }

    /// Returns owned platform services when shutting down the engine.
    pub fn into_services(self) -> PlatformServices<P> {
        self.services
    }

    fn allocate_view_handle(
        &mut self,
    ) -> Result<WebViewHandle, monel_process::IdentifierExhausted> {
        Ok(WebViewHandle {
            identifier: self.view_ids.allocate()?.get(),
        })
    }

    /// Reserves the typed `UIProcess` identity used during process launch.
    ///
    /// # Errors
    ///
    /// Returns an exhaustion error before the process identifier wraps.
    pub fn allocate_ui_process_identifier(
        &mut self,
    ) -> Result<monel_process::Identifier<UiProcess>, monel_process::IdentifierExhausted> {
        self.ui_process_ids.allocate()
    }
}

/// Immutable creation inputs for one `WebView`.
pub struct WebViewConfiguration<P: Platform, Policy: Persistence> {
    /// Native target selected by the same platform as the engine.
    pub surface: SurfaceTarget<P>,
    /// Website-data policy selected at compile time.
    pub data_store: WebsiteDataStore<Policy>,
    /// Initial URL, when navigation should begin immediately.
    pub initial_url: Option<Url>,
}

/// Builds a validated, typed `WebView` creation request.
pub struct WebViewBuilder<P: Platform, Policy: Persistence> {
    data_store: WebsiteDataStore<Policy>,
    initial_url: Option<Url>,
    platform: PhantomData<fn() -> P>,
}

impl<P: Platform> WebViewBuilder<P, Ephemeral> {
    /// Starts a builder with an ephemeral website-data store.
    pub const fn new() -> Self {
        Self {
            data_store: WebsiteDataStore::ephemeral(),
            initial_url: None,
            platform: PhantomData,
        }
    }
}

impl<P: Platform> Default for WebViewBuilder<P, Ephemeral> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: Platform, Policy: Persistence> WebViewBuilder<P, Policy> {
    /// Changes the persistence policy without a runtime persistence enum.
    pub fn with_data_store<NewPolicy: Persistence>(
        self,
        data_store: WebsiteDataStore<NewPolicy>,
    ) -> WebViewBuilder<P, NewPolicy> {
        WebViewBuilder {
            data_store,
            initial_url: self.initial_url,
            platform: PhantomData,
        }
    }

    /// Sets the initial navigation.
    #[must_use]
    pub fn initial_url(mut self, url: Url) -> Self {
        self.initial_url = Some(url);
        self
    }

    /// Consumes the builder and binds it to a matching native surface.
    ///
    /// # Errors
    ///
    /// Returns an exhaustion error before the view identifier wraps.
    pub fn configure(
        self,
        engine: &mut Engine<P>,
        surface: SurfaceTarget<P>,
    ) -> Result<(WebViewHandle, WebViewConfiguration<P, Policy>), monel_process::IdentifierExhausted>
    {
        let handle = engine.allocate_view_handle()?;
        Ok((
            handle,
            WebViewConfiguration {
                surface,
                data_store: self.data_store,
                initial_url: self.initial_url,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{DataStoreError, NativePlatform, WebsiteDataStore};
    use monel_platform::{
        AccessibilityHost, MediaHost, NativeProcessLauncher, PermissionBroker, Platform,
        SandboxPolicy, SystemNetwork,
    };
    use monel_process::ProcessRole;
    use std::future::Future;

    #[derive(Debug)]
    struct TestAccessibility;

    impl AccessibilityHost for TestAccessibility {
        type Update = ();
        type Error = std::convert::Infallible;

        fn publish(&self, (): Self::Update) -> Result<(), Self::Error> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct TestNetwork;

    impl SystemNetwork for TestNetwork {
        type Policy = ();

        fn policy(&self) -> Self::Policy {}
    }

    #[derive(Debug)]
    struct TestPermissions;

    impl PermissionBroker for TestPermissions {
        type Request = ();
        type Response = ();
        type Error = std::convert::Infallible;

        fn request(
            &self,
            (): Self::Request,
        ) -> impl Future<Output = Result<Self::Response, Self::Error>> + Send {
            std::future::ready(Ok(()))
        }
    }

    #[derive(Debug)]
    struct TestMedia;

    impl MediaHost for TestMedia {
        type Command = ();
        type Response = ();
        type Error = std::convert::Infallible;

        fn execute(
            &self,
            (): Self::Command,
        ) -> impl Future<Output = Result<Self::Response, Self::Error>> + Send {
            std::future::ready(Ok(()))
        }
    }

    #[derive(Debug)]
    struct TestSandbox;

    impl SandboxPolicy for TestSandbox {
        type Error = std::convert::Infallible;

        fn apply<R: ProcessRole>(&self) -> Result<(), Self::Error> {
            Ok(())
        }
    }

    type TestPlatform = NativePlatform<
        NativeProcessLauncher,
        TestAccessibility,
        TestNetwork,
        TestPermissions,
        TestMedia,
        TestSandbox,
    >;

    #[test]
    fn persistent_store_rejects_relative_paths() {
        let error = WebsiteDataStore::persistent("relative/path").expect_err("relative path");
        assert!(matches!(error, DataStoreError::RelativePath(_)));
    }

    #[test]
    fn native_platform_is_selected_entirely_at_compile_time() {
        assert_eq!(<TestPlatform as Platform>::NAME, std::env::consts::OS);
    }
}
