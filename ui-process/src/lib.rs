//! `UIProcess`-owned `WaterKit` services.

use std::path::{Path, PathBuf};

use monel_platform::PermissionBroker;
use thiserror::Error;
use waterkit_clipboard::{Clipboard, ClipboardError};
use waterkit_dialog::{Dialog, DialogError, FileDialog};
use waterkit_fs::{FsError, WaterFs};
use waterkit_location::{Location, LocationError};
use waterkit_notification::{Notification, NotificationError, NotificationHandle};
use waterkit_passkey::{
    AuthenticateOptions, AuthenticationResult, Availability, PasskeyError, RegisterOptions,
    RegistrationResult,
};
use waterkit_permission::{Permission, PermissionError, PermissionStatus};
use waterkit_regional::{RegionalContext, SystemSettingsContext};
use waterkit_share::{ShareError, ShareResult, ShareSheet};
use waterkit_system::{Connectivity, SystemError, SystemLoad, ThermalState};

/// Direct `WaterKit` permission service owned by `UIProcess`.
#[derive(Debug, Default)]
pub struct PermissionService;

impl PermissionService {
    /// Reads native permission status without prompting.
    pub async fn check(&self, permission: Permission) -> PermissionStatus {
        let status = waterkit_permission::check(permission).await;
        tracing::debug!(?permission, ?status, "permission status checked");
        status
    }

    /// Executes the native `WaterKit` permission request.
    ///
    /// # Errors
    ///
    /// Returns the typed native permission error.
    pub async fn request(
        &self,
        permission: Permission,
    ) -> Result<PermissionStatus, PermissionError> {
        let status = waterkit_permission::request(permission).await?;
        tracing::info!(?permission, ?status, "permission request resolved");
        Ok(status)
    }
}

impl PermissionBroker for PermissionService {
    type Request = Permission;
    type Response = PermissionStatus;
    type Error = PermissionError;

    async fn request(&self, request: Self::Request) -> Result<Self::Response, Self::Error> {
        Self::request(self, request).await
    }
}

/// Direct `WaterKit` clipboard service owned by `UIProcess`.
#[derive(Debug)]
pub struct ClipboardService {
    clipboard: Clipboard,
}

impl ClipboardService {
    /// Opens the platform clipboard after the native application host is ready.
    ///
    /// # Errors
    ///
    /// Returns the typed native clipboard initialization error.
    pub fn open() -> Result<Self, ClipboardError> {
        Ok(Self {
            clipboard: Clipboard::new()?,
        })
    }

    /// Reads text without blocking the UI run-loop thread.
    ///
    /// # Errors
    ///
    /// Returns the typed native clipboard read error.
    pub async fn text(&self) -> Result<Option<String>, ClipboardError> {
        self.clipboard.text().await
    }

    /// Publishes text to the native clipboard.
    ///
    /// # Errors
    ///
    /// Returns the typed native clipboard write error.
    pub fn set_text(&mut self, text: &str) -> Result<(), ClipboardError> {
        self.clipboard.set_text(text)
    }
}

/// Direct `WaterKit` alert and confirmation service owned by `UIProcess`.
#[derive(Debug, Default)]
pub struct DialogService;

impl DialogService {
    /// Presents an already configured native alert.
    ///
    /// # Errors
    ///
    /// Returns the typed native dialog failure.
    pub async fn show(&self, dialog: Dialog) -> Result<(), DialogError> {
        dialog.show().await
    }

    /// Presents an already configured native confirmation.
    ///
    /// # Errors
    ///
    /// Returns the typed native dialog failure.
    pub async fn confirm(&self, dialog: Dialog) -> Result<bool, DialogError> {
        dialog.show_confirm().await
    }
}

/// Direct `WaterKit` file-selection service owned by `UIProcess`.
#[derive(Debug, Default)]
pub struct FileSelectionService;

impl FileSelectionService {
    /// Selects one file with native security-scoped handling.
    ///
    /// # Errors
    ///
    /// Returns the typed native dialog failure.
    pub async fn pick_single(&self, dialog: FileDialog) -> Result<Option<PathBuf>, DialogError> {
        dialog.pick_single().await
    }

    /// Selects multiple files with native security-scoped handling.
    ///
    /// # Errors
    ///
    /// Returns the typed native dialog failure.
    pub async fn pick_multiple(
        &self,
        dialog: FileDialog,
    ) -> Result<Option<Vec<PathBuf>>, DialogError> {
        dialog.pick_multiple().await
    }
}

/// Direct asynchronous `WaterKit` filesystem service owned by `UIProcess`.
#[derive(Debug, Default)]
pub struct FileSystemService;

impl FileSystemService {
    /// Reads a broker-approved file without blocking the UI thread.
    ///
    /// # Errors
    ///
    /// Returns the typed filesystem failure.
    pub async fn read(&self, path: &Path) -> Result<Vec<u8>, FsError> {
        WaterFs::read(path).await
    }

    /// Imports bytes into the browser's bounded cache subtree.
    ///
    /// # Errors
    ///
    /// Returns the typed filesystem failure.
    pub async fn import_bytes(
        &self,
        bytes: &[u8],
        file_name: &str,
        cache_subdirectory: &Path,
    ) -> Result<PathBuf, FsError> {
        WaterFs::import_bytes_to_cache(bytes, file_name, cache_subdirectory).await
    }
}

/// Location authorization or native location failure.
#[derive(Debug, Error)]
pub enum LocationServiceError {
    /// Native permission request failed.
    #[error(transparent)]
    Permission(#[from] PermissionError),
    /// The user or system policy did not grant location access.
    #[error("location permission was not granted: {0:?}")]
    NotGranted(PermissionStatus),
    /// Native location acquisition failed after authorization.
    #[error(transparent)]
    Location(#[from] LocationError),
}

/// Direct `WaterKit` geolocation service owned by `UIProcess`.
#[derive(Debug, Default)]
pub struct LocationService;

impl LocationService {
    /// Requests foreground authorization and obtains the current location.
    ///
    /// # Errors
    ///
    /// Returns a typed permission or location failure.
    pub async fn request_current(&self) -> Result<Location, LocationServiceError> {
        let status = waterkit_permission::request(Permission::Location).await?;
        if status != PermissionStatus::Granted {
            return Err(LocationServiceError::NotGranted(status));
        }
        Ok(Location::get().await?)
    }
}

/// Direct `WaterKit` regional-settings context owned by `UIProcess`.
#[derive(Debug)]
pub struct RegionalService {
    context: RegionalContext,
}

impl RegionalService {
    /// Creates a context on the UI thread's active local executor.
    ///
    /// # Panics
    ///
    /// Panics when the UI thread has no active `WaterKit` local executor.
    pub fn new() -> Self {
        Self {
            context: RegionalContext::new(),
        }
    }

    /// Returns the current locale, language, region, and timezone snapshot.
    pub fn snapshot(&self) -> SystemSettingsContext {
        self.context.snapshot()
    }

    /// Re-reads the current native regional settings.
    pub fn refresh(&self) -> SystemSettingsContext {
        self.context.refresh()
    }
}

impl Default for RegionalService {
    fn default() -> Self {
        Self::new()
    }
}

/// Direct `WaterKit` operating-system state service owned by `UIProcess`.
#[derive(Debug, Default)]
pub struct SystemService;

impl SystemService {
    /// Follows the current native connectivity state.
    ///
    /// # Errors
    ///
    /// Returns the typed native system failure.
    pub async fn connectivity(&self) -> Result<Connectivity, SystemError> {
        waterkit_system::connectivity().await
    }

    /// Returns the current native thermal state, when exposed by the platform.
    ///
    /// # Errors
    ///
    /// Returns the typed native system failure.
    pub fn thermal_state(&self) -> Result<Option<ThermalState>, SystemError> {
        waterkit_system::thermal_state()
    }

    /// Returns the current native CPU and memory load.
    ///
    /// # Errors
    ///
    /// Returns the typed native system failure.
    pub async fn load(&self) -> Result<SystemLoad, SystemError> {
        waterkit_system::load().await
    }
}

/// Direct `WaterKit` notification service owned by `UIProcess`.
#[derive(Debug, Default)]
pub struct NotificationService;

impl NotificationService {
    /// Publishes an already configured native notification.
    ///
    /// # Errors
    ///
    /// Returns the typed native notification failure.
    pub async fn show(
        &self,
        notification: Notification,
    ) -> Result<NotificationHandle, NotificationError> {
        notification.show().await
    }
}

/// Direct `WaterKit` native-sharing service owned by `UIProcess`.
#[derive(Debug, Default)]
pub struct ShareService;

impl ShareService {
    /// Presents an already configured native share sheet.
    ///
    /// # Errors
    ///
    /// Returns the typed native sharing failure.
    pub async fn show(&self, sheet: ShareSheet) -> Result<ShareResult, ShareError> {
        sheet.show().await
    }
}

/// Direct `WaterKit` platform-authenticator service owned by `UIProcess`.
#[derive(Debug, Default)]
pub struct PasskeyService;

impl PasskeyService {
    /// Queries platform authenticator availability.
    ///
    /// # Errors
    ///
    /// Returns the typed native authenticator failure.
    pub async fn availability(&self) -> Result<Availability, PasskeyError> {
        waterkit_passkey::is_available().await
    }

    /// Executes one `WebAuthn` registration ceremony.
    ///
    /// # Errors
    ///
    /// Returns the typed native authenticator failure.
    pub async fn register(
        &self,
        options: RegisterOptions,
    ) -> Result<RegistrationResult, PasskeyError> {
        waterkit_passkey::register(options).await
    }

    /// Executes one `WebAuthn` authentication ceremony.
    ///
    /// # Errors
    ///
    /// Returns the typed native authenticator failure.
    pub async fn authenticate(
        &self,
        options: AuthenticateOptions,
    ) -> Result<AuthenticationResult, PasskeyError> {
        waterkit_passkey::authenticate(options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_thermal_state_returns_typed_result() {
        let service = SystemService;
        let result = service.thermal_state();
        assert!(result.is_ok(), "thermal_state query failed: {result:?}");
    }

    #[test]
    fn system_load_resolves_memory_metrics() {
        let service = SystemService;
        let load = pollster::block_on(service.load()).expect("system load query should succeed");
        assert!(load.memory_total() > 0);
    }

    #[test]
    fn async_waterkit_service_futures_are_well_typed() {
        fn assert_connectivity_future(
            service: &SystemService,
        ) -> impl std::future::Future<Output = Result<Connectivity, SystemError>> + '_ {
            service.connectivity()
        }

        fn assert_notification_future(
            service: &NotificationService,
            notification: Notification,
        ) -> impl std::future::Future<Output = Result<NotificationHandle, NotificationError>> + '_
        {
            service.show(notification)
        }

        let _ = assert_connectivity_future;
        let _ = assert_notification_future;
    }
}
