//! `UIProcess`-owned `WaterKit` services.

use monel_platform::PermissionBroker;
use waterkit_clipboard::{Clipboard, ClipboardError};
use waterkit_permission::{Permission, PermissionError, PermissionStatus};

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
