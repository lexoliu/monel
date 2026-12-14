//! Persistent JSON store for bookmarks, history, downloads, and browser settings.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use monel_waterui::SandboxMode;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use waterui::Identifiable;

use crate::omnibox::{DEFAULT_HOMEPAGE_URL, GOOGLE_SEARCH_TEMPLATE, SearchEngine};

/// Errors reading or writing the persisted browser profile store.
#[derive(Debug, Error)]
pub enum StoreError {
    /// Filesystem I/O failure.
    #[error("browser store I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialization or deserialization failure.
    #[error("browser store JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// A saved browser bookmark.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Identifiable)]
pub struct BookmarkEntry {
    /// Unique bookmark identifier.
    #[id]
    pub id: u64,
    /// Display title.
    pub title: String,
    /// Target URL.
    pub url: String,
    /// Whether shown on the `monel://newtab` start page.
    pub pinned: bool,
    /// Unix timestamp in seconds when created.
    pub created_at_secs: u64,
}

/// A visited history entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Identifiable)]
pub struct HistoryEntry {
    /// Unique history entry identifier.
    #[id]
    pub id: u64,
    /// Document title at visit time.
    pub title: String,
    /// Visited URL.
    pub url: String,
    /// Unix timestamp in seconds when visited.
    pub visited_at_secs: u64,
}

/// Lifecycle state of a tracked download.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DownloadStatus {
    /// Download is actively transferring.
    InProgress,
    /// Download finished cleanly.
    Completed,
    /// Download failed with an error diagnostic.
    Failed(String),
}

/// A tracked browser download entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Identifiable)]
pub struct DownloadEntry {
    /// Unique download identifier.
    #[id]
    pub id: u64,
    /// Display filename.
    pub file_name: String,
    /// Source URL.
    pub url: String,
    /// Expected total bytes (`0` if unknown).
    pub total_bytes: u64,
    /// Received bytes so far.
    pub received_bytes: u64,
    /// Current download status.
    pub status: DownloadStatus,
    /// Destination path on disk.
    pub local_path: String,
}

impl DownloadEntry {
    /// Normalized completion fraction in `0.0..=1.0`.
    #[must_use]
    pub fn progress_fraction(&self) -> f64 {
        match self.status {
            DownloadStatus::Completed => 1.0,
            DownloadStatus::Failed(_) => 0.0,
            DownloadStatus::InProgress => {
                if self.total_bytes == 0 {
                    0.0
                } else {
                    #[allow(clippy::cast_precision_loss)]
                    let frac = self.received_bytes as f64 / self.total_bytes as f64;
                    frac.clamp(0.0, 1.0)
                }
            }
        }
    }

    /// Human-readable size summary.
    #[must_use]
    pub fn formatted_size(&self) -> String {
        if self.total_bytes == 0 {
            format_bytes(self.received_bytes)
        } else if matches!(self.status, DownloadStatus::Completed) {
            format_bytes(self.total_bytes)
        } else {
            format!(
                "{} / {}",
                format_bytes(self.received_bytes),
                format_bytes(self.total_bytes)
            )
        }
    }
}

/// Serializable mirror of [`SandboxMode`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum PersistedSandboxMode {
    /// Isolated sandbox per tab.
    #[default]
    PerTab,
    /// Shared sandboxed engine across tabs.
    SharedEngine,
}

impl From<SandboxMode> for PersistedSandboxMode {
    fn from(mode: SandboxMode) -> Self {
        match mode {
            SandboxMode::PerTab => Self::PerTab,
            SandboxMode::SharedEngine => Self::SharedEngine,
        }
    }
}

impl From<PersistedSandboxMode> for SandboxMode {
    fn from(mode: PersistedSandboxMode) -> Self {
        match mode {
            PersistedSandboxMode::PerTab => Self::PerTab,
            PersistedSandboxMode::SharedEngine => Self::SharedEngine,
        }
    }
}

/// Persisted browser preferences.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrowserSettings {
    /// Homepage URL opened by the Home button.
    pub homepage: String,
    /// Active omnibox search engine.
    pub search_engine: SearchEngine,
    /// Custom search engine template containing `{query}`.
    pub custom_search_template: String,
    /// Process isolation mode (`PerTab` vs `SharedEngine`).
    pub sandbox_mode: PersistedSandboxMode,
    /// Default zoom level (`0.5..=3.0`).
    pub default_zoom: f32,
    /// Dark theme toggle (`None` follows system preference).
    pub dark_mode: Option<bool>,
}

impl Default for BrowserSettings {
    fn default() -> Self {
        Self {
            homepage: DEFAULT_HOMEPAGE_URL.to_owned(),
            search_engine: SearchEngine::Google,
            custom_search_template: GOOGLE_SEARCH_TEMPLATE.to_owned(),
            sandbox_mode: PersistedSandboxMode::PerTab,
            default_zoom: 1.0,
            dark_mode: None,
        }
    }
}

/// Root persisted JSON document for the Monel browser profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrowserStoreData {
    /// Schema version for forward validation.
    pub schema_version: u32,
    /// Saved bookmarks.
    pub bookmarks: Vec<BookmarkEntry>,
    /// Visited history entries (newest first).
    pub history: Vec<HistoryEntry>,
    /// Tracked downloads (newest first).
    pub downloads: Vec<DownloadEntry>,
    /// User preferences.
    pub settings: BrowserSettings,
}

impl Default for BrowserStoreData {
    fn default() -> Self {
        Self {
            schema_version: 1,
            bookmarks: default_pinned_bookmarks(),
            history: Vec::new(),
            downloads: Vec::new(),
            settings: BrowserSettings::default(),
        }
    }
}

impl BrowserStoreData {
    /// Loads the store from `path`, returning defaults if the file does not exist.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if an existing file cannot be read or parsed.
    pub fn load_from(path: &Path) -> Result<Self, StoreError> {
        match fs::read_to_string(path) {
            Ok(contents) => Ok(serde_json::from_str(&contents)?),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(StoreError::Io(err)),
        }
    }

    /// Atomically persists the store as pretty-printed JSON to `path`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if directory creation, serialization, or atomic
    /// rename fails.
    pub fn save_to(&self, path: &Path) -> Result<(), StoreError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        let tmp_path = path.with_extension("json.tmp");
        fs::write(&tmp_path, json)?;
        fs::rename(&tmp_path, path)?;
        Ok(())
    }
}

/// Resolves the platform app-data path (`dirs::data_dir()/monel/browser_state.json`).
#[must_use]
pub fn default_store_path() -> PathBuf {
    let base = dirs::data_dir().unwrap_or_else(std::env::temp_dir);
    base.join("monel").join("browser_state.json")
}

/// Returns current Unix timestamp in seconds.
#[must_use]
pub fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn default_pinned_bookmarks() -> Vec<BookmarkEntry> {
    let now = unix_now_secs();
    vec![
        BookmarkEntry {
            id: 1,
            title: "Google".to_owned(),
            url: "https://www.google.com/".to_owned(),
            pinned: true,
            created_at_secs: now,
        },
        BookmarkEntry {
            id: 2,
            title: "YouTube".to_owned(),
            url: "https://www.youtube.com/".to_owned(),
            pinned: true,
            created_at_secs: now,
        },
        BookmarkEntry {
            id: 3,
            title: "GitHub".to_owned(),
            url: "https://github.com/".to_owned(),
            pinned: true,
            created_at_secs: now,
        },
        BookmarkEntry {
            id: 4,
            title: "WaterUI".to_owned(),
            url: "https://waterui.dev/".to_owned(),
            pinned: true,
            created_at_secs: now,
        },
    ]
}

fn format_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;

    #[allow(clippy::cast_precision_loss)]
    if bytes >= GB {
        format!("{:.1} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1} KB", bytes as f64 / KB as f64)
    } else {
        format!("{bytes} B")
    }
}
