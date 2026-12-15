//! Typed errors returned by `monel-sandbox`.

use std::path::PathBuf;

use thiserror::Error;

use crate::process::EngineId;
use crate::supervisor::TabId;

/// Result alias for `monel-sandbox` operations.
pub type Result<T> = std::result::Result<T, SandboxError>;

/// Errors produced when configuring, launching, or supervising a sandboxed engine process.
#[derive(Debug, Error)]
pub enum SandboxError {
    /// The configured engine executable path is missing, redirected, or not a regular file.
    #[error("invalid engine executable {path}: {reason}")]
    InvalidExecutable {
        /// Configured path to the engine executable.
        path: PathBuf,
        /// Human-readable reason the executable was rejected.
        reason: String,
    },

    /// A configured filesystem path could not be resolved or verified through `heel`.
    #[error("failed to resolve sandbox path {path}: {source}")]
    PathResolution {
        /// Path that failed validation.
        path: PathBuf,
        /// Underlying `heel` resolution error.
        #[source]
        source: heel::Error,
    },

    /// A configured resource limit is invalid (for example, zero).
    #[error("invalid resource limit {limit}: {reason}")]
    InvalidResourceLimit {
        /// Name of the invalid resource limit.
        limit: &'static str,
        /// Human-readable validation reason.
        reason: String,
    },

    /// Creating the underlying OS sandbox failed.
    #[error("failed to create OS sandbox: {0}")]
    SandboxCreation(#[source] heel::Error),

    /// Spawning the sandboxed engine executable failed.
    #[error("failed to spawn sandboxed engine {executable}: {source}")]
    SpawnFailed {
        /// Resolved executable path that failed to spawn.
        executable: PathBuf,
        /// Underlying `heel` spawn error.
        #[source]
        source: heel::Error,
    },

    /// The spawned child did not provide a required standard stream pipe.
    #[error("sandboxed engine did not expose required {stream} pipe")]
    MissingStdioPipe {
        /// Name of the missing stream (`stdin`, `stdout`, or `stderr`).
        stream: &'static str,
    },

    /// The move-only IPC channels were already taken from this engine process.
    #[error("IPC channels were already taken from engine {engine_id}")]
    IpcChannelsAlreadyTaken {
        /// Engine whose IPC channels were already moved out.
        engine_id: EngineId,
    },

    /// Waiting on, polling, or terminating the sandboxed engine process failed.
    #[error("engine {engine_id} process operation failed: {source}")]
    ProcessControl {
        /// Identifier of the engine process.
        engine_id: EngineId,
        /// Underlying `heel` process error.
        #[source]
        source: heel::Error,
    },

    /// The monotonic engine identifier domain was exhausted.
    #[error("engine identifier domain exhausted")]
    EngineIdExhausted,

    /// A tab already owns a live dedicated engine in [`SandboxMode::PerTab`](crate::SandboxMode::PerTab).
    #[error("tab {tab_id} already has a live engine {engine_id}")]
    TabAlreadyHasEngine {
        /// Tab identifier that already owns an engine.
        tab_id: TabId,
        /// Identifier of the existing engine.
        engine_id: EngineId,
    },

    /// No active engine is currently associated with the requested tab.
    #[error("no active engine for tab {tab_id}")]
    NoEngineForTab {
        /// Tab identifier with no active engine.
        tab_id: TabId,
    },

    /// An operating-system I/O error occurred while configuring pipes or stderr draining.
    #[error("sandbox I/O error: {0}")]
    Io(#[from] std::io::Error),
}
