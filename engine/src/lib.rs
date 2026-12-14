//! Process-1 memory-safe Rust host runtime for Monel's dual-process browser architecture.
//!
//! `monel-engine` connects five memory-safe host components without ever linking C++
//! into the embedder process:
//! - [`monel_sandbox`] (`heel::Sandbox` with `DenyAll` network and strict filesystem isolation)
//! - [`monel_ipc`] (versioned, bounded `MessagePack` IPC with `ProtocolSession` and `LeaseTable`)
//! - [`monel_network`] (Zenwave `native-compio` HTTP/1.1 + HTTP/2 + HTTP/3 broker)
//! - [`monel_gpu_process`] (Cherenkov scene recording and GPU submission)
//! - [`monel_waterui`] (`MonelEngineBackend` and `MonelEngineSink` reactive UI integration)

#![forbid(unsafe_code)]

pub mod backend;
pub mod network_broker;
pub mod scene_translate;

use std::path::PathBuf;

use thiserror::Error;

pub use backend::{
    CanvasReadbackHandler, SandboxedEngineConfig, SandboxedWebCoreBackend,
    discover_webcore_executable,
};
pub use network_broker::{
    FETCH_CHUNK_MAX_BYTES, FetchRequestInput, NetworkBroker, NetworkBrokerConfig,
    parse_data_url,
};
pub use scene_translate::{
    RegisteredFontInfo, RegisteredImageInfo, RegisteredVideoPlaneInfo, SceneResourceTable,
    SceneTranslateError, TranslatedFrame, translate_frame,
};

/// Top-level errors produced while configuring or running the `monel-engine` host runtime.
#[derive(Debug, Error)]
pub enum EngineError {
    /// No `monel-webcore` executable could be discovered in environment or standard build paths.
    #[error("failed to locate monel-webcore executable; searched: {searched:?}")]
    ExecutableNotFound {
        /// Ordered candidate paths inspected during discovery.
        searched: Vec<PathBuf>,
    },
    /// `MONEL_WEBCORE_BIN` was explicitly configured but does not point to a valid file.
    #[error("MONEL_WEBCORE_BIN points to invalid executable '{path}': {reason}")]
    InvalidConfiguredExecutable {
        /// Configured path value.
        path: PathBuf,
        /// Exact failure reason.
        reason: String,
    },
    /// Sandbox configuration, launch, or supervision failed.
    #[error("sandbox error: {0}")]
    Sandbox(#[from] monel_sandbox::SandboxError),
    /// Network broker initialization failed.
    #[error("network initialization error: {0}")]
    Network(#[from] monel_network::NetworkError),
    /// IPC framing or serialization error.
    #[error("IPC transport error: {0}")]
    Ipc(#[from] monel_ipc::IpcError),
    /// IPC session state-machine error.
    #[error("IPC session error: {0}")]
    Session(#[from] monel_ipc::SessionError),
    /// Display-list translation error.
    #[error("scene translation error: {0}")]
    SceneTranslate(#[from] SceneTranslateError),
    /// Dedicated Tokio runtime creation failed.
    #[error("failed to initialize async runtime: {0}")]
    Runtime(#[source] std::io::Error),
}
