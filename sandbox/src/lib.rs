#![forbid(unsafe_code)]
//! Sandboxed execution and crash-containment supervisor for Monel's memory-unsafe `WebCore`
//! auxiliary process (`monel-webcore`).
//!
//! Every memory-unsafe C++ component in Monel executes outside the memory-safe Rust embedder
//! process inside an OS-enforced [`heel::Sandbox`] configured with:
//! - [`heel::DenyAll`] network policy (all HTTP/H2/H3/WebTransport traffic is brokered by
//!   Monel's Rust network stack over framed IPC).
//! - Strict filesystem isolation (`filesystem_strict(true)`, W^X non-executable working dir,
//!   and no access to user home, credentials, cloud configs, browser profiles, or GPU `/dev/dri`).
//! - Minimal explicit `Access::READ` / `Access::READ | Access::EXEC` grants validated through
//!   [`heel::ResolvedPath`].
//! - Configurable OS resource limits and automatic process-tree and working-directory teardown
//!   on [`Drop`].

mod config;
mod error;
mod ipc;
mod process;
mod stderr;
mod supervisor;

pub use config::{
    DEFAULT_MAX_FILE_SIZE_BYTES, DEFAULT_MAX_MEMORY_BYTES, DEFAULT_MAX_PROCESSES,
    DEFAULT_STDERR_TAIL_LIMIT_BYTES, ResolvedWebCoreSandboxConfig, SandboxMode,
    WebCoreResourceLimits, WebCoreSandboxConfig, WebCoreSandboxConfigBuilder,
};
pub use error::{Result, SandboxError};
#[cfg(unix)]
pub use ipc::{AsyncIoEngineStdin, AsyncIoEngineStdout};
pub use ipc::{EngineIpcChannels, EngineStdin, EngineStdout, TokioEngineStdin, TokioEngineStdout};
pub use process::{EngineExitReport, EngineId, SandboxedEngineProcess};
pub use supervisor::{EngineSupervisor, TabId};

// Re-export the core `heel` policy types callers interact with when supplying resolved paths or
// configuring Linux process isolation.
pub use heel::{ProcessIsolation, ResolvedPath};
