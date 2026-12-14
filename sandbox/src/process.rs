//! Sandboxed engine process lifecycle, exit reporting, and automatic cleanup.

use std::fmt::{self, Display, Formatter};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::time::Duration;

use executor_core::Executor;
use heel::{Child, DenyAll, Sandbox, StdioConfig};

use crate::config::WebCoreSandboxConfig;
use crate::error::{Result, SandboxError};
use crate::ipc::EngineIpcChannels;
use crate::stderr::StderrDrain;

/// Grace period after child exit to let buffered stderr bytes reach EOF.
const STDERR_DRAIN_GRACE: Duration = Duration::from_millis(250);

/// Monotonic nonzero identifier assigned to a single sandboxed engine process instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EngineId(NonZeroU64);

impl EngineId {
    /// Creates an [`EngineId`] from a nonzero integer.
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    /// Returns the underlying nonzero integer.
    pub const fn get(self) -> NonZeroU64 {
        self.0
    }
}

impl Display for EngineId {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.0, formatter)
    }
}

/// Structured report produced when a sandboxed engine process exits or crashes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineExitReport {
    /// Identifier of the engine instance that exited.
    pub engine_id: EngineId,
    /// Operating-system exit status of the child process.
    pub status: ExitStatus,
    /// Terminating POSIX signal number when the child was killed by a signal.
    pub signal: Option<i32>,
    /// Bounded tail of child stderr collected prior to exit.
    pub stderr_tail: String,
}

impl EngineExitReport {
    /// Returns `true` if the engine exited abnormally (non-zero status or killed by signal).
    pub fn is_crash(&self) -> bool {
        !self.status.success() || self.signal.is_some()
    }

    /// Returns the exit code if the engine exited normally without a terminating signal.
    pub fn exit_code(&self) -> Option<i32> {
        self.status.code()
    }

    /// Returns `true` if the engine was terminated by an OS signal.
    pub fn was_signaled(&self) -> bool {
        self.signal.is_some()
    }
}

impl Display for EngineExitReport {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match (self.status.code(), self.signal) {
            (Some(code), _) => write!(
                formatter,
                "engine {} exited with code {code}",
                self.engine_id
            ),
            (None, Some(sig)) => {
                write!(
                    formatter,
                    "engine {} terminated by signal {sig}",
                    self.engine_id
                )
            }
            (None, None) => write!(
                formatter,
                "engine {} exited ({})",
                self.engine_id, self.status
            ),
        }
    }
}

/// Extracts the terminating signal number on Unix, or `None` on non-Unix targets.
fn extract_signal(status: ExitStatus) -> Option<i32> {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        status.signal()
    }
    #[cfg(not(unix))]
    {
        let _ = status;
        None
    }
}

/// A live sandboxed `WebCore` auxiliary process together with its owning `heel::Sandbox`.
///
/// Dropping this handle kills any remaining child process tree and removes the sandbox's
/// auto-generated working directory automatically.
pub struct SandboxedEngineProcess {
    id: EngineId,
    pid: u32,
    sandbox_pid: u32,
    working_dir: PathBuf,
    ipc_channels: Option<EngineIpcChannels>,
    stderr_drain: StderrDrain,
    exited: Option<EngineExitReport>,
    // Declared before `sandbox` so the child handle is always cleaned up before sandbox teardown.
    child: Option<Child>,
    sandbox: Option<Sandbox<DenyAll>>,
}

impl fmt::Debug for SandboxedEngineProcess {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SandboxedEngineProcess")
            .field("id", &self.id)
            .field("pid", &self.pid)
            .field("sandbox_pid", &self.sandbox_pid)
            .field("working_dir", &self.working_dir)
            .field("ipc_taken", &self.ipc_channels.is_none())
            .field("exited", &self.exited)
            .field("sandbox_active", &self.sandbox.is_some())
            .finish_non_exhaustive()
    }
}

impl SandboxedEngineProcess {
    /// Spawns a new sandboxed engine process using the active async runtime.
    ///
    /// Automatically selects `executor_core::tokio::TokioGlobal` when invoked inside a Tokio
    /// runtime and `heel`'s default `smol` executor otherwise.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SandboxError`] if path/limit validation fails, OS sandbox creation fails,
    /// or spawning the engine executable fails.
    pub async fn spawn(id: EngineId, config: &WebCoreSandboxConfig) -> Result<Self> {
        let parts = config.resolve()?.into_parts();

        let sandbox = if tokio::runtime::Handle::try_current().is_ok() {
            Sandbox::with_config_and_executor(parts.heel_config, executor_core::tokio::TokioGlobal)
                .await
                .map_err(SandboxError::SandboxCreation)?
        } else {
            Sandbox::with_config(parts.heel_config)
                .await
                .map_err(SandboxError::SandboxCreation)?
        };

        Self::spawn_in_sandbox(
            id,
            sandbox,
            &parts.executable,
            &parts.args,
            &parts.envs,
            parts.stderr_tail_limit_bytes,
        )
        .await
    }

    /// Spawns a new sandboxed engine process on an explicit `executor_core::Executor`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SandboxError`] if validation, sandbox creation, or spawning fails.
    pub async fn spawn_with_executor<E>(
        id: EngineId,
        config: &WebCoreSandboxConfig,
        executor: E,
    ) -> Result<Self>
    where
        E: Executor + Clone + 'static,
    {
        let parts = config.resolve()?.into_parts();

        let sandbox = Sandbox::with_config_and_executor(parts.heel_config, executor)
            .await
            .map_err(SandboxError::SandboxCreation)?;

        Self::spawn_in_sandbox(
            id,
            sandbox,
            &parts.executable,
            &parts.args,
            &parts.envs,
            parts.stderr_tail_limit_bytes,
        )
        .await
    }

    async fn spawn_in_sandbox(
        id: EngineId,
        sandbox: Sandbox<DenyAll>,
        executable: &heel::ResolvedPath,
        args: &[String],
        envs: &[(String, String)],
        stderr_tail_limit: usize,
    ) -> Result<Self> {
        let exe_path = executable.as_path();
        let exe_str = exe_path
            .to_str()
            .ok_or_else(|| SandboxError::InvalidExecutable {
                path: exe_path.to_path_buf(),
                reason: "resolved executable path is not valid UTF-8".to_owned(),
            })?;

        let working_dir = sandbox.working_dir().to_path_buf();
        let mut command = sandbox
            .command(exe_str)
            .args(args)
            .stdin(StdioConfig::Piped)
            .stdout(StdioConfig::Piped)
            .stderr(StdioConfig::Piped);

        for (key, value) in envs {
            command = command.env(key, value);
        }

        let mut child = command
            .spawn()
            .await
            .map_err(|source| SandboxError::SpawnFailed {
                executable: exe_path.to_path_buf(),
                source,
            })?;

        let pid = child.id();
        let sandbox_pid = child.sandbox_id();

        let stdin = child
            .take_stdin()
            .ok_or(SandboxError::MissingStdioPipe { stream: "stdin" })?;
        let stdout = child
            .take_stdout()
            .ok_or(SandboxError::MissingStdioPipe { stream: "stdout" })?;
        let stderr = child
            .take_stderr()
            .ok_or(SandboxError::MissingStdioPipe { stream: "stderr" })?;

        let stderr_drain = StderrDrain::start(id, pid, stderr, stderr_tail_limit)?;
        let ipc_channels = EngineIpcChannels::new(stdin, stdout);

        tracing::info!(
            engine_id = %id,
            pid,
            sandbox_pid,
            executable = %exe_path.display(),
            working_dir = %working_dir.display(),
            "spawned sandboxed webcore engine process"
        );

        Ok(Self {
            id,
            pid,
            sandbox_pid,
            working_dir,
            ipc_channels: Some(ipc_channels),
            stderr_drain,
            exited: None,
            child: Some(child),
            sandbox: Some(sandbox),
        })
    }

    /// Returns the monotonic identifier assigned to this engine process.
    pub const fn id(&self) -> EngineId {
        self.id
    }

    /// Returns the host OS process identifier of the sandboxed engine.
    pub const fn pid(&self) -> u32 {
        self.pid
    }

    /// Returns the process identifier observed inside the sandbox PID namespace.
    pub const fn sandbox_pid(&self) -> u32 {
        self.sandbox_pid
    }

    /// Returns the sandbox working directory owned by this engine process.
    pub fn working_dir(&self) -> &Path {
        &self.working_dir
    }

    /// Returns `true` if the underlying `heel::Sandbox` is still alive and has not been torn down.
    pub fn is_sandbox_alive(&self) -> bool {
        self.sandbox.is_some()
    }

    /// Moves the child's piped stdin and stdout channels out for framed IPC.
    ///
    /// This method transfers ownership once so IPC channels can never be aliased.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::IpcChannelsAlreadyTaken`] if called more than once.
    pub fn take_ipc_channels(&mut self) -> Result<EngineIpcChannels> {
        self.ipc_channels
            .take()
            .ok_or(SandboxError::IpcChannelsAlreadyTaken { engine_id: self.id })
    }

    /// Polls whether the engine process has exited without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::ProcessControl`] if querying the OS process state fails.
    pub fn try_wait(&mut self) -> Result<Option<EngineExitReport>> {
        if let Some(report) = &self.exited {
            return Ok(Some(report.clone()));
        }
        let Some(child) = self.child.as_mut() else {
            return Ok(self.exited.clone());
        };
        let status = child
            .try_wait()
            .map_err(|source| SandboxError::ProcessControl {
                engine_id: self.id,
                source,
            })?;
        let Some(status) = status else {
            return Ok(None);
        };
        let report = self.record_exit(status, self.stderr_drain.snapshot());
        Ok(Some(report))
    }

    /// Waits asynchronously until the engine process exits and returns a typed [`EngineExitReport`].
    ///
    /// Does not block the caller's async executor. Subsequent calls return the cached exit report.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::ProcessControl`] if waiting on the child process fails.
    pub async fn wait_exit(&mut self) -> Result<EngineExitReport> {
        if let Some(report) = &self.exited {
            return Ok(report.clone());
        }

        let Some(child) = self.child.as_mut() else {
            return Err(SandboxError::ProcessControl {
                engine_id: self.id,
                source: heel::Error::Io(std::io::Error::other(
                    "child handle missing before exit report was recorded",
                )),
            });
        };

        let status = child
            .wait()
            .await
            .map_err(|source| SandboxError::ProcessControl {
                engine_id: self.id,
                source,
            })?;

        let stderr_tail = self
            .stderr_drain
            .collect_with_timeout(STDERR_DRAIN_GRACE)
            .await;
        let report = self.record_exit(status, stderr_tail);
        Ok(report)
    }

    /// Terminates the engine process, tears down its `heel::Sandbox`, and cleans up its working
    /// directory immediately without blocking the async executor.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::ProcessControl`] if killing or reaping the child fails.
    pub async fn terminate(&mut self) -> Result<EngineExitReport> {
        // Drop any un-taken IPC pipes first so the child sees EOF on stdin if still alive.
        self.ipc_channels = None;

        if let Some(report) = self.exited.clone() {
            self.teardown_sandbox().await;
            return Ok(report);
        }

        if let Some(mut child) = self.child.take() {
            let (child, kill_result) = blocking::unblock(move || {
                let result = child.kill();
                (child, result)
            })
            .await;
            self.child = Some(child);
            kill_result.map_err(|source| SandboxError::ProcessControl {
                engine_id: self.id,
                source,
            })?;
        }

        let status = if let Some(child) = self.child.as_mut() {
            child
                .wait()
                .await
                .map_err(|source| SandboxError::ProcessControl {
                    engine_id: self.id,
                    source,
                })?
        } else {
            return Err(SandboxError::ProcessControl {
                engine_id: self.id,
                source: heel::Error::Io(std::io::Error::other(
                    "child handle missing during terminate",
                )),
            });
        };

        // Tear down the sandbox so any descendant holding stderr open is killed before final drain.
        self.teardown_sandbox().await;
        let stderr_tail = self
            .stderr_drain
            .collect_with_timeout(STDERR_DRAIN_GRACE)
            .await;
        let report = self.record_exit(status, stderr_tail);
        Ok(report)
    }

    /// Drops the underlying `heel::Sandbox` on a blocking thread so working-directory removal and
    /// process-tree teardown never stall an async executor.
    pub(crate) async fn teardown_sandbox(&mut self) {
        self.ipc_channels = None;
        let child = self.child.take();
        let sandbox = self.sandbox.take();
        if child.is_some() || sandbox.is_some() {
            blocking::unblock(move || {
                drop(child);
                drop(sandbox);
            })
            .await;
        }
    }

    fn record_exit(&mut self, status: ExitStatus, stderr_tail: String) -> EngineExitReport {
        let signal = extract_signal(status);
        let report = EngineExitReport {
            engine_id: self.id,
            status,
            signal,
            stderr_tail,
        };
        if report.is_crash() {
            tracing::error!(
                engine_id = %self.id,
                pid = self.pid,
                exit_code = report.exit_code(),
                signal = report.signal,
                "sandboxed webcore engine crashed"
            );
        } else {
            tracing::info!(
                engine_id = %self.id,
                pid = self.pid,
                exit_code = report.exit_code(),
                "sandboxed webcore engine exited cleanly"
            );
        }
        self.exited = Some(report.clone());
        report
    }
}

impl Drop for SandboxedEngineProcess {
    fn drop(&mut self) {
        self.ipc_channels = None;
        if self.exited.is_none()
            && let Some(mut child) = self.child.take()
            && let Err(error) = child.kill()
        {
            tracing::debug!(
                engine_id = %self.id,
                pid = self.pid,
                %error,
                "failed to kill sandboxed child during drop (may already have exited)"
            );
        }
        // Dropping `sandbox` terminates the container runner and deletes the auto working_dir.
        drop(self.sandbox.take());
    }
}
