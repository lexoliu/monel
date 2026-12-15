//! Sandbox modes, resource limits, and `WebCore` sandbox configuration.

use std::fmt::{self, Display, Formatter};
use std::io;
use std::path::{Path, PathBuf};

use heel::{
    Access, DenyAll, PathRequest, ProcessIsolation, ResolvedPath, ResourceLimits, SandboxConfig,
    SecurityConfig,
};

use crate::error::{Result, SandboxError};

/// Default virtual address space / commit limit for a sandboxed `WebCore` engine (2 GiB).
///
/// Applied by default on Windows (where `heel` enforces it as Job Object commit charge). On Unix
/// (`Linux` and `macOS`), `heel` maps `max_memory_bytes` to `RLIMIT_AS` (virtual address space),
/// which breaks macOS XNU's `dyld` shared cache (`EINVAL`) and `JavaScriptCore` Gigacage /
/// WebAssembly `PROT_NONE` reservations (32-64+ GiB), so it is left `None` by default on Unix and
/// remains opt-in via [`WebCoreSandboxConfigBuilder::max_memory_bytes`].
pub const DEFAULT_MAX_MEMORY_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Default maximum process/thread count for a sandboxed `WebCore` engine (JSC JIT/GC helpers).
///
/// Applied by default on Windows (where Job Objects count only processes inside the sandbox). On
/// Unix, `RLIMIT_NPROC` is accounted per host UID across the entire desktop session and causes
/// `EAGAIN` when the user already has more than 64 processes/threads running, so it is left
/// `None` by default on Unix (while `heel` enforces PID-namespace / process-group isolation and
/// teardown) and remains opt-in via [`WebCoreSandboxConfigBuilder::max_processes`].
pub const DEFAULT_MAX_PROCESSES: u64 = 64;

/// Default maximum single file size inside sandbox scratch storage (64 MiB).
pub const DEFAULT_MAX_FILE_SIZE_BYTES: u64 = 64 * 1024 * 1024;

/// Default bounded byte capacity retained for `stderr_tail` in crash reports (32 KiB).
pub const DEFAULT_STDERR_TAIL_LIMIT_BYTES: usize = 32 * 1024;

/// Isolation topology for sandboxed `WebCore` engine processes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SandboxMode {
    /// Each tab or site-instance owns a dedicated `heel::Sandbox` and engine process
    /// so a crash in one `WebCore` process cannot affect sibling tabs or the host.
    #[default]
    PerTab,
    /// All tabs share one sandboxed `WebCore` engine process for embedders prioritizing
    /// minimal memory footprint while keeping the memory-safety process boundary intact.
    SharedEngine,
}

impl Display for SandboxMode {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::PerTab => formatter.write_str("per-tab"),
            Self::SharedEngine => formatter.write_str("shared-engine"),
        }
    }
}

/// Configurable OS resource limits enforced inside every sandboxed `WebCore` process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WebCoreResourceLimits {
    /// Maximum address space in bytes (`RLIMIT_AS`), or `None` to leave unlimited.
    pub max_memory_bytes: Option<u64>,
    /// Maximum processes/threads (`RLIMIT_NPROC`), or `None` to leave unlimited.
    pub max_processes: Option<u64>,
    /// Maximum file size in bytes (`RLIMIT_FSIZE`), or `None` to leave unlimited.
    pub max_file_size_bytes: Option<u64>,
    /// Optional maximum CPU time in seconds (`RLIMIT_CPU`).
    pub max_cpu_time_secs: Option<u64>,
}

impl Default for WebCoreResourceLimits {
    fn default() -> Self {
        #[cfg(target_os = "windows")]
        let (max_memory_bytes, max_processes) =
            (Some(DEFAULT_MAX_MEMORY_BYTES), Some(DEFAULT_MAX_PROCESSES));

        // On Unix (`Linux` and `macOS`), `heel` maps `max_memory_bytes` to `RLIMIT_AS` and
        // `max_processes` to per-UID `RLIMIT_NPROC`. `RLIMIT_AS = 2 GiB` fails with `EINVAL` on
        // macOS XNU (dyld shared cache already maps >2 GiB) and crashes JavaScriptCore Gigacage
        // / WebAssembly `PROT_NONE` reservations (32-64+ GiB) on both Linux and macOS. Per-UID
        // `RLIMIT_NPROC = 64` fails with `EAGAIN` on desktop sessions with >64 user threads.
        // Callers can still opt into either limit explicitly via the builder.
        #[cfg(not(target_os = "windows"))]
        let (max_memory_bytes, max_processes) = (None, None);

        Self {
            max_memory_bytes,
            max_processes,
            max_file_size_bytes: Some(DEFAULT_MAX_FILE_SIZE_BYTES),
            max_cpu_time_secs: None,
        }
    }
}

impl WebCoreResourceLimits {
    /// Validates and converts these limits into `heel::ResourceLimits`.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::InvalidResourceLimit`] if any configured limit is zero.
    pub fn to_heel_limits(self) -> Result<ResourceLimits> {
        let mut builder = ResourceLimits::builder();
        if let Some(bytes) = self.max_memory_bytes {
            if bytes == 0 {
                return Err(SandboxError::InvalidResourceLimit {
                    limit: "max_memory_bytes",
                    reason: "limit must be greater than zero".to_owned(),
                });
            }
            builder = builder.max_memory_bytes(bytes);
        }
        if let Some(count) = self.max_processes {
            if count == 0 {
                return Err(SandboxError::InvalidResourceLimit {
                    limit: "max_processes",
                    reason: "limit must be greater than zero".to_owned(),
                });
            }
            builder = builder.max_processes(count);
        }
        if let Some(bytes) = self.max_file_size_bytes {
            if bytes == 0 {
                return Err(SandboxError::InvalidResourceLimit {
                    limit: "max_file_size_bytes",
                    reason: "limit must be greater than zero".to_owned(),
                });
            }
            builder = builder.max_file_size_bytes(bytes);
        }
        if let Some(secs) = self.max_cpu_time_secs {
            if secs == 0 {
                return Err(SandboxError::InvalidResourceLimit {
                    limit: "max_cpu_time_secs",
                    reason: "limit must be greater than zero".to_owned(),
                });
            }
            builder = builder.max_cpu_time_secs(secs);
        }
        Ok(builder.build())
    }
}

/// Configuration for launching Monel's memory-unsafe `WebCore` engine inside a `heel` sandbox.
///
/// The resulting sandbox enforces:
/// - `heel::DenyAll` network policy (zero direct network access; all HTTP/H2/H3/WebTransport
///   traffic is brokered by the Rust embedder over IPC).
/// - `filesystem_strict(true)` and `writable_file_system(false)` with user home, credentials,
///   cloud config, browser profiles, keychain, GPU, NPU, and hardware access denied.
/// - Non-executable working directory (W^X) with automatic cleanup on drop.
/// - Minimal explicit `Access::READ` / `Access::EXEC` grants for the engine executable,
///   its library directories, system runtime libraries, system fonts, and caller-supplied
///   read-only asset paths.
#[derive(Debug, Clone)]
pub struct WebCoreSandboxConfig {
    executable: PathBuf,
    args: Vec<String>,
    envs: Vec<(String, String)>,
    library_dirs: Vec<PathBuf>,
    extra_read_only_paths: Vec<PathBuf>,
    resolved_read_only_paths: Vec<ResolvedPath>,
    limits: WebCoreResourceLimits,
    mode: SandboxMode,
    process_isolation: ProcessIsolation,
    stderr_tail_limit_bytes: usize,
}

impl WebCoreSandboxConfig {
    /// Creates a new configuration builder for the given engine executable path.
    pub fn builder(executable: impl Into<PathBuf>) -> WebCoreSandboxConfigBuilder {
        WebCoreSandboxConfigBuilder {
            config: Self {
                executable: executable.into(),
                args: Vec::new(),
                envs: Vec::new(),
                library_dirs: Vec::new(),
                extra_read_only_paths: Vec::new(),
                resolved_read_only_paths: Vec::new(),
                limits: WebCoreResourceLimits::default(),
                mode: SandboxMode::default(),
                process_isolation: ProcessIsolation::default(),
                stderr_tail_limit_bytes: DEFAULT_STDERR_TAIL_LIMIT_BYTES,
            },
        }
    }

    /// Configured engine executable path (before symlink resolution).
    pub fn executable(&self) -> &Path {
        &self.executable
    }

    /// Configured command-line arguments passed to the engine executable.
    pub fn args(&self) -> &[String] {
        &self.args
    }

    /// Configured environment variables injected into the sandboxed engine process.
    pub fn envs(&self) -> &[(String, String)] {
        &self.envs
    }

    /// Explicitly configured engine library directories.
    pub fn library_dirs(&self) -> &[PathBuf] {
        &self.library_dirs
    }

    /// Caller-supplied extra read-only asset paths.
    pub fn extra_read_only_paths(&self) -> &[PathBuf] {
        &self.extra_read_only_paths
    }

    /// Resource limits enforced on the sandboxed engine process.
    pub fn limits(&self) -> WebCoreResourceLimits {
        self.limits
    }

    /// Configured sandbox topology (`PerTab` or `SharedEngine`).
    pub fn mode(&self) -> SandboxMode {
        self.mode
    }

    /// Linux process-isolation backend (`Namespace` by default; ignored on macOS and Windows).
    pub fn process_isolation(&self) -> ProcessIsolation {
        self.process_isolation
    }

    /// Maximum number of bytes retained from child stderr for [`EngineExitReport`](crate::EngineExitReport).
    pub fn stderr_tail_limit_bytes(&self) -> usize {
        self.stderr_tail_limit_bytes
    }

    /// Resolves and validates all configured paths, resource limits, and grants into a
    /// ready-to-launch `heel::SandboxConfig<DenyAll>`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SandboxError`] if the executable does not exist or is not a regular file,
    /// if any required path fails `heel` resolution or symlink checks, or if a resource limit is
    /// invalid.
    pub fn resolve(&self) -> Result<ResolvedWebCoreSandboxConfig> {
        let limits = self.limits.to_heel_limits()?;

        let resolved_executable = resolve_required_path(&self.executable)?;
        let exe_meta = std::fs::metadata(resolved_executable.as_path()).map_err(|error| {
            SandboxError::InvalidExecutable {
                path: self.executable.clone(),
                reason: error.to_string(),
            }
        })?;
        if !exe_meta.is_file() {
            return Err(SandboxError::InvalidExecutable {
                path: self.executable.clone(),
                reason: "configured executable path is not a regular file".to_owned(),
            });
        }

        let security = build_strict_webcore_security();
        let mut builder = SandboxConfig::builder()
            .network(DenyAll)
            .allow_loopback_outbound(false)
            .security(security)
            .filesystem_strict(true)
            .writable_file_system(false)
            .executable_working_dir(false)
            .allow_tty_write(false)
            .process_isolation(self.process_isolation)
            .limits(limits);

        // 1. Engine executable (READ | EXEC).
        builder = builder.grant(resolved_executable.clone(), Access::READ | Access::EXEC);

        // 2. Engine library directories (explicitly supplied, plus standard sibling `lib/`).
        for lib_dir in &self.library_dirs {
            let resolved = resolve_required_path(lib_dir)?;
            builder = builder.grant(resolved, Access::READ | Access::EXEC);
        }
        for candidate in detect_adjacent_library_dirs(resolved_executable.as_path()) {
            if let Some(resolved) = resolve_optional_path(&candidate)? {
                builder = builder.grant(resolved, Access::READ | Access::EXEC);
            }
        }

        // 3. Platform system runtime library directories and system font directories.
        for (path, access) in platform_system_grants() {
            if let Some(resolved) = resolve_optional_path(&path)? {
                builder = builder.grant(resolved, access);
            }
        }

        // 4. Caller-supplied extra read-only asset paths (strictly validated).
        for asset_path in &self.extra_read_only_paths {
            let resolved = resolve_required_path(asset_path)?;
            builder = builder.grant(resolved, Access::READ);
        }
        for resolved in &self.resolved_read_only_paths {
            // Re-verify through `ResolvedPath::new` so a path cannot silently redirect later.
            let verified = ResolvedPath::new(resolved.as_path()).map_err(|source| {
                SandboxError::PathResolution {
                    path: resolved.as_path().to_path_buf(),
                    source,
                }
            })?;
            builder = builder.grant(verified, Access::READ);
        }

        let heel_config = builder.build();

        Ok(ResolvedWebCoreSandboxConfig {
            executable: resolved_executable,
            args: self.args.clone(),
            envs: self.envs.clone(),
            stderr_tail_limit_bytes: self.stderr_tail_limit_bytes,
            heel_config,
        })
    }
}

/// Builder for [`WebCoreSandboxConfig`].
#[must_use]
#[derive(Debug, Clone)]
pub struct WebCoreSandboxConfigBuilder {
    config: WebCoreSandboxConfig,
}

impl WebCoreSandboxConfigBuilder {
    /// Appends one command-line argument for the sandboxed engine executable.
    pub fn arg(mut self, arg: impl Into<String>) -> Self {
        self.config.args.push(arg.into());
        self
    }

    /// Appends multiple command-line arguments for the sandboxed engine executable.
    pub fn args(mut self, args: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.config.args.extend(args.into_iter().map(Into::into));
        self
    }

    /// Adds one environment variable passed to the sandboxed engine process.
    pub fn env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.config.envs.push((key.into(), value.into()));
        self
    }

    /// Adds multiple environment variables passed to the sandboxed engine process.
    pub fn envs(
        mut self,
        envs: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Self {
        self.config
            .envs
            .extend(envs.into_iter().map(|(k, v)| (k.into(), v.into())));
        self
    }

    /// Grants `Access::READ | Access::EXEC` to a directory containing dynamically linked engine
    /// libraries (such as `libMonelWebKit`, `libWebCore`, and `libJavaScriptCore`).
    pub fn library_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.library_dirs.push(path.into());
        self
    }

    /// Grants `Access::READ | Access::EXEC` to multiple engine library directories.
    pub fn library_dirs(mut self, paths: impl IntoIterator<Item = impl Into<PathBuf>>) -> Self {
        self.config
            .library_dirs
            .extend(paths.into_iter().map(Into::into));
        self
    }

    /// Grants `Access::READ` to an additional read-only asset file or directory.
    ///
    /// The path is resolved and validated through `heel::ResolvedPath` at launch time.
    pub fn read_only_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.extra_read_only_paths.push(path.into());
        self
    }

    /// Grants `Access::READ` to multiple additional read-only asset paths.
    pub fn read_only_paths(mut self, paths: impl IntoIterator<Item = impl Into<PathBuf>>) -> Self {
        self.config
            .extra_read_only_paths
            .extend(paths.into_iter().map(Into::into));
        self
    }

    /// Grants `Access::READ` to a path already validated as a `heel::ResolvedPath`.
    pub fn read_only_resolved_path(mut self, path: ResolvedPath) -> Self {
        self.config.resolved_read_only_paths.push(path);
        self
    }

    /// Sets the virtual address space limit in bytes (`RLIMIT_AS`).
    pub fn max_memory_bytes(mut self, bytes: u64) -> Self {
        self.config.limits.max_memory_bytes = Some(bytes);
        self
    }

    /// Sets the maximum process/thread count (`RLIMIT_NPROC`).
    pub fn max_processes(mut self, count: u64) -> Self {
        self.config.limits.max_processes = Some(count);
        self
    }

    /// Sets the maximum created file size in bytes (`RLIMIT_FSIZE`).
    pub fn max_file_size_bytes(mut self, bytes: u64) -> Self {
        self.config.limits.max_file_size_bytes = Some(bytes);
        self
    }

    /// Sets an optional maximum CPU time in seconds (`RLIMIT_CPU`).
    pub fn max_cpu_time_secs(mut self, secs: u64) -> Self {
        self.config.limits.max_cpu_time_secs = Some(secs);
        self
    }

    /// Replaces the complete resource-limit policy.
    pub fn resource_limits(mut self, limits: WebCoreResourceLimits) -> Self {
        self.config.limits = limits;
        self
    }

    /// Selects the isolation topology (`PerTab` by default, or `SharedEngine`).
    pub fn mode(mut self, mode: SandboxMode) -> Self {
        self.config.mode = mode;
        self
    }

    /// Selects the Linux process-isolation strategy (`Namespace` by default).
    ///
    /// Ignored on macOS and Windows.
    pub fn process_isolation(mut self, isolation: ProcessIsolation) -> Self {
        self.config.process_isolation = isolation;
        self
    }

    /// Sets the maximum number of stderr bytes retained for crash reports.
    pub fn stderr_tail_limit_bytes(mut self, bytes: usize) -> Self {
        self.config.stderr_tail_limit_bytes = bytes;
        self
    }

    /// Finishes building the [`WebCoreSandboxConfig`].
    pub fn build(self) -> WebCoreSandboxConfig {
        self.config
    }
}

/// Validated sandbox configuration ready to instantiate a `heel::Sandbox<DenyAll>`.
pub struct ResolvedWebCoreSandboxConfig {
    executable: ResolvedPath,
    args: Vec<String>,
    envs: Vec<(String, String)>,
    stderr_tail_limit_bytes: usize,
    heel_config: SandboxConfig<DenyAll>,
}

impl fmt::Debug for ResolvedWebCoreSandboxConfig {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResolvedWebCoreSandboxConfig")
            .field("executable", &self.executable)
            .field("args", &self.args)
            .field("stderr_tail_limit_bytes", &self.stderr_tail_limit_bytes)
            .field("grants", &self.heel_config.data().grants())
            .finish_non_exhaustive()
    }
}

/// Owned launch parts extracted from a [`ResolvedWebCoreSandboxConfig`].
pub(crate) struct ResolvedSpawnParts {
    pub(crate) executable: ResolvedPath,
    pub(crate) args: Vec<String>,
    pub(crate) envs: Vec<(String, String)>,
    pub(crate) stderr_tail_limit_bytes: usize,
    pub(crate) heel_config: SandboxConfig<DenyAll>,
}

impl ResolvedWebCoreSandboxConfig {
    /// Canonical, symlink-free path to the engine executable.
    pub fn executable(&self) -> &ResolvedPath {
        &self.executable
    }

    /// Command-line arguments passed to the engine executable.
    pub fn args(&self) -> &[String] {
        &self.args
    }

    /// Environment variables passed to the engine executable.
    pub fn envs(&self) -> &[(String, String)] {
        &self.envs
    }

    /// Maximum number of stderr bytes retained for crash reports.
    pub fn stderr_tail_limit_bytes(&self) -> usize {
        self.stderr_tail_limit_bytes
    }

    /// Underlying `heel::SandboxConfig<DenyAll>` for inspection or testing.
    pub fn heel_config(&self) -> &SandboxConfig<DenyAll> {
        &self.heel_config
    }

    /// Consumes this resolved configuration into its owned launch parts.
    pub(crate) fn into_parts(self) -> ResolvedSpawnParts {
        ResolvedSpawnParts {
            executable: self.executable,
            args: self.args,
            envs: self.envs,
            stderr_tail_limit_bytes: self.stderr_tail_limit_bytes,
            heel_config: self.heel_config,
        }
    }
}

/// Builds the strict `SecurityConfig` for `WebCore`: no user home, no credentials, no cloud
/// config, no browser profiles, no keychain, no GPU `/dev/dri`, no NPU, and no hardware devices.
fn build_strict_webcore_security() -> SecurityConfig {
    SecurityConfig::builder()
        .protect_user_home(true)
        .allow_tcc_prompts(false)
        .protect_credentials(true)
        .protect_cloud_config(true)
        .protect_browser_data(true)
        .protect_keychain(true)
        .protect_shell_history(true)
        .protect_package_credentials(true)
        .allow_gpu(false)
        .allow_npu(false)
        .allow_hardware(false)
        .build()
}

/// Resolves a required path through `heel::resolve_paths`, failing fast if missing or redirected.
fn resolve_required_path(path: &Path) -> Result<ResolvedPath> {
    let mut resolved =
        heel::resolve_paths([(PathRequest::readable(path), ())]).map_err(|source| {
            SandboxError::PathResolution {
                path: path.to_path_buf(),
                source,
            }
        })?;
    let Some((resolved_path, ())) = resolved.pop() else {
        return Err(SandboxError::InvalidExecutable {
            path: path.to_path_buf(),
            reason: "heel path resolver returned no path".to_owned(),
        });
    };
    Ok(resolved_path)
}

/// Resolves an optional system or adjacent path, skipping only when absent (`NotFound`).
fn resolve_optional_path(path: &Path) -> Result<Option<ResolvedPath>> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            tracing::debug!(path = %path.display(), "skipping absent optional sandbox path");
            return Ok(None);
        }
        Err(error) => {
            return Err(SandboxError::PathResolution {
                path: path.to_path_buf(),
                source: heel::Error::Io(error),
            });
        }
    }

    match heel::resolve_paths([(PathRequest::readable(path), ())]) {
        Ok(mut resolved) => Ok(resolved.pop().map(|(resolved_path, ())| resolved_path)),
        Err(heel::Error::Path { source, .. }) if source.kind() == io::ErrorKind::NotFound => {
            tracing::debug!(
                path = %path.display(),
                "skipping dangling optional system sandbox symlink"
            );
            Ok(None)
        }
        Err(source) => Err(SandboxError::PathResolution {
            path: path.to_path_buf(),
            source,
        }),
    }
}

/// Detects standard adjacent library directories and co-located shared libraries/frameworks
/// next to an engine executable (`<exe_dir>/lib`, `<prefix>/lib`, `<prefix>/Frameworks`,
/// sibling `*.framework` bundles on macOS, and sibling `*.dll` files on Windows).
fn detect_adjacent_library_dirs(executable: &Path) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let Some(exe_dir) = executable.parent() else {
        return candidates;
    };

    let sibling_lib = exe_dir.join("lib");
    if sibling_lib.is_dir() {
        candidates.push(sibling_lib);
    }

    let sibling_frameworks = exe_dir.join("Frameworks");
    if sibling_frameworks.is_dir() {
        candidates.push(sibling_frameworks);
    }

    let is_bin_dir = exe_dir
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            name == "bin" || name == "libexec" || name == "MacOS" || name == "Helpers"
        });
    if is_bin_dir && let Some(prefix) = exe_dir.parent() {
        let prefix_lib = prefix.join("lib");
        if prefix_lib.is_dir() {
            candidates.push(prefix_lib);
        }
        let prefix_frameworks = prefix.join("Frameworks");
        if prefix_frameworks.is_dir() {
            candidates.push(prefix_frameworks);
        }
    }

    if let Ok(entries) = std::fs::read_dir(exe_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            #[cfg(target_os = "macos")]
            if (path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("framework"))
                && path.is_dir())
                || (path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("dylib"))
                    && path.is_file())
            {
                candidates.push(path);
            }
            #[cfg(target_os = "windows")]
            if path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"))
                && path.is_file()
            {
                candidates.push(path);
            }
            #[cfg(target_os = "linux")]
            {
                let has_versioned_so = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|name| name.contains(".so."));
                if (path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("so"))
                    || has_versioned_so)
                    && path.is_file()
                {
                    candidates.push(path);
                }
            }
        }
    }

    candidates
}

/// Compile-time selected platform runtime library and font grants required by `WebCore`.
#[cfg(target_os = "linux")]
fn platform_system_grants() -> Vec<(PathBuf, Access)> {
    let mut grants = vec![
        // System runtime libraries and dynamic linker cache.
        (PathBuf::from("/lib"), Access::READ | Access::EXEC),
        (PathBuf::from("/lib64"), Access::READ | Access::EXEC),
        (PathBuf::from("/usr/lib"), Access::READ | Access::EXEC),
        (PathBuf::from("/usr/lib64"), Access::READ | Access::EXEC),
        (PathBuf::from("/etc/ld.so.cache"), Access::READ),
        // System font directories for synchronous text shaping.
        (PathBuf::from("/usr/share/fonts"), Access::READ),
        (PathBuf::from("/usr/local/share/fonts"), Access::READ),
        (PathBuf::from("/etc/fonts"), Access::READ),
    ];
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        grants.push((home.join(".local/share/fonts"), Access::READ));
        grants.push((home.join(".fonts"), Access::READ));
    }
    grants
}

/// Compile-time selected platform grants on macOS.
///
/// System libraries are handled automatically by `heel` SBPL profiles; we grant read-only
/// access to system and user font directories so `WebCore` can shape text synchronously
/// without falling back to `LastResort` when `CoreText` resolves a user-installed font.
#[cfg(target_os = "macos")]
fn platform_system_grants() -> Vec<(PathBuf, Access)> {
    let mut grants = vec![
        (PathBuf::from("/System/Library/Fonts"), Access::READ),
        (PathBuf::from("/Library/Fonts"), Access::READ),
        (PathBuf::from("/System/Library/AssetsV2"), Access::READ),
        (
            PathBuf::from("/System/Library/PrivateFrameworks/FontServices.framework"),
            Access::READ,
        ),
    ];
    if let Some(home) = std::env::var_os("HOME") {
        grants.push((PathBuf::from(home).join("Library/Fonts"), Access::READ));
    }
    grants
}

/// Compile-time selected platform grants on Windows.
///
/// System DLLs are handled automatically by `heel` `AppContainer`; we grant read-only access
/// to system and per-user Fonts directories when present.
#[cfg(target_os = "windows")]
fn platform_system_grants() -> Vec<(PathBuf, Access)> {
    let mut grants = Vec::new();
    if let Some(root) = std::env::var_os("SystemRoot") {
        grants.push((PathBuf::from(root).join("Fonts"), Access::READ));
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        grants.push((
            PathBuf::from(local_app_data).join("Microsoft\\Windows\\Fonts"),
            Access::READ,
        ));
    }
    grants
}

/// Fallback platform grant list for non-desktop Unix targets (such as Android).
#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
fn platform_system_grants() -> Vec<(PathBuf, Access)> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sandbox_mode_is_per_tab() {
        assert_eq!(SandboxMode::default(), SandboxMode::PerTab);
        assert_eq!(SandboxMode::PerTab.to_string(), "per-tab");
        assert_eq!(SandboxMode::SharedEngine.to_string(), "shared-engine");
    }

    #[test]
    fn resolved_config_enforces_strict_deny_all_and_no_gpu() {
        let exe = std::env::current_exe().expect("current test exe exists");
        let config = WebCoreSandboxConfig::builder(&exe).build();
        let resolved = config.resolve().expect("current exe resolves cleanly");
        let data = resolved.heel_config().data();

        assert!(data.network_deny_all());
        assert!(!data.allow_loopback_outbound());
        assert!(data.filesystem_strict());
        assert!(!data.writable_file_system());
        assert!(!data.working_dir_is_executable());
        assert!(!data.allow_tty_write());

        let security = data.security();
        assert!(security.protect_user_home());
        assert!(security.protect_credentials());
        assert!(security.protect_cloud_config());
        assert!(security.protect_browser_data());
        assert!(security.protect_keychain());
        assert!(!security.allow_gpu());
        assert!(!security.allow_npu());
        assert!(!security.allow_hardware());

        let limits = data.limits();
        #[cfg(target_os = "windows")]
        {
            assert_eq!(limits.max_memory_bytes(), Some(DEFAULT_MAX_MEMORY_BYTES));
            assert_eq!(limits.max_processes(), Some(DEFAULT_MAX_PROCESSES));
        }
        #[cfg(not(target_os = "windows"))]
        {
            assert_eq!(limits.max_memory_bytes(), None);
            assert_eq!(limits.max_processes(), None);
        }
        assert_eq!(
            limits.max_file_size_bytes(),
            Some(DEFAULT_MAX_FILE_SIZE_BYTES)
        );
    }

    #[test]
    fn explicit_opt_in_resource_limits_are_propagated() {
        let exe = std::env::current_exe().expect("current test exe exists");
        let config = WebCoreSandboxConfig::builder(&exe)
            .max_memory_bytes(DEFAULT_MAX_MEMORY_BYTES)
            .max_processes(DEFAULT_MAX_PROCESSES)
            .max_file_size_bytes(DEFAULT_MAX_FILE_SIZE_BYTES)
            .max_cpu_time_secs(30)
            .build();
        let resolved = config.resolve().expect("explicit limits resolve");
        let limits = resolved.heel_config().data().limits();

        assert_eq!(limits.max_memory_bytes(), Some(DEFAULT_MAX_MEMORY_BYTES));
        assert_eq!(limits.max_processes(), Some(DEFAULT_MAX_PROCESSES));
        assert_eq!(
            limits.max_file_size_bytes(),
            Some(DEFAULT_MAX_FILE_SIZE_BYTES)
        );
        assert_eq!(limits.max_cpu_time_secs(), Some(30));
    }

    #[test]
    fn missing_executable_fails_fast() {
        let config = WebCoreSandboxConfig::builder("/nonexistent/monel-webcore-missing").build();
        let error = config
            .resolve()
            .expect_err("missing executable must fail fast");
        assert!(matches!(error, SandboxError::PathResolution { .. }));
    }

    #[test]
    fn directory_as_executable_fails_fast() {
        let temp = tempfile::tempdir().expect("create tempdir");
        let config = WebCoreSandboxConfig::builder(temp.path()).build();
        let error = config
            .resolve()
            .expect_err("directory as executable must fail fast");
        assert!(matches!(error, SandboxError::InvalidExecutable { .. }));
    }

    #[test]
    fn zero_resource_limits_fail_fast() {
        let exe = std::env::current_exe().expect("current test exe exists");
        let config = WebCoreSandboxConfig::builder(&exe)
            .max_memory_bytes(0)
            .build();
        let error = config
            .resolve()
            .expect_err("zero memory limit must fail fast");
        assert!(matches!(
            error,
            SandboxError::InvalidResourceLimit {
                limit: "max_memory_bytes",
                ..
            }
        ));

        let config = WebCoreSandboxConfig::builder(&exe).max_processes(0).build();
        let error = config
            .resolve()
            .expect_err("zero process limit must fail fast");
        assert!(matches!(
            error,
            SandboxError::InvalidResourceLimit {
                limit: "max_processes",
                ..
            }
        ));
    }
}
