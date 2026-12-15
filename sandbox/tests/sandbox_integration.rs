#![forbid(unsafe_code)]
//! Real OS sandbox integration, negative security, and crash-recovery tests for `monel-sandbox`.

use std::io::ErrorKind;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::process::Command as HostCommand;
use std::time::Duration;

use monel_sandbox::{
    EngineId, EngineSupervisor, SandboxError, SandboxMode, SandboxedEngineProcess, TabId,
    WebCoreSandboxConfig,
};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_test_writer()
        .with_max_level(tracing::Level::WARN)
        .try_init();
}

fn engine_id(n: u64) -> EngineId {
    EngineId::new(NonZeroU64::new(n).expect("nonzero engine id"))
}

fn tab_id(n: u64) -> TabId {
    TabId::new(NonZeroU64::new(n).expect("nonzero tab id"))
}

fn user_home_dir() -> String {
    #[cfg(unix)]
    {
        std::env::var("HOME").expect("HOME is set on test host")
    }
    #[cfg(windows)]
    {
        std::env::var("USERPROFILE").expect("USERPROFILE is set on Windows test host")
    }
}

/// Sends a hard external termination signal (`SIGKILL` on Unix, `taskkill /F` on Windows).
fn force_kill_pid(pid: u32) {
    #[cfg(unix)]
    let status = HostCommand::new("/bin/kill")
        .args(["-KILL", &pid.to_string()])
        .status()
        .expect("host /bin/kill runs");

    #[cfg(windows)]
    let status = HostCommand::new("taskkill")
        .args(["/F", "/PID", &pid.to_string()])
        .status()
        .expect("host taskkill runs");

    assert!(status.success(), "failed to hard-kill pid {pid}: {status}");
}

/// Reads lines from `reader` until one trimmed line equals `expected` (skipping any test-harness
/// preamble when using self-reexec probes).
async fn wait_for_line(reader: &mut BufReader<monel_sandbox::TokioEngineStdout>, expected: &str) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let mut line = String::new();
    loop {
        line.clear();
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(
            !remaining.is_zero(),
            "timed out waiting for line {expected:?}"
        );
        let bytes = tokio::time::timeout(remaining, reader.read_line(&mut line))
            .await
            .expect("read line before timeout")
            .expect("read line from sandboxed stdout");
        assert!(
            bytes > 0,
            "sandboxed stdout reached EOF before emitting {expected:?}"
        );
        if line.trim() == expected {
            return;
        }
    }
}

#[cfg(unix)]
#[tokio::test]
async fn sandbox_runs_allowed_executable_over_piped_ipc() {
    init_tracing();

    // 1. Verify interactive bidirectional stdin/stdout round-trip with `/bin/sh`.
    let sh_config = WebCoreSandboxConfig::builder("/bin/sh")
        .args([
            "-c",
            "while IFS= read -r line; do printf 'ack:%s\\n' \"$line\"; done",
        ])
        .build();

    let mut engine = SandboxedEngineProcess::spawn(engine_id(1), &sh_config)
        .await
        .expect("sandboxed /bin/sh spawns");

    let channels = engine
        .take_ipc_channels()
        .expect("first take_ipc_channels succeeds");
    assert!(matches!(
        engine.take_ipc_channels(),
        Err(SandboxError::IpcChannelsAlreadyTaken { .. })
    ));

    let (mut stdin, stdout) = channels.into_tokio().expect("convert IPC pipes to tokio");
    let mut reader = BufReader::new(stdout);

    for payload in ["frame-hello", "frame-navigate"] {
        stdin
            .write_all(format!("{payload}\n").as_bytes())
            .await
            .expect("write IPC request");
        stdin.flush().await.expect("flush IPC request");
        wait_for_line(&mut reader, &format!("ack:{payload}")).await;
    }

    drop(stdin);
    let report = tokio::time::timeout(Duration::from_secs(5), engine.wait_exit())
        .await
        .expect("wait_exit before timeout")
        .expect("wait_exit succeeds");

    assert_eq!(report.engine_id, engine_id(1));
    assert!(report.status.success(), "unexpected exit: {report}");
    assert_eq!(report.signal, None);
    assert!(!report.is_crash());

    let workdir = engine.working_dir().to_path_buf();
    assert!(workdir.exists());
    drop(engine);
    assert!(
        !workdir.exists(),
        "working directory must be removed on drop"
    );

    // 2. Verify `/usr/bin/env` runs cleanly and receives explicit env without leaking host secrets.
    let env_config = WebCoreSandboxConfig::builder("/usr/bin/env")
        .env("MONEL_IPC_MODE", "framed")
        .build();
    let mut env_engine = SandboxedEngineProcess::spawn(engine_id(2), &env_config)
        .await
        .expect("sandboxed /usr/bin/env spawns");

    let (_stdin, mut stdout) = env_engine
        .take_ipc_channels()
        .expect("take env IPC channels")
        .into_tokio()
        .expect("convert env pipes");
    let mut env_output = String::new();
    stdout
        .read_to_string(&mut env_output)
        .await
        .expect("read env stdout");

    let env_report = env_engine.wait_exit().await.expect("env exits cleanly");
    assert!(env_report.status.success(), "env failed: {env_report}");
    assert!(
        env_output
            .lines()
            .any(|entry| entry == "MONEL_IPC_MODE=framed"),
        "expected MONEL_IPC_MODE=framed in env output:\n{env_output}"
    );
}

#[cfg(windows)]
#[tokio::test]
async fn sandbox_runs_allowed_executable_over_piped_ipc() {
    init_tracing();

    let current_exe = std::env::current_exe().expect("test binary path");
    let config = WebCoreSandboxConfig::builder(&current_exe)
        .args(["--ignored", "--exact", "probe_ipc_echo", "--nocapture"])
        .env("MONEL_IPC_MODE", "framed")
        .build();

    let mut engine = SandboxedEngineProcess::spawn(engine_id(1), &config)
        .await
        .expect("sandboxed Windows probe spawns");

    let channels = engine
        .take_ipc_channels()
        .expect("first take_ipc_channels succeeds");
    assert!(matches!(
        engine.take_ipc_channels(),
        Err(SandboxError::IpcChannelsAlreadyTaken { .. })
    ));

    let (mut stdin, stdout) = channels.into_tokio().expect("convert IPC pipes to tokio");
    let mut reader = BufReader::new(stdout);
    wait_for_line(&mut reader, "ready").await;

    for payload in ["frame-hello", "frame-navigate"] {
        stdin
            .write_all(format!("{payload}\n").as_bytes())
            .await
            .expect("write Windows IPC request");
        stdin.flush().await.expect("flush Windows IPC request");
        wait_for_line(&mut reader, &format!("ack:{payload}:framed")).await;
    }

    drop(stdin);
    let report = tokio::time::timeout(Duration::from_secs(5), engine.wait_exit())
        .await
        .expect("wait_exit before timeout")
        .expect("wait_exit succeeds");
    assert!(report.status.success(), "Windows probe failed: {report}");

    let workdir = engine.working_dir().to_path_buf();
    drop(engine);
    assert!(
        !workdir.exists(),
        "working directory must be removed on drop"
    );
}

#[test]
#[ignore = "executed inside sandbox by piped IPC and isolation tests"]
fn probe_ipc_echo() {
    use std::io::{BufRead, Write};

    let mode = std::env::var("MONEL_IPC_MODE").unwrap_or_else(|_| "default".to_owned());
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "ready").expect("write ready");
    stdout.flush().expect("flush ready");

    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = line.expect("read stdin line");
        writeln!(stdout, "ack:{line}:{mode}").expect("write ack");
        stdout.flush().expect("flush ack");
    }
}

#[tokio::test]
async fn sandbox_denies_reading_user_home_and_ssh() {
    init_tracing();

    let home = user_home_dir();
    let home_secret = tempfile::NamedTempFile::new_in(&home).expect("create home secret file");
    std::fs::write(home_secret.path(), "top-secret-home").expect("write home secret");
    let home_secret_path =
        std::fs::canonicalize(home_secret.path()).expect("canonical home secret");

    let outside_dir = tempfile::tempdir().expect("create outside tempdir");
    let outside_secret = outside_dir.path().join("outside-secret.txt");
    std::fs::write(&outside_secret, "top-secret-outside").expect("write outside secret");
    let outside_secret = std::fs::canonicalize(&outside_secret).expect("canonical outside secret");

    let allowed_dir = tempfile::tempdir().expect("create allowed asset tempdir");
    let allowed_asset = allowed_dir.path().join("asset.txt");
    std::fs::write(&allowed_asset, "allowed-asset-ok").expect("write allowed asset");
    let allowed_asset = std::fs::canonicalize(&allowed_asset).expect("canonical allowed asset");

    let current_exe = std::env::current_exe().expect("test binary path");
    let canonical_exe = std::fs::canonicalize(&current_exe).unwrap_or_else(|_| current_exe.clone());
    let canonical_home = std::fs::canonicalize(&home).unwrap_or_else(|_| PathBuf::from(&home));
    // On macOS Seatbelt, ancestor directories of the granted test binary receive
    // literal directory-traversal access when `target/` lives under `$HOME` (e.g.
    // `/Users/runner/work/...`). Files inside `$HOME` and `~/.ssh` remain denied.
    let expect_home_readdir_denied =
        !(cfg!(target_os = "macos") && canonical_exe.starts_with(&canonical_home));

    let config = WebCoreSandboxConfig::builder(&current_exe)
        .args(["--ignored", "--exact", "probe_read_isolation"])
        .read_only_path(&allowed_asset)
        .env("MONEL_PROBE_HOME", &home)
        .env(
            "MONEL_PROBE_HOME_SECRET",
            home_secret_path.to_string_lossy(),
        )
        .env(
            "MONEL_PROBE_EXPECT_HOME_READDIR_DENIED",
            if expect_home_readdir_denied { "1" } else { "0" },
        )
        .env("MONEL_PROBE_OUTSIDE", outside_secret.to_string_lossy())
        .env("MONEL_PROBE_ALLOWED", allowed_asset.to_string_lossy())
        .build();

    let mut engine = SandboxedEngineProcess::spawn(engine_id(10), &config)
        .await
        .expect("spawn read-isolation probe");
    let (_stdin, mut stdout) = engine
        .take_ipc_channels()
        .expect("take probe IPC channels")
        .into_tokio()
        .expect("convert probe pipes");

    let mut output = String::new();
    stdout
        .read_to_string(&mut output)
        .await
        .expect("read probe stdout");

    let report = engine.wait_exit().await.expect("wait probe exit");
    assert!(
        report.status.success(),
        "read isolation probe failed:\nstdout:\n{output}\nstderr:\n{}",
        report.stderr_tail
    );
    assert!(
        output.contains("1 passed"),
        "expected probe test to execute and pass:\n{output}"
    );
}

#[test]
#[ignore = "executed inside sandbox by sandbox_denies_reading_user_home_and_ssh"]
fn probe_read_isolation() {
    let home = PathBuf::from(std::env::var("MONEL_PROBE_HOME").expect("MONEL_PROBE_HOME set"));
    let home_secret = PathBuf::from(
        std::env::var("MONEL_PROBE_HOME_SECRET").expect("MONEL_PROBE_HOME_SECRET set"),
    );
    let expect_home_readdir_denied =
        std::env::var("MONEL_PROBE_EXPECT_HOME_READDIR_DENIED").as_deref() != Ok("0");
    let outside =
        PathBuf::from(std::env::var("MONEL_PROBE_OUTSIDE").expect("MONEL_PROBE_OUTSIDE set"));
    let allowed =
        PathBuf::from(std::env::var("MONEL_PROBE_ALLOWED").expect("MONEL_PROBE_ALLOWED set"));

    // 1. Reading files inside user home must always be denied, and listing home itself
    // must be denied whenever the test binary is not located under `$HOME` on macOS.
    let home_secret_err =
        std::fs::read(&home_secret).expect_err("reading file inside home must be denied");
    assert!(
        matches!(
            home_secret_err.kind(),
            ErrorKind::PermissionDenied | ErrorKind::NotFound
        ),
        "unexpected error reading file inside home: {home_secret_err:?}"
    );
    if expect_home_readdir_denied {
        let home_err = std::fs::read_dir(&home).expect_err("reading home directory must be denied");
        assert!(
            matches!(
                home_err.kind(),
                ErrorKind::PermissionDenied | ErrorKind::NotFound
            ),
            "unexpected error reading home directory: {home_err:?}"
        );
    }

    // 2. Reading ~/.ssh must be denied (EACCES or ENOENT).
    let ssh_path = home.join(".ssh");
    let ssh_err = std::fs::read_dir(&ssh_path).expect_err("reading ~/.ssh must be denied");
    assert!(
        matches!(
            ssh_err.kind(),
            ErrorKind::PermissionDenied | ErrorKind::NotFound
        ),
        "unexpected error reading ~/.ssh: {ssh_err:?}"
    );

    // 3. Reading a real file outside granted paths must be denied.
    let outside_err = std::fs::read(&outside).expect_err("reading outside file must be denied");
    assert!(
        matches!(
            outside_err.kind(),
            ErrorKind::PermissionDenied | ErrorKind::NotFound
        ),
        "unexpected error reading outside file: {outside_err:?}"
    );

    // 4. GPU device node `/dev/dri` must never be accessible inside WebCore on Linux.
    #[cfg(target_os = "linux")]
    {
        if let Err(dri_err) = std::fs::read_dir("/dev/dri") {
            assert!(
                matches!(
                    dri_err.kind(),
                    ErrorKind::PermissionDenied | ErrorKind::NotFound
                ),
                "unexpected error reading /dev/dri: {dri_err:?}"
            );
        } else {
            panic!("GPU device directory /dev/dri must not be readable inside WebCore sandbox");
        }
    }

    // 5. Explicitly granted read-only asset must remain readable.
    let content = std::fs::read_to_string(&allowed).expect("explicitly granted asset is readable");
    assert_eq!(content, "allowed-asset-ok");
}

#[tokio::test]
async fn sandbox_denies_outbound_network() {
    init_tracing();

    // Bind a real loopback listener on the host to prove even local TCP connect is denied by DenyAll.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind host TCP listener");
    let addr = listener.local_addr().expect("listener local_addr");

    let current_exe = std::env::current_exe().expect("test binary path");
    let config = WebCoreSandboxConfig::builder(&current_exe)
        .args(["--ignored", "--exact", "probe_network_denied"])
        .env("MONEL_PROBE_TCP_ADDR", addr.to_string())
        .build();

    let mut engine = SandboxedEngineProcess::spawn(engine_id(20), &config)
        .await
        .expect("spawn network-denial probe");
    let (_stdin, mut stdout) = engine
        .take_ipc_channels()
        .expect("take probe IPC channels")
        .into_tokio()
        .expect("convert probe pipes");

    let mut output = String::new();
    stdout
        .read_to_string(&mut output)
        .await
        .expect("read probe stdout");

    let report = engine.wait_exit().await.expect("wait probe exit");
    drop(listener);

    assert!(
        report.status.success(),
        "network denial probe failed:\nstdout:\n{output}\nstderr:\n{}",
        report.stderr_tail
    );
    assert!(
        output.contains("1 passed"),
        "expected network probe test to run and pass:\n{output}"
    );
}

#[test]
#[ignore = "executed inside sandbox by sandbox_denies_outbound_network"]
fn probe_network_denied() {
    let addr: SocketAddr = std::env::var("MONEL_PROBE_TCP_ADDR")
        .expect("MONEL_PROBE_TCP_ADDR set")
        .parse()
        .expect("valid socket addr");

    let loopback_err = TcpStream::connect_timeout(&addr, Duration::from_secs(2))
        .expect_err("outbound TCP to loopback must be denied by DenyAll");
    #[cfg(unix)]
    assert_eq!(
        loopback_err.kind(),
        ErrorKind::PermissionDenied,
        "expected PermissionDenied for loopback TCP under DenyAll, got: {loopback_err:?}"
    );
    #[cfg(windows)]
    assert!(
        matches!(
            loopback_err.kind(),
            ErrorKind::PermissionDenied
                | ErrorKind::TimedOut
                | ErrorKind::ConnectionRefused
                | ErrorKind::NetworkUnreachable
                | ErrorKind::HostUnreachable
        ),
        "expected Windows AppContainer DenyAll to block loopback TCP, got: {loopback_err:?}"
    );

    let external_addr: SocketAddr = "192.0.2.1:80".parse().expect("valid TEST-NET addr");
    let external_err = TcpStream::connect_timeout(&external_addr, Duration::from_secs(2))
        .expect_err("outbound TCP to external IP must be denied by DenyAll");
    #[cfg(unix)]
    assert_eq!(
        external_err.kind(),
        ErrorKind::PermissionDenied,
        "expected PermissionDenied for external TCP under DenyAll, got: {external_err:?}"
    );
    #[cfg(windows)]
    assert!(
        matches!(
            external_err.kind(),
            ErrorKind::PermissionDenied
                | ErrorKind::NetworkUnreachable
                | ErrorKind::HostUnreachable
                | ErrorKind::TimedOut
        ),
        "unexpected error for external TCP under Windows DenyAll: {external_err:?}"
    );
}

#[tokio::test]
async fn sandbox_denies_writing_outside_workdir_and_enforces_wx() {
    init_tracing();

    let outside_dir = tempfile::tempdir().expect("create outside tempdir");
    let outside_parent = std::fs::canonicalize(outside_dir.path()).expect("canonical outside dir");
    let outside_target = outside_parent.join("escape.txt");

    let current_exe = std::env::current_exe().expect("test binary path");
    let builder = WebCoreSandboxConfig::builder(&current_exe)
        .args(["--ignored", "--exact", "probe_write_and_wx"])
        .env(
            "MONEL_PROBE_OUTSIDE_WRITE",
            outside_target.to_string_lossy(),
        );

    #[cfg(windows)]
    let (_staged_dir, builder) = {
        let dir = tempfile::tempdir().expect("create staged exe tempdir");
        let system_root = std::env::var("SystemRoot").expect("SystemRoot is set");
        let whoami_bytes =
            std::fs::read(format!("{system_root}\\System32\\whoami.exe")).expect("read whoami.exe");
        let staged_source = dir.path().join("source.exe");
        std::fs::write(&staged_source, whoami_bytes).expect("stage source.exe");
        let staged_source = std::fs::canonicalize(&staged_source).expect("canonical source.exe");
        let builder = builder
            .read_only_path(&staged_source)
            .env("MONEL_PROBE_NATIVE_SOURCE", staged_source.to_string_lossy());
        (dir, builder)
    };

    // On macOS, copying `current_exe` into workdir for the native W^X check may exceed 64 MiB
    // in debug builds with debuginfo, so raise the test's file-size limit only on macOS.
    #[cfg(target_os = "macos")]
    let builder = builder.max_file_size_bytes(512 * 1024 * 1024);

    let config = builder.build();
    let mut engine = SandboxedEngineProcess::spawn(engine_id(30), &config)
        .await
        .expect("spawn write/W^X probe");
    let (_stdin, mut stdout) = engine
        .take_ipc_channels()
        .expect("take probe IPC channels")
        .into_tokio()
        .expect("convert probe pipes");

    let mut output = String::new();
    stdout
        .read_to_string(&mut output)
        .await
        .expect("read probe stdout");

    let report = engine.wait_exit().await.expect("wait probe exit");
    assert!(
        report.status.success(),
        "write/W^X probe failed:\nstdout:\n{output}\nstderr:\n{}",
        report.stderr_tail
    );
    assert!(
        output.contains("1 passed"),
        "expected write/W^X probe test to run and pass:\n{output}"
    );
    assert!(
        !outside_target.exists(),
        "outside target must never be created by sandboxed child"
    );
}

#[test]
#[ignore = "executed inside sandbox by sandbox_denies_writing_outside_workdir_and_enforces_wx"]
fn probe_write_and_wx() {
    let outside_target = PathBuf::from(
        std::env::var("MONEL_PROBE_OUTSIDE_WRITE").expect("MONEL_PROBE_OUTSIDE_WRITE set"),
    );

    // 1. Writing outside the sandbox working directory must be denied.
    let outside_err = std::fs::write(&outside_target, "escape")
        .expect_err("writing outside working dir must be denied");
    assert_eq!(
        outside_err.kind(),
        ErrorKind::PermissionDenied,
        "expected PermissionDenied writing outside workdir, got: {outside_err:?}"
    );

    let workdir = std::env::current_dir().expect("sandbox current_dir");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let tmp_err = std::fs::write("/tmp/monel-sandbox-wx-escape.txt", "escape")
            .expect_err("writing to host /tmp must be denied in strict mode");
        assert_eq!(
            tmp_err.kind(),
            ErrorKind::PermissionDenied,
            "expected PermissionDenied writing to /tmp, got: {tmp_err:?}"
        );

        // 2. Writing inside the sandbox working directory works, but executing it is denied (W^X).
        let script = workdir.join("payload.sh");
        std::fs::write(&script, "#!/bin/sh\necho executed\n").expect("write script inside workdir");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x script");

        let script_err = HostCommand::new(&script)
            .status()
            .expect_err("executing newly written script in workdir must be denied (W^X)");
        assert_eq!(
            script_err.kind(),
            ErrorKind::PermissionDenied,
            "expected PermissionDenied executing script in workdir, got: {script_err:?}"
        );

        // 3. Writing a native binary into workdir and executing it must also be denied (W^X).
        #[cfg(target_os = "linux")]
        let native_source = if PathBuf::from("/usr/bin/true").exists() {
            PathBuf::from("/usr/bin/true")
        } else {
            PathBuf::from("/bin/true")
        };
        #[cfg(target_os = "macos")]
        let native_source = std::env::current_exe().expect("current exe on macOS");

        let native_copy = workdir.join("native-payload");
        std::fs::copy(&native_source, &native_copy).expect("copy native binary into workdir");
        std::fs::set_permissions(&native_copy, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x native binary");

        let native_err = HostCommand::new(&native_copy)
            .status()
            .expect_err("executing newly written native binary in workdir must be denied (W^X)");
        assert_eq!(
            native_err.kind(),
            ErrorKind::PermissionDenied,
            "expected PermissionDenied executing native binary in workdir, got: {native_err:?}"
        );
    }

    #[cfg(windows)]
    {
        let native_source = PathBuf::from(
            std::env::var("MONEL_PROBE_NATIVE_SOURCE").expect("MONEL_PROBE_NATIVE_SOURCE set"),
        );
        let bytes = std::fs::read(&native_source).expect("read staged native source");
        let native_copy = workdir.join("payload.exe");
        // Write via std::fs::write so the new file inherits the working directory's no-exec ACL.
        std::fs::write(&native_copy, bytes).expect("write payload.exe into workdir");

        let native_err = HostCommand::new(&native_copy)
            .status()
            .expect_err("executing newly written payload.exe in workdir must be denied (W^X)");
        assert_eq!(
            native_err.kind(),
            ErrorKind::PermissionDenied,
            "expected PermissionDenied executing payload.exe in workdir, got: {native_err:?}"
        );
    }
}

#[test]
#[ignore = "executed inside sandbox by crash-recovery tests"]
fn probe_crash_target() {
    use std::io::Write;

    let mut stderr = std::io::stderr().lock();
    writeln!(stderr, "webcore-fatal-breadcrumb").expect("write breadcrumb");
    stderr.flush().expect("flush breadcrumb");

    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "ready").expect("write ready");
    stdout.flush().expect("flush ready");

    std::thread::sleep(Duration::from_secs(60));
}

fn crash_target_config(mode: SandboxMode) -> WebCoreSandboxConfig {
    let current_exe = std::env::current_exe().expect("test binary path");
    WebCoreSandboxConfig::builder(current_exe)
        .args(["--ignored", "--exact", "probe_crash_target", "--nocapture"])
        .mode(mode)
        .build()
}

async fn verify_direct_kill_and_drop_cleanup(config: &WebCoreSandboxConfig) {
    let mut direct = SandboxedEngineProcess::spawn(engine_id(40), config)
        .await
        .expect("spawn direct engine");
    let (_stdin, stdout) = direct
        .take_ipc_channels()
        .expect("take direct IPC channels")
        .into_tokio()
        .expect("convert direct pipes");
    let mut reader = BufReader::new(stdout);
    wait_for_line(&mut reader, "ready").await;

    let direct_workdir = direct.working_dir().to_path_buf();
    assert!(direct_workdir.exists());
    force_kill_pid(direct.pid());

    let report = tokio::time::timeout(Duration::from_secs(5), direct.wait_exit())
        .await
        .expect("direct wait_exit before timeout")
        .expect("direct wait_exit succeeds");

    assert_eq!(report.engine_id, engine_id(40));
    assert!(report.is_crash());
    #[cfg(unix)]
    {
        assert!(report.was_signaled());
        assert_eq!(report.signal, Some(9));
    }
    assert!(
        report.stderr_tail.contains("webcore-fatal-breadcrumb"),
        "expected stderr tail to include breadcrumb, got: {:?}",
        report.stderr_tail
    );

    drop(direct);
    assert!(
        !direct_workdir.exists(),
        "direct engine working_dir must be cleaned up on drop"
    );
}

#[tokio::test]
async fn sandbox_crash_recovery_reports_exit_and_cleans_workdir() {
    init_tracing();

    let sleeper_config = crash_target_config(SandboxMode::PerTab);

    // Part 1: Direct SandboxedEngineProcess hard kill + EngineExitReport + drop workdir cleanup.
    verify_direct_kill_and_drop_cleanup(&sleeper_config).await;

    // Part 2: EngineSupervisor crash containment, sandbox teardown, and clean respawn.
    let mut supervisor = EngineSupervisor::new(sleeper_config);
    let tab = tab_id(1);
    let first_engine_id = supervisor
        .spawn_for_tab(tab)
        .await
        .expect("spawn tab 1 engine");

    let first_pid = supervisor.engine(tab).expect("tab 1 engine present").pid();
    let first_workdir = supervisor
        .engine(tab)
        .expect("tab 1 engine present")
        .working_dir()
        .to_path_buf();
    assert!(first_workdir.exists());

    let (_stdin1, stdout1) = supervisor
        .take_ipc_channels(tab)
        .expect("take tab 1 IPC channels")
        .into_tokio()
        .expect("convert tab 1 pipes");
    let mut reader1 = BufReader::new(stdout1);
    wait_for_line(&mut reader1, "ready").await;

    force_kill_pid(first_pid);

    let crash_report = tokio::time::timeout(Duration::from_secs(5), supervisor.wait_exit(tab))
        .await
        .expect("supervisor wait_exit before timeout")
        .expect("supervisor wait_exit succeeds");

    assert_eq!(crash_report.engine_id, first_engine_id);
    assert!(crash_report.is_crash());
    #[cfg(unix)]
    assert_eq!(crash_report.signal, Some(9));
    assert!(
        crash_report
            .stderr_tail
            .contains("webcore-fatal-breadcrumb")
    );
    assert_eq!(supervisor.active_engine_count(), 0);
    assert!(
        !first_workdir.exists(),
        "supervisor must tear down crashed sandbox working_dir"
    );

    // Respawn a fresh sandboxed engine for the same tab and verify it works cleanly.
    let (prev, respawned_id) = supervisor
        .respawn_for_tab(tab)
        .await
        .expect("respawn succeeds");
    assert!(prev.is_none());
    assert_ne!(respawned_id, first_engine_id);

    let respawned_workdir = supervisor
        .engine(tab)
        .expect("respawned engine present")
        .working_dir()
        .to_path_buf();
    assert!(respawned_workdir.exists());
    assert_ne!(respawned_workdir, first_workdir);

    let (_stdin2, stdout2) = supervisor
        .take_ipc_channels(tab)
        .expect("take respawned IPC channels")
        .into_tokio()
        .expect("convert respawned pipes");
    let mut reader2 = BufReader::new(stdout2);
    wait_for_line(&mut reader2, "ready").await;

    let reports = supervisor
        .terminate_all()
        .await
        .expect("terminate_all succeeds");
    assert_eq!(reports.len(), 1);
    assert_eq!(supervisor.active_engine_count(), 0);
    assert!(
        !respawned_workdir.exists(),
        "respawned working_dir must be cleaned up on terminate_all"
    );
}

#[tokio::test]
async fn per_tab_mode_isolates_sibling_tab_from_crash() {
    init_tracing();

    let current_exe = std::env::current_exe().expect("test binary path");
    let echo_config = WebCoreSandboxConfig::builder(current_exe)
        .args(["--ignored", "--exact", "probe_ipc_echo", "--nocapture"])
        .env("MONEL_IPC_MODE", "sibling")
        .mode(SandboxMode::PerTab)
        .build();

    let mut supervisor = EngineSupervisor::new(echo_config);
    let tab1 = tab_id(1);
    let tab2 = tab_id(2);

    let id1 = supervisor.spawn_for_tab(tab1).await.expect("spawn tab 1");
    let id2 = supervisor.spawn_for_tab(tab2).await.expect("spawn tab 2");
    assert_ne!(id1, id2);
    assert_eq!(supervisor.active_engine_count(), 2);

    let pid1 = supervisor.engine(tab1).expect("tab 1").pid();
    let workdir1 = supervisor
        .engine(tab1)
        .expect("tab 1")
        .working_dir()
        .to_path_buf();
    let workdir2 = supervisor
        .engine(tab2)
        .expect("tab 2")
        .working_dir()
        .to_path_buf();
    assert_ne!(workdir1, workdir2);

    let (_stdin1, stdout1) = supervisor
        .take_ipc_channels(tab1)
        .expect("tab 1 IPC")
        .into_tokio()
        .expect("tab 1 tokio pipes");
    let (mut stdin2, stdout2) = supervisor
        .take_ipc_channels(tab2)
        .expect("tab 2 IPC")
        .into_tokio()
        .expect("tab 2 tokio pipes");

    let mut r1 = BufReader::new(stdout1);
    let mut r2 = BufReader::new(stdout2);
    wait_for_line(&mut r1, "ready").await;
    wait_for_line(&mut r2, "ready").await;

    // Kill tab 1 and confirm tab 2 continues serving IPC unaffected.
    force_kill_pid(pid1);
    let crash1 = supervisor.wait_exit(tab1).await.expect("wait tab 1 crash");
    assert!(crash1.is_crash());
    #[cfg(unix)]
    assert_eq!(crash1.signal, Some(9));
    assert!(!workdir1.exists());
    assert!(workdir2.exists());
    assert_eq!(supervisor.active_engine_count(), 1);

    stdin2
        .write_all(b"still-alive\n")
        .await
        .expect("write tab 2");
    stdin2.flush().await.expect("flush tab 2");
    wait_for_line(&mut r2, "ack:still-alive:sibling").await;

    drop(stdin2);
    let exit2 = supervisor.wait_exit(tab2).await.expect("tab 2 clean exit");
    assert!(exit2.status.success());
    assert!(!workdir2.exists());
}

#[tokio::test]
async fn shared_engine_mode_reuses_single_sandbox_and_respawns() {
    init_tracing();

    let config = crash_target_config(SandboxMode::SharedEngine);
    let mut supervisor = EngineSupervisor::new(config);
    let t1 = tab_id(1);
    let t2 = tab_id(2);

    let id1 = supervisor
        .spawn_for_tab(t1)
        .await
        .expect("spawn shared for tab 1");
    let id2 = supervisor
        .spawn_for_tab(t2)
        .await
        .expect("attach tab 2 to shared");
    assert_eq!(id1, id2);
    assert_eq!(supervisor.active_engine_count(), 1);

    let old_pid = supervisor.engine(t1).expect("shared engine").pid();
    let old_workdir = supervisor
        .engine(t1)
        .expect("shared engine")
        .working_dir()
        .to_path_buf();

    let (_stdin, stdout) = supervisor
        .take_ipc_channels(t1)
        .expect("take shared IPC channels")
        .into_tokio()
        .expect("convert shared pipes");
    let mut reader = BufReader::new(stdout);
    wait_for_line(&mut reader, "ready").await;

    force_kill_pid(old_pid);
    let crash = supervisor.wait_exit(t1).await.expect("shared engine crash");
    assert!(crash.is_crash());
    #[cfg(unix)]
    assert_eq!(crash.signal, Some(9));
    assert!(!old_workdir.exists());
    assert_eq!(supervisor.active_engine_count(), 0);

    let (_prev, new_id) = supervisor
        .respawn_for_tab(t1)
        .await
        .expect("respawn shared");
    assert_ne!(new_id, id1);
    assert_eq!(supervisor.active_engine_count(), 1);

    supervisor.terminate_all().await.expect("terminate shared");
    assert_eq!(supervisor.active_engine_count(), 0);
}

#[test]
#[ignore = "executed inside sandbox by stderr_drain_prevents_pipe_deadlock_and_bounds_tail"]
fn probe_verbose_stderr() {
    use std::io::Write;

    let mut stderr = std::io::stderr().lock();
    for _ in 0..4096 {
        writeln!(
            stderr,
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde"
        )
        .expect("write verbose stderr line");
    }
    writeln!(stderr, "TAIL-END-MARKER").expect("write marker");
    stderr.flush().expect("flush stderr");
}

#[tokio::test]
async fn stderr_drain_prevents_pipe_deadlock_and_bounds_tail() {
    init_tracing();

    // Write ~256 KiB to stderr (exceeding OS pipe buffers) without calling wait_exit first,
    // proving background draining prevents pipe deadlock on every platform.
    let current_exe = std::env::current_exe().expect("test binary path");
    let config = WebCoreSandboxConfig::builder(current_exe)
        .args([
            "--ignored",
            "--exact",
            "probe_verbose_stderr",
            "--nocapture",
        ])
        .stderr_tail_limit_bytes(512)
        .build();

    let mut engine = SandboxedEngineProcess::spawn(engine_id(60), &config)
        .await
        .expect("spawn verbose stderr child");

    let report = tokio::time::timeout(Duration::from_secs(10), engine.wait_exit())
        .await
        .expect("verbose child must not deadlock on stderr pipe")
        .expect("wait_exit succeeds");

    assert!(report.status.success(), "verbose child failed: {report}");
    assert!(
        report.stderr_tail.len() <= 512,
        "stderr tail exceeded limit: {} bytes",
        report.stderr_tail.len()
    );
    assert!(
        report.stderr_tail.contains("TAIL-END-MARKER"),
        "expected trailing marker in bounded tail, got: {:?}",
        report.stderr_tail
    );
}

#[cfg(unix)]
#[test]
fn sandbox_works_under_smol_runtime() {
    use futures_lite::io::{AsyncReadExt as _, AsyncWriteExt as _};

    init_tracing();

    smol::block_on(async {
        let config = WebCoreSandboxConfig::builder("/bin/sh")
            .args(["-c", "IFS= read -r msg; printf 'smol:%s\\n' \"$msg\""])
            .build();

        let mut engine = SandboxedEngineProcess::spawn(engine_id(70), &config)
            .await
            .expect("spawn under smol");
        let (mut stdin, mut stdout) = engine
            .take_ipc_channels()
            .expect("take smol IPC channels")
            .into_async_io()
            .expect("convert to smol async_io pipes");

        stdin.write_all(b"hello-smol\n").await.expect("write smol");
        stdin.flush().await.expect("flush smol");
        drop(stdin);

        let mut response = String::new();
        stdout
            .read_to_string(&mut response)
            .await
            .expect("read smol stdout");
        assert_eq!(response.trim(), "smol:hello-smol");

        let report = engine.wait_exit().await.expect("smol wait_exit");
        assert!(report.status.success(), "smol child failed: {report}");
    });
}
