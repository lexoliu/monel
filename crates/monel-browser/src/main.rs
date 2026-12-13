#![forbid(unsafe_code)]

use std::env;
#[cfg(any(target_os = "linux", test))]
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::Parser;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use url::Url;

const DEFAULT_URL: &str = "https://github.com/lexoliu/monel";

#[derive(Debug, Parser)]
#[command(
    name = "monel",
    about = "Build and launch the Monel browser against isolated WebKit auxiliary processes"
)]
struct Cli {
    #[arg(
        default_value = DEFAULT_URL,
        help = "Target URL to load (defaults to https://github.com/lexoliu/monel)."
    )]
    url: String,

    #[arg(
        long,
        help = "Force CMake reconfigure and incremental Ninja build before launch."
    )]
    rebuild: bool,

    #[arg(
        long,
        help = "Build the auxiliary WebKit engine binaries and exit without launching."
    )]
    build_only: bool,

    #[arg(
        long,
        default_value = "1280x800",
        help = "Viewport dimensions WxH forwarded to the Linux runner."
    )]
    size: String,

    #[arg(
        long,
        default_value = "1.0",
        help = "Device scale factor forwarded to the Linux runner."
    )]
    scale: String,

    #[arg(
        long,
        default_value = "/tmp/monel-frames",
        help = "Output directory for rendered frames and snapshots on Linux."
    )]
    out_dir: PathBuf,

    #[arg(
        long,
        default_value_t = 3,
        help = "Number of rendered frames to capture when no --step actions are given."
    )]
    frames: u32,

    #[arg(
        long,
        default_value_t = 30_000,
        help = "Per-action or load timeout in milliseconds forwarded to the Linux runner."
    )]
    timeout_ms: u32,

    #[arg(
        long = "step",
        value_name = "ACTION",
        help = "Ordered interactive step forwarded to MonelLinuxRunner (repeatable)."
    )]
    steps: Vec<String>,
}

fn main() -> ExitCode {
    init_tracing();

    let cli = Cli::parse();
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            error!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

fn run(cli: &Cli) -> Result<(), String> {
    let url = normalize_url(&cli.url)?;
    validate_size(&cli.size)?;
    validate_scale(&cli.scale)?;

    let root = find_repo_root()?;
    preflight_checks(&root)?;
    launch_platform(&root, cli, &url)
}

fn normalize_url(raw: &str) -> Result<Url, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("URL must not be empty".to_owned());
    }

    let candidate = if trimmed.contains("://") || trimmed.starts_with("about:") {
        trimmed.to_owned()
    } else {
        format!("https://{trimmed}")
    };

    let parsed = Url::parse(&candidate).map_err(|err| format!("Invalid URL '{trimmed}': {err}"))?;

    match parsed.scheme() {
        "http" | "https" => {
            if !parsed.has_host() {
                return Err(format!("URL '{parsed}' must include a valid host"));
            }
        }
        "file" | "about" => {}
        scheme => {
            return Err(format!(
                "Unsupported URL scheme '{scheme}' in '{parsed}' (expected http, https, file, or about)"
            ));
        }
    }

    Ok(parsed)
}

fn validate_size(size: &str) -> Result<(), String> {
    let Some((width_str, height_str)) = size.split_once(['x', 'X']) else {
        return Err(format!(
            "Invalid --size '{size}': expected WxH (for example 1280x800)"
        ));
    };
    let width: u32 = width_str
        .parse()
        .map_err(|_| format!("Invalid width in --size '{size}'"))?;
    let height: u32 = height_str
        .parse()
        .map_err(|_| format!("Invalid height in --size '{size}'"))?;
    if width == 0 || height == 0 {
        return Err(format!(
            "Viewport dimensions in --size '{size}' must be positive"
        ));
    }
    Ok(())
}

fn validate_scale(scale: &str) -> Result<(), String> {
    let parsed: f32 = scale
        .parse()
        .map_err(|_| format!("Invalid --scale '{scale}': expected a positive number"))?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err(format!(
            "Scale factor '{scale}' must be finite and greater than zero"
        ));
    }
    Ok(())
}

fn is_repo_root(dir: &Path) -> bool {
    dir.join("Cargo.toml").is_file()
        && dir.join("pins").join("WaterKit.lock").is_file()
        && dir.join("pins").join("WaterUI.lock").is_file()
}

fn find_repo_root() -> Result<PathBuf, String> {
    if let Ok(cwd) = env::current_dir() {
        for ancestor in cwd.ancestors() {
            if is_repo_root(ancestor) {
                return Ok(ancestor.to_path_buf());
            }
        }
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for ancestor in manifest_dir.ancestors() {
        if is_repo_root(ancestor) {
            return Ok(ancestor.to_path_buf());
        }
    }

    Err("Could not locate Monel repository root (expected Cargo.toml, pins/WaterKit.lock, and pins/WaterUI.lock)".to_owned())
}

fn preflight_checks(root: &Path) -> Result<(), String> {
    let webkit_cmake = root.join("WebKit").join("CMakeLists.txt");
    if !webkit_cmake.is_file() {
        return Err(format!(
            "WebKit submodule is missing at '{}'. Initialize it with: git submodule update --init --depth 1 WebKit third_party/hstspreload",
            webkit_cmake.display()
        ));
    }

    Ok(())
}

fn read_rust_toolchain_channel(root: &Path) -> Result<String, String> {
    if let Ok(explicit) = env::var("MONEL_RUST_TOOLCHAIN") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }

    let toolchain_file = root.join("rust-toolchain.toml");
    let contents = fs::read_to_string(&toolchain_file).map_err(|err| {
        format!(
            "Failed to read Rust toolchain pin at '{}': {err}",
            toolchain_file.display()
        )
    })?;
    parse_rust_toolchain_channel(&contents).ok_or_else(|| {
        format!(
            "Could not parse toolchain channel from '{}'",
            toolchain_file.display()
        )
    })
}

fn parse_rust_toolchain_channel(contents: &str) -> Option<String> {
    for line in contents.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("channel") else {
            continue;
        };
        let rest = rest.trim_start();
        let Some(rest) = rest.strip_prefix('=') else {
            continue;
        };
        let rest = rest.trim();
        if let Some(quoted) = rest.strip_prefix('"')
            && let Some(end) = quoted.find('"')
        {
            let value = quoted[..end].trim();
            if !value.is_empty() {
                return Some(value.to_owned());
            }
        }
    }
    None
}

fn rust_toolchain_matches_channel(cached: &str, channel: &str) -> bool {
    cached == channel || cached.starts_with(&format!("{channel}-"))
}

fn cmake_cache_has_mismatched_rust_toolchain(build_dir: &Path, channel: &str) -> bool {
    let cache_path = build_dir.join("CMakeCache.txt");
    let Ok(contents) = fs::read_to_string(cache_path) else {
        return false;
    };
    for line in contents.lines() {
        if let Some(value) = line.strip_prefix("Rust_TOOLCHAIN:STRING=") {
            return !rust_toolchain_matches_channel(value.trim(), channel);
        }
    }
    false
}

fn is_stow_shim_value(value: &str) -> bool {
    value.contains("stow-cc-launcher")
        || value.contains("stow-cc")
        || value.contains("stow-cxx")
        || value.contains("stow-rustc-wrapper")
        || value.contains("/stow/shims/")
        || value.contains("\\stow\\shims\\")
}

fn is_stow_compiler_path(value: &str) -> bool {
    value.contains("/stow/") || value.contains("\\stow\\")
}

fn should_strip_build_env_var(key: &str, value: &str) -> bool {
    if key.starts_with("STOW_") {
        return true;
    }
    if key == "COMPILER_PATH" {
        return is_stow_compiler_path(value);
    }
    let is_compiler_or_wrapper = matches!(
        key,
        "CMAKE_C_COMPILER_LAUNCHER"
            | "CMAKE_CXX_COMPILER_LAUNCHER"
            | "RUSTC_WRAPPER"
            | "CARGO_BUILD_RUSTC_WRAPPER"
            | "CC"
            | "CXX"
    ) || key.starts_with("CC_")
        || key.starts_with("CXX_")
        || key.starts_with("CARGO_TARGET_");

    is_compiler_or_wrapper && is_stow_shim_value(value)
}

fn sanitize_build_tool_env(command: &mut Command) {
    for (key, value) in env::vars_os() {
        let key_str = key.to_string_lossy();
        let value_str = value.to_string_lossy();
        if should_strip_build_env_var(&key_str, &value_str) {
            command.env_remove(&key);
        }
    }
}

fn detect_stale_stow_cmake_cache_vars(build_dir: &Path) -> Vec<&'static str> {
    let cache_path = build_dir.join("CMakeCache.txt");
    let Ok(contents) = fs::read_to_string(cache_path) else {
        return Vec::new();
    };
    detect_stale_stow_cmake_cache_vars_in_contents(&contents)
}

fn detect_stale_stow_cmake_cache_vars_in_contents(contents: &str) -> Vec<&'static str> {
    let mut vars = Vec::new();
    for line in contents.lines() {
        let Some((lhs, rhs)) = line.split_once('=') else {
            continue;
        };
        let key = lhs.split(':').next().unwrap_or("");
        if !is_stow_shim_value(rhs.trim()) {
            continue;
        }
        let canonical = match key {
            "CMAKE_C_COMPILER_LAUNCHER" => Some("CMAKE_C_COMPILER_LAUNCHER"),
            "CMAKE_CXX_COMPILER_LAUNCHER" => Some("CMAKE_CXX_COMPILER_LAUNCHER"),
            "CMAKE_C_COMPILER" => Some("CMAKE_C_COMPILER"),
            "CMAKE_CXX_COMPILER" => Some("CMAKE_CXX_COMPILER"),
            _ => None,
        };
        if let Some(name) = canonical
            && !vars.contains(&name)
        {
            vars.push(name);
        }
    }
    vars
}

fn build_inputs_newer_than(root: &Path, artifact: &Path) -> bool {
    let Ok(artifact_mtime) = fs::metadata(artifact).and_then(|meta| meta.modified()) else {
        return true;
    };
    let watched_inputs = [
        root.join("Cargo.toml"),
        root.join("Cargo.lock"),
        root.join("cmake").join("MonelRust.cmake"),
        root.join("cmake").join("MonelCxxBridge.cmake"),
    ];
    watched_inputs.iter().any(|input| {
        fs::metadata(input)
            .and_then(|meta| meta.modified())
            .is_ok_and(|mtime| mtime > artifact_mtime)
    })
}

#[cfg(any(target_os = "macos", test))]
fn macos_minibrowser_executable(build_dir: &Path) -> PathBuf {
    build_dir
        .join("MiniBrowser.app")
        .join("Contents")
        .join("MacOS")
        .join("MiniBrowser")
}

fn apply_cmake_rust_toolchain_args(
    cmake: &mut Command,
    rust_toolchain: &str,
    stale_stow_vars: &[&str],
) {
    cmake.args([
        format!("-DRust_TOOLCHAIN={rust_toolchain}"),
        "-URust_COMPILER_CACHED".to_owned(),
        "-URust_CARGO_CACHED".to_owned(),
        "-UCORROSION_TOOLS_RUSTC".to_owned(),
        "-UCORROSION_TOOLS_CARGO".to_owned(),
    ]);
    for var in stale_stow_vars {
        cmake.arg(format!("-U{var}"));
    }
}

fn run_checked(command: &mut Command, label: &str) -> Result<(), String> {
    info!("Running {label}");
    let status = command
        .status()
        .map_err(|err| format!("Failed to start {label}: {err}"))?;
    if !status.success() {
        return Err(format!("{label} exited with status {status}"));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn tool_on_path(binary: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| dir.join(binary).is_file())
}

#[cfg(target_os = "linux")]
fn launch_platform(root: &Path, cli: &Cli, url: &Url) -> Result<(), String> {
    let build_dir = root.join("build-webkit-linux");
    let bin_dir = build_dir.join("bin");
    let required_binaries = [
        "MonelLinuxRunner",
        "WebKitWebProcess",
        "WebKitNetworkProcess",
        "WebKitGPUProcess",
    ];

    let runner = bin_dir.join("MonelLinuxRunner");
    let rust_toolchain = read_rust_toolchain_channel(root)?;
    let missing_binary = required_binaries
        .iter()
        .any(|name| !bin_dir.join(name).is_file());
    let mismatched_toolchain = cmake_cache_has_mismatched_rust_toolchain(&build_dir, &rust_toolchain);
    let stale_stow_vars = detect_stale_stow_cmake_cache_vars(&build_dir);
    let needs_configure = cli.rebuild
        || !build_dir.join("build.ninja").is_file()
        || mismatched_toolchain
        || !stale_stow_vars.is_empty();
    let needs_build = cli.rebuild
        || needs_configure
        || missing_binary
        || build_inputs_newer_than(root, &runner);

    if needs_configure {
        let mut cmake = Command::new("cmake");
        sanitize_build_tool_env(&mut cmake);
        cmake
            .current_dir(root)
            .arg("-S")
            .arg(root.join("WebKit"))
            .arg("-B")
            .arg(&build_dir)
            .args([
                "-G",
                "Ninja",
                "-DPORT=Monel",
                "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
                "-DDEVELOPER_MODE=ON",
            ]);
        apply_cmake_rust_toolchain_args(&mut cmake, &rust_toolchain, &stale_stow_vars);
        if env::var_os("CC").is_none()
            && env::var_os("CXX").is_none()
            && tool_on_path("clang")
            && tool_on_path("clang++")
        {
            cmake.args(["-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++"]);
        }
        if tool_on_path("ld.lld") {
            cmake.arg("-DUSE_LD_LLD=ON");
        }
        run_checked(&mut cmake, "CMake configure for Linux WebKit")?;
    }

    if needs_build {
        let mut ninja = Command::new("ninja");
        sanitize_build_tool_env(&mut ninja);
        ninja.arg("-C").arg(&build_dir).args(required_binaries);
        run_checked(&mut ninja, "Ninja build for Linux WebKit")?;
    }

    if cli.build_only {
        return Ok(());
    }

    let runner = bin_dir.join("MonelLinuxRunner");
    if !runner.is_file() {
        return Err(format!(
            "MonelLinuxRunner binary missing at '{}' after build",
            runner.display()
        ));
    }

    let mut cmd = Command::new(&runner);
    cmd.args(build_linux_runner_args(cli, url));
    if env::var_os("WEBKIT_EXEC_PATH").is_none() {
        cmd.env("WEBKIT_EXEC_PATH", &bin_dir);
    }
    if env::var_os("WGPU_BACKEND").is_none() {
        cmd.env("WGPU_BACKEND", "vulkan");
    }
    run_checked(&mut cmd, "MonelLinuxRunner")
}

#[cfg(any(target_os = "linux", test))]
fn build_linux_runner_args(cli: &Cli, url: &Url) -> Vec<OsString> {
    let mut args: Vec<OsString> = vec![
        "--url".into(),
        url.as_str().into(),
        "--size".into(),
        cli.size.as_str().into(),
        "--scale".into(),
        cli.scale.as_str().into(),
        "--out-dir".into(),
        cli.out_dir.as_os_str().to_os_string(),
        "--frames".into(),
        cli.frames.to_string().into(),
        "--timeout-ms".into(),
        cli.timeout_ms.to_string().into(),
    ];
    for step in &cli.steps {
        args.push("--step".into());
        args.push(step.into());
    }
    args
}

#[cfg(target_os = "macos")]
fn launch_platform(root: &Path, cli: &Cli, url: &Url) -> Result<(), String> {
    let build_dir = root.join("WebKit").join("WebKitBuild").join("Release");
    let mini_browser_bin = macos_minibrowser_executable(&build_dir);
    let run_script = root
        .join("WebKit")
        .join("Tools")
        .join("Scripts")
        .join("run-minibrowser");

    if !run_script.is_file() {
        return Err(format!(
            "macOS launcher script missing at '{}'",
            run_script.display()
        ));
    }

    let rust_toolchain = read_rust_toolchain_channel(root)?;
    let mismatched_toolchain = cmake_cache_has_mismatched_rust_toolchain(&build_dir, &rust_toolchain);
    let stale_stow_vars = detect_stale_stow_cmake_cache_vars(&build_dir);
    let needs_configure = cli.rebuild
        || !build_dir.join("build.ninja").is_file()
        || mismatched_toolchain
        || !stale_stow_vars.is_empty();
    let needs_build = cli.rebuild
        || needs_configure
        || !mini_browser_bin.is_file()
        || build_inputs_newer_than(root, &mini_browser_bin);

    if needs_configure {
        let mut cmake = Command::new("cmake");
        sanitize_build_tool_env(&mut cmake);
        cmake
            .current_dir(root)
            .arg("-S")
            .arg(root.join("WebKit"))
            .arg("-B")
            .arg(&build_dir)
            .args([
                "-G",
                "Ninja",
                "-DPORT=Monel",
                "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
            ]);
        apply_cmake_rust_toolchain_args(&mut cmake, &rust_toolchain, &stale_stow_vars);
        run_checked(&mut cmake, "CMake configure for macOS WebKit")?;
    }

    if needs_build {
        let mut ninja = Command::new("ninja");
        sanitize_build_tool_env(&mut ninja);
        ninja.arg("-C").arg(&build_dir);
        run_checked(&mut ninja, "Ninja build for macOS WebKit")?;
    }

    if cli.build_only {
        return Ok(());
    }

    if !mini_browser_bin.is_file() {
        return Err(format!(
            "MiniBrowser executable missing at '{}' after build",
            mini_browser_bin.display()
        ));
    }

    let mut cmd = Command::new(&run_script);
    cmd.current_dir(root).arg("--release").arg(url.as_str());
    run_checked(&mut cmd, "run-minibrowser")
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn launch_platform(_root: &Path, _cli: &Cli, _url: &Url) -> Result<(), String> {
    Err("monel-browser launcher currently supports Linux and macOS targets only".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn url_normalization_accepts_full_urls_and_prepends_https() {
        let full = normalize_url("https://github.com/lexoliu/monel").expect("valid https url");
        assert_eq!(full.as_str(), "https://github.com/lexoliu/monel");

        let bare = normalize_url("example.com/docs?q=1").expect("bare host should prepend https");
        assert_eq!(bare.as_str(), "https://example.com/docs?q=1");

        let about = normalize_url("about:blank").expect("about:blank should be accepted");
        assert_eq!(about.as_str(), "about:blank");
    }

    #[test]
    fn url_normalization_rejects_empty_or_malformed_urls() {
        assert!(normalize_url("").is_err());
        assert!(normalize_url("   ").is_err());
        assert!(normalize_url("ftp://example.com").is_err());
        assert!(normalize_url("https://").is_err());
        assert!(normalize_url("not a valid url with spaces").is_err());
    }

    #[test]
    fn cli_parses_defaults_and_repeatable_steps() {
        let defaults = Cli::try_parse_from(["monel"]).expect("default CLI args should parse");
        assert_eq!(defaults.url, DEFAULT_URL);
        assert_eq!(defaults.size, "1280x800");
        assert_eq!(defaults.scale, "1.0");
        assert_eq!(defaults.out_dir, PathBuf::from("/tmp/monel-frames"));
        assert_eq!(defaults.frames, 3);
        assert_eq!(defaults.timeout_ms, 30_000);
        assert!(!defaults.rebuild);
        assert!(!defaults.build_only);
        assert_eq!(defaults.steps, Vec::<String>::new());

        let custom = Cli::try_parse_from([
            "monel",
            "https://example.com",
            "--rebuild",
            "--size",
            "1440x900",
            "--step",
            "wait:500",
            "--step",
            "snapshot:home",
        ])
        .expect("custom CLI args should parse");
        assert_eq!(custom.url, "https://example.com");
        assert!(custom.rebuild);
        assert_eq!(custom.size, "1440x900");
        assert_eq!(custom.steps, vec!["wait:500", "snapshot:home"]);
    }

    #[test]
    fn linux_runner_args_forward_size_scale_frames_timeout_and_steps() {
        let cli = Cli::try_parse_from([
            "monel",
            "https://example.com/app",
            "--size",
            "1024x768",
            "--scale",
            "2.0",
            "--out-dir",
            "/tmp/custom-out",
            "--frames",
            "5",
            "--timeout-ms",
            "45000",
            "--step",
            "click:100,200",
            "--step",
            "snapshot:after",
        ])
        .expect("CLI should parse");
        let url = normalize_url(&cli.url).expect("valid URL");
        let forwarded = build_linux_runner_args(&cli, &url);
        let strings: Vec<String> = forwarded
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();

        assert_eq!(
            strings,
            vec![
                "--url",
                "https://example.com/app",
                "--size",
                "1024x768",
                "--scale",
                "2.0",
                "--out-dir",
                "/tmp/custom-out",
                "--frames",
                "5",
                "--timeout-ms",
                "45000",
                "--step",
                "click:100,200",
                "--step",
                "snapshot:after",
            ]
        );
    }

    #[test]
    fn repo_root_and_preflight_validation_checks_required_files() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let sandbox = env::temp_dir().join(format!("monel-browser-test-{unique}"));
        let root = sandbox.join("monel");
        fs::create_dir_all(root.join("pins")).expect("create pins");
        fs::write(root.join("Cargo.toml"), "[workspace]\n").expect("write Cargo.toml");
        fs::write(root.join("pins/WaterKit.lock"), "commit=abc\n").expect("write WaterKit.lock");
        fs::write(root.join("pins/WaterUI.lock"), "commit=def\n").expect("write WaterUI.lock");

        assert!(is_repo_root(&root));
        assert!(preflight_checks(&root).is_err());

        fs::create_dir_all(root.join("WebKit")).expect("create WebKit");
        fs::write(root.join("WebKit/CMakeLists.txt"), "# cmake\n").expect("write CMakeLists.txt");

        preflight_checks(&root).expect("preflight should pass when WebKit exists");
        let _ = fs::remove_dir_all(&sandbox);
    }

    #[test]
    fn rust_toolchain_channel_parsing_and_cache_mismatch_detection() {
        let parsed = parse_rust_toolchain_channel(
            "[toolchain]\nchannel = \"stable\"\ncomponents = [\"clippy\"]\n",
        );
        assert_eq!(parsed.as_deref(), Some("stable"));
        assert_eq!(parse_rust_toolchain_channel("[toolchain]\nprofile = \"minimal\"\n"), None);

        assert!(rust_toolchain_matches_channel("stable", "stable"));
        assert!(rust_toolchain_matches_channel(
            "stable-aarch64-apple-darwin",
            "stable"
        ));
        assert!(!rust_toolchain_matches_channel(
            "nightly-2026-07-20-aarch64-apple-darwin",
            "stable"
        ));

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let build_dir = env::temp_dir().join(format!("monel-cmake-cache-test-{unique}"));
        fs::create_dir_all(&build_dir).expect("create build dir");
        assert!(!cmake_cache_has_mismatched_rust_toolchain(
            &build_dir, "stable"
        ));

        fs::write(
            build_dir.join("CMakeCache.txt"),
            "Rust_TOOLCHAIN:STRING=nightly-2026-07-20-aarch64-apple-darwin\n",
        )
        .expect("write stale cache");
        assert!(cmake_cache_has_mismatched_rust_toolchain(
            &build_dir, "stable"
        ));

        fs::write(
            build_dir.join("CMakeCache.txt"),
            "Rust_TOOLCHAIN:STRING=stable-aarch64-apple-darwin\n",
        )
        .expect("write matching cache");
        assert!(!cmake_cache_has_mismatched_rust_toolchain(
            &build_dir, "stable"
        ));

        let _ = fs::remove_dir_all(&build_dir);
    }

    #[test]
    fn stow_env_sanitization_and_stale_cmake_cache_detection() {
        assert!(should_strip_build_env_var(
            "CMAKE_CXX_COMPILER_LAUNCHER",
            "/Users/lexoliu/.cargo/stow/shims/e23824dda33649d7/stow-cc-launcher"
        ));
        assert!(should_strip_build_env_var(
            "CC_aarch64_apple_darwin",
            "/Users/lexoliu/.cargo/stow/shims/e23824dda33649d7/stow-cc"
        ));
        assert!(should_strip_build_env_var(
            "RUSTC_WRAPPER",
            "/Users/lexoliu/.cargo/stow/shims/e23824dda33649d7/stow-rustc-wrapper"
        ));
        assert!(should_strip_build_env_var("STOW_SESSION_ID", "abc"));
        assert!(should_strip_build_env_var(
            "COMPILER_PATH",
            "/home/ubuntu/.local/share/stow/tools/mold/bin"
        ));

        assert!(!should_strip_build_env_var(
            "CMAKE_CXX_COMPILER_LAUNCHER",
            "/opt/homebrew/bin/ccache"
        ));
        assert!(!should_strip_build_env_var("CC", "clang"));
        assert!(!should_strip_build_env_var("PATH", "/usr/bin:/bin"));

        let poisoned = "\
CMAKE_C_COMPILER:FILEPATH=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang
CMAKE_C_COMPILER_LAUNCHER:STRING=/Users/lexoliu/.cargo/stow/shims/e23824dda33649d7/stow-cc-launcher
CMAKE_CXX_COMPILER_LAUNCHER:STRING=/Users/lexoliu/.cargo/stow/shims/e23824dda33649d7/stow-cc-launcher
";
        let detected = detect_stale_stow_cmake_cache_vars_in_contents(poisoned);
        assert_eq!(
            detected,
            vec!["CMAKE_C_COMPILER_LAUNCHER", "CMAKE_CXX_COMPILER_LAUNCHER"]
        );

        let clean = "\
CMAKE_C_COMPILER_LAUNCHER:STRING=/opt/homebrew/bin/ccache
CMAKE_CXX_COMPILER_LAUNCHER:STRING=/opt/homebrew/bin/ccache
";
        assert_eq!(
            detect_stale_stow_cmake_cache_vars_in_contents(clean),
            Vec::<&str>::new()
        );
    }

    #[test]
    fn macos_minibrowser_bundle_dir_without_executable_still_requires_build() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let build_dir = env::temp_dir().join(format!("monel-minibrowser-test-{unique}"));
        fs::create_dir_all(
            build_dir
                .join("MiniBrowser.app")
                .join("Contents")
                .join("Resources"),
        )
        .expect("create configure-time bundle resources dir");

        let executable = macos_minibrowser_executable(&build_dir);
        assert!(!executable.is_file());

        fs::create_dir_all(executable.parent().expect("MacOS dir")).expect("create MacOS dir");
        fs::write(&executable, b"stub").expect("write executable");
        assert!(executable.is_file());

        let _ = fs::remove_dir_all(&build_dir);
    }
}
