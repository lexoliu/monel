#![forbid(unsafe_code)]
//! Headless CLI runner driving Monel's production dual-process architecture
//! (`SandboxedWebCoreBackend` -> `heel::Sandbox<DenyAll>` -> `MonelWebCore` +
//! Zenwave + Cherenkov `RenderRuntime`) for WPT, visual reftests, and local
//! browser benchmarks.

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use monel_engine::{SandboxedEngineConfig, SandboxedWebCoreBackend, discover_webcore_executable};
use monel_gpu_process::renderer::{PageTexture, RenderSize, readback_rgba8};
use monel_gpu_process::runtime::RenderRuntime;
use monel_gpu_process::scene::{ColorSpace, PixelFormat, SceneSubmission};
use monel_sandbox::WebCoreSandboxConfig;
use monel_waterui::surface::DrainedFrame;
use monel_waterui::{
    BackendEngineStatus, BackendEvent, BackendUpdate, JsEvalReply, MonelConfig, MonelEngineBackend,
    MonelEngineSink, SceneReplaySink,
};

enum LastRenderedFrame {
    Flat(SceneSubmission),
    RetainedLayers { scale: f32 },
}

struct Args {
    url: String,
    width: u32,
    height: u32,
    out_dir: Option<PathBuf>,
    timeout_ms: u64,
    eval_js: Option<String>,
    wait_js: Option<String>,
    dump_js: Option<String>,
    screenshot: Option<PathBuf>,
    render_frames: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut url: Option<String> = None;
    let mut width = 1280_u32;
    let mut height = 800_u32;
    let mut out_dir: Option<PathBuf> = None;
    let mut timeout_ms = 15_000_u64;
    let mut eval_js: Option<String> = None;
    let mut wait_js: Option<String> = None;
    let mut dump_js: Option<String> = None;
    let mut screenshot: Option<PathBuf> = None;
    let mut render_frames = false;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--url" => url = Some(it.next().ok_or("--url requires a value")?),
            "--size" => {
                let raw = it.next().ok_or("--size requires WxH")?;
                let (w, h) = raw
                    .split_once('x')
                    .ok_or_else(|| format!("invalid --size '{raw}' (expected WxH)"))?;
                width = w
                    .parse::<u32>()
                    .map_err(|e| format!("invalid width: {e}"))?;
                height = h
                    .parse::<u32>()
                    .map_err(|e| format!("invalid height: {e}"))?;
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(
                    it.next().ok_or("--out-dir requires a value")?,
                ));
            }
            "--timeout-ms" => {
                let raw = it.next().ok_or("--timeout-ms requires a value")?;
                timeout_ms = raw
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --timeout-ms: {e}"))?;
            }
            "--eval-js" => eval_js = Some(it.next().ok_or("--eval-js requires a value")?),
            "--wait-js" => wait_js = Some(it.next().ok_or("--wait-js requires a value")?),
            "--dump-js" => dump_js = Some(it.next().ok_or("--dump-js requires a value")?),
            "--screenshot" => {
                screenshot = Some(PathBuf::from(
                    it.next().ok_or("--screenshot requires a path")?,
                ));
                render_frames = true;
            }
            "--render-frames" => render_frames = true,
            other if !other.starts_with('-') && url.is_none() => url = Some(other.to_owned()),
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let url = url.ok_or("missing required --url")?;
    Ok(Args {
        url,
        width: width.max(1),
        height: height.max(1),
        out_dir,
        timeout_ms: timeout_ms.max(500),
        eval_js,
        wait_js,
        dump_js,
        screenshot,
        render_frames,
    })
}

fn locate_webcore() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("MONEL_WEBCORE_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Ok(pb);
        }
    }
    if let Ok(p) = discover_webcore_executable() {
        return Ok(p);
    }
    for candidate in [
        "build-webkit-linux/bin/MonelWebCore",
        "WebKit/WebKitBuild/Release/MonelWebCore",
        "WebKit/WebKitBuild/Release/bin/MonelWebCore",
    ] {
        let pb = PathBuf::from(candidate);
        if pb.is_file() {
            return Ok(pb);
        }
    }
    Err("MonelWebCore executable not found (set MONEL_WEBCORE_BIN)".to_owned())
}

fn decode_js_string(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2 {
        let inner = &trimmed[1..trimmed.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') | None => out.push('\\'),
                    Some('/') => out.push('/'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('b') => out.push('\u{0008}'),
                    Some('f') => out.push('\u{000C}'),
                    Some('u') => {
                        let hex: String = chars.by_ref().take(4).collect();
                        if let Ok(code) = u32::from_str_radix(&hex, 16)
                            && let Some(decoded) = char::from_u32(code)
                        {
                            out.push(decoded);
                        }
                    }
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else {
                out.push(ch);
            }
        }
        return out;
    }
    trimmed.to_owned()
}

fn is_js_truthy(raw: &str) -> bool {
    let t = raw.trim();
    !t.is_empty() && t != "false" && t != "null" && t != "undefined" && t != "0" && t != "\"\""
}

async fn eval_js_with_timeout(
    backend: &SandboxedWebCoreBackend,
    script: &str,
    timeout: Duration,
) -> Result<String, String> {
    let (reply, rx) = JsEvalReply::channel();
    backend.eval_js(script, reply);
    match tokio::time::timeout(timeout, rx.recv()).await {
        Ok(Ok(Ok(val))) => Ok(val),
        Ok(Ok(Err(err))) => Err(format!("JS error: {err}")),
        Ok(Err(_)) => Err("JS reply channel closed".to_owned()),
        Err(_) => Err("JS evaluation timed out".to_owned()),
    }
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("monel-runner: {err}");
            return ExitCode::from(2);
        }
    };

    let exe = match locate_webcore() {
        Ok(p) => p,
        Err(err) => {
            eprintln!("monel-runner: {err}");
            return ExitCode::from(2);
        }
    };

    if let Some(dir) = &args.out_dir {
        let _ = std::fs::create_dir_all(dir);
    }

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(err) => {
            eprintln!("monel-runner: tokio runtime error: {err}");
            return ExitCode::from(2);
        }
    };

    let code = rt.block_on(run_session(&args, &exe));
    ExitCode::from(code)
}

#[allow(clippy::too_many_lines)]
async fn run_session(args: &Args, exe: &Path) -> u8 {
    let deadline = Instant::now() + Duration::from_millis(args.timeout_ms);

    let mut sb_builder = WebCoreSandboxConfig::builder(exe);
    if let Some(dir) = exe.parent() {
        sb_builder = sb_builder.library_dir(dir);
        if let Some(parent) = dir.parent() {
            let lib_dir = parent.join("lib");
            if lib_dir.is_dir() {
                sb_builder = sb_builder.library_dir(lib_dir);
            }
        }
    }
    let sandbox = sb_builder.build();
    let engine_config = SandboxedEngineConfig::from_sandbox_config(sandbox)
        .initial_viewport(args.width, args.height, 1.0)
        .handshake_timeout(Duration::from_secs(15));

    let backend = SandboxedWebCoreBackend::new(engine_config);
    let (tx, rx) = async_channel::bounded(512);
    let scene_sink = SceneReplaySink::new();
    let sink = MonelEngineSink::new(tx, scene_sink.clone());

    if let Err(err) = backend.start(&MonelConfig::new(&args.url), sink) {
        eprintln!("monel-runner: failed to start backend: {err}");
        return 1;
    }

    let mut gpu: Option<Arc<RenderRuntime>> = if args.render_frames {
        match RenderRuntime::new() {
            Ok(g) => {
                let shared = Arc::new(g);
                scene_sink.attach_runtime(Arc::clone(&shared));
                Some(shared)
            }
            Err(err) => {
                eprintln!("monel-runner: failed to initialize Cherenkov GPU runtime: {err}");
                backend.shutdown();
                return 1;
            }
        }
    } else {
        None
    };

    let mut page_loaded = false;
    let mut eval_ran = false;
    let mut last_gen = 0_u64;
    let mut last_frame: Option<LastRenderedFrame> = None;
    let reusable_target: Option<PageTexture> = gpu.as_ref().and_then(|runtime| {
        let (Some(w), Some(h)) = (NonZeroU32::new(args.width), NonZeroU32::new(args.height)) else {
            return None;
        };
        Some(PageTexture::new(
            runtime.device(),
            RenderSize {
                width: w,
                height: h,
            },
            Some("monel-runner-target"),
        ))
    });
    let loop_started = Instant::now();
    let mut last_wait_js_check: Option<Instant> = None;

    // Wait for initial load or timeout.
    while Instant::now() < deadline {
        while let Ok(update) = rx.try_recv() {
            match update {
                BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(reason)) => {
                    eprintln!("monel-runner: engine crashed: {reason}");
                    backend.shutdown();
                    return 1;
                }
                BackendUpdate::Event(BackendEvent::Loaded { .. }) => {
                    page_loaded = true;
                }
                BackendUpdate::Event(BackendEvent::Error(err)) => {
                    eprintln!("monel-runner: navigation error: {err}");
                }
                _ => {}
            }
        }

        if let Some(runtime) = gpu.as_ref() {
            if let Some(drained) = scene_sink.drain_frame_into_runtime(
                runtime,
                &mut last_gen,
                (args.width, args.height),
            ) {
                match drained {
                    DrainedFrame::Flat(sub) => {
                        if let Some(target) = reusable_target.as_ref() {
                            let _ = runtime.render_with_color_space(
                                &sub,
                                target,
                                PixelFormat::Rgba8,
                                ColorSpace::Srgb,
                                1.0,
                                false,
                            );
                        }
                        last_frame = Some(LastRenderedFrame::Flat(sub));
                    }
                    DrainedFrame::RetainedLayers { scale } => {
                        if let Some(target) = reusable_target.as_ref() {
                            let _ = runtime.render_retained_layers(
                                target,
                                PixelFormat::Rgba8,
                                ColorSpace::Srgb,
                                scale,
                            );
                        }
                        last_frame = Some(LastRenderedFrame::RetainedLayers { scale });
                    }
                }
            }
        } else {
            scene_sink.discard_pending_resources();
        }

        if page_loaded {
            if let Some(script) = args.eval_js.as_deref()
                && !eval_ran
            {
                let rem = deadline.saturating_duration_since(Instant::now());
                let _ =
                    eval_js_with_timeout(&backend, script, rem.min(Duration::from_secs(3))).await;
                eval_ran = true;
            }
            if let Some(wait_script) = args.wait_js.as_deref() {
                let should_check = last_wait_js_check
                    .is_none_or(|prev| prev.elapsed() >= Duration::from_millis(200));
                if should_check {
                    last_wait_js_check = Some(Instant::now());
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    if let Ok(res) =
                        eval_js_with_timeout(&backend, wait_script, rem.min(Duration::from_secs(2)))
                            .await
                        && is_js_truthy(&res)
                    {
                        break;
                    }
                }
            } else {
                break;
            }
        }

        let poll_ms = if args.render_frames {
            16
        } else if loop_started.elapsed() < Duration::from_secs(2) {
            35
        } else {
            250
        };
        tokio::time::sleep(Duration::from_millis(poll_ms)).await;
    }

    // If page_loaded never fired (e.g. slow subresource), still try eval_js once before dump.
    if !eval_ran && let Some(script) = args.eval_js.as_deref() {
        let _ = eval_js_with_timeout(&backend, script, Duration::from_secs(2)).await;
    }

    if let Some(wait_script) = args.wait_js.as_deref() {
        let ready = eval_js_with_timeout(&backend, wait_script, Duration::from_secs(2))
            .await
            .is_ok_and(|r| is_js_truthy(&r));
        if !ready {
            eprintln!(
                "monel-runner: timed out waiting for --wait-js after {}ms",
                args.timeout_ms
            );
            backend.shutdown();
            return 124;
        }
    }

    if let Some(png_path) = args.screenshot.as_deref()
        && let Some(runtime) = gpu.as_ref()
    {
        if let Some(drained) =
            scene_sink.drain_frame_into_runtime(runtime, &mut last_gen, (args.width, args.height))
        {
            last_frame = Some(match drained {
                DrainedFrame::Flat(sub) => LastRenderedFrame::Flat(sub),
                DrainedFrame::RetainedLayers { scale } => {
                    LastRenderedFrame::RetainedLayers { scale }
                }
            });
        }
        if let Some(frame) = last_frame.as_ref()
            && let (Some(w), Some(h)) = (NonZeroU32::new(args.width), NonZeroU32::new(args.height))
        {
            let size = RenderSize {
                width: w,
                height: h,
            };
            let target = PageTexture::new(runtime.device(), size, Some("monel-runner-shot"));
            let rendered = match frame {
                LastRenderedFrame::Flat(sub) => runtime.render_with_color_space(
                    sub,
                    &target,
                    PixelFormat::Rgba8,
                    ColorSpace::Srgb,
                    1.0,
                    false,
                ),
                LastRenderedFrame::RetainedLayers { scale } => runtime.render_retained_layers(
                    &target,
                    PixelFormat::Rgba8,
                    ColorSpace::Srgb,
                    *scale,
                ),
            };
            if rendered.is_ok() {
                let rgba = readback_rgba8(runtime.device(), runtime.queue(), &target);
                write_png(png_path, args.width, args.height, &rgba);
            }
        }
    }

    let exit_code = if let Some(dump_script) = args.dump_js.as_deref() {
        match eval_js_with_timeout(&backend, dump_script, Duration::from_secs(5)).await {
            Ok(raw) => {
                println!("{}", decode_js_string(&raw));
                0
            }
            Err(err) => {
                eprintln!("monel-runner: --dump-js failed: {err}");
                1
            }
        }
    } else {
        0
    };

    if let Some(runtime) = gpu.take() {
        scene_sink.detach_runtime(&runtime);
    }

    backend.shutdown();
    exit_code
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) {
    let mut raw = Vec::with_capacity((width as usize * 4 + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0);
        let row = &rgba[y * width as usize * 4..(y + 1) * width as usize * 4];
        raw.extend_from_slice(row);
    }
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut pos = 0;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65535);
        zlib.push(u8::from(pos + len == raw.len()));
        let l16 = u16::try_from(len).expect("zlib block len clamped to u16::MAX");
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut png = Vec::new();
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_png_chunk(&mut png, *b"IHDR", &ihdr);
    push_png_chunk(&mut png, *b"IDAT", &zlib);
    push_png_chunk(&mut png, *b"IEND", &[]);
    let _ = std::fs::write(path, png);
}

fn push_png_chunk(out: &mut Vec<u8>, tag: [u8; 4], data: &[u8]) {
    let len_u32 = u32::try_from(data.len()).expect("PNG chunk fits in u32");
    out.extend_from_slice(&len_u32.to_be_bytes());
    out.extend_from_slice(&tag);
    out.extend_from_slice(data);
    let mut crc_buf = Vec::with_capacity(4 + data.len());
    crc_buf.extend_from_slice(&tag);
    crc_buf.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_buf).to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}
