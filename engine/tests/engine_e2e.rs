#![forbid(unsafe_code)]
//! Real end-to-end integration tests for `monel-engine` running both a self-reexec
//! mock `MonelWebCore` probe AND the real C++23 `MonelWebCore` daemon inside a
//! REAL `heel::Sandbox` (`DenyAll`).
//!
//! Built with `harness = false` so the self-reexec child mode owns `stdin`/`stdout`
//! exclusively for binary length-prefixed `MessagePack` IPC with zero `libtest`
//! stdout pollution.

use std::io::{ErrorKind, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_channel::Receiver;
use monel_engine::{SandboxedEngineConfig, SandboxedWebCoreBackend, discover_webcore_executable};
use monel_ipc::draw::{ColorF32, DrawOp, PositionedGlyph, RectF64};
use monel_ipc::{
    CursorKind, EngineToHost, FrameReader, FrameWriter, HostToEngine, ImagePixelFormat,
    MAX_MESSAGE_BYTES, PROTOCOL_VERSION,
};
use monel_sandbox::WebCoreSandboxConfig;
use monel_waterui::{
    BackendEngineStatus, BackendEvent, BackendUpdate, JsEvalReply, MonelConfig, MonelEngineBackend,
    MonelEngineSink, MonelError, MonelInputEvent, MonelPointerButton, SceneReplaySink,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tracing_subscriber::prelude::*;

const PROBE_FLAG: &str = "--monel-mock-webcore-probe";
const PROBE_MODE_ENV: &str = "MONEL_E2E_PROBE_MODE";
const PROBE_DIRECT_ADDR_ENV: &str = "MONEL_E2E_DIRECT_ADDR";

// Use the sandbox's structured exit report to distinguish a clean exit from
// an engine that happened to disappear because the host killed it.
#[derive(Debug, Default)]
struct ProbeExit {
    pid: u64,
    code: Option<i64>,
}

impl tracing::field::Visit for ProbeExit {
    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        if field.name() == "pid" {
            self.pid = value;
        }
    }

    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
        if field.name() == "exit_code" {
            self.code = Some(value);
        }
    }

    fn record_debug(&mut self, _: &tracing::field::Field, _: &dyn std::fmt::Debug) {}
}

struct ExitMonitor(async_channel::Sender<ProbeExit>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for ExitMonitor {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        if event.metadata().target() == "monel_sandbox::process"
            && event.metadata().fields().field("exit_code").is_some()
        {
            let mut report = ProbeExit::default();
            event.record(&mut report);
            let _ = self.0.try_send(report);
        }
    }
}

type E2eTestCase = (
    &'static str,
    fn(&tokio::runtime::Runtime, &Receiver<ProbeExit>),
);

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|arg| arg == PROBE_FLAG) {
        run_mock_webcore_probe();
        return;
    }

    let (exit_tx, exit_rx) = async_channel::unbounded();
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer().with_filter(tracing::level_filters::LevelFilter::WARN),
        )
        .with(ExitMonitor(exit_tx))
        .init();

    let filter = args
        .iter()
        .skip(1)
        .find(|arg| !arg.starts_with('-'))
        .cloned();

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("build test tokio runtime");

    let tests: &[E2eTestCase] = &[
        (
            "graceful_shutdown_restart_and_replacement",
            test_graceful_shutdown,
        ),
        ("stuck_shutdown_is_bounded", |rt, exits| {
            rt.block_on(test_stuck_shutdown(exits));
        }),
        (
            "sandboxed_round_trip_network_broker_and_scene_delivery",
            |rt, _| rt.block_on(test_sandboxed_round_trip_network_broker_and_scene_delivery()),
        ),
        (
            "negative_ipc_oversized_frame_is_rejected_and_tears_down_sandbox",
            |rt, _| rt.block_on(test_negative_ipc_oversized_frame_rejected()),
        ),
        (
            "negative_ipc_malformed_draw_ops_rejected_and_tears_down_sandbox",
            |rt, _| rt.block_on(test_negative_ipc_malformed_draw_ops_rejected()),
        ),
        (
            "crash_recovery_revokes_leases_reports_stderr_and_respawns_clean_sandbox",
            |rt, _| rt.block_on(test_crash_recovery_revokes_leases_and_respawns()),
        ),
        (
            "real_webcore_daemon_inside_heel_sandbox_renders_proxied_http_page",
            |rt, exits| rt.block_on(test_real_webcore_daemon_inside_heel_sandbox(exits)),
        ),
        ("real_webcore_favicon_png_raster_path", |rt, exits| {
            rt.block_on(test_real_webcore_favicon_png_raster_path(exits));
        }),
    ];

    let mut passed = 0_usize;
    for &(name, test_fn) in tests {
        if let Some(ref f) = filter
            && !name.contains(f.as_str())
        {
            continue;
        }
        eprintln!("running test {name} ...");
        test_fn(&runtime, &exit_rx);
        eprintln!("test {name} ... ok");
        passed += 1;
    }
    eprintln!("engine_e2e: {passed} passed, 0 failed");
}

// ============================================================================
// Self-reexec mock MonelWebCore child running INSIDE a real heel::Sandbox
// ============================================================================

struct ProbeState {
    page_id: u64,
    width: u32,
    height: u32,
    scale: f32,
    generation: u64,
    next_fetch_id: u64,
    resources_registered: bool,
    last_title: String,
    lease_counter: u64,
}

fn run_mock_webcore_probe() {
    let mode = std::env::var(PROBE_MODE_ENV).unwrap_or_else(|_| "normal".to_owned());
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = FrameReader::new(stdin.lock());
    let mut writer = FrameWriter::new(stdout.lock());

    let hello = reader
        .read_frame::<HostToEngine>()
        .expect("probe read Hello");
    assert!(matches!(hello.payload, HostToEngine::Hello { .. }));
    writer
        .send(EngineToHost::Ready {
            protocol_version: PROTOCOL_VERSION,
            engine_name: "mock-monel-webcore".to_owned(),
        })
        .expect("probe send Ready");

    let (page_id, width, height, scale) = loop {
        let frame = reader
            .read_frame::<HostToEngine>()
            .expect("probe read CreatePage");
        match frame.payload {
            HostToEngine::MediaCapabilities { .. } => {}
            HostToEngine::CreatePage {
                page_id,
                width,
                height,
                scale,
            } => break (page_id, width, height, scale),
            other => panic!("probe expected CreatePage, got {}", other.variant_name()),
        }
    };

    if mode == "oversized" {
        let mut raw_out = writer.into_inner();
        let huge_len = u32::try_from(MAX_MESSAGE_BYTES + 1024).expect("fits u32");
        let _ = raw_out.write_all(&huge_len.to_le_bytes());
        let _ = raw_out.write_all(&[0_u8; 64]);
        let _ = raw_out.flush();
        std::thread::sleep(Duration::from_secs(5));
        return;
    }

    if mode == "bad_ops" {
        // Bypass Rust sender-side validation to simulate a compromised C++ child
        // emitting an unbalanced DisplayList (`Save` without matching `Restore`).
        let envelope = monel_ipc::IpcEnvelope::new(
            2,
            EngineToHost::CommitFrame {
                page_id,
                generation: 1,
                width,
                height,
                scale,
                ops: vec![DrawOp::Save],
                lease_id: None,
            },
        );
        let payload = rmp_serde::to_vec_named(&envelope).expect("encode raw bad_ops frame");
        let len = u32::try_from(payload.len()).expect("fits u32");
        let mut raw_out = writer.into_inner();
        let _ = raw_out.write_all(&len.to_le_bytes());
        let _ = raw_out.write_all(&payload);
        let _ = raw_out.flush();
        std::thread::sleep(Duration::from_secs(5));
        return;
    }

    if matches!(mode.as_str(), "drain" | "stuck") {
        run_closing_probe(&mut reader, &mut writer, page_id, &mode);
        return;
    }

    let mut state = ProbeState {
        page_id,
        width,
        height,
        scale,
        generation: 1,
        next_fetch_id: 1,
        resources_registered: false,
        last_title: String::new(),
        lease_counter: 700,
    };

    while let Ok(envelope) = reader.read_frame::<HostToEngine>() {
        if !handle_probe_command(&mut state, &mut reader, &mut writer, envelope.payload) {
            break;
        }
    }
}

fn run_closing_probe<R: std::io::Read, W: Write>(
    reader: &mut FrameReader<R>,
    writer: &mut FrameWriter<W>,
    page_id: u64,
    mode: &str,
) {
    let mut closed = false;
    loop {
        match reader
            .read_frame::<HostToEngine>()
            .expect("terminal command")
            .payload
        {
            HostToEngine::Navigate { .. } => {}
            HostToEngine::ClosePage { page_id: closing } => {
                assert_eq!(closing, page_id);
                closed = true;
                // More frames than the host reader's bounded queue and
                // enough data to fill the pipe before reading Shutdown.
                for _ in 0..128 {
                    writer
                        .send(EngineToHost::TitleChanged {
                            page_id,
                            title: "x".repeat(4096),
                        })
                        .expect("write queued output");
                }
            }
            HostToEngine::Shutdown => {
                assert!(closed);
                if mode == "stuck" {
                    // Longer than the parent's deadline to observe a forced exit.
                    std::thread::sleep(Duration::from_secs(15));
                }
                return;
            }
            other => panic!("unexpected closing probe command {}", other.variant_name()),
        }
    }
}

fn handle_probe_command<R: std::io::Read, W: std::io::Write>(
    state: &mut ProbeState,
    reader: &mut FrameReader<R>,
    writer: &mut FrameWriter<W>,
    payload: HostToEngine,
) -> bool {
    match payload {
        HostToEngine::Navigate { url, .. } => handle_probe_navigate(state, reader, writer, &url),
        HostToEngine::Resize {
            width,
            height,
            scale,
            ..
        } => {
            state.width = width;
            state.height = height;
            state.scale = scale;
            true
        }
        HostToEngine::FindInPage { query, .. } => {
            let (match_count, active_index) = if query.is_empty() { (0, 0) } else { (3, 1) };
            writer
                .send(EngineToHost::FindResult {
                    page_id: state.page_id,
                    match_count,
                    active_index,
                })
                .expect("send FindResult");
            true
        }
        HostToEngine::EvalJs {
            request_id, script, ..
        } => {
            if script == "trigger_crash" {
                let mut stderr = std::io::stderr().lock();
                let _ = writeln!(stderr, "mock-webcore-crash-breadcrumb");
                let _ = stderr.flush();
                std::process::exit(134);
            }
            let value = match script.as_str() {
                "document.title" => format!("\"{}\"", state.last_title),
                "1 + 1" => "2".to_owned(),
                _ => "null".to_owned(),
            };
            writer
                .send(EngineToHost::JsResult {
                    request_id,
                    ok: true,
                    value,
                })
                .expect("send JsResult");
            true
        }
        HostToEngine::Shutdown => false,
        _ => true,
    }
}

fn handle_probe_navigate<R: std::io::Read, W: std::io::Write>(
    state: &mut ProbeState,
    reader: &mut FrameReader<R>,
    writer: &mut FrameWriter<W>,
    url: &str,
) -> bool {
    if let Ok(direct_addr) = std::env::var(PROBE_DIRECT_ADDR_ENV) {
        let addr: SocketAddr = direct_addr.parse().expect("valid direct addr");
        let err = TcpStream::connect_timeout(&addr, Duration::from_secs(2))
            .expect_err("DenyAll sandbox MUST block direct TCP from child");
        #[cfg(windows)]
        assert!(
            matches!(
                err.kind(),
                ErrorKind::PermissionDenied
                    | ErrorKind::TimedOut
                    | ErrorKind::ConnectionRefused
                    | ErrorKind::NetworkUnreachable
                    | ErrorKind::HostUnreachable
                    | ErrorKind::AddrNotAvailable
            ),
            "expected blocked direct TCP in Windows DenyAll AppContainer, got {err:?}"
        );
        #[cfg(not(windows))]
        assert_eq!(
            err.kind(),
            ErrorKind::PermissionDenied,
            "expected PermissionDenied for direct TCP in DenyAll sandbox, got {err:?}"
        );
    }

    writer
        .send(EngineToHost::NavigationStarted {
            page_id: state.page_id,
            url: url.to_owned(),
        })
        .expect("send NavigationStarted");

    let req_id = state.next_fetch_id;
    state.next_fetch_id += 1;
    writer
        .send(EngineToHost::FetchRequest {
            request_id: req_id,
            page_id: state.page_id,
            method: "GET".to_owned(),
            url: url.to_owned(),
            headers: vec![("accept".to_owned(), "text/html".to_owned())],
            body: Vec::new(),
        })
        .expect("send FetchRequest");

    let Some((final_url, body)) =
        read_probe_fetch_response(state.page_id, req_id, url, reader, writer)
    else {
        return true;
    };

    let html = String::from_utf8_lossy(&body);
    state.last_title = extract_title(&html).unwrap_or_else(|| "Untitled".to_owned());
    emit_probe_committed_frame(state, writer, final_url);
    true
}

fn read_probe_fetch_response<R: std::io::Read, W: std::io::Write>(
    page_id: u64,
    req_id: u64,
    initial_url: &str,
    reader: &mut FrameReader<R>,
    writer: &mut FrameWriter<W>,
) -> Option<(String, Vec<u8>)> {
    let mut body = Vec::new();
    let mut final_url = initial_url.to_owned();
    loop {
        let reply = reader
            .read_frame::<HostToEngine>()
            .expect("read fetch reply");
        match reply.payload {
            HostToEngine::FetchResponseHead {
                request_id,
                status,
                final_url: resolved,
                ..
            } if request_id == req_id => {
                assert_eq!(status, 200, "expected HTTP 200 from local server");
                final_url = resolved;
            }
            HostToEngine::FetchResponseChunk { request_id, data } if request_id == req_id => {
                body.extend_from_slice(&data);
            }
            HostToEngine::FetchResponseComplete { request_id } if request_id == req_id => {
                return Some((final_url, body));
            }
            HostToEngine::FetchResponseFailed { request_id, error } if request_id == req_id => {
                writer
                    .send(EngineToHost::NavigationFailed {
                        page_id,
                        url: final_url,
                        error,
                    })
                    .expect("send NavigationFailed");
                return None;
            }
            HostToEngine::Shutdown => return None,
            _ => {}
        }
    }
}

fn register_probe_resources<W: std::io::Write>(
    state: &mut ProbeState,
    writer: &mut FrameWriter<W>,
) {
    if state.resources_registered {
        return;
    }
    writer
        .send(EngineToHost::RegisterFont {
            font_id: 1,
            content_hash: 0xABCD_1234,
            face_index: 0,
            sfnt_bytes: b"OTTO_MOCK_SFNT_DATA".to_vec(),
            shm_lease: None,
        })
        .expect("send RegisterFont");
    writer
        .send(EngineToHost::RegisterImage {
            image_id: 2,
            width: 2,
            height: 2,
            format: ImagePixelFormat::Rgba8,
            premultiplied: true,
            pixels: vec![255_u8; 2 * 2 * 4],
            shm_lease: None,
        })
        .expect("send RegisterImage");
    state.resources_registered = true;
}

fn emit_probe_committed_frame<W: std::io::Write>(
    state: &mut ProbeState,
    writer: &mut FrameWriter<W>,
    final_url: String,
) {
    writer
        .send(EngineToHost::NavigationCommitted {
            page_id: state.page_id,
            url: final_url.clone(),
            can_go_back: false,
            can_go_forward: false,
            same_document: false,
        })
        .expect("send NavigationCommitted");
    writer
        .send(EngineToHost::TitleChanged {
            page_id: state.page_id,
            title: state.last_title.clone(),
        })
        .expect("send TitleChanged");
    writer
        .send(EngineToHost::LoadProgress {
            page_id: state.page_id,
            progress: 1.0,
        })
        .expect("send LoadProgress");

    register_probe_resources(state, writer);

    let lease_id = state.lease_counter;
    state.lease_counter += 1;

    writer
        .send(EngineToHost::CommitFrame {
            page_id: state.page_id,
            generation: state.generation,
            width: state.width,
            height: state.height,
            scale: state.scale,
            ops: vec![
                DrawOp::Save,
                DrawOp::SetFillColor {
                    color: ColorF32::srgb(0.95, 0.96, 0.98, 1.0),
                },
                DrawOp::FillRect {
                    rect: RectF64::new(0.0, 0.0, f64::from(state.width), f64::from(state.height)),
                },
                DrawOp::SetFillColor {
                    color: ColorF32::srgb(0.1, 0.2, 0.3, 1.0),
                },
                DrawOp::DrawGlyphs {
                    font_id: 1,
                    font_size: 16.0,
                    glyphs: vec![PositionedGlyph {
                        glyph_id: 42,
                        x: 24.0,
                        y: 48.0,
                    }],
                    variations: Vec::new(),
                    synthetic_oblique_skew: 0.0,
                    synthetic_bold_px: 0.0,
                },
                DrawOp::DrawImage {
                    image_id: 2,
                    src_rect: RectF64::new(0.0, 0.0, 2.0, 2.0),
                    dst_rect: RectF64::new(100.0, 40.0, 32.0, 32.0),
                    sampling: monel_ipc::draw::ImageSampling::Linear,
                    opacity: 1.0,
                },
                DrawOp::Restore,
            ],
            lease_id: Some(lease_id),
        })
        .expect("send CommitFrame");
    state.generation += 1;

    writer
        .send(EngineToHost::CursorChanged {
            page_id: state.page_id,
            cursor: CursorKind::Pointer,
        })
        .expect("send CursorChanged");
    writer
        .send(EngineToHost::NavigationFinished {
            page_id: state.page_id,
            url: final_url,
        })
        .expect("send NavigationFinished");
}

fn extract_title(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let start = lower.find("<title>")? + "<title>".len();
    let end = lower[start..].find("</title>")? + start;
    Some(html[start..end].trim().to_owned())
}

// ============================================================================
// Test Helpers
// ============================================================================

/// Encodes a solid-color `RGBA8` square PNG for the raster icon path.
fn solid_rgba_png(side: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, side, side);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("png header");
        let data = rgba.repeat((side * side) as usize);
        writer.write_image_data(&data).expect("png encode");
    }
    png_bytes
}

async fn spawn_http_server(html: String) -> (SocketAddr, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local HTTP server");
    let addr = listener.local_addr().expect("local addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = Arc::clone(&hits);
    let favicon_png = solid_rgba_png(32, [37, 99, 235, 255]);

    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            hits_clone.fetch_add(1, Ordering::SeqCst);
            let body = html.clone();
            let icon = favicon_png.clone();
            tokio::spawn(async move {
                let mut req_buf = [0_u8; 4096];
                let n = socket.read(&mut req_buf).await.unwrap_or(0);
                let request = String::from_utf8_lossy(&req_buf[..n]);
                let (content_type, body): (&str, &[u8]) =
                    if request.starts_with("GET /favicon.png ") {
                        ("image/png", icon.as_slice())
                    } else {
                        ("text/html; charset=utf-8", body.as_bytes())
                    };
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = socket.write_all(header.as_bytes()).await;
                let _ = socket.write_all(body).await;
            });
        }
    });

    (addr, hits)
}

fn make_sink() -> (MonelEngineSink, Receiver<BackendUpdate>, SceneReplaySink) {
    let (tx, rx) = async_channel::bounded(512);
    let scene_sink = SceneReplaySink::new();
    let sink = MonelEngineSink::new(tx, scene_sink.clone());
    (sink, rx, scene_sink)
}

async fn wait_for_update<F>(
    rx: &Receiver<BackendUpdate>,
    timeout: Duration,
    mut predicate: F,
) -> BackendUpdate
where
    F: FnMut(&BackendUpdate) -> bool,
{
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(
            !remaining.is_zero(),
            "timed out waiting for expected BackendUpdate"
        );
        let update = tokio::time::timeout(remaining, rx.recv())
            .await
            .expect("receive update before timeout")
            .expect("update channel still open");
        if predicate(&update) {
            return update;
        }
    }
}

async fn wait_for_generation(sink: &SceneReplaySink, target: u64, timeout: Duration) {
    let deadline = tokio::time::Instant::now() + timeout;
    while tokio::time::Instant::now() < deadline {
        if sink.submission_generation() >= target {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!(
        "timed out waiting for SceneReplaySink generation >= {target}, current={}",
        sink.submission_generation()
    );
}

async fn eval_js_async(
    backend: &SandboxedWebCoreBackend,
    script: &str,
) -> Result<String, MonelError> {
    let (reply, rx) = JsEvalReply::channel();
    backend.eval_js(script, reply);
    tokio::time::timeout(Duration::from_secs(10), rx.recv())
        .await
        .expect("eval_js reply before timeout")
        .expect("eval_js channel open")
}

fn mock_probe_sandbox_config(mode: &str, direct_addr: Option<SocketAddr>) -> WebCoreSandboxConfig {
    let current_exe = std::env::current_exe().expect("test binary path");
    let mut builder = WebCoreSandboxConfig::builder(current_exe)
        .arg(PROBE_FLAG)
        .env(PROBE_MODE_ENV, mode);
    if let Some(addr) = direct_addr {
        builder = builder.env(PROBE_DIRECT_ADDR_ENV, addr.to_string());
    }
    builder.build()
}

async fn wait_for_exit(exits: &Receiver<ProbeExit>, pid: u32) -> ProbeExit {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let report = exits.recv().await.expect("exit monitor");
            if report.pid == u64::from(pid) {
                return report;
            }
        }
    })
    .await
    .expect("sandbox did not reap the process")
}

async fn wait_for_engine(backend: &SandboxedWebCoreBackend, rx: &Receiver<BackendUpdate>) -> u32 {
    wait_for_update(rx, Duration::from_secs(15), |event| {
        matches!(
            event,
            BackendUpdate::EngineStatus(BackendEngineStatus::Running)
        )
    })
    .await;
    backend.engine_pid().expect("active process")
}

fn test_graceful_shutdown(rt: &tokio::runtime::Runtime, exits: &Receiver<ProbeExit>) {
    // Start outside the test runtime to exercise the backend's owned executor.
    let backend =
        SandboxedWebCoreBackend::with_sandbox_config(mock_probe_sandbox_config("drain", None));
    let config = MonelConfig::new("https://example.test/");
    let (sink, rx, _) = make_sink();
    backend.start(&config, sink).expect("start first engine");
    let first = rt.block_on(wait_for_engine(&backend, &rx));
    backend.restart().expect("restart live engine");
    assert_eq!(rt.block_on(wait_for_exit(exits, first)).code, Some(0));
    let second = rt.block_on(wait_for_engine(&backend, &rx));
    assert_ne!(first, second);
    let (replacement, updates, _) = make_sink();
    backend
        .start(&config, replacement)
        .expect("replace active engine");
    let third = rt.block_on(wait_for_engine(&backend, &updates));
    assert_eq!(rt.block_on(wait_for_exit(exits, second)).code, Some(0));
    assert_eq!(backend.engine_pid(), Some(third));
    drop(backend);
    assert_eq!(rt.block_on(wait_for_exit(exits, third)).code, Some(0));
}

async fn test_stuck_shutdown(exits: &Receiver<ProbeExit>) {
    let backend =
        SandboxedWebCoreBackend::with_sandbox_config(mock_probe_sandbox_config("stuck", None));
    let (sink, rx, _) = make_sink();
    backend
        .start(&MonelConfig::new("https://example.test/"), sink)
        .expect("start stuck engine");
    let pid = wait_for_engine(&backend, &rx).await;
    let start = tokio::time::Instant::now();
    backend.shutdown();
    assert_ne!(wait_for_exit(exits, pid).await.code, Some(0));
    // The host must grant the whole readback grace period before termination.
    assert!(start.elapsed() >= Duration::from_secs(5));
}

// ============================================================================
// E2E Test 1: Full Round-Trip inside Real heel::Sandbox (DenyAll)
// ============================================================================

async fn test_sandboxed_round_trip_network_broker_and_scene_delivery() {
    let html = "<!doctype html><html><head><title>Monel Sandbox E2E</title></head><body><h1>Brokered</h1></body></html>".to_owned();
    let (addr, hits) = spawn_http_server(html).await;
    let url = format!("http://{addr}/index.html");

    let sandbox_cfg = mock_probe_sandbox_config("normal", Some(addr));
    let backend = SandboxedWebCoreBackend::with_sandbox_config(sandbox_cfg);
    let (sink, rx, scene_sink) = make_sink();

    backend
        .start(&MonelConfig::new(&url), sink)
        .expect("start SandboxedWebCoreBackend");

    // Verify title update from Zenwave-brokered HTTP HTML.
    let mut saw_title = false;
    let mut saw_loaded = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    while !(saw_title && saw_loaded) {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(!remaining.is_zero(), "timed out waiting for title & loaded");
        let update = tokio::time::timeout(remaining, rx.recv())
            .await
            .expect("recv update")
            .expect("channel open");
        match update {
            BackendUpdate::Title(title) if title == "Monel Sandbox E2E" => saw_title = true,
            BackendUpdate::Event(BackendEvent::Loaded {
                url: loaded_url,
                title,
            }) => {
                assert_eq!(loaded_url, url);
                assert_eq!(title, "Monel Sandbox E2E");
                saw_loaded = true;
            }
            BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(reason)) => {
                panic!("unexpected sandboxed engine crash: {reason}");
            }
            _ => {}
        }
    }

    assert!(
        hits.load(Ordering::SeqCst) >= 1,
        "local HTTP server must have served the Zenwave-brokered fetch"
    );
    wait_for_generation(&scene_sink, 1, Duration::from_secs(5)).await;
    assert_eq!(backend.status(), BackendEngineStatus::Running);
    assert_eq!(backend.registered_font_count(), 1);
    assert_eq!(backend.registered_image_count(), 1);
    assert_eq!(backend.active_lease_count(), 1);
    assert_eq!(backend.current_cursor(), CursorKind::Pointer);

    // Verify EvalJs round-trip.
    let title_js = eval_js_async(&backend, "document.title")
        .await
        .expect("eval_js succeeds");
    assert_eq!(title_js, "\"Monel Sandbox E2E\"");

    // Verify FindInPage 0-based -> 1-based match index translation.
    backend
        .find_in_page("Brokered", true)
        .expect("find_in_page succeeds");
    wait_for_update(&rx, Duration::from_secs(5), |u| {
        matches!(u, BackendUpdate::FindMatches(2, 3))
    })
    .await;

    backend.shutdown();
}

// ============================================================================
// E2E Test 2: Negative IPC (Oversized Frame Rejected + Sandbox Torn Down)
// ============================================================================

async fn test_negative_ipc_oversized_frame_rejected() {
    let sandbox_cfg = mock_probe_sandbox_config("oversized", None);
    let backend = SandboxedWebCoreBackend::with_sandbox_config(sandbox_cfg);
    let (sink, rx, _scene_sink) = make_sink();

    backend
        .start(&MonelConfig::new("about:blank"), sink)
        .expect("start backend");

    let crashed = wait_for_update(&rx, Duration::from_secs(10), |u| {
        matches!(
            u,
            BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(_))
        )
    })
    .await;

    let BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(reason)) = crashed else {
        unreachable!();
    };
    assert!(
        reason.contains("exceeds maximum") || reason.contains("oversized"),
        "expected oversized-frame diagnostic, got: {reason}"
    );
    assert!(matches!(
        backend.navigate("https://example.com"),
        Err(MonelError::EngineCrashed(_))
    ));
    backend.shutdown();
}

// ============================================================================
// E2E Test 3: Negative IPC (Unbalanced DrawOp Rejected + Sandbox Torn Down)
// ============================================================================

async fn test_negative_ipc_malformed_draw_ops_rejected() {
    let sandbox_cfg = mock_probe_sandbox_config("bad_ops", None);
    let backend = SandboxedWebCoreBackend::with_sandbox_config(sandbox_cfg);
    let (sink, rx, scene_sink) = make_sink();

    backend
        .start(&MonelConfig::new("about:blank"), sink)
        .expect("start backend");

    let crashed = wait_for_update(&rx, Duration::from_secs(10), |u| {
        matches!(
            u,
            BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(_))
        )
    })
    .await;

    let BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(reason)) = crashed else {
        unreachable!();
    };
    assert!(
        reason.contains("unclosed Save")
            || reason.contains("unbalanced")
            || reason.contains("validation"),
        "expected draw-op validation failure diagnostic, got: {reason}"
    );
    assert_eq!(
        scene_sink.submission_generation(),
        0,
        "invalid frame must never reach SceneReplaySink"
    );
    backend.shutdown();
}

// ============================================================================
// E2E Test 4: Crash Recovery (Leases Revoked + Stderr Reported + Fresh Sandbox)
// ============================================================================

async fn test_crash_recovery_revokes_leases_and_respawns() {
    let html = "<!doctype html><html><head><title>Crash Recovery Page</title></head><body>OK</body></html>".to_owned();
    let (addr, _hits) = spawn_http_server(html).await;
    let url = format!("http://{addr}/crash-test.html");

    let sandbox_cfg = mock_probe_sandbox_config("normal", Some(addr));
    let backend = SandboxedWebCoreBackend::with_sandbox_config(sandbox_cfg);
    let (sink, rx, scene_sink) = make_sink();

    backend
        .start(&MonelConfig::new(&url), sink)
        .expect("start backend");

    wait_for_generation(&scene_sink, 1, Duration::from_secs(15)).await;
    let first_pid = backend.engine_pid().expect("engine pid available");
    assert_eq!(
        backend.active_lease_count(),
        1,
        "active frame lease must be tracked prior to crash"
    );

    // Trigger mid-session abort inside the sandboxed child.
    let eval_err = eval_js_async(&backend, "trigger_crash")
        .await
        .expect_err("in-flight EvalJs must fail when engine crashes");
    assert!(
        matches!(eval_err, MonelError::EngineCrashed(_)),
        "expected EngineCrashed, got {eval_err:?}"
    );

    let crashed = wait_for_update(&rx, Duration::from_secs(10), |u| {
        matches!(
            u,
            BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(_))
        )
    })
    .await;
    let BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(reason)) = crashed else {
        unreachable!();
    };
    assert!(
        reason.contains("mock-webcore-crash-breadcrumb"),
        "crash diagnostic must include child stderr tail, got: {reason}"
    );
    assert_eq!(
        backend.active_lease_count(),
        0,
        "all leases must be revoked on crash"
    );
    let report = backend
        .last_crash_report()
        .expect("CrashRevocationReport recorded");
    assert!(
        report.revoked_leases.iter().any(|l| l.lease_id == 700),
        "expected frame lease 700 in revoked_leases, got: {:?}",
        report.revoked_leases
    );

    // Respawn a fresh heel sandbox and verify reload + next frame succeed.
    backend.restart().expect("restart succeeds");
    wait_for_update(&rx, Duration::from_secs(15), |u| {
        matches!(u, BackendUpdate::Event(BackendEvent::EngineRestarted))
    })
    .await;
    wait_for_generation(&scene_sink, 2, Duration::from_secs(15)).await;

    let second_pid = backend.engine_pid().expect("respawned engine pid");
    assert_ne!(first_pid, second_pid, "restart must spawn a fresh process");
    assert_eq!(backend.status(), BackendEngineStatus::Running);

    let sum = eval_js_async(&backend, "1 + 1")
        .await
        .expect("eval_js works after restart");
    assert_eq!(sum, "2");

    backend.shutdown();
}

// ============================================================================
// E2E Test 5: Real C++23 MonelWebCore Daemon inside Real heel::Sandbox
// ============================================================================

/// Raster (non-SVG) favicon path: the page declares a PNG icon fetched through
/// the brokered network stack and the engine publishes the rasterized pixels.
async fn test_real_webcore_favicon_png_raster_path(exits: &Receiver<ProbeExit>) {
    let Some(webcore_bin) = locate_real_webcore_daemon() else {
        eprintln!("skipping real_webcore_favicon_png_raster_path: MonelWebCore binary not built");
        return;
    };

    let html = include_str!("fixtures/real_webcore_favicon_page.html").to_owned();
    let (addr, _hits) = spawn_http_server(html).await;
    let url = format!("http://{addr}/index.html");

    let sandbox_cfg = WebCoreSandboxConfig::builder(&webcore_bin).build();
    let engine_cfg = SandboxedEngineConfig::from_sandbox_config(sandbox_cfg)
        .initial_viewport(800, 600, 1.0)
        .handshake_timeout(Duration::from_secs(20));
    let backend = SandboxedWebCoreBackend::new(engine_cfg);
    let (sink, rx, _scene_sink) = make_sink();

    backend
        .start(&MonelConfig::new(&url), sink)
        .expect("start real MonelWebCore for favicon raster path");

    wait_for_update(&rx, Duration::from_secs(20), |u| {
        matches!(
            u,
            BackendUpdate::Event(BackendEvent::Committed {
                url: committed,
                same_document: false
            }) if committed == &url
        )
    })
    .await;
    wait_for_update(&rx, Duration::from_secs(20), |u| match u {
        BackendUpdate::Favicon { side, rgba } => {
            assert_eq!(*side, monel_ipc::FAVICON_SIDE);
            assert_eq!(rgba.len(), (side * side * 4) as usize);
            // Interior pixel of the solid #2563eb PNG, in RGBA order; exact
            // color catches channel swaps too.
            let center = 16 * (side * 4) as usize + 16 * 4;
            assert_eq!(&rgba[center..center + 4], &[37, 99, 235, 255]);
            true
        }
        BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(reason)) => {
            panic!("real MonelWebCore crashed unexpectedly: {reason}");
        }
        _ => false,
    })
    .await;

    // An SPA pushState commits a same-document URL update: the icon stays.
    eval_js_async(
        &backend,
        "history.pushState({}, '', '#article'); location.href",
    )
    .await
    .expect("pushState succeeds");
    wait_for_update(&rx, Duration::from_secs(10), |u| {
        matches!(
            u,
            BackendUpdate::Event(BackendEvent::Committed {
                url,
                same_document: true
            }) if url.ends_with("#article")
        )
    })
    .await;

    let pid = backend.engine_pid().expect("active real WebCore process");
    backend.shutdown();
    assert_eq!(wait_for_exit(exits, pid).await.code, Some(0));
}

fn locate_real_webcore_daemon() -> Option<PathBuf> {
    if let Ok(path) = discover_webcore_executable() {
        return Some(path);
    }
    let known = PathBuf::from("/home/ubuntu/repos/monel/build-webkit-linux/bin/MonelWebCore");
    if std::fs::metadata(&known).is_ok_and(|m| m.is_file()) {
        return Some(known);
    }
    None
}

fn force_kill_pid(pid: u32) {
    #[cfg(unix)]
    let status = std::process::Command::new("/bin/kill")
        .args(["-KILL", &pid.to_string()])
        .status()
        .expect("run /bin/kill");
    #[cfg(windows)]
    let status = std::process::Command::new("taskkill")
        .args(["/F", "/PID", &pid.to_string()])
        .status()
        .expect("run taskkill");
    assert!(status.success(), "failed to kill pid {pid}: {status}");
}

#[allow(clippy::too_many_lines)]
async fn test_real_webcore_daemon_inside_heel_sandbox(exits: &Receiver<ProbeExit>) {
    let Some(webcore_bin) = locate_real_webcore_daemon() else {
        eprintln!(
            "skipping real_webcore_daemon_inside_heel_sandbox_renders_proxied_http_page: MonelWebCore binary not built"
        );
        return;
    };

    let html = include_str!("fixtures/real_webcore_page.html").to_owned();

    let (addr, hits) = spawn_http_server(html).await;
    let url = format!("http://{addr}/index.html");

    let sandbox_cfg = WebCoreSandboxConfig::builder(&webcore_bin).build();
    let engine_cfg = SandboxedEngineConfig::from_sandbox_config(sandbox_cfg)
        .initial_viewport(800, 600, 1.0)
        .handshake_timeout(Duration::from_secs(20));
    let backend = SandboxedWebCoreBackend::new(engine_cfg);
    let (sink, rx, scene_sink) = make_sink();

    backend
        .start(&MonelConfig::new(&url), sink)
        .expect("start real MonelWebCore inside heel sandbox");

    // Wait for real TitleChanged and the engine-rasterized SVG favicon from
    // the proxied HTTP page; either may arrive first.
    let mut saw_title = false;
    let mut saw_favicon = false;
    wait_for_update(&rx, Duration::from_secs(20), |u| {
        match u {
            BackendUpdate::Title(title) if title == "Monel Real WebCore" => saw_title = true,
            BackendUpdate::Favicon { side, rgba } => {
                assert_eq!(*side, monel_ipc::FAVICON_SIDE);
                assert_eq!(rgba.len(), (side * side * 4) as usize);
                // Center pixel of the blue #2563eb circle icon, in RGBA order;
                // exact color catches channel swaps too.
                let center = 16 * (side * 4) as usize + 16 * 4;
                assert_eq!(&rgba[center..center + 4], &[37, 99, 235, 255]);
                saw_favicon = true;
            }
            BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(reason)) => {
                panic!("real MonelWebCore crashed unexpectedly: {reason}");
            }
            _ => {}
        }
        saw_title && saw_favicon
    })
    .await;

    // Wait for translated CherenkovScene frame delivery.
    wait_for_generation(&scene_sink, 1, Duration::from_secs(15)).await;
    assert!(
        hits.load(Ordering::SeqCst) >= 1,
        "local HTTP server must have received Zenwave-brokered request from real MonelWebCore"
    );
    assert!(
        backend.registered_font_count() >= 1,
        "real MonelWebCore must register at least one SFNT font"
    );

    // Verify EvalJs against real JavaScriptCore inside the sandboxed WebCore.
    let js_title = eval_js_async(&backend, "document.title")
        .await
        .expect("EvalJs(document.title) succeeds");
    assert_eq!(js_title, "\"Monel Real WebCore\"");

    // Dispatch real PointerButton press + release onto #btn at (100, 60).
    let gen_before_click = scene_sink.submission_generation();
    backend.dispatch_input(MonelInputEvent::PointerMove { x: 100.0, y: 60.0 });
    backend.dispatch_input(MonelInputEvent::PointerButton {
        pressed: true,
        button: MonelPointerButton::Primary,
        x: 100.0,
        y: 60.0,
        click_count: 1,
    });
    backend.dispatch_input(MonelInputEvent::PointerButton {
        pressed: false,
        button: MonelPointerButton::Primary,
        x: 100.0,
        y: 60.0,
        click_count: 1,
    });

    wait_for_update(
        &rx,
        Duration::from_secs(10),
        |u| matches!(u, BackendUpdate::Title(title) if title == "Clicked Real WebCore"),
    )
    .await;
    let clicked = eval_js_async(&backend, "window.__clicked")
        .await
        .expect("EvalJs(window.__clicked) succeeds");
    assert_eq!(clicked, "true");
    wait_for_generation(&scene_sink, gen_before_click + 1, Duration::from_secs(10)).await;

    // Regression: IndexedDB access (e.g. YouTube) must not crash inside the sandbox.
    let has_idb = eval_js_async(&backend, "Boolean(window.indexedDB)")
        .await
        .expect("EvalJs(window.indexedDB) succeeds without crash");
    assert_eq!(has_idb, "true");

    // Regression: clicking an <input> and typing (Key + paired TextInput dedup + Backspace + Space).
    backend.dispatch_input(MonelInputEvent::PointerMove { x: 100.0, y: 140.0 });
    backend.dispatch_input(MonelInputEvent::PointerButton {
        pressed: true,
        button: MonelPointerButton::Primary,
        x: 100.0,
        y: 140.0,
        click_count: 1,
    });
    backend.dispatch_input(MonelInputEvent::PointerButton {
        pressed: false,
        button: MonelPointerButton::Primary,
        x: 100.0,
        y: 140.0,
        click_count: 1,
    });
    for (key, code, is_named_key, paired_text) in [
        ("h", "KeyH", false, Some("h")),
        ("i", "KeyI", false, Some("i")),
        ("Backspace", "Backspace", true, None),
        ("o", "KeyO", false, Some("o")),
        (" ", "Space", false, Some(" ")),
        ("w", "KeyW", false, None),
    ] {
        backend.dispatch_input(MonelInputEvent::Key {
            pressed: true,
            key: key.to_owned(),
            code: code.to_owned(),
            is_named_key,
            modifiers: monel_waterui::MonelKeyModifiers::default(),
            repeat: false,
        });
        if let Some(text) = paired_text {
            backend.dispatch_input(MonelInputEvent::TextInput(text.to_owned()));
        }
        backend.dispatch_input(MonelInputEvent::Key {
            pressed: false,
            key: key.to_owned(),
            code: code.to_owned(),
            is_named_key,
            modifiers: monel_waterui::MonelKeyModifiers::default(),
            repeat: false,
        });
    }
    backend.dispatch_input(MonelInputEvent::TextInput("!".to_owned()));
    let typed = eval_js_async(&backend, "document.getElementById('text-input').value")
        .await
        .expect("EvalJs(input.value) succeeds");
    assert_eq!(typed, "\"ho w!\"");

    // Crash recovery on the real C++23 MonelWebCore daemon.
    let first_pid = backend.engine_pid().expect("real MonelWebCore pid");
    force_kill_pid(first_pid);

    wait_for_update(&rx, Duration::from_secs(10), |u| {
        matches!(
            u,
            BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(_))
        )
    })
    .await;

    let gen_before_restart = scene_sink.submission_generation();
    backend.restart().expect("restart real MonelWebCore");
    // The first submitted frame can still belong to the blank document.
    // Wait for both signals even when the title arrives before the restart event.
    let mut restarted = false;
    let mut restored = false;
    wait_for_update(&rx, Duration::from_secs(20), |update| {
        match update {
            BackendUpdate::Event(BackendEvent::EngineRestarted) => restarted = true,
            BackendUpdate::Title(title) if title == "Monel Real WebCore" => restored = true,
            _ => {}
        }
        restarted && restored
    })
    .await;
    wait_for_generation(&scene_sink, gen_before_restart + 1, Duration::from_secs(20)).await;

    let second_pid = backend
        .engine_pid()
        .expect("respawned real MonelWebCore pid");
    assert_ne!(first_pid, second_pid);
    let recovered_title = eval_js_async(&backend, "document.title")
        .await
        .expect("EvalJs works after real MonelWebCore crash recovery");
    assert_eq!(recovered_title, "\"Monel Real WebCore\"");

    let pid = backend.engine_pid().expect("active real WebCore process");
    backend.shutdown();
    assert_eq!(wait_for_exit(exits, pid).await.code, Some(0));
}
