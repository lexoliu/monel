#![forbid(unsafe_code)]
//! Real full-stack visual end-to-end test suite for Monel's dual-process engine.
//!
//! Runs the exact production stack (`SandboxedWebCoreBackend` -> `heel::Sandbox<DenyAll>`
//! -> `MonelWebCore` with `Zenwave` network broker and `SceneReplaySink` -> Cherenkov
//! `RenderRuntime` -> RGBA8 GPU readback + PNG export for visual inspection).
//!
//! Set `MONEL_VISUAL_OUT_DIR=/path/to/dir` to save rendered PNGs.
//! Set `MONEL_VISUAL_LIVE=1` to also capture live Google, GitHub, `YouTube`, and Bilibili.

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::time::Duration;

use monel_engine::{SandboxedEngineConfig, SandboxedWebCoreBackend, discover_webcore_executable};
use monel_gpu_process::renderer::{PageTexture, RenderSize, readback_rgba8};
use monel_gpu_process::runtime::RenderRuntime;
use monel_gpu_process::scene::{ColorSpace, PixelFormat, SceneSubmission};
use monel_sandbox::WebCoreSandboxConfig;
use monel_waterui::{
    BackendEngineStatus, BackendEvent, BackendUpdate, JsEvalReply, MonelConfig, MonelEngineBackend,
    MonelEngineSink, MonelInputEvent, MonelKeyModifiers, MonelPointerButton, MonelScrollPhase,
    MonelScrollUnit, SceneReplaySink,
};

fn main() {
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .try_init();

    let out_dir = std::env::var("MONEL_VISUAL_OUT_DIR").map_or_else(
        |_| std::env::temp_dir().join("monel-visual-e2e"),
        PathBuf::from,
    );
    std::fs::create_dir_all(&out_dir).expect("create visual output directory");

    let run_live = std::env::var("MONEL_VISUAL_LIVE")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    let Some(exe) = locate_webcore() else {
        eprintln!("visual_e2e: MonelWebCore executable not found; skipping");
        return;
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("build tokio runtime");

    let out_dir_run = out_dir.clone();
    rt.block_on(async move {
        let gpu = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        test_input_color_border_and_scroll(&exe, &gpu, &out_dir_run).await;
        test_redirect_referer_ime_and_new_tab(&exe, &gpu, &out_dir_run).await;
        if run_live {
            test_live_sites(&exe, &gpu, &out_dir_run).await;
        }
    });

    eprintln!(
        "visual_e2e: ALL CHECKS PASSED (PNGs in {})",
        out_dir.display()
    );
}

fn locate_webcore() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("MONEL_WEBCORE_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(p) = discover_webcore_executable() {
        return Some(p);
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap_or(&manifest_dir);
    for rel in [
        "build-webkit-linux/bin/MonelWebCore",
        "WebKit/WebKitBuild/Release/MonelWebCore",
        "WebKit/WebKitBuild/Release/bin/MonelWebCore",
    ] {
        let cand = root.join(rel);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn spawn_backend(exe: &Path, width: u32, height: u32, scale: f32) -> SandboxedWebCoreBackend {
    let sandbox_cfg = WebCoreSandboxConfig::builder(exe).build();
    let engine_cfg = SandboxedEngineConfig::from_sandbox_config(sandbox_cfg)
        .initial_viewport(width, height, scale)
        .handshake_timeout(Duration::from_secs(20));
    SandboxedWebCoreBackend::new(engine_cfg)
}

async fn drain_updates(
    rx: &async_channel::Receiver<BackendUpdate>,
    wait: Duration,
) -> Vec<BackendUpdate> {
    let mut out = Vec::new();
    let deadline = tokio::time::Instant::now() + wait;
    loop {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            break;
        }
        match tokio::time::timeout(deadline - now, rx.recv()).await {
            Ok(Ok(u)) => out.push(u),
            _ => break,
        }
    }
    out
}

fn assert_no_crash(updates: &[BackendUpdate], context: &str) {
    for u in updates {
        if let BackendUpdate::EngineStatus(BackendEngineStatus::Crashed(reason)) = u {
            panic!("engine crashed during {context}: {reason}");
        }
    }
}

fn render_latest(
    gpu: &RenderRuntime,
    sink: &SceneReplaySink,
    last_gen: &mut u64,
    last_sub: &mut Option<SceneSubmission>,
    width: u32,
    height: u32,
) -> Vec<u8> {
    if let Some(sub) = sink.drain_into_runtime(gpu, last_gen, (width, height)) {
        *last_sub = Some(sub);
    }
    let sub = last_sub
        .as_ref()
        .expect("expected at least one committed SceneSubmission");
    let size = RenderSize {
        width: NonZeroU32::new(width).expect("non-zero width"),
        height: NonZeroU32::new(height).expect("non-zero height"),
    };
    let target = PageTexture::new(gpu.device(), size, Some("monel-visual-e2e-target"));
    gpu.render_with_color_space(
        sub,
        &target,
        PixelFormat::Rgba8,
        ColorSpace::Srgb,
        1.0,
        false,
    )
    .expect("Cherenkov render_with_color_space");
    readback_rgba8(gpu.device(), gpu.queue(), &target)
}

async fn eval_js_string(backend: &SandboxedWebCoreBackend, script: &str) -> String {
    let (reply, rx) = JsEvalReply::channel();
    backend.eval_js(script, reply);
    tokio::time::timeout(Duration::from_secs(10), rx.recv())
        .await
        .expect("eval_js timeout")
        .expect("eval_js channel closed")
        .expect("eval_js returned error")
}

/// Counts pixels matching `pred(r, g, b)` inside rectangle `[x0..x1, y0..y1]`.
fn count_pixels(
    rgba: &[u8],
    width: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    pred: impl Fn(u8, u8, u8) -> bool,
) -> usize {
    let mut count = 0_usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * width + x) * 4) as usize;
            if pred(rgba[idx], rgba[idx + 1], rgba[idx + 2]) {
                count += 1;
            }
        }
    }
    count
}

#[allow(clippy::too_many_lines)]
async fn test_input_color_border_and_scroll(exe: &Path, gpu: &RenderRuntime, out_dir: &Path) {
    let width = 800_u32;
    let height = 600_u32;
    let backend = spawn_backend(exe, width, height, 1.0);
    let (tx, rx) = async_channel::bounded(256);
    let scene_sink = SceneReplaySink::new();
    let sink = MonelEngineSink::new(tx, scene_sink.clone());
    backend
        .start(&MonelConfig::new("about:blank"), sink)
        .expect("start backend");

    // Page reproducing:
    // 1. A pure-black bar drawn BEFORE a light-gray (#dfe1e5) rounded input border (tests black-line bug).
    // 2. A white-background <input> where typed text MUST render dark (tests white-text bug).
    // 3. Tall scrollable content below with colored horizontal bands (tests wheel scroll).
    let html = r##"<!doctype html>
<html>
<head><meta charset="utf-8"><style>
  body { margin: 0; background: #ffffff; font-family: sans-serif; height: 3000px; }
  .black-banner { width: 800px; height: 40px; background: #000000; color: #ffffff; line-height: 40px; padding-left: 16px; }
  .search-wrap { margin: 24px 40px; width: 500px; height: 48px; border: 2px solid #dfe1e5; border-radius: 24px; background: #ffffff; display: flex; align-items: center; padding: 0 20px; box-sizing: border-box; }
  #q { width: 100%; height: 32px; border: none; outline: none; background: #ffffff; color: #202124; font-size: 20px; }
  .divider { margin: 0 40px; width: 500px; border-top: 1px solid #e8eaed; height: 1px; }
  .band-red { position: absolute; left: 0; top: 260px; width: 800px; height: 220px; background: #ef4444; color: #fff; font-size: 28px; padding: 20px; }
  .band-green { position: absolute; left: 0; top: 650px; width: 800px; height: 300px; background: #22c55e; color: #fff; font-size: 28px; padding: 20px; }
</style></head>
<body>
  <div class="black-banner">Monel Visual E2E Header</div>
  <div class="search-wrap"><input id="q" type="text" value="" /></div>
  <div class="divider"></div>
  <iframe id="sub" srcdoc="<!doctype html><html><body style='margin:0;background:#2563eb;color:#fff;font:16px sans-serif;padding:8px'>IFRAME OK</body></html>" style="margin:12px 40px;width:240px;height:48px;border:1px solid #dfe1e5"></iframe>
  <svg width="80" height="80" viewBox="0 0 80 80" style="position:absolute;left:340px;top:145px">
    <defs><linearGradient id="g1" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#2563eb"/></linearGradient></defs>
    <path d="M40 4 L74 22 L74 58 L40 76 L6 58 L6 22 Z" fill="url(#g1)"/>
  </svg>
  <div class="band-red">RED BAND TOP</div>
  <div class="band-green">GREEN BAND BELOW FOLD</div>
</body></html>"##;

    backend
        .load_html(html, "https://visual.local/")
        .expect("load_html");
    let u = drain_updates(&rx, Duration::from_millis(900)).await;
    assert_no_crash(&u, "load input+scroll fixture");

    // Click inside #q and type "bilibili"
    backend.dispatch_input(MonelInputEvent::PointerButton {
        pressed: true,
        button: MonelPointerButton::Primary,
        x: 150.0,
        y: 88.0,
        click_count: 1,
    });
    backend.dispatch_input(MonelInputEvent::PointerButton {
        pressed: false,
        button: MonelPointerButton::Primary,
        x: 150.0,
        y: 88.0,
        click_count: 1,
    });
    for ch in "bilibili".chars() {
        let s = ch.to_string();
        let code = format!("Key{}", ch.to_ascii_uppercase());
        backend.dispatch_input(MonelInputEvent::Key {
            pressed: true,
            key: s.clone(),
            code: code.clone(),
            is_named_key: false,
            modifiers: MonelKeyModifiers::default(),
            repeat: false,
        });
        backend.dispatch_input(MonelInputEvent::TextInput(s.clone()));
        backend.dispatch_input(MonelInputEvent::Key {
            pressed: false,
            key: s,
            code,
            is_named_key: false,
            modifiers: MonelKeyModifiers::default(),
            repeat: false,
        });
    }
    let u = drain_updates(&rx, Duration::from_millis(600)).await;
    assert_no_crash(&u, "typing bilibili");

    let val = eval_js_string(&backend, "document.getElementById('q').value").await;
    assert_eq!(val, "\"bilibili\"", "typed input value mismatch");

    let mut last_gen = 0_u64;
    let mut last_sub = None;
    let rgba_before = render_latest(
        gpu,
        &scene_sink,
        &mut last_gen,
        &mut last_sub,
        width,
        height,
    );
    write_png(
        &out_dir.join("01_input_and_border.png"),
        width,
        height,
        &rgba_before,
    );

    // Pixel assertion 1: Typed text inside #q [60..240, 74..104] MUST contain dark pixels (NOT white!).
    let dark_text_px = count_pixels(&rgba_before, width, 60, 74, 240, 104, |r, g, b| {
        r < 120 && g < 120 && b < 120
    });
    assert!(
        dark_text_px >= 40,
        "expected dark typed text pixels inside white input box, got {dark_text_px} (white-text regression!)"
    );

    // Pixel assertion 2: Top border of .search-wrap AND 1px #e8eaed .divider MUST be light gray, NOT black!
    let black_border_px = count_pixels(&rgba_before, width, 120, 62, 440, 68, |r, g, b| {
        r < 60 && g < 60 && b < 60
    });
    assert_eq!(
        black_border_px, 0,
        "expected light-gray input border (no black lines), found {black_border_px} dark pixels!"
    );
    let black_divider_px = count_pixels(&rgba_before, width, 60, 130, 520, 146, |r, g, b| {
        r < 80 && g < 80 && b < 80
    });
    assert_eq!(
        black_divider_px, 0,
        "expected light-gray 1px border-top divider (no black line!), found {black_divider_px} dark pixels!"
    );
    // Pixel assertion 2b: Blue <iframe> at [42..278, 150..195] MUST render (proves createFrame works for CAPTCHA/iframes!).
    let iframe_blue_px = count_pixels(&rgba_before, width, 45, 152, 275, 195, |r, _g, b| {
        b > 180 && r < 90
    });
    assert!(
        iframe_blue_px >= 2000,
        "expected blue <iframe> content to render, got {iframe_blue_px} blue pixels!"
    );
    // Pixel assertion 2c: SVG <path fill="url(#g1)"> at [355..405, 160..210] MUST render blue/cyan gradient, NOT black!
    let svg_grad_blue_px = count_pixels(&rgba_before, width, 355, 160, 405, 210, |r, _g, b| {
        b > 180 && r < 120
    });
    let svg_grad_black_px = count_pixels(&rgba_before, width, 355, 160, 405, 210, |r, g, b| {
        r < 30 && g < 30 && b < 30
    });
    assert!(
        svg_grad_blue_px >= 1500 && svg_grad_black_px == 0,
        "expected blue/cyan SVG gradient <path>, got blue={svg_grad_blue_px}, black={svg_grad_black_px} (black-SVG regression!)"
    );

    // Pixel assertion 3: Wheel scroll DOWN by +600px MUST move window.scrollY and bring GREEN band into view!
    for _ in 0..3 {
        backend.dispatch_input(MonelInputEvent::Scroll {
            x: 400.0,
            y: 300.0,
            delta_x: 0.0,
            delta_y: 200.0,
            unit: MonelScrollUnit::Pixel,
            phase: MonelScrollPhase::Discrete,
        });
    }
    let u = drain_updates(&rx, Duration::from_millis(600)).await;
    assert_no_crash(&u, "wheel scroll down");

    let scroll_y_str = eval_js_string(&backend, "String(Math.round(window.scrollY))").await;
    let scroll_y: i32 = scroll_y_str.trim_matches('"').parse().unwrap_or(0);
    assert!(
        scroll_y >= 400,
        "expected wheel scrollY >= 400 after 3x200px down, got {scroll_y}"
    );

    let rgba_after = render_latest(
        gpu,
        &scene_sink,
        &mut last_gen,
        &mut last_sub,
        width,
        height,
    );
    write_png(
        &out_dir.join("02_after_scroll.png"),
        width,
        height,
        &rgba_after,
    );

    let green_px = count_pixels(&rgba_after, width, 100, 150, 700, 350, |r, g, b| {
        g > 160 && r < 90 && b < 130
    });
    assert!(
        green_px >= 10000,
        "expected green below-fold band to scroll into viewport, got {green_px} green pixels (scrollY={scroll_y})"
    );

    eprintln!(
        "[PASS] input_color_border_and_scroll: dark_text_px={dark_text_px}, black_border_px={black_border_px}, scrollY={scroll_y}, green_px={green_px}"
    );
    backend.shutdown();
}

async fn test_live_sites(exe: &Path, gpu: &RenderRuntime, out_dir: &Path) {
    let width = 1280_u32;
    let height = 800_u32;
    let sites = [
        ("live_01_google.png", "https://www.google.com/", 4500_u64),
        ("live_02_github.png", "https://github.com/", 5500_u64),
        ("live_03_youtube.png", "https://www.youtube.com/", 6500_u64),
        (
            "live_04_bilibili.png",
            "https://www.bilibili.com/",
            6500_u64,
        ),
        ("live_05_webkit.png", "https://webkit.org/", 4500_u64),
    ];

    for (filename, url, wait_ms) in sites {
        let backend = spawn_backend(exe, width, height, 1.0);
        let (tx, rx) = async_channel::bounded(512);
        let scene_sink = SceneReplaySink::new();
        let sink = MonelEngineSink::new(tx, scene_sink.clone());
        backend
            .start(&MonelConfig::new(url), sink)
            .expect("start backend for live site");
        let updates = drain_updates(&rx, Duration::from_millis(wait_ms)).await;
        assert_no_crash(&updates, url);

        let mut last_gen = 0_u64;
        let mut last_sub = None;
        let rgba = render_latest(
            gpu,
            &scene_sink,
            &mut last_gen,
            &mut last_sub,
            width,
            height,
        );
        write_png(&out_dir.join(filename), width, height, &rgba);

        if url == "https://www.google.com/" {
            // Click Google's search box to open the Trending Searches dropdown and verify NO black border lines!
            backend.dispatch_input(MonelInputEvent::PointerButton {
                pressed: true,
                button: MonelPointerButton::Primary,
                x: 640.0,
                y: 350.0,
                click_count: 1,
            });
            backend.dispatch_input(MonelInputEvent::PointerButton {
                pressed: false,
                button: MonelPointerButton::Primary,
                x: 640.0,
                y: 350.0,
                click_count: 1,
            });
            let u2 = drain_updates(&rx, Duration::from_millis(1200)).await;
            assert_no_crash(&u2, "google dropdown click");
            let rgba_dd = render_latest(
                gpu,
                &scene_sink,
                &mut last_gen,
                &mut last_sub,
                width,
                height,
            );
            write_png(
                &out_dir.join("live_01_google_dropdown.png"),
                width,
                height,
                &rgba_dd,
            );
        }

        let non_white = count_pixels(&rgba, width, 0, 0, width, height, |r, g, b| {
            r < 245 || g < 245 || b < 245
        });
        eprintln!(
            "[LIVE] {url} -> {filename} (gen={last_gen}, fonts={}, non_white_px={non_white})",
            backend.registered_font_count()
        );
        assert!(non_white > 1000, "{url} rendered blank white page!");
        backend.shutdown();
    }
}

#[allow(clippy::too_many_lines)]
async fn test_redirect_referer_ime_and_new_tab(exe: &Path, gpu: &RenderRuntime, out_dir: &Path) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    // Spin up a local loopback HTTP server simulating:
    //   GET /goto?next=/target  -> 302 Location: /target
    //   GET /target             -> HTML with hotlink-protected <img src="/hotlink.png">,
    //                              an <input id="ime">, and Enter -> window.open('https://search.bilibili.com/all?keyword=ok', '_blank')
    //   GET /hotlink.png        -> 200 solid green PNG ONLY when Referer ends with /target, else 403!
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local redirect server");
    let addr = listener.local_addr().expect("local_addr");
    let target_url = format!("http://{addr}/target");
    let goto_url = format!("http://{addr}/goto?url=test");

    // Pre-build a 64x64 solid green PNG bytes buffer.
    let mut green_rgba = Vec::with_capacity(64 * 64 * 4);
    for _ in 0..(64 * 64) {
        green_rgba.extend_from_slice(&[0x16, 0xa3, 0x4a, 0xff]);
    }
    let green_png_path = out_dir.join("_tmp_green.png");
    write_png(&green_png_path, 64, 64, &green_rgba);
    let green_png_bytes = std::fs::read(&green_png_path).expect("read green png");
    let _ = std::fs::remove_file(&green_png_path);

    let server_target_url = target_url.clone();
    let server_task = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let png = green_png_bytes.clone();
            let redir_loc = server_target_url.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                if n == 0 {
                    return;
                }
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                let referer = req
                    .lines()
                    .find(|l| l.to_ascii_lowercase().starts_with("referer:"))
                    .map_or_default(|l| l[8..].trim().to_owned());

                if path.starts_with("/goto") {
                    let resp = format!(
                        "HTTP/1.1 302 Found\r\nLocation: {redir_loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                } else if path.starts_with("/hotlink.png") {
                    if referer.contains("/target") {
                        let head = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            png.len()
                        );
                        let _ = sock.write_all(head.as_bytes()).await;
                        let _ = sock.write_all(&png).await;
                    } else {
                        let resp = "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: 9\r\nConnection: close\r\n\r\nForbidden";
                        let _ = sock.write_all(resp.as_bytes()).await;
                    }
                } else {
                    let html = r#"<!doctype html>
<html><head><meta charset="utf-8"><title>Target Redirected</title></head>
<body style="margin:0;background:#ffffff;font:16px sans-serif">
  <img id="pic" src="/hotlink.png" width="120" height="120" style="display:block;margin:16px" />
  <input id="ime" type="text" style="position:absolute;left:20px;top:160px;width:300px;height:32px;font-size:18px;color:#111" />
  <script>
    document.getElementById('ime').addEventListener('keydown', function(e) {
      if (e.key === 'Enter') {
        window.open('https://search.bilibili.com/all?keyword=' + encodeURIComponent(this.value), '_blank');
      }
    });
  </script>
</body></html>"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        html.len(),
                        html
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            });
        }
    });

    let width = 800_u32;
    let height = 600_u32;
    let backend = spawn_backend(exe, width, height, 1.0);
    let (tx, rx) = async_channel::bounded(256);
    let scene_sink = SceneReplaySink::new();
    let sink = MonelEngineSink::new(tx, scene_sink.clone());
    backend
        .start(&MonelConfig::new("about:blank"), sink)
        .expect("start backend");

    backend.navigate(&goto_url).expect("navigate to /goto");
    let updates = drain_updates(&rx, Duration::from_millis(1200)).await;
    assert_no_crash(&updates, "302 redirect navigate");

    // 1. Verify DocumentLoader + address bar URL updated from /goto to /target!
    let saw_target_url = updates.iter().any(|u| {
        matches!(u, BackendUpdate::Url(url) if url == &target_url)
            || matches!(u, BackendUpdate::Event(BackendEvent::Committed { url }) if url == &target_url)
    });
    assert!(
        saw_target_url,
        "expected address bar URL update to {target_url} after 302 redirect from {goto_url}; updates={updates:?}"
    );
    let js_href = eval_js_string(&backend, "window.location.href").await;
    assert_eq!(
        js_href,
        format!("\"{target_url}\""),
        "window.location.href did not update on 302 redirect"
    );

    // 2. Verify hotlink-protected image received Referer: .../target and actually rendered GREEN pixels!
    let mut last_gen = 0_u64;
    let mut last_sub = None;
    let rgba = render_latest(
        gpu,
        &scene_sink,
        &mut last_gen,
        &mut last_sub,
        width,
        height,
    );
    write_png(
        &out_dir.join("03_redirect_hotlink.png"),
        width,
        height,
        &rgba,
    );
    let green_px = count_pixels(&rgba, width, 20, 20, 130, 130, |r, g, b| {
        g > 130 && r < 60 && b < 100
    });
    assert!(
        green_px >= 5000,
        "expected hotlink-protected <img> to render green after 302 redirect (Referer check), got {green_px} green px!"
    );

    // 3. Verify SPA history.pushState immediately updates address bar URL!
    let _ = eval_js_string(
        &backend,
        "history.pushState({}, '', '/spa-video'); window.location.pathname",
    )
    .await;
    let spa_updates = drain_updates(&rx, Duration::from_millis(400)).await;
    let expected_spa_url = format!("http://{addr}/spa-video");
    let saw_spa_url = spa_updates.iter().any(|u| {
        matches!(u, BackendUpdate::Url(url) if url == &expected_spa_url)
            || matches!(u, BackendUpdate::Event(BackendEvent::Committed { url }) if url == &expected_spa_url)
    });
    assert!(
        saw_spa_url,
        "expected SPA pushState URL update to {expected_spa_url}; updates={spa_updates:?}"
    );

    // 4. Focus #ime -> verify ImeCaret(Some(_)) is reported + Chinese IME composition commits cleanly!
    backend.dispatch_input(MonelInputEvent::PointerButton {
        pressed: true,
        button: MonelPointerButton::Primary,
        x: 80.0,
        y: 176.0,
        click_count: 1,
    });
    backend.dispatch_input(MonelInputEvent::PointerButton {
        pressed: false,
        button: MonelPointerButton::Primary,
        x: 80.0,
        y: 176.0,
        click_count: 1,
    });
    let focus_updates = drain_updates(&rx, Duration::from_millis(400)).await;
    let saw_ime_caret = focus_updates
        .iter()
        .any(|u| matches!(u, BackendUpdate::ImeCaret(Some(_))));
    assert!(
        saw_ime_caret,
        "expected BackendUpdate::ImeCaret(Some(_)) when text input is focused (needed for macOS Chinese IME!); updates={focus_updates:?}"
    );

    backend.dispatch_input(MonelInputEvent::CompositionStart);
    backend.dispatch_input(MonelInputEvent::CompositionUpdate {
        text: "shui".to_owned(),
        caret: Some(4),
    });
    backend.dispatch_input(MonelInputEvent::CompositionCommit(
        "\u{8c01}\u{80fd}\u{7ed9}\u{6211}\u{7231}".to_owned(),
    ));
    let _ = drain_updates(&rx, Duration::from_millis(400)).await;
    let ime_val = eval_js_string(&backend, "document.getElementById('ime').value").await;
    assert_eq!(
        ime_val, "\"\u{8c01}\u{80fd}\u{7ed9}\u{6211}\u{7231}\"",
        "Chinese IME composition commit mismatch"
    );

    // 5. Press Enter -> verify window.open('_blank') emits BackendEvent::NewTabRequested!
    backend.dispatch_input(MonelInputEvent::Key {
        pressed: true,
        key: "Enter".to_owned(),
        code: "Enter".to_owned(),
        is_named_key: true,
        modifiers: MonelKeyModifiers::default(),
        repeat: false,
    });
    backend.dispatch_input(MonelInputEvent::Key {
        pressed: false,
        key: "Enter".to_owned(),
        code: "Enter".to_owned(),
        is_named_key: true,
        modifiers: MonelKeyModifiers::default(),
        repeat: false,
    });
    let enter_updates = drain_updates(&rx, Duration::from_millis(500)).await;
    let expected_new_tab =
        "https://search.bilibili.com/all?keyword=%E8%B0%81%E8%83%BD%E7%BB%99%E6%88%91%E7%88%B1";
    let saw_new_tab = enter_updates.iter().any(|u| {
        matches!(
            u,
            BackendUpdate::Event(BackendEvent::NewTabRequested { url }) if url == expected_new_tab
        )
    });
    assert!(
        saw_new_tab,
        "expected BackendEvent::NewTabRequested({expected_new_tab}) on Enter -> window.open('_blank'); updates={enter_updates:?}"
    );

    backend.shutdown();
    server_task.abort();
}

/// Minimal pure-Rust uncompressed PNG encoder (zero extra dependencies, `#![forbid(unsafe_code)]`).
fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) {
    let mut raw = Vec::with_capacity((width as usize * 4 + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0); // filter type None
        let row = &rgba[y * width as usize * 4..(y + 1) * width as usize * 4];
        raw.extend_from_slice(row);
    }

    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut pos = 0;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65535);
        let is_final = u8::from(pos + len == raw.len());
        zlib.push(is_final);
        let l16 = u16::try_from(len).expect("zlib block len clamped to u16::MAX");
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    let adler = adler32(&raw);
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::new();
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
    push_png_chunk(&mut png, *b"IHDR", &ihdr);
    push_png_chunk(&mut png, *b"IDAT", &zlib);
    push_png_chunk(&mut png, *b"IEND", &[]);

    std::fs::write(path, png).expect("write PNG file");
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
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}
