//! Version-controlled local acceptance application for Monel.

use std::net::SocketAddr;

use axum::{
    Router,
    body::Body,
    extract::{
        Path,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use clap::Parser;
use futures_util::SinkExt;
use tracing::info;
use tracing_subscriber::EnvFilter;

const INDEX_HTML: &str = include_str!("../index.html");
const APPEARANCE_HTML: &str = include_str!("../appearance.html");
const APPEARANCE_JS: &str = include_str!("../appearance.js");
const MASK_HTML: &str = include_str!("../mask.html");
const FOCUS_HTML: &str = include_str!("../focus.html");
const FOCUS_JS: &str = include_str!("../focus.js");
const PATTERN_HTML: &str = include_str!("../pattern.html");
const PATTERN_JS: &str = include_str!("../pattern.js");
const TILE_SVG: &str = include_str!("../tile.svg");
const FILTER_HTML: &str = include_str!("../filter.html");
const DROP_SHADOW_HTML: &str = include_str!("../drop-shadow.html");
const STROKE_HTML: &str = include_str!("../stroke.html");
const COMPOSITE_HTML: &str = include_str!("../composite.html");
const CONTROLS_HTML: &str = include_str!("../controls.html");
const SVG_FILTERS_HTML: &str = include_str!("../svg-filters.html");
const ORIENTATION_HTML: &str = include_str!("../orientation.html");
const ORIENTATION_JS: &str = include_str!("../orientation.js");
const GLYPH_COORDINATES_HTML: &str = include_str!("../glyph-coordinates.html");
const PARTIAL_REPAINT_HTML: &str = include_str!("../partial-repaint.html");
const TILED_BACKGROUND_HTML: &str = include_str!("../tiled-background.html");
const OVERLAY_REPAINT_HTML: &str = include_str!("../overlay-repaint.html");
const OVERLAY_REPAINT_JS: &str = include_str!("../overlay-repaint.js");
const PARSER_STACK_OVERFLOW_HTML: &str =
    include_str!("../parser-stack-overflow-does-not-crash.html");
const ORIENTATION_IMAGES: [&[u8]; 8] = [
    include_bytes!("../../WebKit/LayoutTests/fast/images/resources/exif-orientation-1-ul.jpg"),
    include_bytes!("../../WebKit/LayoutTests/fast/images/resources/exif-orientation-2-ur.jpg"),
    include_bytes!("../../WebKit/LayoutTests/fast/images/resources/exif-orientation-3-lr.jpg"),
    include_bytes!("../../WebKit/LayoutTests/fast/images/resources/exif-orientation-4-lol.jpg"),
    include_bytes!("../../WebKit/LayoutTests/fast/images/resources/exif-orientation-5-lu.jpg"),
    include_bytes!("../../WebKit/LayoutTests/fast/images/resources/exif-orientation-6-ru.jpg"),
    include_bytes!("../../WebKit/LayoutTests/fast/images/resources/exif-orientation-7-rl.jpg"),
    include_bytes!("../../WebKit/LayoutTests/fast/images/resources/exif-orientation-8-llo.jpg"),
];
const APP_JS: &str = include_str!("../app.js");
const MODULE_PROBE_JS: &str = include_str!("../module-probe.js");
const DYNAMIC_PROBE_JS: &str = include_str!("../dynamic-probe.js");
const SERVICE_WORKER_JS: &str = include_str!("../service-worker.js");
const STYLES_CSS: &str = include_str!("../styles.css");
const SEARCH_SVG: &str = include_str!("../search.svg");

#[derive(Debug, Parser)]
#[command(name = "monel-acceptance")]
struct Arguments {
    /// Socket address used by the local acceptance application.
    #[arg(long)]
    bind: SocketAddr,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();
    let arguments = Arguments::parse();
    let listener = tokio::net::TcpListener::bind(arguments.bind)
        .await
        .expect("failed to bind Monel acceptance server");
    let address = listener
        .local_addr()
        .expect("acceptance listener has no local address");
    info!(%address, "Monel acceptance server listening");
    axum::serve(listener, application())
        .await
        .expect("Monel acceptance server failed");
}

fn application() -> Router {
    Router::new()
        .route("/", get(index))
        .route("/appearance", get(appearance))
        .route("/appearance.js", get(appearance_javascript))
        .route("/mask", get(mask))
        .route("/focus", get(focus))
        .route("/focus.js", get(focus_javascript))
        .route("/pattern", get(pattern))
        .route("/pattern.js", get(pattern_javascript))
        .route("/tile.svg", get(tile_svg))
        .route("/filter", get(filter))
        .route("/drop-shadow", get(drop_shadow))
        .route("/stroke", get(stroke))
        .route("/composite", get(composite))
        .route("/controls", get(controls))
        .route("/svg-filters", get(svg_filters))
        .route("/empty.mp4", get(async || StatusCode::NO_CONTENT))
        .route("/motion.mp4", get(motion_video))
        .route("/orientation", get(orientation))
        .route("/glyph-coordinates", get(glyph_coordinates))
        .route("/partial-repaint", get(partial_repaint))
        .route("/tiled-background", get(tiled_background))
        .route("/overlay-repaint", get(overlay_repaint))
        .route("/overlay-repaint.js", get(overlay_repaint_javascript))
        .route("/parser-stack-overflow", get(parser_stack_overflow))
        .route("/orientation.js", get(orientation_javascript))
        .route("/orientation/{fixture}", get(orientation_fixture))
        .route("/app.js", get(javascript))
        .route("/module-probe.js", get(module_probe_javascript))
        .route("/dynamic-probe.js", get(dynamic_probe_javascript))
        .route("/service-worker.js", get(service_worker_javascript))
        .route("/websocket", get(websocket))
        .route("/styles.css", get(stylesheet))
        .route("/search.svg", get(search_svg))
        .route("/echo", post(echo))
        .route("/redirect-303", post(redirect_303))
        .route("/redirect-target", get(redirect_target))
        .fallback(not_found)
}

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn appearance() -> Html<&'static str> {
    Html(APPEARANCE_HTML)
}

async fn appearance_javascript() -> Response {
    javascript_response(APPEARANCE_JS)
}

async fn mask() -> Html<&'static str> {
    Html(MASK_HTML)
}

async fn focus() -> Html<&'static str> {
    Html(FOCUS_HTML)
}

async fn focus_javascript() -> Response {
    (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        FOCUS_JS,
    )
        .into_response()
}

async fn pattern() -> Html<&'static str> {
    Html(PATTERN_HTML)
}

async fn pattern_javascript() -> Response {
    (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        PATTERN_JS,
    )
        .into_response()
}

async fn tile_svg() -> Response {
    (
        [(header::CONTENT_TYPE, "image/svg+xml; charset=utf-8")],
        TILE_SVG,
    )
        .into_response()
}

async fn filter() -> Html<&'static str> {
    Html(FILTER_HTML)
}

async fn drop_shadow() -> Html<&'static str> {
    Html(DROP_SHADOW_HTML)
}

async fn stroke() -> Html<&'static str> {
    Html(STROKE_HTML)
}

async fn composite() -> Html<&'static str> {
    Html(COMPOSITE_HTML)
}

async fn controls() -> Html<&'static str> {
    Html(CONTROLS_HTML)
}

async fn svg_filters() -> Html<&'static str> {
    Html(SVG_FILTERS_HTML)
}

async fn orientation() -> Html<&'static str> {
    Html(ORIENTATION_HTML)
}

async fn glyph_coordinates() -> Html<&'static str> {
    Html(GLYPH_COORDINATES_HTML)
}

async fn partial_repaint() -> Html<&'static str> {
    Html(PARTIAL_REPAINT_HTML)
}

async fn tiled_background() -> Html<&'static str> {
    Html(TILED_BACKGROUND_HTML)
}

async fn overlay_repaint() -> Html<&'static str> {
    Html(OVERLAY_REPAINT_HTML)
}

async fn overlay_repaint_javascript() -> Response {
    (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        OVERLAY_REPAINT_JS,
    )
        .into_response()
}

async fn parser_stack_overflow() -> Html<&'static str> {
    Html(PARSER_STACK_OVERFLOW_HTML)
}

async fn orientation_javascript() -> Response {
    (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        ORIENTATION_JS,
    )
        .into_response()
}

async fn motion_video(headers: HeaderMap) -> Response {
    let clip = include_bytes!("../../WebKit/LayoutTests/media/content/test.mp4");
    let common = [
        (header::CONTENT_TYPE, "video/mp4"),
        (header::ACCEPT_RANGES, "bytes"),
    ];
    let Some(value) = headers.get(header::RANGE) else {
        return (common, clip.as_slice()).into_response();
    };
    let length = clip.len() as u64;
    let ranges = value.to_str().ok().and_then(|text| {
        http_range_header::parse_range_header(text)
            .and_then(|ranges| ranges.validate(length))
            .ok()
    });
    let Some([range]) = ranges.as_deref() else {
        return (
            StatusCode::RANGE_NOT_SATISFIABLE,
            [(header::CONTENT_RANGE, format!("bytes */{length}"))],
        )
            .into_response();
    };
    let (start, end) = (*range.start(), *range.end());
    let bytes = &clip[usize::try_from(start).expect("validated start")
        ..=usize::try_from(end).expect("validated end")];
    (
        StatusCode::PARTIAL_CONTENT,
        common,
        [(
            header::CONTENT_RANGE,
            format!("bytes {start}-{end}/{length}"),
        )],
        bytes,
    )
        .into_response()
}

async fn orientation_fixture(Path(fixture): Path<String>) -> Response {
    let orientation = fixture
        .strip_suffix(".jpg")
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| (1..=ORIENTATION_IMAGES.len()).contains(value));
    let Some(orientation) = orientation else {
        return StatusCode::NOT_FOUND.into_response();
    };
    (
        [(header::CONTENT_TYPE, "image/jpeg")],
        ORIENTATION_IMAGES[orientation - 1],
    )
        .into_response()
}

async fn javascript() -> Response {
    (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        APP_JS,
    )
        .into_response()
}

async fn module_probe_javascript() -> Response {
    javascript_response(MODULE_PROBE_JS)
}

async fn dynamic_probe_javascript() -> Response {
    javascript_response(DYNAMIC_PROBE_JS)
}

async fn service_worker_javascript() -> Response {
    javascript_response(SERVICE_WORKER_JS)
}

fn javascript_response(source: &'static str) -> Response {
    (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        source,
    )
        .into_response()
}

async fn websocket(upgrade: WebSocketUpgrade) -> Response {
    upgrade.on_upgrade(websocket_echo)
}

async fn websocket_echo(mut socket: WebSocket) {
    while let Some(message) = socket.recv().await {
        let message = message.expect("Monel acceptance WebSocket receive failed");
        match message {
            Message::Text(text) => socket
                .send(Message::Text(text))
                .await
                .expect("Monel acceptance WebSocket text echo failed"),
            Message::Binary(bytes) => socket
                .send(Message::Binary(bytes))
                .await
                .expect("Monel acceptance WebSocket binary echo failed"),
            Message::Ping(bytes) => socket
                .send(Message::Pong(bytes))
                .await
                .expect("Monel acceptance WebSocket pong failed"),
            Message::Pong(_) => {}
            Message::Close(_) => {
                socket
                    .flush()
                    .await
                    .expect("Monel acceptance WebSocket close flush failed");
                return;
            }
        }
    }
}

async fn stylesheet() -> Response {
    (
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        STYLES_CSS,
    )
        .into_response()
}

async fn search_svg() -> Response {
    (
        [(header::CONTENT_TYPE, "image/svg+xml; charset=utf-8")],
        SEARCH_SVG,
    )
        .into_response()
}

async fn echo(body: Body) -> Body {
    body
}

async fn redirect_303() -> impl IntoResponse {
    (
        StatusCode::SEE_OTHER,
        [(header::LOCATION, "/redirect-target")],
    )
}

async fn redirect_target() -> &'static str {
    "redirected"
}

async fn not_found() -> StatusCode {
    StatusCode::NOT_FOUND
}
