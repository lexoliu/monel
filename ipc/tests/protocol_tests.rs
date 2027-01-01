#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::io::Cursor;

use monel_ipc::{
    AsyncFrameReader, AsyncFrameWriter, BlendMode, CircularArc, ColorF32, ColorSpace,
    CompositeOperator, CornerRadii, CursorKind, DrawOp, EngineToHost, FAVICON_SIDE, FillRule,
    FrameReader, FrameWriter, GradientSpread, GradientStop, HostToEngine, ImagePixelFormat,
    ImageSampling, IpcEnvelope, IpcError, LeaseError, LeaseKind, LeaseTable, MAX_ACTIVE_LEASES,
    MAX_DRAW_OPS_PER_FRAME, MAX_HEADER_VALUE_BYTES, MAX_MESSAGE_BYTES, MAX_SHM_LEASE_BYTES,
    MAX_URL_BYTES, MAX_VIEWPORT_DIM, MODIFIER_CONTROL, MODIFIER_SHIFT, PROTOCOL_VERSION,
    PathElement, PointerButtonKind, PositionedGlyph, ProtocolSession, RectF64, SceneReplay,
    SessionError, SessionState, ShmSliceRef, StrokeCap, StrokeJoin, StrokeStyle, Transform2d,
    Validate, ValidationError, VariationSetting, VideoPlaneFormat, decode_envelope_with_limit,
    encode_envelope_with_limit, read_frame, read_frame_async, read_frame_with_limit,
    validate_draw_ops, write_frame, write_frame_async,
};

#[test]
fn media_seek_requires_a_representable_target_and_preserves_the_request_id() {
    let seek = |seconds| EngineToHost::MediaControl {
        player_id: 1,
        action: monel_ipc::MediaControlAction::Seek {
            request_id: std::num::NonZeroU64::new(42).expect("nonzero"),
            seconds,
        },
    };
    for invalid in [-1.0, f64::INFINITY, f64::NAN, f64::MAX] {
        assert!(seek(invalid).validate().is_err());
    }
    let request = IpcEnvelope::new(1, seek(2.3));
    let wire = encode_envelope_with_limit(&request, MAX_MESSAGE_BYTES).expect("encode seek");
    let copy: IpcEnvelope<EngineToHost> =
        decode_envelope_with_limit(&wire, MAX_MESSAGE_BYTES).expect("decode seek");
    assert_eq!(request, copy);
}

fn sample_state_and_clip_ops() -> Vec<DrawOp> {
    vec![
        DrawOp::Save,
        DrawOp::ConcatTransform {
            transform: Transform2d {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 12.5,
                f: 24.0,
            },
        },
        DrawOp::ClipRect {
            rect: RectF64::new(0.0, 0.0, 800.0, 600.0),
        },
        DrawOp::ClipRoundedRect {
            rect: RectF64::new(4.0, 4.0, 792.0, 592.0),
            radii: CornerRadii::uniform(8.0),
        },
        DrawOp::ClipPath {
            elements: vec![
                PathElement::MoveTo { x: 0.0, y: 0.0 },
                PathElement::LineTo { x: 100.0, y: 0.0 },
                PathElement::QuadTo {
                    cx: 120.0,
                    cy: 50.0,
                    x: 100.0,
                    y: 100.0,
                },
                PathElement::CubicTo {
                    c1x: 60.0,
                    c1y: 120.0,
                    c2x: 40.0,
                    c2y: 120.0,
                    x: 0.0,
                    y: 100.0,
                },
                PathElement::Close,
            ],
            fill_rule: FillRule::EvenOdd,
        },
        DrawOp::SetFillColor {
            color: ColorF32::srgb(0.1, 0.2, 0.8, 1.0),
        },
        DrawOp::SetStrokeColor {
            color: ColorF32 {
                r: 1.1,
                g: 0.5,
                b: 0.2,
                a: 0.9,
                space: ColorSpace::ExtendedLinearSrgb,
            },
        },
        DrawOp::SetStrokeStyle {
            style: StrokeStyle {
                width: 2.0,
                cap: StrokeCap::Round,
                join: StrokeJoin::Bevel,
                miter_limit: 4.0,
                dash_pattern: vec![6.0, 3.0],
                dash_offset: 1.5,
            },
        },
        DrawOp::SetAlpha { alpha: 0.85 },
        DrawOp::SetCompositeMode {
            operator: CompositeOperator::SourceOver,
            blend_mode: BlendMode::Multiply,
        },
        DrawOp::SetDropShadow {
            offset_x: 2.0,
            offset_y: 4.0,
            blur_radius: 6.0,
            color: ColorF32::srgb(0.0, 0.0, 0.0, 0.5),
            opacity: 0.75,
        },
    ]
}

fn sample_primitive_and_media_ops() -> Vec<DrawOp> {
    vec![
        DrawOp::FillRect {
            rect: RectF64::new(10.0, 20.0, 200.0, 80.0),
        },
        DrawOp::FillRoundedRect {
            rect: RectF64::new(30.0, 40.0, 120.0, 44.0),
            radii: CornerRadii {
                top_left: 6.0,
                top_right: 6.0,
                bottom_right: 12.0,
                bottom_left: 12.0,
            },
        },
        DrawOp::ClearDropShadow,
        DrawOp::BeginTransparencyLayer {
            opacity: 0.7,
            composite_operator: CompositeOperator::SourceOver,
            blend_mode: BlendMode::Screen,
            blur_sigma: Some(3.0),
        },
        DrawOp::FillPath {
            elements: vec![
                PathElement::MoveTo { x: 1.0, y: 1.0 },
                PathElement::LineTo { x: 50.0, y: 10.0 },
                PathElement::Close,
            ],
            fill_rule: FillRule::NonZero,
        },
        DrawOp::StrokePath {
            elements: vec![
                PathElement::MoveTo { x: 0.0, y: 0.0 },
                PathElement::LineTo { x: 80.0, y: 80.0 },
            ],
        },
        DrawOp::DrawGlyphs {
            font_id: 11,
            font_size: 16.0,
            glyphs: vec![
                PositionedGlyph {
                    glyph_id: 42,
                    x: 10.0,
                    y: 22.0,
                },
                PositionedGlyph {
                    glyph_id: 43,
                    x: 20.5,
                    y: 22.0,
                },
            ],
            variations: vec![VariationSetting {
                tag: u32::from_be_bytes(*b"wght"),
                value: 0.5,
            }],
            synthetic_oblique_skew: 0.0,
            synthetic_bold_px: 0.0,
        },
        DrawOp::DrawImage {
            image_id: 22,
            src_rect: RectF64::new(0.0, 0.0, 64.0, 64.0),
            dst_rect: RectF64::new(100.0, 100.0, 32.0, 32.0),
            sampling: ImageSampling::Linear,
            opacity: 1.0,
        },
        DrawOp::DrawVideoPlane {
            lease_id: 33,
            width: 1280,
            height: 720,
            format: VideoPlaneFormat::Nv12,
            src_rect: RectF64::new(0.0, 0.0, 1280.0, 720.0),
            dst_rect: RectF64::new(0.0, 0.0, 640.0, 360.0),
            opacity: 1.0,
        },
    ]
}

fn sample_gradient_and_close_ops() -> Vec<DrawOp> {
    vec![
        DrawOp::FillLinearGradient {
            rect: RectF64::new(0.0, 0.0, 100.0, 20.0),
            start_x: 0.0,
            start_y: 0.0,
            end_x: 100.0,
            end_y: 0.0,
            spread: GradientSpread::Pad,
            stops: vec![
                GradientStop {
                    offset: 0.0,
                    color: ColorF32::srgb(1.0, 0.0, 0.0, 1.0),
                },
                GradientStop {
                    offset: 1.0,
                    color: ColorF32::srgb(0.0, 0.0, 1.0, 1.0),
                },
            ],
        },
        DrawOp::FillRadialGradient {
            rect: RectF64::new(0.0, 0.0, 100.0, 100.0),
            start_x: 50.0,
            start_y: 50.0,
            start_radius: 0.0,
            end_x: 50.0,
            end_y: 50.0,
            end_radius: 50.0,
            aspect_ratio: 1.0,
            spread: GradientSpread::Reflect,
            stops: vec![
                GradientStop {
                    offset: 0.0,
                    color: ColorF32::srgb(1.0, 1.0, 1.0, 1.0),
                },
                GradientStop {
                    offset: 1.0,
                    color: ColorF32::srgb(0.0, 0.0, 0.0, 0.0),
                },
            ],
        },
        DrawOp::EndTransparencyLayer,
        DrawOp::Restore,
    ]
}

fn sample_all_draw_ops() -> Vec<DrawOp> {
    let mut ops = sample_state_and_clip_ops();
    ops.extend(sample_primitive_and_media_ops());
    ops.extend(sample_gradient_and_close_ops());
    ops
}

fn sample_host_navigation_and_input_messages() -> Vec<HostToEngine> {
    vec![
        HostToEngine::Hello {
            protocol_version: PROTOCOL_VERSION,
            max_message_bytes: 4 * 1024 * 1024,
        },
        HostToEngine::CreatePage {
            page_id: 1,
            width: 1280,
            height: 720,
            scale: 2.0,
        },
        HostToEngine::Navigate {
            page_id: 1,
            url: "https://example.com/".to_owned(),
        },
        HostToEngine::LoadHtml {
            page_id: 1,
            html: "<h1>Hello Monel</h1>".to_owned(),
            base_url: "https://example.com/".to_owned(),
        },
        HostToEngine::Reload { page_id: 1 },
        HostToEngine::Stop { page_id: 1 },
        HostToEngine::GoBack { page_id: 1 },
        HostToEngine::GoForward { page_id: 1 },
        HostToEngine::Resize {
            page_id: 1,
            width: 1440,
            height: 900,
            scale: 2.0,
        },
        HostToEngine::PointerMove {
            page_id: 1,
            x: 120.5,
            y: 340.25,
        },
        HostToEngine::PointerButton {
            page_id: 1,
            x: 120.5,
            y: 340.25,
            button: PointerButtonKind::Primary,
            pressed: true,
            click_count: 1,
        },
        HostToEngine::Wheel {
            page_id: 1,
            x: 120.5,
            y: 340.25,
            delta_x: 0.0,
            delta_y: -48.0,
            precise: true,
            phase: 2,
            momentum_phase: 0,
        },
        HostToEngine::Key {
            page_id: 1,
            key: "a".to_owned(),
            code: "KeyA".to_owned(),
            pressed: true,
            modifiers: MODIFIER_CONTROL | MODIFIER_SHIFT,
        },
        HostToEngine::TextInput {
            page_id: 1,
            text: "hello".to_owned(),
        },
    ]
}

fn sample_host_control_and_reply_messages() -> Vec<HostToEngine> {
    vec![
        HostToEngine::CompositionUpdate {
            page_id: 1,
            text: "ni".to_owned(),
        },
        HostToEngine::CompositionCommit {
            page_id: 1,
            text: "nihao".to_owned(),
        },
        HostToEngine::EvalJs {
            page_id: 1,
            request_id: 10,
            script: "document.title".to_owned(),
        },
        HostToEngine::FindInPage {
            page_id: 1,
            query: "Monel".to_owned(),
            forward: true,
            case_sensitive: false,
        },
        HostToEngine::SetZoom {
            page_id: 1,
            zoom: 1.25,
        },
        HostToEngine::FetchResponseHead {
            request_id: 50,
            status: 200,
            final_url: "https://example.com/".to_owned(),
            headers: vec![("content-type".to_owned(), "text/html".to_owned())],
            mime_type: "text/html".to_owned(),
        },
        HostToEngine::FetchResponseChunk {
            request_id: 50,
            data: vec![0xDE, 0xAD, 0xBE, 0xEF],
        },
        HostToEngine::FetchResponseComplete { request_id: 50 },
        HostToEngine::FetchResponseFailed {
            request_id: 51,
            error: "connection reset".to_owned(),
        },
        HostToEngine::CanvasReadbackReply {
            request_id: 60,
            width: 2,
            height: 2,
            rgba: vec![255; 16],
        },
        HostToEngine::ReleaseLease { lease_id: 99 },
        HostToEngine::ClosePage { page_id: 1 },
        HostToEngine::Shutdown,
    ]
}

fn sample_all_host_messages() -> Vec<HostToEngine> {
    let mut msgs = sample_host_navigation_and_input_messages();
    msgs.extend(sample_host_control_and_reply_messages());
    msgs
}

fn sample_all_engine_messages() -> Vec<EngineToHost> {
    let mut msgs = sample_engine_navigation_and_ui_messages();
    msgs.extend(sample_engine_resource_and_reply_messages());
    msgs
}

fn sample_engine_navigation_and_ui_messages() -> Vec<EngineToHost> {
    vec![
        EngineToHost::Ready {
            protocol_version: PROTOCOL_VERSION,
            engine_name: "monel-webcore".to_owned(),
        },
        EngineToHost::NavigationStarted {
            page_id: 1,
            url: "https://example.com/".to_owned(),
        },
        EngineToHost::NavigationCommitted {
            page_id: 1,
            url: "https://example.com/".to_owned(),
            can_go_back: false,
            can_go_forward: false,
            same_document: false,
        },
        EngineToHost::LoadProgress {
            page_id: 1,
            progress: 0.75,
        },
        EngineToHost::TitleChanged {
            page_id: 1,
            title: "Example Domain".to_owned(),
        },
        EngineToHost::FaviconChanged {
            page_id: 1,
            rgba: vec![0xAB; (FAVICON_SIDE * FAVICON_SIDE * 4) as usize],
        },
        EngineToHost::NavigationFinished {
            page_id: 1,
            url: "https://example.com/".to_owned(),
        },
        EngineToHost::NavigationFailed {
            page_id: 1,
            url: "https://example.invalid/".to_owned(),
            error: "DNS lookup failed".to_owned(),
        },
        EngineToHost::CursorChanged {
            page_id: 1,
            cursor: CursorKind::Pointer,
        },
        EngineToHost::DownloadRequested {
            page_id: 1,
            url: "https://example.com/file.bin".to_owned(),
            suggested_filename: "file.bin".to_owned(),
            mime_type: "application/octet-stream".to_owned(),
        },
    ]
}

fn sample_engine_resource_and_reply_messages() -> Vec<EngineToHost> {
    vec![
        EngineToHost::FetchRequest {
            request_id: 50,
            page_id: 1,
            method: "POST".to_owned(),
            url: "https://example.com/api".to_owned(),
            headers: vec![("accept".to_owned(), "application/json".to_owned())],
            body: b"{\"ok\":true}".to_vec(),
        },
        EngineToHost::FetchCancel { request_id: 50 },
        EngineToHost::RegisterFont {
            font_id: 11,
            content_hash: 0x0102_0304_0506_0708,
            face_index: 0,
            sfnt_bytes: vec![0x00, 0x01, 0x00, 0x00],
            shm_lease: None,
        },
        EngineToHost::RegisterImage {
            image_id: 22,
            width: 2,
            height: 2,
            format: ImagePixelFormat::Rgba8,
            premultiplied: true,
            pixels: vec![0x80; 16],
            shm_lease: None,
        },
        EngineToHost::CommitFrame {
            page_id: 1,
            generation: 1,
            width: 800,
            height: 600,
            scale: 2.0,
            ops: sample_all_draw_ops(),
            lease_id: Some(77),
        },
        EngineToHost::CanvasReadbackRequest {
            request_id: 60,
            page_id: 1,
            x: 0,
            y: 0,
            width: 64,
            height: 64,
        },
        EngineToHost::JsResult {
            request_id: 10,
            ok: true,
            value: "\"Example Domain\"".to_owned(),
        },
        EngineToHost::FindResult {
            page_id: 1,
            match_count: 3,
            active_index: 1,
        },
        EngineToHost::Error {
            code: 42,
            message: "recoverable warning".to_owned(),
        },
    ]
}

fn establish_active_session_with_page_one() -> ProtocolSession {
    let mut session = ProtocolSession::new();
    session
        .on_host_envelope(&IpcEnvelope::new(
            1,
            HostToEngine::Hello {
                protocol_version: PROTOCOL_VERSION,
                max_message_bytes: 2 * 1024 * 1024,
            },
        ))
        .expect("Hello accepted");
    session
        .on_engine_envelope(&IpcEnvelope::new(
            1,
            EngineToHost::Ready {
                protocol_version: PROTOCOL_VERSION,
                engine_name: "monel-webcore".to_owned(),
            },
        ))
        .expect("Ready accepted");
    session
        .on_host_envelope(&IpcEnvelope::new(
            2,
            HostToEngine::CreatePage {
                page_id: 1,
                width: 800,
                height: 600,
                scale: 2.0,
            },
        ))
        .expect("CreatePage accepted");
    session
}

#[test]
fn sync_framed_roundtrip_all_host_and_engine_messages() {
    let mut host_buf = Vec::new();
    let mut writer = FrameWriter::new(&mut host_buf);
    let host_msgs = sample_all_host_messages();
    assert_eq!(host_msgs.len(), 27);
    for (idx, msg) in host_msgs.iter().enumerate() {
        let seq = writer.send(msg.clone()).expect("encode host message");
        assert_eq!(seq, (idx + 1) as u64);
    }

    let mut reader = FrameReader::new(Cursor::new(host_buf));
    for (idx, expected) in host_msgs.iter().enumerate() {
        let env: IpcEnvelope<HostToEngine> = reader.read_frame().expect("decode host message");
        assert_eq!(env.version, PROTOCOL_VERSION);
        assert_eq!(env.seq, (idx + 1) as u64);
        assert_eq!(&env.payload, expected);
    }
    assert!(matches!(
        reader.read_frame::<HostToEngine>(),
        Err(IpcError::ConnectionClosed)
    ));

    let mut engine_buf = Vec::new();
    let engine_msgs = sample_all_engine_messages();
    assert_eq!(engine_msgs.len(), 19);
    for (idx, msg) in engine_msgs.iter().enumerate() {
        let env = IpcEnvelope::new((idx + 1) as u64, msg.clone());
        write_frame(&mut engine_buf, &env).expect("encode engine message");
    }

    let mut cursor = Cursor::new(engine_buf);
    for (idx, expected) in engine_msgs.iter().enumerate() {
        let env: IpcEnvelope<EngineToHost> =
            read_frame(&mut cursor).expect("decode engine message");
        assert_eq!(env.version, PROTOCOL_VERSION);
        assert_eq!(env.seq, (idx + 1) as u64);
        assert_eq!(&env.payload, expected);
    }
    assert!(matches!(
        read_frame::<_, EngineToHost>(&mut cursor),
        Err(IpcError::ConnectionClosed)
    ));
}

#[tokio::test]
async fn async_framed_roundtrip_over_duplex_channel() {
    let (mut client, mut server) = tokio::io::duplex(64 * 1024);

    let send_task = tokio::spawn(async move {
        let mut writer = AsyncFrameWriter::new(&mut client);
        writer
            .send(HostToEngine::Hello {
                protocol_version: PROTOCOL_VERSION,
                max_message_bytes: 1024 * 1024,
            })
            .await
            .expect("send hello");
        writer
            .send(HostToEngine::CreatePage {
                page_id: 7,
                width: 800,
                height: 600,
                scale: 1.0,
            })
            .await
            .expect("send create page");
        writer
            .send(HostToEngine::Shutdown)
            .await
            .expect("send shutdown");
    });

    let mut reader = AsyncFrameReader::new(&mut server);
    let m1: IpcEnvelope<HostToEngine> = reader.read_frame().await.expect("read hello");
    assert_eq!(m1.seq, 1);
    assert!(matches!(m1.payload, HostToEngine::Hello { .. }));

    let m2: IpcEnvelope<HostToEngine> = reader.read_frame().await.expect("read create page");
    assert_eq!(m2.seq, 2);
    assert!(matches!(
        m2.payload,
        HostToEngine::CreatePage { page_id: 7, .. }
    ));

    let m3: IpcEnvelope<HostToEngine> = reader.read_frame().await.expect("read shutdown");
    assert_eq!(m3.seq, 3);
    assert_eq!(m3.payload, HostToEngine::Shutdown);

    send_task.await.expect("writer task");
    assert!(matches!(
        reader.read_frame::<HostToEngine>().await,
        Err(IpcError::ConnectionClosed)
    ));
}

#[test]
fn wire_format_uses_named_maps_le_length_and_binary_or_array_bytes() {
    let env = IpcEnvelope::new(
        5,
        HostToEngine::FetchResponseChunk {
            request_id: 9,
            data: vec![0x01, 0x80, 0xFF],
        },
    );
    let mut framed = Vec::new();
    write_frame(&mut framed, &env).expect("write frame");

    let len = u32::from_le_bytes(framed[0..4].try_into().expect("4-byte prefix")) as usize;
    assert_eq!(len, framed.len() - 4);

    let value = rmpv::decode::read_value(&mut Cursor::new(&framed[4..])).expect("valid msgpack");
    let root = value.as_map().expect("envelope must be a named map");
    assert!(
        root.iter().any(|(k, v)| k.as_str() == Some("version")
            && v.as_u64() == Some(u64::from(PROTOCOL_VERSION)))
    );
    assert!(
        root.iter()
            .any(|(k, v)| k.as_str() == Some("seq") && v.as_u64() == Some(5))
    );
    let payload = root
        .iter()
        .find_map(|(k, v)| (k.as_str() == Some("payload")).then_some(v))
        .and_then(rmpv::Value::as_map)
        .expect("payload must be a named map");
    assert!(
        payload
            .iter()
            .any(|(k, v)| k.as_str() == Some("type") && v.as_str() == Some("FetchResponseChunk"))
    );
    let encoded_data = payload
        .iter()
        .find_map(|(k, v)| (k.as_str() == Some("data")).then_some(v))
        .expect("data field present");
    assert_eq!(encoded_data.as_slice(), Some(&[0x01_u8, 0x80, 0xFF][..]));

    // Also verify a peer encoding `data` as a MessagePack array of u8 decodes cleanly.
    let array_msg = rmpv::Value::Map(vec![
        (
            rmpv::Value::String("version".into()),
            rmpv::Value::from(PROTOCOL_VERSION),
        ),
        (rmpv::Value::String("seq".into()), rmpv::Value::from(6_u64)),
        (
            rmpv::Value::String("payload".into()),
            rmpv::Value::Map(vec![
                (
                    rmpv::Value::String("type".into()),
                    rmpv::Value::String("FetchResponseChunk".into()),
                ),
                (
                    rmpv::Value::String("request_id".into()),
                    rmpv::Value::from(9_u64),
                ),
                (
                    rmpv::Value::String("data".into()),
                    rmpv::Value::Array(vec![
                        rmpv::Value::from(1_u8),
                        rmpv::Value::from(128_u8),
                        rmpv::Value::from(255_u8),
                    ]),
                ),
            ]),
        ),
    ]);
    let mut raw = Vec::new();
    rmpv::encode::write_value(&mut raw, &array_msg).expect("encode array msgpack");
    let decoded: IpcEnvelope<HostToEngine> =
        decode_envelope_with_limit(&raw, MAX_MESSAGE_BYTES).expect("decode array-encoded bytes");
    assert_eq!(
        decoded.payload,
        HostToEngine::FetchResponseChunk {
            request_id: 9,
            data: vec![0x01, 0x80, 0xFF],
        }
    );
}

#[test]
fn negative_framing_rejects_oversized_zero_truncated_malformed_and_wrong_version() {
    let zero_len = 0_u32.to_le_bytes();
    assert!(matches!(
        read_frame::<_, HostToEngine>(&mut Cursor::new(zero_len)),
        Err(IpcError::EmptyFrame)
    ));

    // Oversized frame rejected before reading or allocating body (only 4 bytes provided).
    let oversized_len = u32::try_from(MAX_MESSAGE_BYTES + 1)
        .expect("fits u32")
        .to_le_bytes();
    assert!(matches!(
        read_frame::<_, HostToEngine>(&mut Cursor::new(oversized_len)),
        Err(IpcError::FrameTooLarge { len, max }) if len == MAX_MESSAGE_BYTES + 1 && max == MAX_MESSAGE_BYTES
    ));

    let small_limit_prefix = 512_u32.to_le_bytes();
    assert!(matches!(
        read_frame_with_limit::<_, HostToEngine>(&mut Cursor::new(small_limit_prefix), 256),
        Err(IpcError::FrameTooLarge { len: 512, max: 256 })
    ));

    assert!(matches!(
        read_frame::<_, HostToEngine>(&mut Cursor::new([10_u8, 0])),
        Err(IpcError::TruncatedFrame)
    ));

    let mut truncated = 20_u32.to_le_bytes().to_vec();
    truncated.extend_from_slice(&[0x81, 0xA1, b'x']);
    assert!(matches!(
        read_frame::<_, HostToEngine>(&mut Cursor::new(truncated)),
        Err(IpcError::TruncatedFrame)
    ));

    let mut malformed = 4_u32.to_le_bytes().to_vec();
    malformed.extend_from_slice(&[0xC1, 0xFF, 0xFF, 0xFF]);
    assert!(matches!(
        read_frame::<_, HostToEngine>(&mut Cursor::new(malformed)),
        Err(IpcError::Decode(_))
    ));

    let future_msg = rmpv::Value::Map(vec![
        (
            rmpv::Value::String("version".into()),
            rmpv::Value::from(PROTOCOL_VERSION + 99),
        ),
        (rmpv::Value::String("seq".into()), rmpv::Value::from(1_u64)),
        (
            rmpv::Value::String("payload".into()),
            rmpv::Value::Map(vec![(
                rmpv::Value::String("type".into()),
                rmpv::Value::String("HypotheticalV100Command".into()),
            )]),
        ),
    ]);
    let mut future_payload = Vec::new();
    rmpv::encode::write_value(&mut future_payload, &future_msg).expect("encode future msg");
    let mut future_frame = u32::try_from(future_payload.len())
        .expect("fits u32")
        .to_le_bytes()
        .to_vec();
    future_frame.extend_from_slice(&future_payload);
    assert!(matches!(
        read_frame::<_, HostToEngine>(&mut Cursor::new(future_frame)),
        Err(IpcError::UnsupportedVersion { expected, actual })
            if expected == PROTOCOL_VERSION && actual == PROTOCOL_VERSION + 99
    ));

    let bad_env = IpcEnvelope {
        version: PROTOCOL_VERSION + 1,
        seq: 1,
        payload: HostToEngine::Shutdown,
    };
    assert!(matches!(
        encode_envelope_with_limit(&bad_env, MAX_MESSAGE_BYTES),
        Err(IpcError::UnsupportedVersion {
            expected: PROTOCOL_VERSION,
            actual
        }) if actual == PROTOCOL_VERSION + 1
    ));
}

struct FrameSink {
    capacity_per_write: usize,
    bytes: Vec<u8>,
    writes: usize,
    flushes: usize,
}

impl FrameSink {
    fn new(capacity_per_write: usize) -> Self {
        Self {
            capacity_per_write,
            bytes: Vec::new(),
            writes: 0,
            flushes: 0,
        }
    }
}

impl std::io::Write for FrameSink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let len = bytes.len().min(self.capacity_per_write);
        self.bytes.extend_from_slice(&bytes[..len]);
        self.writes += 1;
        Ok(len)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.flushes += 1;
        Ok(())
    }
}

impl tokio::io::AsyncWrite for FrameSink {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
        bytes: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        std::task::Poll::Ready(std::io::Write::write(&mut *self, bytes))
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(std::io::Write::flush(&mut *self))
    }

    fn poll_shutdown(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }
}

#[tokio::test]
async fn frame_writers_submit_prefix_and_payload_together() {
    let envelope = IpcEnvelope::new(
        1,
        HostToEngine::FetchResponseChunk {
            request_id: 1,
            data: (0..=u8::MAX).collect(),
        },
    );
    let payload = rmp_serde::to_vec_named(&envelope).expect("encode reference payload");
    let limit = payload.len();
    let mut expected = u32::try_from(limit)
        .expect("fits u32")
        .to_le_bytes()
        .to_vec();
    expected.extend_from_slice(&payload);

    // Three bytes forces a short write even within the length field.
    for capacity in [expected.len(), 3] {
        let mut sync = FrameSink::new(capacity);
        let mut asynchronous = FrameSink::new(capacity);
        monel_ipc::write_frame_with_limit(&mut sync, &envelope, limit).expect("write frame");
        monel_ipc::write_frame_async_with_limit(&mut asynchronous, &envelope, limit)
            .await
            .expect("write async frame");
        for sink in [sync, asynchronous] {
            assert_eq!(sink.bytes, expected);
            assert_eq!(sink.writes, expected.len().div_ceil(capacity));
            assert_eq!(sink.flushes, 1);
        }
    }

    let mut rejected = FrameSink::new(expected.len());
    let too_small = limit - 1;
    let errors = [
        monel_ipc::write_frame_with_limit(&mut rejected, &envelope, too_small),
        monel_ipc::write_frame_async_with_limit(&mut rejected, &envelope, too_small).await,
    ];
    for result in errors {
        assert!(
            matches!(result, Err(IpcError::FrameTooLarge { len, max }) if len == limit && max == too_small)
        );
    }
    assert_eq!((rejected.writes, rejected.flushes), (0, 0));
}

#[tokio::test]
async fn async_negative_framing_rejects_oversized_and_truncated() {
    let oversized = u32::try_from(MAX_MESSAGE_BYTES + 128)
        .expect("fits u32")
        .to_le_bytes();
    let mut cursor = Cursor::new(oversized);
    assert!(matches!(
        read_frame_async::<_, HostToEngine>(&mut cursor).await,
        Err(IpcError::FrameTooLarge { .. })
    ));

    let mut buf = Vec::new();
    write_frame_async(
        &mut buf,
        &IpcEnvelope::new(
            1,
            HostToEngine::Hello {
                protocol_version: PROTOCOL_VERSION,
                max_message_bytes: 65536,
            },
        ),
    )
    .await
    .expect("write async frame");
    buf.truncate(buf.len() - 3);
    let mut truncated_cursor = Cursor::new(buf);
    assert!(matches!(
        read_frame_async::<_, HostToEngine>(&mut truncated_cursor).await,
        Err(IpcError::TruncatedFrame)
    ));
}

#[test]
fn draw_op_validation_rejects_nan_inf_and_out_of_range_values() {
    let ops = sample_all_draw_ops();
    let summary = validate_draw_ops(&ops).expect("all valid ops should pass");
    assert_eq!(summary.op_count, ops.len());
    assert_eq!(summary.max_stack_depth, 2);
    assert!(summary.referenced_fonts.contains(&11));
    assert!(summary.referenced_images.contains(&22));
    assert!(summary.referenced_video_leases.contains(&33));

    assert!(matches!(
        DrawOp::FillRect {
            rect: RectF64::new(f64::NAN, 0.0, 10.0, 10.0),
        }
        .validate(),
        Err(ValidationError::InvalidFloat { .. })
    ));
    assert!(matches!(
        DrawOp::ConcatTransform {
            transform: Transform2d {
                a: f64::INFINITY,
                ..Transform2d::IDENTITY
            },
        }
        .validate(),
        Err(ValidationError::InvalidFloat { .. })
    ));
    assert!(matches!(
        DrawOp::SetAlpha { alpha: 1.5 }.validate(),
        Err(ValidationError::InvalidFloat { .. })
    ));
    assert!(matches!(
        DrawOp::SetAlpha { alpha: -0.01 }.validate(),
        Err(ValidationError::InvalidFloat { .. })
    ));
    assert!(matches!(
        DrawOp::SetAlpha { alpha: f32::NAN }.validate(),
        Err(ValidationError::InvalidFloat { .. })
    ));
    assert!(matches!(
        DrawOp::FillRect {
            rect: RectF64::new(0.0, 0.0, -5.0, 10.0),
        }
        .validate(),
        Err(ValidationError::InvalidFloat { .. })
    ));

    let fonts = BTreeSet::new();
    let images = BTreeSet::new();
    assert!(matches!(
        SceneReplay::validate_ops_with_resources(&ops, &fonts, &images),
        Err(ValidationError::UnregisteredResource {
            resource_kind: "font",
            id: 11,
            ..
        })
    ));
}

#[test]
fn draw_op_replay_rejects_unbalanced_stacks_too_many_ops_and_transform_overflow() {
    assert!(matches!(
        validate_draw_ops(&[DrawOp::Restore]),
        Err(ValidationError::UnbalancedStateStack { index: 0, .. })
    ));
    assert!(matches!(
        validate_draw_ops(&[DrawOp::Save]),
        Err(ValidationError::UnbalancedStateStack { index: 1, .. })
    ));

    let cross_stack = vec![
        DrawOp::Save,
        DrawOp::BeginTransparencyLayer {
            opacity: 0.5,
            composite_operator: CompositeOperator::SourceOver,
            blend_mode: BlendMode::Normal,
            blur_sigma: None,
        },
        DrawOp::Restore,
        DrawOp::EndTransparencyLayer,
    ];
    assert!(matches!(
        validate_draw_ops(&cross_stack),
        Err(ValidationError::UnbalancedStateStack { index: 2, .. })
    ));

    let cross_stack_reverse = vec![
        DrawOp::BeginTransparencyLayer {
            opacity: 0.5,
            composite_operator: CompositeOperator::SourceOver,
            blend_mode: BlendMode::Normal,
            blur_sigma: None,
        },
        DrawOp::Save,
        DrawOp::EndTransparencyLayer,
        DrawOp::Restore,
    ];
    assert!(matches!(
        validate_draw_ops(&cross_stack_reverse),
        Err(ValidationError::UnbalancedStateStack { index: 2, .. })
    ));

    let too_many_ops = vec![DrawOp::ClearDropShadow; MAX_DRAW_OPS_PER_FRAME + 1];
    assert!(matches!(
        validate_draw_ops(&too_many_ops),
        Err(ValidationError::TooManyDrawOps { count, max })
            if count == MAX_DRAW_OPS_PER_FRAME + 1 && max == MAX_DRAW_OPS_PER_FRAME
    ));

    let overflow_transforms = vec![
        DrawOp::ConcatTransform {
            transform: Transform2d {
                a: 1e200,
                b: 0.0,
                c: 0.0,
                d: 1e200,
                e: 0.0,
                f: 0.0,
            },
        },
        DrawOp::ConcatTransform {
            transform: Transform2d {
                a: 1e200,
                b: 0.0,
                c: 0.0,
                d: 1e200,
                e: 0.0,
                f: 0.0,
            },
        },
    ];
    assert!(matches!(
        validate_draw_ops(&overflow_transforms),
        Err(ValidationError::InvalidDrawOp { index: 1, .. })
    ));
}

#[test]
fn message_validation_rejects_oversized_urls_bad_dims_and_modifiers() {
    let huge_url = "https://example.com/".to_owned() + &"a".repeat(MAX_URL_BYTES);
    assert!(matches!(
        HostToEngine::Navigate {
            page_id: 1,
            url: huge_url,
        }
        .validate(),
        Err(ValidationError::LengthExceeded { field: "url", .. })
    ));

    assert!(matches!(
        HostToEngine::CreatePage {
            page_id: 1,
            width: MAX_VIEWPORT_DIM + 1,
            height: 600,
            scale: 1.0,
        }
        .validate(),
        Err(ValidationError::InvalidDimensions { .. })
    ));

    assert!(matches!(
        HostToEngine::Key {
            page_id: 1,
            key: "a".to_owned(),
            code: "KeyA".to_owned(),
            pressed: true,
            modifiers: 0b1000_0000,
        }
        .validate(),
        Err(ValidationError::InvalidBitmask {
            field: "modifiers",
            bits: 0b1000_0000
        })
    ));

    assert!(matches!(
        EngineToHost::FindResult {
            page_id: 1,
            match_count: 2,
            active_index: 2,
        }
        .validate(),
        Err(ValidationError::OutOfRange {
            field: "active_index",
            ..
        })
    ));
}

#[test]
fn message_validation_rejects_ambiguous_blobs_and_invalid_shm_slices() {
    assert!(matches!(
        EngineToHost::RegisterFont {
            font_id: 1,
            content_hash: 1,
            face_index: 0,
            sfnt_bytes: Vec::new(),
            shm_lease: None,
        }
        .validate(),
        Err(ValidationError::AmbiguousBlobTransport {
            field: "RegisterFont"
        })
    ));

    assert!(matches!(
        EngineToHost::RegisterFont {
            font_id: 1,
            content_hash: 1,
            face_index: 0,
            sfnt_bytes: vec![1, 2, 3, 4],
            shm_lease: Some(ShmSliceRef {
                lease_id: 1,
                offset: 0,
                len: 4,
            }),
        }
        .validate(),
        Err(ValidationError::AmbiguousBlobTransport {
            field: "RegisterFont"
        })
    ));

    assert!(matches!(
        EngineToHost::RegisterImage {
            image_id: 1,
            width: 4,
            height: 4,
            format: ImagePixelFormat::Rgba8,
            premultiplied: true,
            pixels: vec![0; 10],
            shm_lease: None,
        }
        .validate(),
        Err(ValidationError::ByteLengthMismatch {
            field: "pixels",
            expected: 64,
            actual: 10
        })
    ));

    assert!(matches!(
        ShmSliceRef {
            lease_id: 1,
            offset: u64::MAX - 4,
            len: 16,
        }
        .validate(),
        Err(ValidationError::InvalidShmSlice { .. })
    ));
}

#[test]
fn lease_table_enforces_single_release_bounds_and_crash_revocation() {
    let mut table = LeaseTable::new();

    let token = table
        .acquire(LeaseKind::ShmBuffer, 4096, Some(1))
        .expect("acquire lease");
    let lease_id = token.id();
    assert_eq!(table.active_count(), 1);
    assert!(table.is_active(lease_id));

    let released = table.release_token(token).expect("single release succeeds");
    assert_eq!(released.lease_id, lease_id);
    assert_eq!(table.active_count(), 0);

    assert_eq!(
        table.release_by_id(lease_id),
        Err(LeaseError::DoubleRelease { lease_id })
    );
    assert_eq!(
        table.release_by_id(9999),
        Err(LeaseError::UnknownLease { lease_id: 9999 })
    );
    assert_eq!(
        table.acquire(LeaseKind::ShmBuffer, MAX_SHM_LEASE_BYTES + 1, None),
        Err(LeaseError::InvalidByteLength {
            byte_len: MAX_SHM_LEASE_BYTES + 1,
            max: MAX_SHM_LEASE_BYTES,
        })
    );

    let t2 = table
        .acquire(LeaseKind::ShmBuffer, 1024, Some(2))
        .expect("acquire lease 2");
    let t3 = table
        .acquire(LeaseKind::FrameBuffer, 2048, Some(3))
        .expect("acquire lease 3");
    assert!(
        table
            .validate_active_slice(ShmSliceRef {
                lease_id: t2.id(),
                offset: 512,
                len: 512,
            })
            .is_ok()
    );
    assert!(matches!(
        table.validate_active_slice(ShmSliceRef {
            lease_id: t2.id(),
            offset: 512,
            len: 513,
        }),
        Err(LeaseError::SliceOutOfBounds { .. })
    ));

    let t2_id = t2.id();
    let t3_id = t3.id();
    let revoked = table.revoke_all();
    assert_eq!(revoked.len(), 2);
    assert_eq!(table.active_count(), 0);
    assert_eq!(
        table.release_token(t2),
        Err(LeaseError::LeaseRevoked { lease_id: t2_id })
    );
    assert_eq!(
        table.release_by_id(t3_id),
        Err(LeaseError::LeaseRevoked { lease_id: t3_id })
    );

    let mut cap_table = LeaseTable::new();
    for _ in 0..MAX_ACTIVE_LEASES {
        let _token = cap_table
            .acquire(LeaseKind::FrameBuffer, 64, None)
            .expect("within active cap");
    }
    assert_eq!(
        cap_table.acquire(LeaseKind::FrameBuffer, 64, None),
        Err(LeaseError::TooManyActiveLeases {
            max: MAX_ACTIVE_LEASES
        })
    );
}

#[test]
fn protocol_session_enforces_handshake_and_sequence_order() {
    let mut session = ProtocolSession::new();
    assert_eq!(session.state(), &SessionState::AwaitingHello);

    assert!(matches!(
        session.on_host_message(&HostToEngine::CreatePage {
            page_id: 1,
            width: 800,
            height: 600,
            scale: 1.0,
        }),
        Err(SessionError::OutOfState {
            message: "CreatePage",
            state: "AwaitingHello"
        })
    ));
    assert!(matches!(
        session.on_engine_message(&EngineToHost::Ready {
            protocol_version: PROTOCOL_VERSION,
            engine_name: "monel-webcore".to_owned(),
        }),
        Err(SessionError::OutOfState {
            message: "Ready",
            state: "AwaitingHello"
        })
    ));

    session
        .on_host_envelope(&IpcEnvelope::new(
            1,
            HostToEngine::Hello {
                protocol_version: PROTOCOL_VERSION,
                max_message_bytes: 2 * 1024 * 1024,
            },
        ))
        .expect("Hello accepted");
    assert!(matches!(
        session.state(),
        SessionState::AwaitingReady { .. }
    ));

    assert!(matches!(
        session.on_host_message(&HostToEngine::CreatePage {
            page_id: 1,
            width: 800,
            height: 600,
            scale: 1.0,
        }),
        Err(SessionError::OutOfState {
            message: "CreatePage",
            state: "AwaitingReady"
        })
    ));

    session
        .on_engine_envelope(&IpcEnvelope::new(
            1,
            EngineToHost::Ready {
                protocol_version: PROTOCOL_VERSION,
                engine_name: "monel-webcore".to_owned(),
            },
        ))
        .expect("Ready accepted");
    assert!(session.is_active());

    assert!(matches!(
        session.on_host_envelope(&IpcEnvelope::new(
            1,
            HostToEngine::CreatePage {
                page_id: 1,
                width: 800,
                height: 600,
                scale: 1.0,
            },
        )),
        Err(SessionError::NonMonotonicSequence {
            direction: "host->engine",
            last: 1,
            actual: 1
        })
    ));
}

#[test]
fn favicon_changed_validates_exact_rgba_length_and_live_page() {
    let rgba_len = (FAVICON_SIDE * FAVICON_SIDE * 4) as usize;
    let mut session = establish_active_session_with_page_one();
    session
        .on_engine_message(&EngineToHost::FaviconChanged {
            page_id: 1,
            rgba: vec![0xAB; rgba_len],
        })
        .expect("valid FaviconChanged accepted");

    for actual in [rgba_len - 1, rgba_len + 1] {
        assert!(matches!(
            EngineToHost::FaviconChanged {
                page_id: 1,
                rgba: vec![0; actual],
            }
            .validate(),
            Err(ValidationError::ByteLengthMismatch {
                field: "rgba",
                expected,
                ..
            }) if expected == rgba_len
        ));
    }
    assert!(matches!(
        EngineToHost::FaviconChanged {
            page_id: 0,
            rgba: vec![0; rgba_len],
        }
        .validate(),
        Err(ValidationError::ZeroIdentifier { field: "page_id" })
    ));
    assert!(matches!(
        session.on_engine_message(&EngineToHost::FaviconChanged {
            page_id: 99,
            rgba: vec![0; rgba_len],
        }),
        Err(SessionError::UnknownPage { page_id: 99 })
    ));
}

#[test]
fn protocol_session_enforces_pages_and_fetch_ordering() {
    let mut session = establish_active_session_with_page_one();

    assert!(matches!(
        session.on_host_message(&HostToEngine::CreatePage {
            page_id: 1,
            width: 800,
            height: 600,
            scale: 2.0,
        }),
        Err(SessionError::DuplicatePage { page_id: 1 })
    ));
    assert!(matches!(
        session.on_host_message(&HostToEngine::Navigate {
            page_id: 99,
            url: "https://example.com".to_owned(),
        }),
        Err(SessionError::UnknownPage { page_id: 99 })
    ));

    session
        .on_engine_message(&EngineToHost::FetchRequest {
            request_id: 500,
            page_id: 1,
            method: "GET".to_owned(),
            url: "https://example.com".to_owned(),
            headers: Vec::new(),
            body: Vec::new(),
        })
        .expect("FetchRequest accepted");
    assert!(matches!(
        session.on_host_message(&HostToEngine::FetchResponseChunk {
            request_id: 500,
            data: vec![1, 2, 3],
        }),
        Err(SessionError::InvalidFetchState {
            request_id: 500,
            ..
        })
    ));
    session
        .on_host_message(&HostToEngine::FetchResponseHead {
            request_id: 500,
            status: 200,
            final_url: "https://example.com".to_owned(),
            headers: Vec::new(),
            mime_type: "text/html".to_owned(),
        })
        .expect("FetchResponseHead accepted");
    session
        .on_host_message(&HostToEngine::FetchResponseChunk {
            request_id: 500,
            data: b"<html></html>".to_vec(),
        })
        .expect("FetchResponseChunk accepted");
    session
        .on_host_message(&HostToEngine::FetchResponseComplete { request_id: 500 })
        .expect("FetchResponseComplete accepted");
}

#[test]
fn protocol_session_enforces_frames_and_double_release() {
    let mut session = establish_active_session_with_page_one();

    session
        .on_engine_message(&EngineToHost::RegisterFont {
            font_id: 11,
            content_hash: 123,
            face_index: 0,
            sfnt_bytes: vec![0, 1, 0, 0],
            shm_lease: None,
        })
        .expect("RegisterFont accepted");
    session
        .on_engine_message(&EngineToHost::RegisterImage {
            image_id: 22,
            width: 2,
            height: 2,
            format: ImagePixelFormat::Rgba8,
            premultiplied: true,
            pixels: vec![0xFF; 16],
            shm_lease: None,
        })
        .expect("RegisterImage accepted");

    let summary = session
        .on_engine_message(&EngineToHost::CommitFrame {
            page_id: 1,
            generation: 1,
            width: 800,
            height: 600,
            scale: 2.0,
            ops: sample_all_draw_ops(),
            lease_id: Some(77),
        })
        .expect("CommitFrame accepted")
        .expect("returns SceneReplaySummary");
    assert_eq!(summary.op_count, sample_all_draw_ops().len());
    assert!(session.leases().is_active(77));
    assert!(session.leases().is_active(33));

    assert!(matches!(
        session.on_engine_message(&EngineToHost::CommitFrame {
            page_id: 1,
            generation: 1,
            width: 800,
            height: 600,
            scale: 2.0,
            ops: Vec::new(),
            lease_id: None,
        }),
        Err(SessionError::StaleFrameGeneration {
            page_id: 1,
            last: 1,
            actual: 1
        })
    ));

    session
        .on_host_message(&HostToEngine::ReleaseLease { lease_id: 77 })
        .expect("first release succeeds");
    assert!(matches!(
        session.on_host_message(&HostToEngine::ReleaseLease { lease_id: 77 }),
        Err(SessionError::Lease(LeaseError::DoubleRelease {
            lease_id: 77
        }))
    ));
}

#[test]
fn protocol_session_crash_revokes_leases_and_blocks_further_commands() {
    let mut session = establish_active_session_with_page_one();
    session
        .on_engine_message(&EngineToHost::RegisterFont {
            font_id: 11,
            content_hash: 123,
            face_index: 0,
            sfnt_bytes: vec![0, 1, 0, 0],
            shm_lease: None,
        })
        .expect("RegisterFont accepted");
    session
        .on_engine_message(&EngineToHost::RegisterImage {
            image_id: 22,
            width: 2,
            height: 2,
            format: ImagePixelFormat::Rgba8,
            premultiplied: true,
            pixels: vec![0xFF; 16],
            shm_lease: None,
        })
        .expect("RegisterImage accepted");
    session
        .on_engine_message(&EngineToHost::CommitFrame {
            page_id: 1,
            generation: 1,
            width: 800,
            height: 600,
            scale: 2.0,
            ops: sample_all_draw_ops(),
            lease_id: Some(77),
        })
        .expect("CommitFrame accepted");

    session
        .on_host_message(&HostToEngine::EvalJs {
            page_id: 1,
            request_id: 88,
            script: "1 + 1".to_owned(),
        })
        .expect("EvalJs accepted");
    session
        .on_engine_message(&EngineToHost::FetchRequest {
            request_id: 901,
            page_id: 1,
            method: "GET".to_owned(),
            url: "https://example.com/app.js".to_owned(),
            headers: Vec::new(),
            body: Vec::new(),
        })
        .expect("FetchRequest accepted");

    let report = session.on_engine_crash("SIGSEGV in WebCore layout");
    assert_eq!(report.closed_pages, vec![1]);
    assert_eq!(report.aborted_js_requests, vec![88]);
    assert_eq!(report.aborted_fetches, vec![901]);
    assert_eq!(report.revoked_leases.len(), 2);
    assert!(!session.is_active());
    assert_eq!(session.leases().active_count(), 0);

    assert!(matches!(
        session.on_host_message(&HostToEngine::Navigate {
            page_id: 1,
            url: "https://example.com".to_owned(),
        }),
        Err(SessionError::OutOfState {
            message: "Navigate",
            state: "Failed"
        })
    ));
}

#[test]
fn phase2_engine_envelope_roundtrip() {
    use monel_ipc::phase2::{
        Gpu3dApiKind, Gpu3dCreateContext, LocalStorageRequest, Phase2EngineToHost, RtcCreatePeer,
        RtcIceTransportPolicy, StorageOriginKey, SwRegister, SwUpdateViaCache,
    };

    let origin = StorageOriginKey::from_url_str("https://example.com/app").expect("valid origin");

    let engine_msgs = vec![
        EngineToHost::Phase2 {
            payload: Box::new(Phase2EngineToHost::LocalStorage(LocalStorageRequest::Set {
                request_id: 1,
                page_id: 1,
                origin: origin.clone(),
                key: "theme".to_owned(),
                value: "dark".to_owned(),
            })),
        },
        EngineToHost::Phase2 {
            payload: Box::new(Phase2EngineToHost::SwRegister(SwRegister {
                request_id: 2,
                page_id: 1,
                origin: origin.clone(),
                scope: "https://example.com/".to_owned(),
                script_url: "https://example.com/sw.js".to_owned(),
                update_via_cache: SwUpdateViaCache::Imports,
            })),
        },
        EngineToHost::Phase2 {
            payload: Box::new(Phase2EngineToHost::Gpu3dCreateContext(Gpu3dCreateContext {
                request_id: 3,
                page_id: 1,
                context_id: 10,
                api: Gpu3dApiKind::WebGpu,
                width: 64,
                height: 64,
                alpha: true,
                depth: false,
                stencil: false,
                antialias: false,
            })),
        },
        EngineToHost::Phase2 {
            payload: Box::new(Phase2EngineToHost::RtcCreatePeer(RtcCreatePeer {
                request_id: 4,
                page_id: 1,
                peer_id: 20,
                origin,
                ice_servers: Vec::new(),
                ice_transport_policy: RtcIceTransportPolicy::All,
            })),
        },
    ];

    for (idx, msg) in engine_msgs.into_iter().enumerate() {
        assert_eq!(msg.variant_name(), "Phase2");
        msg.validate().expect("valid EngineToHost::Phase2");
        let env = IpcEnvelope::new((idx + 1) as u64, msg.clone());
        let encoded = encode_envelope_with_limit(&env, MAX_MESSAGE_BYTES)
            .expect("encode EngineToHost::Phase2");
        let decoded: IpcEnvelope<EngineToHost> =
            decode_envelope_with_limit(&encoded, MAX_MESSAGE_BYTES)
                .expect("decode EngineToHost::Phase2");
        assert_eq!(decoded, env);
    }
}

#[test]
fn phase2_host_envelope_roundtrip() {
    use monel_ipc::phase2::{
        Gpu3dReply, LocalStorageReply, Phase2HostToEngine, RtcEvent, RtcSignalingState, SwReply,
    };

    let host_msgs = vec![
        HostToEngine::Phase2 {
            payload: Box::new(Phase2HostToEngine::LocalStorageReply(
                LocalStorageReply::Updated {
                    request_id: 1,
                    page_id: 1,
                    total_bytes: 9,
                },
            )),
        },
        HostToEngine::Phase2 {
            payload: Box::new(Phase2HostToEngine::SwReply(SwReply::Unregistered {
                request_id: 2,
                page_id: 1,
                removed: true,
            })),
        },
        HostToEngine::Phase2 {
            payload: Box::new(Phase2HostToEngine::Gpu3dReply(Gpu3dReply::FramePresented {
                request_id: 3,
                page_id: 1,
                context_id: 10,
                frame_generation: 1,
                target_image_id: 0x4000_0000_0000_000A,
                width: 64,
                height: 64,
                rgba8: Vec::new(),
            })),
        },
        HostToEngine::Phase2 {
            payload: Box::new(Phase2HostToEngine::RtcEvent(RtcEvent::PeerCreated {
                request_id: 4,
                page_id: 1,
                peer_id: 20,
                signaling_state: RtcSignalingState::Stable,
            })),
        },
    ];

    for (idx, msg) in host_msgs.into_iter().enumerate() {
        assert_eq!(msg.variant_name(), "Phase2");
        msg.validate().expect("valid HostToEngine::Phase2");
        let env = IpcEnvelope::new((idx + 1) as u64, msg.clone());
        let encoded = encode_envelope_with_limit(&env, MAX_MESSAGE_BYTES)
            .expect("encode HostToEngine::Phase2");
        let decoded: IpcEnvelope<HostToEngine> =
            decode_envelope_with_limit(&encoded, MAX_MESSAGE_BYTES)
                .expect("decode HostToEngine::Phase2");
        assert_eq!(decoded, env);
    }
}

#[test]
fn phase2_validation_and_session_rules() {
    use monel_ipc::phase2::{
        Gpu3dApiKind, Gpu3dCreateContext, Phase2EngineToHost, Phase2HostToEngine,
        Phase2ValidationError, SwReply,
    };

    // Invalid Phase 2 payload fails Validate with ValidationError::Phase2.
    let bad = EngineToHost::Phase2 {
        payload: Box::new(Phase2EngineToHost::Gpu3dCreateContext(Gpu3dCreateContext {
            request_id: 0,
            page_id: 1,
            context_id: 1,
            api: Gpu3dApiKind::WebGl2,
            width: 64,
            height: 64,
            alpha: true,
            depth: false,
            stencil: false,
            antialias: false,
        })),
    };
    assert!(matches!(
        bad.validate(),
        Err(ValidationError::Phase2(
            Phase2ValidationError::ZeroIdentifier { .. }
        ))
    ));

    // Phase 2 is rejected before Active state.
    let mut unready = ProtocolSession::new();
    let valid_engine = EngineToHost::Phase2 {
        payload: Box::new(Phase2EngineToHost::Gpu3dCreateContext(Gpu3dCreateContext {
            request_id: 1,
            page_id: 1,
            context_id: 7,
            api: Gpu3dApiKind::WebGpu,
            width: 32,
            height: 32,
            alpha: true,
            depth: false,
            stencil: false,
            antialias: false,
        })),
    };
    assert!(matches!(
        unready.on_engine_message(&valid_engine),
        Err(SessionError::OutOfState {
            message: "Phase2",
            ..
        })
    ));

    // Active session requires a valid existing page_id on EngineToHost::Phase2.
    let mut session = establish_active_session_with_page_one();
    let wrong_page = EngineToHost::Phase2 {
        payload: Box::new(Phase2EngineToHost::Gpu3dCreateContext(Gpu3dCreateContext {
            request_id: 1,
            page_id: 99,
            context_id: 7,
            api: Gpu3dApiKind::WebGpu,
            width: 32,
            height: 32,
            alpha: true,
            depth: false,
            stencil: false,
            antialias: false,
        })),
    };
    assert!(matches!(
        session.on_engine_message(&wrong_page),
        Err(SessionError::UnknownPage { page_id: 99 })
    ));

    // Valid EngineToHost::Phase2 and HostToEngine::Phase2 pass in Active state.
    session
        .on_engine_message(&valid_engine)
        .expect("active EngineToHost::Phase2 accepted");
    session
        .on_host_message(&HostToEngine::Phase2 {
            payload: Box::new(Phase2HostToEngine::SwReply(SwReply::Unregistered {
                request_id: 1,
                page_id: 1,
                removed: false,
            })),
        })
        .expect("active HostToEngine::Phase2 accepted");
}

#[test]
fn websocket_ipc_roundtrip() {
    let engine_msgs = [
        EngineToHost::WsConnect {
            ws_id: 1,
            page_id: 1,
            url: "wss://web-platform.test:8443/echo".to_owned(),
            protocols: vec!["chat".to_owned(), "superchat".to_owned()],
        },
        EngineToHost::WsSend {
            ws_id: 1,
            binary: false,
            data: b"hello ws".to_vec(),
        },
        EngineToHost::WsSend {
            ws_id: 1,
            binary: true,
            data: vec![0xDE, 0xAD, 0xBE, 0xEF],
        },
        EngineToHost::WsClose {
            ws_id: 1,
            code: 1000,
            reason: "done".to_owned(),
        },
    ];
    for (idx, msg) in engine_msgs.iter().enumerate() {
        msg.validate().expect("valid Ws* EngineToHost");
        let env = IpcEnvelope::new((idx + 1) as u64, msg.clone());
        let encoded = encode_envelope_with_limit(&env, MAX_MESSAGE_BYTES).expect("encode ws");
        let decoded: IpcEnvelope<EngineToHost> =
            decode_envelope_with_limit(&encoded, MAX_MESSAGE_BYTES).expect("decode ws");
        assert_eq!(decoded, env);
    }

    let host_msgs = [
        HostToEngine::WsOpened {
            ws_id: 1,
            protocol: "chat".to_owned(),
            extensions: String::new(),
        },
        HostToEngine::WsMessage {
            ws_id: 1,
            binary: true,
            data: vec![1, 2, 3],
        },
        HostToEngine::WsError {
            ws_id: 1,
            message: "TLS handshake failed".to_owned(),
        },
        HostToEngine::WsClosed {
            ws_id: 1,
            clean: true,
            code: 1000,
            reason: "normal".to_owned(),
        },
    ];
    for (idx, msg) in host_msgs.iter().enumerate() {
        msg.validate().expect("valid Ws* HostToEngine");
        let env = IpcEnvelope::new((idx + 1) as u64, msg.clone());
        let encoded = encode_envelope_with_limit(&env, MAX_MESSAGE_BYTES).expect("encode ws host");
        let decoded: IpcEnvelope<HostToEngine> =
            decode_envelope_with_limit(&encoded, MAX_MESSAGE_BYTES).expect("decode ws host");
        assert_eq!(decoded, env);
    }
}

#[test]
fn websocket_ipc_validation_and_session_rules() {
    use monel_ipc::{MAX_WS_DATA_BYTES, MAX_WS_PROTOCOLS, MAX_WS_REASON_BYTES};

    assert!(matches!(
        EngineToHost::WsConnect {
            ws_id: 0,
            page_id: 1,
            url: "ws://localhost/echo".to_owned(),
            protocols: Vec::new(),
        }
        .validate(),
        Err(ValidationError::ZeroIdentifier { field: "ws_id" })
    ));
    assert!(matches!(
        EngineToHost::WsConnect {
            ws_id: 1,
            page_id: 1,
            url: "https://example.com/not-ws".to_owned(),
            protocols: Vec::new(),
        }
        .validate(),
        Err(ValidationError::InvalidValue { field: "url", .. })
    ));
    assert!(matches!(
        EngineToHost::WsConnect {
            ws_id: 1,
            page_id: 1,
            url: "ws://localhost/echo".to_owned(),
            protocols: vec!["p".to_owned(); MAX_WS_PROTOCOLS + 1],
        }
        .validate(),
        Err(ValidationError::LengthExceeded {
            field: "protocols",
            ..
        })
    ));
    assert!(matches!(
        EngineToHost::WsSend {
            ws_id: 1,
            binary: true,
            data: vec![0; MAX_WS_DATA_BYTES + 1],
        }
        .validate(),
        Err(ValidationError::LengthExceeded { field: "data", .. })
    ));
    assert!(matches!(
        EngineToHost::WsClose {
            ws_id: 1,
            code: 1000,
            reason: "x".repeat(MAX_WS_REASON_BYTES + 1),
        }
        .validate(),
        Err(ValidationError::LengthExceeded {
            field: "reason",
            ..
        })
    ));

    let connect = EngineToHost::WsConnect {
        ws_id: 1,
        page_id: 1,
        url: "ws://localhost/echo".to_owned(),
        protocols: Vec::new(),
    };
    let mut unready = ProtocolSession::new();
    assert!(matches!(
        unready.on_engine_message(&connect),
        Err(SessionError::OutOfState {
            message: "WsConnect",
            ..
        })
    ));
    let mut session = establish_active_session_with_page_one();
    assert!(matches!(
        session.on_engine_message(&EngineToHost::WsConnect {
            ws_id: 1,
            page_id: 42,
            url: "ws://localhost/echo".to_owned(),
            protocols: Vec::new(),
        }),
        Err(SessionError::UnknownPage { page_id: 42 })
    ));
    session
        .on_engine_message(&connect)
        .expect("active WsConnect accepted");
    session
        .on_host_message(&HostToEngine::WsOpened {
            ws_id: 1,
            protocol: String::new(),
            extensions: String::new(),
        })
        .expect("active WsOpened accepted");
}

fn sample_arc() -> CircularArc {
    CircularArc {
        center_x: 19.5,
        center_y: -7.0,
        radius: 12.5,
        start_angle: 4.0,
        sweep_angle: -std::f64::consts::TAU,
    }
}

#[test]
fn packed_draw_ops_roundtrip_all_opcodes_and_enums() {
    use monel_ipc::{
        decode_packed_draw_ops, encode_packed_draw_ops, for_each_packed_draw_op,
        validate_packed_draw_ops,
    };

    let mut ops = sample_all_draw_ops();
    let arc = sample_arc();
    ops.push(DrawOp::StrokeCircularArc { arc });
    ops.push(DrawOp::FillCircularPie {
        arc: CircularArc {
            sweep_angle: 0.75,
            ..arc
        },
    });
    // Cover blur_sigma: None as well as all ColorSpace / BlendMode / CompositeOperator /
    // StrokeCap / StrokeJoin / ImageSampling / VideoPlaneFormat / GradientSpread values.
    ops.push(DrawOp::BeginTransparencyLayer {
        opacity: 0.5,
        composite_operator: CompositeOperator::PlusDarker,
        blend_mode: BlendMode::PlusLighter,
        blur_sigma: None,
    });
    for space in [
        ColorSpace::Srgb,
        ColorSpace::LinearSrgb,
        ColorSpace::DisplayP3,
        ColorSpace::LinearDisplayP3,
        ColorSpace::Rec2020,
        ColorSpace::ExtendedSrgb,
        ColorSpace::ExtendedLinearSrgb,
    ] {
        ops.push(DrawOp::SetFillColor {
            color: ColorF32 {
                r: 0.25,
                g: 0.5,
                b: 0.75,
                a: 1.0,
                space,
            },
        });
    }
    for (cap, join) in [
        (StrokeCap::Butt, StrokeJoin::Miter),
        (StrokeCap::Round, StrokeJoin::Round),
        (StrokeCap::Square, StrokeJoin::Bevel),
    ] {
        ops.push(DrawOp::SetStrokeStyle {
            style: StrokeStyle {
                width: 1.5,
                cap,
                join,
                miter_limit: 4.0,
                dash_pattern: vec![2.0, 4.0],
                dash_offset: 0.5,
            },
        });
    }
    for raw_op in 0..=13_u8 {
        let operator = CompositeOperator::from_webcore(raw_op).expect("valid operator");
        ops.push(DrawOp::SetCompositeMode {
            operator,
            blend_mode: BlendMode::from_webcore((raw_op % 18) + 1).expect("valid blend"),
        });
    }
    for raw_blend in 1..=18_u8 {
        ops.push(DrawOp::SetCompositeMode {
            operator: CompositeOperator::SourceOver,
            blend_mode: BlendMode::from_webcore(raw_blend).expect("valid blend"),
        });
    }
    ops.push(DrawOp::EndTransparencyLayer);

    let packed = encode_packed_draw_ops(&ops);
    let decoded = decode_packed_draw_ops(&packed).expect("decode all packed opcodes");
    assert_eq!(decoded, ops);
    let streamed = for_each_packed_draw_op(
        &packed,
        |error| error,
        |index, op| {
            assert_eq!(op, &ops[index]);
            Ok(())
        },
    )
    .expect("stream all packed opcodes");
    assert_eq!(streamed, ops.len());

    // Every strict prefix must fail cleanly with truncation error.
    for cut in 0..packed.len() {
        let prefix = &packed[..cut];
        assert_eq!(
            decode_packed_draw_ops(prefix).expect_err("truncated display list"),
            validate_packed_draw_ops(prefix).expect_err("truncated display list"),
            "decoders disagree at byte {cut}"
        );
    }

    // Trailing byte must fail cleanly.
    let mut with_trailing = packed;
    with_trailing.push(0);
    assert!(matches!(
        decode_packed_draw_ops(&with_trailing),
        Err(ValidationError::InvalidValue {
            field: "packed_ops",
            ..
        })
    ));
}

#[test]
fn rejects_invalid_circular_geometry_before_replay() {
    use monel_ipc::{decode_packed_draw_ops, encode_packed_draw_ops, validate_packed_draw_ops};
    let arc = sample_arc();
    for invalid in [
        CircularArc {
            center_x: f64::NAN,
            ..arc
        },
        CircularArc {
            center_y: f64::INFINITY,
            ..arc
        },
        CircularArc { radius: 0.0, ..arc },
        CircularArc {
            radius: f64::MAX,
            ..arc
        },
        CircularArc {
            start_angle: -1.0,
            ..arc
        },
        CircularArc {
            sweep_angle: 0.0,
            ..arc
        },
        CircularArc {
            sweep_angle: -7.0,
            ..arc
        },
        CircularArc {
            sweep_angle: f64::NAN,
            ..arc
        },
    ] {
        for op in [
            DrawOp::StrokeCircularArc { arc: invalid },
            DrawOp::FillCircularPie { arc: invalid },
        ] {
            assert!(op.validate().is_err());
            let bytes = encode_packed_draw_ops(&[op]);
            assert!(decode_packed_draw_ops(&bytes).is_err());
            assert!(validate_packed_draw_ops(&bytes).is_err());
        }
    }
}

#[test]
fn packed_draw_ops_reject_unknown_tags_oversized_counts_and_bad_values() {
    use monel_ipc::decode_packed_draw_ops;

    // Oversized op_count rejected immediately without OOM.
    let huge_count = (u32::try_from(MAX_DRAW_OPS_PER_FRAME).unwrap() + 1).to_le_bytes();
    assert!(matches!(
        decode_packed_draw_ops(&huge_count),
        Err(ValidationError::TooManyDrawOps { .. })
    ));

    // Unknown opcode tag 26.
    let mut bad_op = Vec::new();
    bad_op.extend_from_slice(&1_u32.to_le_bytes());
    bad_op.push(26);
    assert!(matches!(
        decode_packed_draw_ops(&bad_op),
        Err(ValidationError::InvalidValue {
            field: "packed_ops.op_tag",
            ..
        })
    ));

    // Invalid has_blur == 2 in BeginTransparencyLayer (tag 13).
    let mut bad_blur = Vec::new();
    bad_blur.extend_from_slice(&1_u32.to_le_bytes());
    bad_blur.push(13);
    bad_blur.extend_from_slice(&1.0_f32.to_le_bytes());
    bad_blur.push(2); // SourceOver
    bad_blur.push(0); // Normal
    bad_blur.push(2); // invalid has_blur
    assert!(matches!(
        decode_packed_draw_ops(&bad_blur),
        Err(ValidationError::InvalidValue {
            field: "layer.has_blur",
            ..
        })
    ));

    // Invalid ColorSpace == 7 in SetFillColor (tag 6).
    let mut bad_space = Vec::new();
    bad_space.extend_from_slice(&1_u32.to_le_bytes());
    bad_space.push(6);
    for _ in 0..4 {
        bad_space.extend_from_slice(&1.0_f32.to_le_bytes());
    }
    bad_space.push(7);
    assert!(matches!(
        decode_packed_draw_ops(&bad_space),
        Err(ValidationError::InvalidValue {
            field: "color.space",
            ..
        })
    ));

    // Unbalanced Save without Restore fails validate_draw_ops.
    let mut unbalanced = Vec::new();
    unbalanced.extend_from_slice(&1_u32.to_le_bytes());
    unbalanced.push(0); // Save
    assert!(matches!(
        decode_packed_draw_ops(&unbalanced),
        Err(ValidationError::UnbalancedStateStack { .. })
    ));
}

#[test]
fn commit_frame_packed_envelope_and_session_rules() {
    use monel_ipc::encode_packed_draw_ops;

    let ops = sample_all_draw_ops();
    let packed_ops = encode_packed_draw_ops(&ops);
    let msg = EngineToHost::CommitFramePacked {
        page_id: 1,
        generation: 1,
        width: 800,
        height: 600,
        scale: 2.0,
        packed_ops,
        lease_id: Some(77),
    };
    assert_eq!(msg.variant_name(), "CommitFramePacked");
    msg.validate().expect("CommitFramePacked validates");

    let env = IpcEnvelope::new(10, msg.clone());
    let encoded =
        encode_envelope_with_limit(&env, MAX_MESSAGE_BYTES).expect("encode CommitFramePacked");
    let decoded: IpcEnvelope<EngineToHost> =
        decode_envelope_with_limit(&encoded, MAX_MESSAGE_BYTES).expect("decode CommitFramePacked");
    assert_eq!(decoded, env);

    let mut session = establish_active_session_with_page_one();
    session
        .on_engine_message(&EngineToHost::RegisterFont {
            font_id: 11,
            content_hash: 123,
            face_index: 0,
            sfnt_bytes: vec![0, 1, 0, 0],
            shm_lease: None,
        })
        .expect("RegisterFont accepted");
    session
        .on_engine_message(&EngineToHost::RegisterImage {
            image_id: 22,
            width: 2,
            height: 2,
            format: ImagePixelFormat::Rgba8,
            premultiplied: true,
            pixels: vec![0xFF; 16],
            shm_lease: None,
        })
        .expect("RegisterImage accepted");

    let (summary, decoded_ops) = session
        .on_engine_envelope_take_ops(&env)
        .expect("CommitFramePacked accepted by ProtocolSession");
    assert_eq!(summary.expect("summary").op_count, ops.len());
    assert_eq!(decoded_ops.expect("decoded ops"), ops);
    assert!(session.leases().is_active(77));
    assert!(session.leases().is_active(33));

    // Stale generation is rejected identically to CommitFrame.
    let stale = IpcEnvelope::new(11, msg);
    assert!(matches!(
        session.on_engine_envelope(&stale),
        Err(SessionError::StaleFrameGeneration {
            page_id: 1,
            last: 1,
            actual: 1
        })
    ));
}

#[test]
fn fetch_request_accepts_64kib_url_and_large_headers_but_rejects_oversized() {
    let prefix = "https://data.bilibili.com/log/web?payload=";
    let url_64kib = format!("{prefix}{}", "a".repeat(65_536 - prefix.len()));
    assert_eq!(url_64kib.len(), 65_536);

    let req_64kib = EngineToHost::FetchRequest {
        request_id: 1,
        page_id: 1,
        method: "GET".to_owned(),
        url: url_64kib,
        headers: vec![("cookie".to_owned(), "k=".to_owned() + &"v".repeat(32_766))],
        body: Vec::new(),
    };
    req_64kib
        .validate()
        .expect("65,536-byte FetchRequest URL and 32 KiB header must succeed");

    let mut session = establish_active_session_with_page_one();
    session
        .on_engine_message(&req_64kib)
        .expect("ProtocolSession accepts 65,536-byte FetchRequest URL");

    let url_at_limit = format!("{prefix}{}", "b".repeat(MAX_URL_BYTES - prefix.len()));
    assert_eq!(url_at_limit.len(), MAX_URL_BYTES);
    EngineToHost::FetchRequest {
        request_id: 2,
        page_id: 1,
        method: "GET".to_owned(),
        url: url_at_limit,
        headers: vec![("cookie".to_owned(), "c".repeat(MAX_HEADER_VALUE_BYTES))],
        body: Vec::new(),
    }
    .validate()
    .expect("URL at MAX_URL_BYTES and header at MAX_HEADER_VALUE_BYTES must succeed");

    let url_over_limit = format!("{prefix}{}", "c".repeat(MAX_URL_BYTES + 1 - prefix.len()));
    assert_eq!(url_over_limit.len(), MAX_URL_BYTES + 1);
    assert!(matches!(
        EngineToHost::FetchRequest {
            request_id: 3,
            page_id: 1,
            method: "GET".to_owned(),
            url: url_over_limit,
            headers: Vec::new(),
            body: Vec::new(),
        }
        .validate(),
        Err(ValidationError::LengthExceeded {
            field: "url",
            len,
            max: MAX_URL_BYTES,
        }) if len == MAX_URL_BYTES + 1
    ));

    assert!(matches!(
        EngineToHost::FetchRequest {
            request_id: 4,
            page_id: 1,
            method: "GET".to_owned(),
            url: "https://example.com/".to_owned(),
            headers: vec![("cookie".to_owned(), "x".repeat(MAX_HEADER_VALUE_BYTES + 1))],
            body: Vec::new(),
        }
        .validate(),
        Err(ValidationError::LengthExceeded {
            field: "header.value",
            len,
            max: MAX_HEADER_VALUE_BYTES,
        }) if len == MAX_HEADER_VALUE_BYTES + 1
    ));
}

#[test]
fn video_seek_success_requires_an_uploaded_frame_but_failure_does_not() {
    let reply = |seq, image, error: &str| HostToEngine::MediaStateUpdate {
        player_id: 7,
        current_time_s: 2.3,
        duration_s: 4.0,
        width: 96,
        height: 54,
        ready_state: 2,
        paused: true,
        ended: false,
        has_video: true,
        has_audio: false,
        completed_seek_id: 11,
        frame_sequence: seq,
        video_image_id: image,
        buffered: vec![(0.0, 4.0)],
        error_message: error.to_owned(),
    };
    assert!(reply(0, 1, "").validate().is_err());
    assert!(reply(1, 0, "").validate().is_err());
    for update in [reply(1, 1, ""), reply(0, 0, "decoder failed")] {
        let envelope = IpcEnvelope::new(1, update);
        let wire = encode_envelope_with_limit(&envelope, MAX_MESSAGE_BYTES).expect("encode reply");
        let copy: IpcEnvelope<HostToEngine> =
            decode_envelope_with_limit(&wire, MAX_MESSAGE_BYTES).expect("decode reply");
        assert_eq!(envelope, copy);
    }
}
