#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::Cursor;

use monel_ipc::{
    BlendMode, CANVAS_2D_IMAGE_ID_BASE, ColorF32, ColorSpace, CornerRadii, DrawOp, EngineToHost,
    GPU_3D_IMAGE_ID_BASE, GPU_SLOT_NAMESPACE_MASK, HostToEngine, ImagePixelFormat, ImageSampling,
    IpcEnvelope, LayerAnimation, LayerAnimationDirection, LayerAnimationFillMode,
    LayerAnimationKeyframe, LayerAnimationValue, LayerContentKind, LayerMutation, LayerProperties,
    LayerTimingFunction, MAX_ANIMATIONS_PER_LAYER, MAX_CANVAS_2D_DIM, MAX_CANVASES_PER_PAGE,
    MAX_KEYFRAMES_PER_ANIMATION, MAX_LAYER_BLUR_SIGMA, MAX_LAYERS_PER_PAGE, PROTOCOL_VERSION,
    ProtocolSession, RectF64, SessionError, Transform2d, VIDEO_IMAGE_ID_BASE, Validate,
    ValidationError, canvas_2d_image_id, encode_packed_draw_ops, read_frame,
    validate_layer_tree_acyclic, validate_packed_draw_ops, write_frame,
};

fn sample_layer_properties() -> LayerProperties {
    LayerProperties {
        bounds: RectF64::new(0.0, 0.0, 400.0, 300.0),
        anchor_point: [0.5, 0.5],
        transform: Transform2d::IDENTITY,
        scroll_offset: [0.0, 12.5],
        opacity: 0.9,
        blend_mode: BlendMode::Normal,
        masks_to_bounds: true,
        rounded_clip: Some((
            RectF64::new(0.0, 0.0, 400.0, 300.0),
            CornerRadii::uniform(12.0),
        )),
        blur_sigma: Some(4.0),
        backdrop_blur_sigma: Some(8.0),
        z_order: 2,
        animations: Vec::new(),
    }
}

fn sample_rect_packed_ops() -> (Vec<u8>, u32) {
    let ops = vec![
        DrawOp::SetFillColor {
            color: ColorF32::srgb(0.2, 0.6, 0.9, 1.0),
        },
        DrawOp::FillRect {
            rect: RectF64::new(0.0, 0.0, 64.0, 64.0),
        },
    ];
    let count = u32::try_from(ops.len()).expect("fits u32");
    (encode_packed_draw_ops(&ops), count)
}

fn active_session_with_page_one() -> ProtocolSession {
    let mut session = ProtocolSession::new();
    session
        .on_host_message(&HostToEngine::Hello {
            protocol_version: PROTOCOL_VERSION,
            max_message_bytes: 4 * 1024 * 1024,
        })
        .expect("Hello");
    session
        .on_engine_message(&EngineToHost::Ready {
            protocol_version: PROTOCOL_VERSION,
            engine_name: "monel-webcore".to_owned(),
        })
        .expect("Ready");
    session
        .on_host_message(&HostToEngine::CreatePage {
            page_id: 1,
            width: 1280,
            height: 720,
            scale: 2.0,
        })
        .expect("CreatePage");
    session
}

#[test]
fn gpu_slot_namespace_constants_are_disjoint() {
    assert_eq!(CANVAS_2D_IMAGE_ID_BASE & GPU_3D_IMAGE_ID_BASE, 0);
    assert_eq!(CANVAS_2D_IMAGE_ID_BASE & VIDEO_IMAGE_ID_BASE, 0);
    assert_eq!(GPU_3D_IMAGE_ID_BASE & VIDEO_IMAGE_ID_BASE, 0);
    assert_eq!(canvas_2d_image_id(0x2a), CANVAS_2D_IMAGE_ID_BASE | 0x2a);
    assert_eq!(
        canvas_2d_image_id(0x2a) & GPU_SLOT_NAMESPACE_MASK,
        CANVAS_2D_IMAGE_ID_BASE
    );
}

#[test]
fn canvas2d_engine_messages_roundtrip() {
    let (packed_ops, op_count) = sample_rect_packed_ops();
    let engine_msgs = [
        EngineToHost::CreateCanvas2D {
            page_id: 1,
            canvas_id: 7,
            width: 320,
            height: 240,
            format: ImagePixelFormat::Rgba8,
            color_space: ColorSpace::DisplayP3,
        },
        EngineToHost::Canvas2DCommitOps {
            page_id: 1,
            canvas_id: 7,
            generation: 1,
            reset: false,
            packed_ops,
            op_count,
        },
        EngineToHost::Canvas2DPutPixels {
            page_id: 1,
            canvas_id: 7,
            x: 10,
            y: 20,
            width: 2,
            height: 2,
            format: ImagePixelFormat::Rgba8,
            premultiplied: true,
            pixels: vec![0xAA; 16],
        },
        EngineToHost::Canvas2DReadbackRequest {
            page_id: 1,
            request_id: 101,
            canvas_id: 7,
            x: 0,
            y: 0,
            width: 2,
            height: 2,
            format: ImagePixelFormat::Rgba8,
            unpremultiplied: true,
        },
        EngineToHost::DestroyCanvas2D {
            page_id: 1,
            canvas_id: 7,
        },
    ];

    let mut buf = Vec::new();
    for (idx, msg) in engine_msgs.iter().enumerate() {
        write_frame(&mut buf, &IpcEnvelope::new((idx + 1) as u64, msg.clone()))
            .expect("encode canvas2d engine msg");
    }

    let mut cursor = Cursor::new(&buf);
    for (idx, expected) in engine_msgs.iter().enumerate() {
        let decoded: IpcEnvelope<EngineToHost> =
            read_frame(&mut cursor).expect("decode canvas2d engine msg");
        assert_eq!(decoded.seq, (idx + 1) as u64);
        assert_eq!(&decoded.payload, expected);
    }
}

#[test]
fn canvas2d_readback_reply_roundtrip_and_msgpack_bin() {
    let host_replies = [
        HostToEngine::Canvas2DReadbackReply {
            page_id: 1,
            request_id: 101,
            ok: true,
            width: 2,
            height: 2,
            pixels: vec![0x55; 16],
            error: String::new(),
        },
        HostToEngine::Canvas2DReadbackReply {
            page_id: 1,
            request_id: 102,
            ok: false,
            width: 0,
            height: 0,
            pixels: Vec::new(),
            error: "canvas destroyed during readback".to_owned(),
        },
    ];
    let mut reply_buf = Vec::new();
    for (idx, reply) in host_replies.iter().enumerate() {
        write_frame(
            &mut reply_buf,
            &IpcEnvelope::new((idx + 1) as u64, reply.clone()),
        )
        .expect("encode readback reply");
    }
    let mut reply_cursor = Cursor::new(&reply_buf);
    for expected in &host_replies {
        let decoded: IpcEnvelope<HostToEngine> =
            read_frame(&mut reply_cursor).expect("decode readback reply");
        assert_eq!(&decoded.payload, expected);
    }

    let first_len = u32::from_le_bytes(reply_buf[0..4].try_into().expect("prefix")) as usize;
    let val = rmpv::decode::read_value(&mut Cursor::new(&reply_buf[4..4 + first_len]))
        .expect("valid msgpack");
    let payload = val
        .as_map()
        .expect("root map")
        .iter()
        .find_map(|(k, v)| (k.as_str() == Some("payload")).then_some(v))
        .and_then(rmpv::Value::as_map)
        .expect("payload map");
    assert!(
        payload
            .iter()
            .any(|(k, v)| k.as_str() == Some("type") && v.as_str() == Some("Canvas2DReadbackReply"))
    );
    let pixels_val = payload
        .iter()
        .find_map(|(k, v)| (k.as_str() == Some("pixels")).then_some(v))
        .expect("pixels field");
    assert_eq!(pixels_val.as_slice(), Some(&[0x55_u8; 16][..]));
}

#[test]
fn retained_layer_tree_message_roundtrip_all_mutations_and_content_kinds() {
    let (packed_ops, op_count) = sample_rect_packed_ops();
    let msg = EngineToHost::CommitLayerTree {
        page_id: 1,
        generation: 1,
        viewport_width: 1280,
        viewport_height: 720,
        scale: 2.0,
        root_layers: vec![1],
        mutations: vec![
            LayerMutation::Create {
                layer_id: 1,
                parent_id: None,
                properties: sample_layer_properties(),
            },
            LayerMutation::Create {
                layer_id: 2,
                parent_id: Some(1),
                properties: sample_layer_properties(),
            },
            LayerMutation::Create {
                layer_id: 3,
                parent_id: Some(1),
                properties: sample_layer_properties(),
            },
            LayerMutation::SetChildren {
                parent_id: 1,
                children: vec![3, 2],
            },
            LayerMutation::UpdateProperties {
                layer_id: 2,
                properties: LayerProperties {
                    opacity: 0.5,
                    ..sample_layer_properties()
                },
            },
            LayerMutation::UpdateContent {
                layer_id: 2,
                content: LayerContentKind::PicturePacked {
                    packed_ops,
                    op_count,
                    content_size: [64, 64],
                },
            },
            LayerMutation::UpdateContent {
                layer_id: 3,
                content: LayerContentKind::ExternalSlot {
                    image_id: canvas_2d_image_id(7),
                    src_size: [320, 240],
                    sampling: ImageSampling::Linear,
                },
            },
            LayerMutation::UpdateContent {
                layer_id: 1,
                content: LayerContentKind::None,
            },
            LayerMutation::Destroy { layer_id: 3 },
        ],
    };

    let mut framed = Vec::new();
    write_frame(&mut framed, &IpcEnvelope::new(1, msg.clone())).expect("encode CommitLayerTree");
    let decoded: IpcEnvelope<EngineToHost> =
        read_frame(&mut Cursor::new(&framed)).expect("decode CommitLayerTree");
    assert_eq!(decoded.payload, msg);
}

#[test]
fn negative_canvas2d_creation_bounds_validation() {
    assert!(matches!(
        EngineToHost::CreateCanvas2D {
            page_id: 1,
            canvas_id: 1,
            width: MAX_CANVAS_2D_DIM + 1,
            height: 64,
            format: ImagePixelFormat::Rgba8,
            color_space: ColorSpace::Srgb,
        }
        .validate(),
        Err(ValidationError::InvalidDimensions { .. })
    ));

    // 8192 x 8192 x 4 = 256 MiB > MAX_CANVAS_2D_BYTES (64 MiB).
    assert!(matches!(
        EngineToHost::CreateCanvas2D {
            page_id: 1,
            canvas_id: 1,
            width: MAX_CANVAS_2D_DIM,
            height: MAX_CANVAS_2D_DIM,
            format: ImagePixelFormat::Rgba8,
            color_space: ColorSpace::Srgb,
        }
        .validate(),
        Err(ValidationError::LengthExceeded {
            field: "canvas2d.bytes",
            ..
        })
    ));

    assert!(matches!(
        EngineToHost::CreateCanvas2D {
            page_id: 1,
            canvas_id: CANVAS_2D_IMAGE_ID_BASE | 1,
            width: 64,
            height: 64,
            format: ImagePixelFormat::Rgba8,
            color_space: ColorSpace::Srgb,
        }
        .validate(),
        Err(ValidationError::InvalidValue {
            field: "canvas_id",
            ..
        })
    ));
}

#[test]
fn negative_canvas2d_pixels_ops_and_reply_validation() {
    assert!(matches!(
        EngineToHost::Canvas2DPutPixels {
            page_id: 1,
            canvas_id: 1,
            x: 0,
            y: 0,
            width: 4,
            height: 4,
            format: ImagePixelFormat::Rgba8,
            premultiplied: true,
            pixels: vec![0; 12],
        }
        .validate(),
        Err(ValidationError::ByteLengthMismatch {
            field: "pixels",
            expected: 64,
            actual: 12,
        })
    ));

    let (packed_ops, op_count) = sample_rect_packed_ops();
    assert!(matches!(
        EngineToHost::Canvas2DCommitOps {
            page_id: 1,
            canvas_id: 1,
            generation: 1,
            reset: false,
            packed_ops,
            op_count: op_count + 1,
        }
        .validate(),
        Err(ValidationError::InvalidValue {
            field: "op_count",
            ..
        })
    ));

    assert!(matches!(
        HostToEngine::Canvas2DReadbackReply {
            page_id: 1,
            request_id: 1,
            ok: false,
            width: 0,
            height: 0,
            pixels: Vec::new(),
            error: String::new(),
        }
        .validate(),
        Err(ValidationError::EmptyField { field: "error" })
    ));

    assert!(matches!(
        HostToEngine::Canvas2DReadbackReply {
            page_id: 1,
            request_id: 1,
            ok: false,
            width: 0,
            height: 0,
            pixels: vec![1, 2, 3, 4],
            error: "failed".to_owned(),
        }
        .validate(),
        Err(ValidationError::InvalidValue {
            field: "pixels",
            ..
        })
    ));
}

#[test]
fn negative_layer_properties_and_acyclicity_checks() {
    let mut bad_transform = sample_layer_properties();
    bad_transform.transform.a = f64::NAN;
    assert!(matches!(
        bad_transform.validate(),
        Err(ValidationError::InvalidFloat {
            field: "transform.a",
            ..
        })
    ));

    let mut bad_opacity = sample_layer_properties();
    bad_opacity.opacity = 1.05;
    assert!(matches!(
        bad_opacity.validate(),
        Err(ValidationError::InvalidFloat {
            field: "layer.opacity",
            ..
        })
    ));

    let mut bad_blur = sample_layer_properties();
    bad_blur.blur_sigma = Some(MAX_LAYER_BLUR_SIGMA + 0.1);
    assert!(matches!(
        bad_blur.validate(),
        Err(ValidationError::InvalidFloat {
            field: "layer.blur_sigma",
            ..
        })
    ));

    assert!(matches!(
        LayerMutation::Create {
            layer_id: 5,
            parent_id: Some(5),
            properties: sample_layer_properties(),
        }
        .validate(),
        Err(ValidationError::InvalidValue {
            field: "layer.parent_id",
            ..
        })
    ));

    let cyclic: BTreeMap<u64, Vec<u64>> =
        BTreeMap::from([(1, vec![2]), (2, vec![3]), (3, vec![1])]);
    assert!(matches!(
        validate_layer_tree_acyclic(&[1], &cyclic),
        Err(ValidationError::InvalidValue { .. })
    ));

    let disconnected_cycle: BTreeMap<u64, Vec<u64>> =
        BTreeMap::from([(1, vec![]), (10, vec![11]), (11, vec![10])]);
    assert!(matches!(
        validate_layer_tree_acyclic(&[1], &disconnected_cycle),
        Err(ValidationError::InvalidValue {
            field: "layer_tree",
            ..
        })
    ));

    let diamond: BTreeMap<u64, Vec<u64>> =
        BTreeMap::from([(1, vec![2, 3]), (2, vec![4]), (3, vec![4]), (4, vec![])]);
    assert!(matches!(
        validate_layer_tree_acyclic(&[1], &diamond),
        Err(ValidationError::InvalidValue {
            field: "layer_tree.children",
            ..
        })
    ));

    let mut too_many = BTreeMap::new();
    for id in 1..=(MAX_LAYERS_PER_PAGE as u64 + 1) {
        too_many.insert(id, Vec::new());
    }
    assert!(matches!(
        validate_layer_tree_acyclic(&[1], &too_many),
        Err(ValidationError::LengthExceeded {
            field: "layer_tree.layers",
            ..
        })
    ));
}

#[test]
fn protocol_session_tracks_canvas2d_ops_bounds_and_readback() {
    let mut session = active_session_with_page_one();
    let (packed_ops, op_count) = sample_rect_packed_ops();

    assert!(matches!(
        session.on_engine_message(&EngineToHost::Canvas2DCommitOps {
            page_id: 1,
            canvas_id: 1,
            generation: 1,
            reset: true,
            packed_ops: packed_ops.clone(),
            op_count,
        }),
        Err(SessionError::UnknownCanvas {
            page_id: 1,
            canvas_id: 1
        })
    ));

    for canvas_id in [1_u64, 2] {
        session
            .on_engine_message(&EngineToHost::CreateCanvas2D {
                page_id: 1,
                canvas_id,
                width: 100,
                height: 100,
                format: ImagePixelFormat::Rgba8,
                color_space: ColorSpace::Srgb,
            })
            .expect("create canvas");
    }
    assert!(session.is_image_registered(canvas_2d_image_id(1)));

    let cross_canvas_ops = vec![DrawOp::DrawImage {
        image_id: canvas_2d_image_id(1),
        src_rect: RectF64::new(0.0, 0.0, 100.0, 100.0),
        dst_rect: RectF64::new(0.0, 0.0, 50.0, 50.0),
        sampling: ImageSampling::Linear,
        opacity: 1.0,
    }];
    session
        .on_engine_message(&EngineToHost::Canvas2DCommitOps {
            page_id: 1,
            canvas_id: 2,
            generation: 1,
            reset: false,
            packed_ops: encode_packed_draw_ops(&cross_canvas_ops),
            op_count: 1,
        })
        .expect("cross-canvas drawImage passes validation");

    assert!(matches!(
        session.on_engine_message(&EngineToHost::Canvas2DCommitOps {
            page_id: 1,
            canvas_id: 2,
            generation: 1,
            reset: false,
            packed_ops,
            op_count,
        }),
        Err(SessionError::StaleCanvasGeneration {
            page_id: 1,
            canvas_id: 2,
            last: 1,
            actual: 1
        })
    ));

    assert!(matches!(
        session.on_engine_message(&EngineToHost::Canvas2DPutPixels {
            page_id: 1,
            canvas_id: 1,
            x: 90,
            y: 0,
            width: 20,
            height: 10,
            format: ImagePixelFormat::Rgba8,
            premultiplied: true,
            pixels: vec![0; 20 * 10 * 4],
        }),
        Err(SessionError::CanvasBoundsExceeded { canvas_id: 1, .. })
    ));
}

#[test]
fn protocol_session_tracks_canvas2d_readback_correlation() {
    let mut session = active_session_with_page_one();
    session
        .on_engine_message(&EngineToHost::CreateCanvas2D {
            page_id: 1,
            canvas_id: 1,
            width: 100,
            height: 100,
            format: ImagePixelFormat::Rgba8,
            color_space: ColorSpace::Srgb,
        })
        .expect("create canvas 1");

    session
        .on_engine_message(&EngineToHost::Canvas2DReadbackRequest {
            page_id: 1,
            request_id: 77,
            canvas_id: 1,
            x: 0,
            y: 0,
            width: 4,
            height: 4,
            format: ImagePixelFormat::Rgba8,
            unpremultiplied: true,
        })
        .expect("readback request");
    assert!(matches!(
        session.on_host_message(&HostToEngine::Canvas2DReadbackReply {
            page_id: 1,
            request_id: 77,
            ok: true,
            width: 4,
            height: 4,
            pixels: vec![0; 4 * 4 * 8],
            error: String::new(),
        }),
        Err(SessionError::Validation(
            ValidationError::ByteLengthMismatch {
                field: "pixels",
                expected: 64,
                actual: 128,
            }
        ))
    ));
    session
        .on_host_message(&HostToEngine::Canvas2DReadbackReply {
            page_id: 1,
            request_id: 77,
            ok: true,
            width: 4,
            height: 4,
            pixels: vec![0xFF; 64],
            error: String::new(),
        })
        .expect("matching readback reply accepted");
}

#[test]
fn protocol_session_enforces_canvas2d_destroy_and_page_cap() {
    let mut session = active_session_with_page_one();
    for cid in 1..=(MAX_CANVASES_PER_PAGE as u64) {
        session
            .on_engine_message(&EngineToHost::CreateCanvas2D {
                page_id: 1,
                canvas_id: cid,
                width: 8,
                height: 8,
                format: ImagePixelFormat::Rgba8,
                color_space: ColorSpace::Srgb,
            })
            .expect("within canvas cap");
    }
    assert!(matches!(
        session.on_engine_message(&EngineToHost::CreateCanvas2D {
            page_id: 1,
            canvas_id: MAX_CANVASES_PER_PAGE as u64 + 1,
            width: 8,
            height: 8,
            format: ImagePixelFormat::Rgba8,
            color_space: ColorSpace::Srgb,
        }),
        Err(SessionError::TooManyCanvases {
            page_id: 1,
            max: MAX_CANVASES_PER_PAGE
        })
    ));

    session
        .on_engine_message(&EngineToHost::DestroyCanvas2D {
            page_id: 1,
            canvas_id: 1,
        })
        .expect("destroy canvas 1");
    assert!(!session.is_image_registered(canvas_2d_image_id(1)));
    assert!(matches!(
        session.on_engine_message(&EngineToHost::DestroyCanvas2D {
            page_id: 1,
            canvas_id: 1,
        }),
        Err(SessionError::UnknownCanvas {
            page_id: 1,
            canvas_id: 1
        })
    ));
}

#[test]
fn protocol_session_enforces_retained_layer_tree_atomicity_and_references() {
    let mut session = active_session_with_page_one();
    session
        .on_engine_message(&EngineToHost::CreateCanvas2D {
            page_id: 1,
            canvas_id: 10,
            width: 256,
            height: 256,
            format: ImagePixelFormat::Rgba8,
            color_space: ColorSpace::Srgb,
        })
        .expect("create canvas 10");

    let (packed_ops, op_count) = sample_rect_packed_ops();
    session
        .on_engine_message(&EngineToHost::CommitLayerTree {
            page_id: 1,
            generation: 1,
            viewport_width: 1280,
            viewport_height: 720,
            scale: 2.0,
            root_layers: vec![1],
            mutations: vec![
                LayerMutation::Create {
                    layer_id: 1,
                    parent_id: None,
                    properties: sample_layer_properties(),
                },
                LayerMutation::Create {
                    layer_id: 2,
                    parent_id: Some(1),
                    properties: sample_layer_properties(),
                },
                LayerMutation::UpdateContent {
                    layer_id: 1,
                    content: LayerContentKind::PicturePacked {
                        packed_ops,
                        op_count,
                        content_size: [1280, 720],
                    },
                },
                LayerMutation::UpdateContent {
                    layer_id: 2,
                    content: LayerContentKind::ExternalSlot {
                        image_id: canvas_2d_image_id(10),
                        src_size: [256, 256],
                        sampling: ImageSampling::Linear,
                    },
                },
            ],
        })
        .expect("valid initial layer tree commit");
    assert_eq!(session.page_layer_count(1), 2);

    // Cyclic reparenting fails and rolls back staged mutations atomically.
    assert!(matches!(
        session.on_engine_message(&EngineToHost::CommitLayerTree {
            page_id: 1,
            generation: 2,
            viewport_width: 1280,
            viewport_height: 720,
            scale: 2.0,
            root_layers: vec![1],
            mutations: vec![
                LayerMutation::Create {
                    layer_id: 99,
                    parent_id: Some(2),
                    properties: sample_layer_properties(),
                },
                LayerMutation::SetChildren {
                    parent_id: 2,
                    children: vec![1, 99],
                },
            ],
        }),
        Err(SessionError::Validation(
            ValidationError::InvalidValue { .. }
        ))
    ));
    assert_eq!(session.page_layer_count(1), 2);
    assert_eq!(session.page(1).expect("page 1").last_frame_generation, 1);
}

#[test]
fn protocol_session_rejects_unknown_layer_and_unregistered_external_slot() {
    let mut session = active_session_with_page_one();
    session
        .on_engine_message(&EngineToHost::CommitLayerTree {
            page_id: 1,
            generation: 1,
            viewport_width: 1280,
            viewport_height: 720,
            scale: 2.0,
            root_layers: vec![1],
            mutations: vec![
                LayerMutation::Create {
                    layer_id: 1,
                    parent_id: None,
                    properties: sample_layer_properties(),
                },
                LayerMutation::Create {
                    layer_id: 2,
                    parent_id: Some(1),
                    properties: sample_layer_properties(),
                },
            ],
        })
        .expect("initial tree");

    // Unknown layer mutation fails.
    assert!(matches!(
        session.on_engine_message(&EngineToHost::CommitLayerTree {
            page_id: 1,
            generation: 2,
            viewport_width: 1280,
            viewport_height: 720,
            scale: 2.0,
            root_layers: vec![1],
            mutations: vec![LayerMutation::UpdateProperties {
                layer_id: 404,
                properties: sample_layer_properties(),
            }],
        }),
        Err(SessionError::UnknownLayer {
            page_id: 1,
            layer_id: 404
        })
    ));

    // Unregistered ExternalSlot image fails.
    assert!(matches!(
        session.on_engine_message(&EngineToHost::CommitLayerTree {
            page_id: 1,
            generation: 2,
            viewport_width: 1280,
            viewport_height: 720,
            scale: 2.0,
            root_layers: vec![1],
            mutations: vec![LayerMutation::UpdateContent {
                layer_id: 2,
                content: LayerContentKind::ExternalSlot {
                    image_id: canvas_2d_image_id(999),
                    src_size: [64, 64],
                    sampling: ImageSampling::Nearest,
                },
            }],
        }),
        Err(SessionError::Validation(
            ValidationError::UnregisteredResource {
                resource_kind: "image",
                ..
            }
        ))
    ));
}

#[test]
fn protocol_session_enforces_max_layers_per_page_and_crash_cleanup() {
    let mut session = active_session_with_page_one();
    session
        .on_engine_message(&EngineToHost::CreateCanvas2D {
            page_id: 1,
            canvas_id: 10,
            width: 64,
            height: 64,
            format: ImagePixelFormat::Rgba8,
            color_space: ColorSpace::Srgb,
        })
        .expect("create canvas 10");

    session
        .on_engine_message(&EngineToHost::CommitLayerTree {
            page_id: 1,
            generation: 1,
            viewport_width: 1280,
            viewport_height: 720,
            scale: 2.0,
            root_layers: vec![1],
            mutations: vec![LayerMutation::Create {
                layer_id: 1,
                parent_id: None,
                properties: sample_layer_properties(),
            }],
        })
        .expect("create root layer");

    let mut next_id = 2_u64;
    let mut generation = 2_u64;
    while session.page_layer_count(1) < MAX_LAYERS_PER_PAGE {
        let remaining = MAX_LAYERS_PER_PAGE - session.page_layer_count(1);
        let batch = remaining.min(1024);
        let mut mutations = Vec::with_capacity(batch);
        for _ in 0..batch {
            mutations.push(LayerMutation::Create {
                layer_id: next_id,
                parent_id: Some(1),
                properties: sample_layer_properties(),
            });
            next_id += 1;
        }
        session
            .on_engine_message(&EngineToHost::CommitLayerTree {
                page_id: 1,
                generation,
                viewport_width: 1280,
                viewport_height: 720,
                scale: 2.0,
                root_layers: vec![1],
                mutations,
            })
            .expect("within MAX_LAYERS_PER_PAGE");
        generation += 1;
    }
    assert_eq!(session.page_layer_count(1), MAX_LAYERS_PER_PAGE);

    assert!(matches!(
        session.on_engine_message(&EngineToHost::CommitLayerTree {
            page_id: 1,
            generation,
            viewport_width: 1280,
            viewport_height: 720,
            scale: 2.0,
            root_layers: vec![1],
            mutations: vec![LayerMutation::Create {
                layer_id: next_id,
                parent_id: Some(1),
                properties: sample_layer_properties(),
            }],
        }),
        Err(SessionError::TooManyLayers {
            page_id: 1,
            max: MAX_LAYERS_PER_PAGE
        })
    ));

    session
        .on_engine_message(&EngineToHost::Canvas2DReadbackRequest {
            page_id: 1,
            request_id: 888,
            canvas_id: 10,
            x: 0,
            y: 0,
            width: 8,
            height: 8,
            format: ImagePixelFormat::Rgba8,
            unpremultiplied: false,
        })
        .expect("queue readback");
    let report = session.on_engine_crash("simulated crash");
    assert!(report.aborted_readbacks.contains(&888));
    assert_eq!(session.page_layer_count(1), 0);
    assert!(session.canvas(1, 10).is_none());
}

fn commit_layer_tree_create_and_update(
    session: &mut ProtocolSession,
    generation: u64,
    layer_id: u64,
    include_create: bool,
) -> Result<(), SessionError> {
    let (packed_ops, op_count) = sample_rect_packed_ops();
    let mut mutations = Vec::new();
    if include_create {
        mutations.push(LayerMutation::Create {
            layer_id,
            parent_id: None,
            properties: sample_layer_properties(),
        });
    }
    mutations.push(LayerMutation::UpdateContent {
        layer_id,
        content: LayerContentKind::PicturePacked {
            packed_ops,
            op_count,
            content_size: [1280, 720],
        },
    });
    session
        .on_engine_message(&EngineToHost::CommitLayerTree {
            page_id: 1,
            generation,
            viewport_width: 1280,
            viewport_height: 720,
            scale: 2.0,
            root_layers: vec![layer_id],
            mutations,
        })
        .map(|_| ())
}

#[test]
fn flat_commit_frame_clears_retained_layers_and_requires_recreate() {
    let mut session = active_session_with_page_one();
    let (packed_ops, _) = sample_rect_packed_ops();

    commit_layer_tree_create_and_update(&mut session, 1, 19, true)
        .expect("initial CommitLayerTree creates L19");
    assert_eq!(session.page_layer_count(1), 1);

    // Rejected CommitFramePacked (stale generation) must not clear retained layers.
    assert!(matches!(
        session.on_engine_message(&EngineToHost::CommitFramePacked {
            page_id: 1,
            generation: 1,
            width: 1280,
            height: 720,
            scale: 2.0,
            packed_ops: packed_ops.clone(),
            lease_id: None,
        }),
        Err(SessionError::StaleFrameGeneration {
            page_id: 1,
            last: 1,
            actual: 1
        })
    ));
    assert_eq!(session.page_layer_count(1), 1);

    // Valid flat CommitFramePacked clears page 1's retained layer tree.
    session
        .on_engine_message(&EngineToHost::CommitFramePacked {
            page_id: 1,
            generation: 2,
            width: 1280,
            height: 720,
            scale: 2.0,
            packed_ops,
            lease_id: None,
        })
        .expect("flat CommitFramePacked succeeds");
    assert_eq!(session.page_layer_count(1), 0);

    // Stale UpdateContent(L19) without Create must be rejected.
    assert!(matches!(
        commit_layer_tree_create_and_update(&mut session, 3, 19, false),
        Err(SessionError::UnknownLayer {
            page_id: 1,
            layer_id: 19
        })
    ));
    assert_eq!(session.page(1).expect("page 1").last_frame_generation, 2);

    // Fresh CommitLayerTree recreating L19 with Create + UpdateContent succeeds.
    commit_layer_tree_create_and_update(&mut session, 3, 19, true)
        .expect("fresh CommitLayerTree recreates L19");
    assert_eq!(session.page_layer_count(1), 1);
    assert_eq!(session.page(1).expect("page 1").last_frame_generation, 3);

    // Unpacked CommitFrame also clears retained layers and requires Create.
    session
        .on_engine_message(&EngineToHost::CommitFrame {
            page_id: 1,
            generation: 4,
            width: 1280,
            height: 720,
            scale: 2.0,
            ops: vec![DrawOp::FillRect {
                rect: RectF64::new(0.0, 0.0, 64.0, 64.0),
            }],
            lease_id: None,
        })
        .expect("flat CommitFrame succeeds");
    assert_eq!(session.page_layer_count(1), 0);
    assert!(matches!(
        commit_layer_tree_create_and_update(&mut session, 5, 19, false),
        Err(SessionError::UnknownLayer {
            page_id: 1,
            layer_id: 19
        })
    ));
    commit_layer_tree_create_and_update(&mut session, 5, 19, true)
        .expect("fresh CommitLayerTree after CommitFrame recreates L19");
    assert_eq!(session.page_layer_count(1), 1);
}

fn sample_transform_roll_animation() -> LayerAnimation {
    LayerAnimation {
        duration_s: 2.5,
        elapsed_s: 0.0,
        iteration_count: 1.0,
        direction: LayerAnimationDirection::Normal,
        fill_mode: LayerAnimationFillMode::Forwards,
        paused: false,
        keyframes: vec![
            LayerAnimationKeyframe {
                offset: 0.0,
                value: LayerAnimationValue::Transform {
                    tx: 0.0,
                    ty: 0.0,
                    rotate_rad: 0.0,
                    sx: 1.0,
                    sy: 1.0,
                },
                timing: LayerTimingFunction::Linear,
            },
            LayerAnimationKeyframe {
                offset: 1.0,
                value: LayerAnimationValue::Transform {
                    tx: -1186.0,
                    ty: 0.0,
                    rotate_rad: 0.0,
                    sx: 1.0,
                    sy: 1.0,
                },
                timing: LayerTimingFunction::Linear,
            },
        ],
    }
}

#[test]
fn layer_animation_roundtrip_and_negative_validation() {
    let mut valid_props = sample_layer_properties();
    valid_props
        .animations
        .push(sample_transform_roll_animation());
    valid_props.validate().expect("valid roll animation passes");

    let env = IpcEnvelope::new(
        1,
        EngineToHost::CommitLayerTree {
            page_id: 1,
            generation: 1,
            viewport_width: 1280,
            viewport_height: 720,
            scale: 2.0,
            root_layers: vec![1],
            mutations: vec![LayerMutation::Create {
                layer_id: 1,
                parent_id: None,
                properties: valid_props,
            }],
        },
    );
    let mut wire = Vec::new();
    write_frame(&mut wire, &env).expect("encode layer animation commit");
    let decoded: IpcEnvelope<EngineToHost> =
        read_frame(&mut Cursor::new(&wire)).expect("decode layer animation commit");
    assert_eq!(decoded, env);

    // Negative: non-positive duration.
    let mut bad = sample_transform_roll_animation();
    bad.duration_s = 0.0;
    assert!(bad.validate().is_err());

    // Negative: non-finite elapsed_s.
    let mut bad = sample_transform_roll_animation();
    bad.elapsed_s = f64::NAN;
    assert!(bad.validate().is_err());

    // Negative: invalid iteration_count.
    let mut bad = sample_transform_roll_animation();
    bad.iteration_count = -2.0;
    assert!(bad.validate().is_err());

    // Negative: fewer than 2 keyframes.
    let mut bad = sample_transform_roll_animation();
    bad.keyframes.truncate(1);
    assert!(bad.validate().is_err());

    // Negative: exceeds MAX_KEYFRAMES_PER_ANIMATION.
    let mut bad = sample_transform_roll_animation();
    let max_kf_f64 = f64::from(u32::try_from(MAX_KEYFRAMES_PER_ANIMATION).expect("fits u32"));
    bad.keyframes = (0..=MAX_KEYFRAMES_PER_ANIMATION)
        .map(|i| LayerAnimationKeyframe {
            offset: f64::from(u32::try_from(i).expect("fits u32")) / max_kf_f64,
            value: LayerAnimationValue::Opacity { value: 0.5 },
            timing: LayerTimingFunction::Linear,
        })
        .collect();
    assert!(matches!(
        bad.validate(),
        Err(ValidationError::LengthExceeded { .. })
    ));

    // Negative: non-monotonic keyframe offsets.
    let mut bad = sample_transform_roll_animation();
    bad.keyframes[0].offset = 0.6;
    bad.keyframes[1].offset = 0.4;
    assert!(bad.validate().is_err());

    // Negative: mixed Opacity and Transform keyframes.
    let mut bad = sample_transform_roll_animation();
    bad.keyframes[1].value = LayerAnimationValue::Opacity { value: 0.5 };
    assert!(bad.validate().is_err());

    // Negative: cubic-bezier x1 out of 0..=1.
    let mut bad = sample_transform_roll_animation();
    bad.keyframes[0].timing = LayerTimingFunction::CubicBezier {
        x1: 1.5,
        y1: 0.0,
        x2: 0.5,
        y2: 1.0,
    };
    assert!(bad.validate().is_err());

    // Negative: exceeds MAX_ANIMATIONS_PER_LAYER.
    let mut too_many = sample_layer_properties();
    for _ in 0..=MAX_ANIMATIONS_PER_LAYER {
        too_many.animations.push(sample_transform_roll_animation());
    }
    assert!(matches!(
        too_many.validate(),
        Err(ValidationError::LengthExceeded { .. })
    ));
}

#[test]
fn streaming_packed_draw_ops_validator_matches_full_decode() {
    let (packed, count) = sample_rect_packed_ops();
    let summary = validate_packed_draw_ops(&packed).expect("valid packed ops");
    assert_eq!(summary.op_count, count as usize);
    assert_eq!(summary.draw_call_count, 1);

    // Truncated stream must be rejected.
    assert!(validate_packed_draw_ops(&packed[..packed.len() - 1]).is_err());

    // Trailing garbage byte must be rejected.
    let mut with_trailing = packed;
    with_trailing.push(0xAA);
    assert!(validate_packed_draw_ops(&with_trailing).is_err());
}

#[test]
fn vsync_ipc_roundtrip_and_negative_validation() {
    let tick = HostToEngine::VsyncTick {
        page_id: 1,
        nominal_fps: 60,
    };
    tick.validate().expect("valid 60Hz VsyncTick");
    let mut framed = Vec::new();
    write_frame(&mut framed, &IpcEnvelope::new(1, tick.clone())).expect("encode VsyncTick");
    let decoded: IpcEnvelope<HostToEngine> =
        read_frame(&mut Cursor::new(&framed)).expect("decode VsyncTick");
    assert_eq!(decoded.payload, tick);

    // Negative: zero page_id or out-of-range nominal_fps must be rejected.
    assert!(
        HostToEngine::VsyncTick {
            page_id: 0,
            nominal_fps: 60,
        }
        .validate()
        .is_err()
    );
    assert!(
        HostToEngine::VsyncTick {
            page_id: 1,
            nominal_fps: 0,
        }
        .validate()
        .is_err()
    );
    assert!(
        HostToEngine::VsyncTick {
            page_id: 1,
            nominal_fps: 241,
        }
        .validate()
        .is_err()
    );

    let active = EngineToHost::SetVsyncActive {
        page_id: 1,
        active: true,
    };
    active.validate().expect("valid SetVsyncActive");
    let mut framed_e = Vec::new();
    write_frame(&mut framed_e, &IpcEnvelope::new(2, active.clone()))
        .expect("encode SetVsyncActive");
    let decoded_e: IpcEnvelope<EngineToHost> =
        read_frame(&mut Cursor::new(&framed_e)).expect("decode SetVsyncActive");
    assert_eq!(decoded_e.payload, active);

    assert!(
        EngineToHost::SetVsyncActive {
            page_id: 0,
            active: true,
        }
        .validate()
        .is_err()
    );
}
