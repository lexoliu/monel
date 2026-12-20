//! Integration and unit tests for `monel-waterui`.

use std::cell::RefCell;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;

use kurbo::{Point, Rect, Size};
use monel_gpu_process::scene::{CherenkovScene, PageExtent, Rgba8};
use monel_waterui::{
    BackendEngineStatus, BackendEvent, EngineStatus, LocalSceneBackend, MonelConfig, MonelError,
    MonelEvent, MonelGesturePhase, MonelInputEvent, MonelKeyModifiers, MonelPointerButton,
    MonelScrollPhase, MonelScrollUnit, MonelView, SandboxMode, SceneReplaySink, step_smooth_scroll,
    translate_surface_input,
};
use waterui::Signal;
use waterui::graphics::input::{
    Code, GesturePhase, Key, Modifiers, NamedKey, ScrollPhase, ScrollUnit, SurfaceInputEvent,
    SurfacePointerButton,
};
use waterui::prelude::*;

#[test]
fn monel_view_reactive_signal_wiring_and_history() {
    let events = Rc::new(RefCell::new(Vec::<MonelEvent>::new()));
    let events_sink = Rc::clone(&events);

    let view = MonelView::with_config(
        MonelConfig::new("https://example.com")
            .initial_zoom(1.25)
            .sandbox_mode(SandboxMode::PerTab),
    )
    .on_event(move |event| {
        events_sink.borrow_mut().push(event);
    });

    let (_surface, proxy) = view.build_parts();

    assert_eq!(proxy.url().snapshot().as_str(), "https://example.com/");
    assert_eq!(proxy.title().snapshot().as_str(), "example.com");
    assert!(proxy.is_secure().snapshot());
    assert!(!proxy.is_loading().snapshot());
    assert!(!proxy.can_go_back().snapshot());
    assert!(!proxy.can_go_forward().snapshot());
    assert_eq!(proxy.engine_status().snapshot(), EngineStatus::Running);
    assert!((proxy.zoom().snapshot() - 1.25).abs() < 1e-4);
    assert!((proxy.progress().snapshot() - 1.0).abs() < 1e-4);

    // Navigate to an insecure http URL and verify back/forward & security signals.
    proxy.navigate("http://localhost:3000/app");
    assert_eq!(proxy.url().snapshot().as_str(), "http://localhost:3000/app");
    assert!(!proxy.is_secure().snapshot());
    assert!(proxy.can_go_back().snapshot());
    assert!(!proxy.can_go_forward().snapshot());

    proxy.go_back();
    assert_eq!(proxy.url().snapshot().as_str(), "https://example.com/");
    assert!(proxy.is_secure().snapshot());
    assert!(!proxy.can_go_back().snapshot());
    assert!(proxy.can_go_forward().snapshot());

    proxy.go_forward();
    assert_eq!(proxy.url().snapshot().as_str(), "http://localhost:3000/app");
    assert!(proxy.can_go_back().snapshot());
    assert!(!proxy.can_go_forward().snapshot());

    // Load HTML and verify title extraction + find_in_page + eval_js.
    proxy.load_html(
        "<html><head><title>Monel Docs</title></head><body>Monel browser engine test Monel</body></html>",
        "https://docs.monel.dev/",
    );
    assert_eq!(proxy.title().snapshot().as_str(), "Monel Docs");
    assert!(proxy.is_secure().snapshot());

    proxy.find_in_page("monel", true);
    let (active, total) = proxy.find_matches().snapshot();
    assert_eq!(active, 1);
    assert!(total >= 3);

    proxy.find_in_page("monel", true);
    assert_eq!(proxy.find_matches().snapshot().0, 2);

    proxy.find_in_page("monel", false);
    assert_eq!(proxy.find_matches().snapshot().0, 1);

    let title_json = pollster::block_on(proxy.eval_js("document.title")).expect("eval_js");
    assert_eq!(title_json.as_str(), "\"Monel Docs\"");

    // Verify zoom clamping.
    proxy.set_zoom(5.0);
    assert!((proxy.zoom().snapshot() - 3.0).abs() < 1e-4);
    proxy.set_zoom(0.1);
    assert!((proxy.zoom().snapshot() - 0.5).abs() < 1e-4);

    let captured = events.borrow();
    assert!(
        captured
            .iter()
            .any(|e| matches!(e, MonelEvent::Loaded { .. }))
    );
}

#[test]
fn favicon_updates_track_navigation_crash_and_recovery() {
    let view = MonelView::with_config(MonelConfig::new("https://example.com"));
    let (_surface, proxy) = view.build_parts();
    let sink = proxy.engine_sink();
    let rgba = vec![0xABu8; 32 * 32 * 4];

    assert!(proxy.favicon().snapshot().is_none());
    sink.set_favicon(32, rgba.clone());
    proxy.pump_updates();
    assert!(proxy.favicon().snapshot().is_some());

    // A second proxy is unaffected: icon state is per-surface.
    let other = MonelView::with_config(MonelConfig::new("https://example.com"));
    let (_surface, other_proxy) = other.build_parts();
    assert!(other_proxy.favicon().snapshot().is_none());

    // An SPA history update keeps the current document and its icon.
    sink.emit_event(BackendEvent::Committed {
        url: "https://example.com/#article".to_owned(),
        same_document: true,
    });
    proxy.pump_updates();
    assert!(proxy.favicon().snapshot().is_some());

    // A committed new document, even at the same URL, clears the icon
    // until republished.
    sink.emit_event(BackendEvent::Committed {
        url: "https://example.com/#article".to_owned(),
        same_document: false,
    });
    proxy.pump_updates();
    assert!(proxy.favicon().snapshot().is_none());

    // Republish, then an engine crash clears it again.
    sink.set_favicon(32, rgba.clone());
    proxy.pump_updates();
    assert!(proxy.favicon().snapshot().is_some());
    sink.set_engine_status(BackendEngineStatus::Crashed(
        "render process gone".to_owned(),
    ));
    proxy.pump_updates();
    assert!(proxy.favicon().snapshot().is_none());

    // Recovery republishes the icon for the new document.
    sink.set_engine_status(BackendEngineStatus::Running);
    sink.set_favicon(32, rgba.clone());
    proxy.pump_updates();
    assert!(proxy.favicon().snapshot().is_some());

    // Malformed pixel data is diagnosed and dropped, leaving the last icon.
    sink.set_favicon(32, vec![0u8; 10]);
    proxy.pump_updates();
    assert!(proxy.favicon().snapshot().is_some());

    proxy.shutdown();
    assert!(proxy.favicon().snapshot().is_none());
}

#[test]
fn crash_isolation_and_restart_recovery() {
    let backend = Arc::new(LocalSceneBackend::new());
    let events = Rc::new(RefCell::new(Vec::<MonelEvent>::new()));
    let events_sink = Rc::clone(&events);

    let (_surface, proxy) = MonelView::open("https://news.ycombinator.com/")
        .shared_backend(Arc::clone(&backend) as Arc<dyn monel_waterui::MonelEngineBackend>)
        .on_event(move |event| {
            events_sink.borrow_mut().push(event);
        })
        .build_parts();

    assert_eq!(proxy.engine_status().snapshot(), EngineStatus::Running);

    backend.simulate_crash("WebContent IPC pipe broken (SIGSEGV)");
    proxy.pump_updates();

    assert_eq!(
        proxy.engine_status().snapshot(),
        EngineStatus::Crashed(Str::from_static("WebContent IPC pipe broken (SIGSEGV)"))
    );

    let err = pollster::block_on(proxy.eval_js("document.title"))
        .expect_err("eval_js must fail while engine is crashed");
    assert!(matches!(err, MonelError::EngineCrashed(_)));

    proxy.restart_engine();
    assert_eq!(proxy.engine_status().snapshot(), EngineStatus::Running);
    assert_eq!(
        proxy.url().snapshot().as_str(),
        "https://news.ycombinator.com/"
    );

    let captured = events.borrow();
    assert!(
        captured
            .iter()
            .any(|e| matches!(e, MonelEvent::EngineCrashed(_)))
    );
    assert!(
        captured
            .iter()
            .any(|e| matches!(e, MonelEvent::EngineRestarted))
    );
}

#[test]
fn proxy_scope_builds_view_and_exposes_proxy() {
    let view = MonelView::open("monel://newtab").proxy_scope(|page, proxy| {
        assert_eq!(proxy.url().snapshot().as_str(), "monel://newtab");
        vstack((text(proxy.title()), page))
    });
    let _ = view;
}

#[test]
fn surface_input_translation_covers_all_variants() {
    let resize = translate_surface_input(&SurfaceInputEvent::Resize {
        size: Size::new(1024.0, 768.0),
        scale: 2.0,
    });
    assert_eq!(
        resize,
        MonelInputEvent::Resize {
            width: 1024.0,
            height: 768.0,
            scale: 2.0
        }
    );

    assert_eq!(
        translate_surface_input(&SurfaceInputEvent::Focus(true)),
        MonelInputEvent::Focus(true)
    );

    let mods = translate_surface_input(&SurfaceInputEvent::Modifiers(
        Modifiers::CONTROL | Modifiers::SHIFT,
    ));
    assert_eq!(
        mods,
        MonelInputEvent::Modifiers(MonelKeyModifiers {
            shift: true,
            control: true,
            alt: false,
            meta: false,
        })
    );

    assert_eq!(
        translate_surface_input(&SurfaceInputEvent::PointerMove {
            position: Point::new(12.5, 44.0),
        }),
        MonelInputEvent::PointerMove { x: 12.5, y: 44.0 }
    );

    assert_eq!(
        translate_surface_input(&SurfaceInputEvent::PointerButton {
            pressed: true,
            button: SurfacePointerButton::Secondary,
            position: Point::new(80.0, 90.0),
            click_count: NonZeroU32::new(2).expect("nonzero click count"),
        }),
        MonelInputEvent::PointerButton {
            pressed: true,
            button: MonelPointerButton::Secondary,
            x: 80.0,
            y: 90.0,
            click_count: 2,
        }
    );

    assert_eq!(
        translate_surface_input(&SurfaceInputEvent::Scroll {
            position: Point::new(50.0, 60.0),
            delta_x: -4.0,
            delta_y: 12.0,
            unit: ScrollUnit::Pixel,
            phase: ScrollPhase::Momentum(GesturePhase::Moved),
        }),
        MonelInputEvent::Scroll {
            x: 50.0,
            y: 60.0,
            delta_x: -4.0,
            delta_y: 12.0,
            unit: MonelScrollUnit::Pixel,
            phase: MonelScrollPhase::Momentum(MonelGesturePhase::Moved),
        }
    );
}

#[test]
fn surface_input_translation_key_and_ime() {
    let key = translate_surface_input(&SurfaceInputEvent::Key {
        pressed: true,
        key: Key::Named(NamedKey::Enter),
        code: Code::Enter,
        modifiers: Modifiers::ALT,
        repeat: false,
    });
    assert_eq!(
        key,
        MonelInputEvent::Key {
            pressed: true,
            key: "Enter".to_owned(),
            code: "Enter".to_owned(),
            is_named_key: true,
            modifiers: MonelKeyModifiers {
                shift: false,
                control: false,
                alt: true,
                meta: false,
            },
            repeat: false,
        }
    );

    assert_eq!(
        translate_surface_input(&SurfaceInputEvent::TextInput(Str::from_static("hello"))),
        MonelInputEvent::TextInput("hello".to_owned())
    );
    assert_eq!(
        translate_surface_input(&SurfaceInputEvent::Paste(Str::from_static("clip"))),
        MonelInputEvent::Paste("clip".to_owned())
    );
    assert_eq!(
        translate_surface_input(&SurfaceInputEvent::CompositionStart),
        MonelInputEvent::CompositionStart
    );
    assert_eq!(
        translate_surface_input(&SurfaceInputEvent::CompositionUpdate {
            text: Str::from_static("ni"),
            caret: Some(2),
        }),
        MonelInputEvent::CompositionUpdate {
            text: "ni".to_owned(),
            caret: Some(2),
        }
    );
    assert_eq!(
        translate_surface_input(&SurfaceInputEvent::CompositionCommit(Str::from_static(
            "你"
        ))),
        MonelInputEvent::CompositionCommit("你".to_owned())
    );
    assert_eq!(
        translate_surface_input(&SurfaceInputEvent::CompositionCancel),
        MonelInputEvent::CompositionCancel
    );
}

#[test]
fn scene_replay_sink_and_smooth_scroll_step() {
    let sink = SceneReplaySink::new();
    let extent = PageExtent::new(640.0, 480.0).expect("valid extent");
    let mut scene = CherenkovScene::new(extent);
    scene.fill_rect_with_color(
        Rect::new(0.0, 0.0, 640.0, 480.0),
        Rgba8 {
            red: 25,
            green: 120,
            blue: 220,
            alpha: 255,
        },
    );
    sink.submit_scene(scene.finish_submission());
    assert_eq!(sink.submission_generation(), 1);

    sink.add_scroll_delta(0.0, 120.0);
    let mut current = [0.0_f32, 0.0_f32];
    let mut frames = 0;
    loop {
        let (next, animating) = step_smooth_scroll(current, [0.0, 120.0], 1.0 / 120.0);
        current = next;
        frames += 1;
        if !animating || frames > 200 {
            break;
        }
    }
    assert!(frames > 5 && frames < 120);
    assert!((current[1] - 120.0).abs() < 0.5);
}
