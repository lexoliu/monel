# Monel Four-Platform Implementation Plan

## Summary

Monel is a production WebView built from WebCore, JavaScriptCore, Zenwave
(Hyper, rustls, HTTP/3, WebTransport), Skyzen, Cherenkov, wgpu, and WaterKit.

The implementation:

- supports Linux, Windows, macOS, and Android from the first phase;
- excludes iOS completely;
- is implemented sequentially by one expert LLM;
- uses phases without schedules, calendar estimates, or staffing projections;
- builds production components directly instead of disposable prototypes;
- uses WaterKit as the mandatory audio, video, capture, and reusable
  cross-platform capability layer;
- succeeds only when it renders and interacts with modern websites smoothly
  while passing browser conformance, regression, stability, and performance
  gates.

The entire document uses ASCII English.

## Architecture and Public Interfaces

- Add a new WebKit port using `PORT=Monel`, `PLATFORM(MONEL)`,
  `USE(HYPER)`, and `USE(CHERENKOV)`.
- Retain the WebKit UIProcess, WebContent, NetworkProcess, and GPUProcess
  architecture.
- Use Zenwave (Hyper, rustls, HTTP/3, WebTransport) and Skyzen as the only
  production HTTP, TLS, and WebTransport stack (never native-tls or
  curl-backend).
- Use Cherenkov (`cherenkov`, `cherenkov-record`, `cherenkov-gpu`, `filtrate`)
  and wgpu as the only production page renderer.
- Use WaterKit as the only production implementation of reusable audio, video,
  codec, capture, permission, clipboard, filesystem, dialog, regional, system,
  screen, location, notification, sharing, and passkey capabilities.
- Treat WPE, existing WebKit ports, Soup, Curl, Skia, and Cairo strictly as test
  oracles.
- Define the Rust API around:
  - `Engine<P: Platform>`;
  - `WebView<P>`;
  - `WebViewHandle`;
  - `WebViewBuilder<P>`;
  - `SurfaceTarget<P>`;
  - `WebsiteDataStore<Persistence>`;
  - consuming navigation, permission, authentication, and download decisions.
- Define platform services through traits with associated types:
  - `ProcessLauncher`;
  - `RunLoopBridge`;
  - `GraphicsInterop`;
  - `WindowHost`;
  - `InputHost`;
  - `AccessibilityHost`;
  - `SystemNetwork`;
  - `PermissionBroker`;
  - `MediaHost`;
  - `SandboxPolicy`.
- Implement `MediaHost` and every reusable operation exposed by
  `PermissionBroker` directly in the owning Monel process modules with
  WaterKit concrete types. The remaining traits represent WebKit-specific port
  integration and may not duplicate WaterKit services.
- Select concrete platform implementations at compile time.
- Do not expose runtime platform enums or untyped native handles.
- Model external frames as a typed move-only lifecycle:
  `Rendered -> Acquired -> Submitted -> Released`.
- Implement native frame transport with:
  - DMA-BUF and explicit synchronization on Linux;
  - D3D12 shared resources and shared fences on Windows;
  - IOSurface and Metal shared events on macOS;
  - AHardwareBuffer and sync fences on Android.

## Rendering Model

Monel uses Cherenkov (`cherenkov`, `cherenkov-record`, `cherenkov-gpu`, and
`filtrate`) on a single shared `wgpu::Device` (`cherenkov_gpu::interop::SharedDevice`)
with dual support for WebKit's per-`ImageBuffer` draws and retained composited
page layers:

- Per-`ImageBuffer` `SceneBridge` rendering (Phase A): WebKit's imperative
  `DisplayList` and `GraphicsContext` operations (`ImageBuffer`, 2D Canvas,
  mask buffers, SVG filter surfaces, and `preserve_contents` incremental
  buffers) record into a structured `SceneProgram` and lower to a Cherenkov
  `Surface<Gpu>` layer tree (`cherenkov-record` `Picture::record` for vector
  runs plus child `Layer`s for zero-copy external GPU images, masks, SVG
  filter graphs, and `PlusDarker` composition).
- Semantic primitives across the Rust/CXX bridge (Phase B): direct
  `RoundedRect` shapes, analytic `Shadow` (`Draw::shadow`), direct `GlyphRun`
  with engine-scoped font registration (`register_font` / `unregister_font`),
  wide-gamut float `Color` + `ColorSpace`, and an explicit fixed-discriminant
  `PixelFormat` enum replace lossy path/8-bit lowering.
- Native linear-light HDR pipeline (Phase B): SDR 8-bit `ImageBuffer` targets
  blend in `BlendSpace::SrgbEncoded` for CSS/2D Canvas SDR parity, while
  wide-gamut and HDR targets (`Rgb10`, `Rgb10A8`, `Rgba16F`,
  `ExtendedLinearSrgb`) composite in Cherenkov's native linear-light
  `Rgba16Float` / `Rgb10a2Unorm` pipeline (`BlendSpace::Linear`) with
  `Presenter::texture_in` gamut and tone mapping.
- `filtrate` integration: standard isotropic Gaussian blur
  (`filtrate::GaussianBlur`), drop shadows (`Draw::shadow`), and CSS backdrop
  filters run inline through `filtrate` and Cherenkov, while full SVG filter
  DAGs execute on the shared `wgpu::Device` under
  `crates/monel-gpu-process/src/filters/` (and optionally via
  `filtrate::Effect`).
- Retained `PageCompositor` (Phase B): separated from per-`ImageBuffer`
  `SceneBridge` draws, `PageCompositor` manages one persistent `Surface<Gpu>`
  and persistent `Layer` tree per WebView for WebKit composited layers
  (`GraphicsLayer` / `RemoteLayerTree`), supporting damage-aware partial
  repaint, transform/scroll/opacity/filter/backdrop updates without
  re-rasterization, and zero-copy `ExternalFrame::yuv` / native video planes.

Two invariants remain fixed across both models:

- A canvas still retains its contents between draws, because that is what
  the HTML canvas is. `preserve_contents` on an image buffer expresses that
  retention via GPU-to-GPU snapshot preservation without premultiplied-alpha
  decay across incremental submissions.
- Pixel repaint tests observe the damage rectangles an engine reports. Under
  Phase A per-`ImageBuffer` / whole-frame submission, reported damage will
  disagree with a port that computes narrow damage; that is a legitimate
  difference in rendering architecture until retained `PageCompositor` layer
  updates are wired into the WebKit C++ port.

## WaterKit and WaterUI Integration Boundary

The authoritative WaterKit source is the pinned Cargo git revision of
`https://github.com/water-rs/waterkit.git` recorded in `pins/WaterKit.lock`.
The authoritative WaterUI source for `cherenkov`, `cherenkov-record`,
`cherenkov-gpu`, and `filtrate` is the pinned Cargo git revision of
`https://github.com/water-rs/waterui.git` recorded in `pins/WaterUI.lock`.
Both lock files are enforced by `tools/verify-architecture.sh` and are the only
places those revisions are written.

- Pin WaterKit as a reproducible Monel dependency. Do not copy WaterKit source
  into Monel or depend on an unversioned filesystem state.
- Couple the Monel UIProcess and GPUProcess Rust services directly to focused
  WaterKit crates and concrete WaterKit types. Do not add a wrapper or adapter
  crate between Monel and WaterKit.
- Keep the existing generated CXX boundary between WebKit C++ and the owning
  Monel Rust process service. Do not expose WaterKit through a second FFI
  layer.
- Depend on focused WaterKit crates rather than the `full` feature:
  - `waterkit-audio` for audio output, recording, streaming, playback rate, and
    media-session integration;
  - `waterkit-codec` for platform hardware decode and encode with GPU frame
    output;
  - `waterkit-video` for containers, streaming, track selection, playback, and
    processing;
  - `waterkit-camera` and `waterkit-screen` for camera and display capture;
  - `waterkit-permission`, `waterkit-clipboard`, `waterkit-fs`,
    `waterkit-dialog`, `waterkit-regional`, `waterkit-system`,
    `waterkit-location`, `waterkit-notification`, `waterkit-share`, and
    `waterkit-passkey` for reusable platform services.
- Enable the WaterKit codec `software-fallback` feature on the desktop targets
  where the pinned WaterKit revision supports it. It is a supported
  implementation inside the single `waterkit-codec` contract, not a second
  Monel renderer or media architecture.
- At the pinned WaterKit revision, H.264 and H.265 use the platform hardware
  decoders. The software feature provides the desktop AV1 codec path and is not
  a general replacement for a failed hardware decoder.
- Return a typed unsupported or initialization error when the requested
  WaterKit codec has no valid backend. Do not silently substitute a different
  codec or decoding path.
- Add any broader software codec support to WaterKit before exposing that
  capability in Monel.
- Record the selected WaterKit codec backend in structured tracing and media
  metrics. Never switch backends silently.
- Use one pinned wgpu version and one compatible native device contract across
  Monel, Cherenkov, Filtrate, and WaterKit. Do not bridge two wgpu major
  versions through type erasure or texture copies.
- Do not allow WaterKit media components to create an independent browser
  network stack. WebKit and `NetworkDataTaskHyper` fetch manifests, segments,
  keys, and media bytes. WaterKit receives bounded byte streams or uses an
  injected Monel transport implemented by the same Hyper and rustls session.
- Disable `native-tls` and `curl-backend` features across Monel and WaterKit;
  use Zenwave (`hyper-backend`, `rustls`, `http2`, `http3`, `webtransport`,
  `ws`) and Skyzen strictly on pure-Rust `rustls`. If a required WaterKit
  streaming API cannot accept an injected transport, keep media fetches in
  `monel-network` and deliver bounded byte streams to WaterKit without
  bypassing WebKit cookie, cache, credential, proxy, or origin policy.
- Extend WaterKit first when a reusable platform or media capability is
  missing. Do not add a second private implementation inside Monel.
- Keep WebKit-specific process launch, run-loop integration, window surfaces,
  input routing, accessibility tree publication, sandbox policy, and external
  frame brokering in Monel.
- Keep WebCore as the authority for HTML media, MSE, WebAudio, WebRTC, origin,
  permission, track, timing, and lifecycle semantics. WaterKit supplies the
  native devices, codecs, playback, capture, and platform operations.

Process placement is fixed:

- UIProcess owns WaterKit permission, clipboard, dialog, filesystem picker,
  regional, location, notification, sharing, and passkey adapters.
- GPUProcess owns WaterKit audio, codec, video, camera, screen-capture, and GPU
  frame adapters.
- WebContent processes never initialize WaterKit native services directly.
- NetworkProcess does not link WaterKit media or UI capability features.
- Every WaterKit request crosses an owning-process actor and a bounded typed
  channel. No WaterKit future blocks a WebKit run-loop thread.

## Implementation Phases

### Phase 0: Four-Platform Foundation

- Create the Monel superproject and pinned WebKit fork.
- Pin the Rust toolchain, WaterKit commit (`pins/WaterKit.lock`), WaterUI commit
  (`pins/WaterUI.lock`), Clang (with LLD on Linux; never GCC) for all C and
  C++ compilation, and all Rust and CMake dependencies.
- Create shared, Linux, Windows, macOS, and Android crates.
- Add the focused WaterKit dependencies directly to the Monel UIProcess and
  GPUProcess Rust services with exact process-specific feature sets.
- Integrate Cargo through Corrosion and generate the CXX bridge.
- Unify the wgpu dependency used by Cherenkov, Filtrate, Monel, and WaterKit
  before creating any GPU-facing API.
- Build JavaScriptCore, WebCore, WebKit, and all auxiliary processes on every
  target.
- Build the selected WaterKit crates on all four target platforms.
- Add structured tracing across view, page, process, request, frame, and
  resource identifiers.
- Enforce that shared crates cannot import platform-native APIs.
- Verify that Monel products do not contain Soup, Curl, Skia, or Cairo backend
  factories.
- Verify that Monel does not directly implement or directly depend on native
  audio, video, camera, screen-capture, permission, clipboard, file-picker,
  regional, location, notification, sharing, or passkey backends outside
  WaterKit.

Exit gate:

- The same Monel port builds on all four platforms.
- Engine and auxiliary-process creation and destruction complete without hangs
  or global Rust state.
- Every platform has a real process launcher, run-loop bridge, and native
  surface target.
- Every selected WaterKit crate compiles with the same public types and feature
  contract required by Monel.
- The GPUProcess links only WaterKit media features, and the UIProcess links
  only WaterKit UI and platform-service features.

### Phase 1: Production Vertical Slice

- Implement production `NetworkSessionHyper` and `NetworkDataTaskHyper`.
- Load HTTP and HTTPS main resources and subresources with streaming and
  cancellation.
- Implement an exhaustive WebCore display-list visitor.
- Make new unhandled display-list item types fail compilation.
- Make recognized but unfinished operations terminate tests with precise
  diagnostics.
- Render text, paths, images, clipping, transparency, and basic blending
  through Cherenkov.
- Create real Vulkan, D3D12, and Metal wgpu devices.
- Prove that `waterkit-codec` can produce a GPU frame consumable by the same
  wgpu device contract used by Monel and Cherenkov.
- Complete native cross-process frame transfer and release synchronization on
  all platforms.
- Present the result in both headless and native-surface modes.

Exit gate:

- One common page loads HTML, CSS, JavaScript, fonts, and images on all four
  platforms.
- The page executes through JSC and renders through Cherenkov without CPU image
  transport.
- A WaterKit-decoded media frame reaches the Monel compositor without a CPU
  readback or a second GPU device. Hardware frames remain zero-copy; software
  frames use one WaterKit upload into the shared wgpu device.
- Resize, navigation cancellation, surface loss, GPU reset, and rapid
  destruction have deterministic results.
- No implementation from this phase is scheduled to be discarded or replaced.

### Phase 2: WebView API and Interaction

- Complete navigation, history, reload, stop, title, URL, progress, and favicon
  APIs.
- Add asynchronous JavaScript evaluation, isolated worlds, user scripts,
  styles, and message channels.
- Add navigation, response, permission, authentication, and download delegates.
- Implement permission, clipboard, file-picker, regional, and system callbacks
  by calling the corresponding WaterKit crates directly from the UIProcess Rust
  service.
- Implement keyboard, pointer, touch, wheel, focus, scaling, window lifecycle,
  and IME.
- Add snapshots, frame consumers, native embedding, Web Inspector, and
  process-crash events.
- Ensure the ordinary public API requires no application-side operating-system
  branches.

Exit gate:

- One Rust application source runs unchanged on all supported platforms.
- The public WebView API does not expose WaterKit platform-specific types.
- Consuming decisions cannot be resolved more than once.
- The UI thread never performs blocking network, filesystem, or GPU waits.
- Auxiliary-process failure is reported without terminating the embedder.

### Phase 3: Browser-Grade Networking

- Complete connection pooling, DNS, Happy Eyeballs, HTTP/1.1, HTTP/2, TLS,
  ALPN, and system trust.
- Implement native proxy, certificate, credential, and network-policy adapters.
- Use `waterkit-system` for connectivity state and `waterkit-regional` for
  locale, language, region, and timezone context exposed to WebKit.
- Complete redirects, authentication, uploads, downloads, ranges, compression,
  multipart bodies, and backpressure.
- Integrate WebKit cookies, cache, HSTS, partitioning, credentials, and service
  workers.
- Complete Fetch, XHR, EventSource, WebSocket, preconnect, and navigation
  preload.
- Deliver media manifests, segments, encryption keys, and progressive byte
  streams from `NetworkDataTaskHyper` to WaterKit through bounded typed
  channels. WaterKit must not bypass WebKit cookie, cache, credential, proxy,
  or origin policy.
- Implement HTTP/3, QUIC, and WebTransport through Zenwave (and Skyzen for
  server/acceptance harnesses) on `rustls`.
- Represent request transitions with typed states and prohibit callbacks after
  terminal completion.

Exit gate:

- Network test results do not regress from the same-commit reference WebKit
  port.
- Slow consumers and unlimited response streams maintain bounded memory.
- All network timing values come from observed transport events.
- Each NetworkProcess passes its platform sandbox and broker tests.

### Phase 4: Complete Rendering and Composition

- Cover every WebCore display-list operation.
- Implement paths, strokes, gradients, patterns, clips, masks, blend modes,
  filters, shadows, and backdrop effects.
- Implement ordinary, variable, and color fonts, decorations, selections,
  controls, and focus rings.
- Complete image animation, Canvas, readback, color management, linear-light
  blending, HDR where supported, snapshots, and PDF output.
- Render per-`ImageBuffer` scenes through `SceneBridge` (Phase A) and migrate
  composited `GraphicsLayer` / `RemoteLayerTree` presentation to the retained
  `PageCompositor` (`Surface<Gpu>` + persistent `Layer` tree) with
  damage-aware partial repaint (Phase B).
- Implement asynchronous scrolling and compositor animation against the retained
  `PageCompositor` layer tree.
- Integrate video, WebGL, WebGPU, and decoded external textures.
- Use `waterkit-codec` and `waterkit-video` for decoded video frames, container
  and streaming integration, track selection, playback, and media processing.
- Exercise WaterKit hardware H.264 and H.265 paths and the supported WaterKit
  desktop software AV1 path. Unsupported codec and hardware initialization
  failures must remain typed errors unless WaterKit explicitly provides a
  compatible implementation for that codec.
- Use `waterkit-audio` for WebAudio output, media-element audio, capture input,
  playback-rate processing, and media-session commands.
- Implement bounded scene, glyph, image, and texture caches with WebKit
  memory-pressure handling.

Exit gate:

- Every page-painting operation routes through Cherenkov.
- No production renderer fallback exists.
- Reftests, pixel tests, resource-lifetime tests, GPU-reset tests, and
  destruction-order tests pass.
- Vulkan, D3D12, and Metal produce equivalent page semantics within approved
  platform rendering baselines.
- WaterKit audio and video clocks remain synchronized with WebCore media time
  through seek, rate change, suspension, process interruption, and resume.

### Phase 5: Platform Product Completion

- Complete Wayland, Win32, AppKit, Android, and headless surfaces.
- Complete clipboard, drag and drop, file selection, context menus, cursors,
  tooltips, popups, and IME.
- Implement clipboard through `waterkit-clipboard`, file access through
  `waterkit-fs`, and file or media selection through `waterkit-dialog`.
- Implement AT-SPI, UI Automation, NSAccessibility, and Android Accessibility.
- Implement native permission decisions through `waterkit-permission`,
  geolocation through `waterkit-location`, and system context through
  `waterkit-regional` and `waterkit-system`.
- Implement camera capture through `waterkit-camera`, display capture through
  `waterkit-screen`, audio capture through `waterkit-audio`, and hardware media
  processing through `waterkit-codec` and `waterkit-video`.
- Complete media playback, MSE, WebAudio, WebRTC, capture, picture-in-picture,
  media-session commands, and external decoded frames through the WaterKit
  integration boundary.
- Route notifications, native sharing, and WebAuthn platform ceremonies through
  `waterkit-notification`, `waterkit-share`, and `waterkit-passkey`.
- Complete downloads, custom schemes, website data, automation, and Inspector
  integration.

Exit gate:

- Input, IME, accessibility, permissions, and media pass real product-surface
  tests.
- Video validation includes moving intermediate frames, audio synchronization,
  seeking, pause, and resume.
- Platform crates contain adaptation only and do not duplicate engine policy.
- Monel contains no private duplicate of a WaterKit media or platform
  capability.
- Platform capability differences are explicit and typed.

### Phase 6: Browser Conformance and Release Hardening

- Complete native process sandboxing and brokered resource access.
- Validate IPC ownership, shared memory, native handles, frame leases, and
  process teardown.
- Run ASan, UBSan, TSan, Rust sanitizers, fuzzers, and crash-recovery tests.
- Run the complete WebKit API, layout, JavaScript, WPT, WebDriver, and Inspector
  suites.
- Run the selected WaterKit crates' full unit, integration, GPU, media, and
  platform tests on their supported targets.
- Create reproducible packages, debug symbols, source bundles, licenses, and
  security-update procedures.
- Rebase onto a newer WebKit commit and repeat the complete acceptance gate.

Exit gate:

- All final product, conformance, performance, stability, and packaging
  criteria below pass on all four platforms.
- The release records the exact WaterKit and WaterUI commits, feature set,
  wgpu version, and WaterKit test results.

## Final Product Acceptance

### Modern Website Journeys

Run the following public pages on every platform:

- `https://github.com/WebKit/WebKit`
- `https://developer.mozilla.org/en-US/`
- `https://en.wikipedia.org/wiki/WebKit`
- `https://www.youtube.com/`
- `https://www.google.com/maps`
- `https://threejs.org/examples/#webgl_animation_keyframes`
- `https://webgpu.github.io/webgpu-samples/`
- `https://browserbench.org/Speedometer3.1/`

Each journey must:

- reach visually complete rendering without a crash or hang;
- support scrolling, pointer or touch input, keyboard input, internal
  navigation, back, forward, and reload;
- preserve correct layout during resize and scale-factor changes;
- keep animations and media progressing while the main page is interactive;
- complete three consecutive runs on every reference device;
- treat an external-site failure as infrastructure-only when the same request
  fails concurrently in a stable reference browser on the same machine.

A version-controlled local acceptance application must additionally exercise:

- ES modules and dynamic imports;
- WebAssembly;
- service workers and Cache Storage;
- IndexedDB;
- WebSocket and streaming Fetch;
- CSS Grid, Flexbox, container queries, animations, and transforms;
- Canvas 2D, WebGL2, and WebGPU;
- MSE video, WebAudio, and WebRTC loopback;
- accessibility, IME, clipboard, file selection, and downloads.

The acceptance application must prove the WaterKit integration paths:

- hardware-decoded video frames arrive as WaterKit GPU frames and are composed
  without CPU readback;
- software-decoded video frames use the WaterKit software codec and one
  `DecodedFrameUploader` transfer into the shared wgpu device without a second
  GPU device or post-upload CPU readback;
- media-element audio and WebAudio use WaterKit audio output;
- microphone, camera, and display capture use WaterKit capture services;
- permissions, clipboard, file selection, geolocation, notifications, sharing,
  and passkeys use WaterKit platform services;
- interruption, backgrounding, device loss, and permission revocation propagate
  through WaterKit into the correct WebKit-visible state.

### Browser Test Gate

Use the same pinned WebKit commit for Monel and its platform oracle.

Mandatory suites:

- JavaScriptCore JSTests;
- Test262 through the WebKit JSC test path;
- TestWebKitAPI;
- complete WebKit LayoutTests with pixel tests;
- WebKit-imported Web Platform Tests;
- upstream WPT through the Monel automation driver;
- WebDriver tests;
- Web Inspector protocol tests.
- WaterKit audio, codec, video, camera, screen, permission, clipboard,
  filesystem, dialog, regional, system, location, notification, sharing, and
  passkey tests.

Acceptance rules:

- Monel-specific API, process, network, graphics, and platform tests must pass
  completely.
- JSC and Test262 must have zero regressions from the same-commit JSC baseline.
- LayoutTests and WPT must introduce no new failures, crashes, or timeouts
  relative to the same-commit reference port.
- A platform-specific expected result is allowed only for a legitimate native
  rendering difference.
- A correctness failure must never be hidden by a new expected image,
  expectation entry, skip, or timeout allowance.
- Every retained upstream expected failure must include its existing upstream
  bug reference.
- Browser test results must be stored as release artifacts with pass, fail,
  timeout, crash, and skip deltas.
- WaterKit test failures cannot be hidden as Monel platform expectations.

WebKit documents LayoutTests, TestWebKitAPI, JavaScript tests, and performance
tests in its
[official testing guide](https://docs.webkit.org/Build%20%26%20Debug/Tests.html).
WPT execution follows the
[official WPT runner](https://web-platform-tests.org/running-tests/).

### Smoothness and Performance Gate

Build Monel and the same-commit reference port with equivalent optimized,
symbolizable configurations. Monel WebKit uses Clang (with LLD on Linux, never
GCC) and CMake `RelWithDebInfo` with `-O2 -g -DNDEBUG`. Monel Rust code uses the `profiling` Cargo profile, which
inherits the release profile, uses optimization level 3 and thin LTO, retains
full debug information, disables symbol stripping, and preserves frame
pointers. Debug builds, `RELEASE_WITHOUT_OPTIMIZATIONS`, stripped-only builds,
and mismatched reference-port optimization settings are invalid performance
evidence. Store the unstripped binaries, platform symbol bundles, compiler
versions, complete flags, and flame graphs with each result artifact.

Run current pinned versions of:

- [Speedometer 3.1](https://browserbench.org/Speedometer3.1/)
- [JetStream 3.0](https://browserbench.org/JetStream3.0/)
- [MotionMark 1.3.2](https://browserbench.org/MotionMark1.3.2/)

On identical hardware and operating-system configuration:

- Speedometer must reach at least 90 percent of the same-commit reference WebKit
  port.
- JetStream must reach at least 95 percent of the same-commit reference because
  Monel uses the same JSC engine.
- MotionMark must reach at least 90 percent of the reference port.
- No benchmark subtest may fail, omit a duration, crash, or use non-default
  parameters.

For controlled scrolling, animation, and input journeys on a 60 Hz reference
display:

- At least 95 percent of presented frames must complete within 16.67 ms.
- At least 99 percent must complete within 33.33 ms.
- No continuous presentation stall may exceed 100 ms.
- Input-to-next-present latency must remain at or below 50 ms at P95.
- A 30-minute mixed browsing session must show no unbounded process or
  GPU-memory growth.
- Ten minutes of media playback must maintain audio and video synchronization
  within 100 ms.
- Media tests must verify moving intermediate WaterKit video frames, not only a
  final still frame.
- Media tests must exercise WaterKit hardware H.264/H.265 and desktop software
  AV1 selections, unsupported-codec startup, hardware initialization failure,
  and hardware-device loss.
- Camera and display capture must sustain the reference frame rate without CPU
  pixel copies between WaterKit and Monel.

### Release Acceptance

A release is accepted only when:

- modern website journeys pass on Linux, Windows, macOS, and Android;
- browser conformance introduces no regression from the pinned WebKit baseline;
- smoothness and performance thresholds pass on all reference devices;
- no production binary contains a fallback renderer or network backend;
- no production binary contains a non-WaterKit audio, video, codec, capture, or
  reusable platform-service backend;
- no unexplained crash, timeout, skip, unsupported paint operation, or sandbox
  exception remains;
- packages contain every auxiliary process, resource, sandbox policy, Inspector
  asset, debug artifact, source obligation, and license notice;
- an upstream WebKit update can be integrated and passed through the same gate.
- the pinned WaterKit and WaterUI revisions can be rebuilt and passed through
  their complete Monel integration gate.

## Document Requirements and Assumptions

- The final plan is stored at `docs/research-and-roadmap.md`.
- The entire file uses English ASCII text, including headings, diagrams, table
  labels, and punctuation.
- The English-only check must produce no output:

  `LC_ALL=C grep -n '[^ -~]' docs/research-and-roadmap.md`

- The plan contains phases but no dates, weeks, months, staffing estimates,
  agent topology, parallel implementation instructions, or timeline
  projections.
- One expert LLM implements the phases sequentially.
- Linux, Windows, macOS, and Android are day-one targets.
- WaterKit pinned at `pins/WaterKit.lock` is the mandatory source for audio,
  video, capture, and reusable platform capabilities, and WaterUI pinned at
  `pins/WaterUI.lock` is the mandatory source for Cherenkov and Filtrate.
- Missing reusable capabilities are implemented in WaterKit first and then
  consumed directly by the owning Monel Rust process service.
- Monel desktop production builds enable the WaterKit codec
  `software-fallback` feature for its supported AV1 path as part of the single
  WaterKit codec architecture.
- iOS has no crate, build target, adapter, compatibility layer, or release
  artifact.
- Browser chrome, extension ecosystems, account synchronization, and
  proprietary DRM remain outside v1.
- Missing required upstream functionality is implemented properly instead of
  being replaced by another renderer, another browser network backend, or a
  reduced feature.

## Known Divergences

These are measured differences from the reference port, recorded so the
next change starts from evidence rather than a rediscovery.

### Reported damage does not match the reference port

This reflects the Phase A per-`ImageBuffer` / whole-frame submission model
rather than a pixel correctness defect.

`fast/repaint` passes 384 of 388 tests when only text results are compared
and 261 of 388 once pixel results are compared. The pixel repaint tests
disagree in both directions: `fast/repaint/selection-clear` invalidates
almost the whole page where the reference port invalidates one small
region, and `svg/dynamic-updates/SVGFEBlendElement-dom-mode-attr`
invalidates almost nothing where the reference port invalidates the whole
page. The rendered content matches in both cases.

Pixel repaint tests fill the snapshot and clear the rectangles the engine
reported, so they measure damage bookkeeping rather than what was drawn. Under
Phase A whole-frame / per-`ImageBuffer` submission, narrow damage bookkeeping
is not computed. Phase B introduces the retained `PageCompositor`
(`Surface<Gpu>` + persistent `Layer` tree) with damage-aware partial repaint
once wired into the WebKit C++ port. `svg/dynamic-updates` contains 688 of
these tests and accounts for roughly nine tenths of the severe pixel
differences across the SVG, CSS3, compositing, transform, animation, and
transition suites.

Monel-specific expected results are correct for Phase A submissions. The
narrower direction is the one still worth understanding, because
under-reporting damage could leave a stale frame while contents are preserved;
no stale pixels have been observed in the captured comparisons.

### Unimplemented pixel formats

Under the previous Vello backend, `RGB10` and `RGBA16F` external images
terminated with a typed diagnostic. This covered the HDR canvas and HDR image
tests and caused image-based lighting to render dark: a three.js scene lit by a
`PMREMGenerator` environment map requires half-float render targets, whereas
the same scene rendered correctly in the reference browser.

`RGB10` (`Rgb10a2Unorm`) and `RGBA16F` (`Rgba16Float`) pixel formats are
addressed by Cherenkov's native linear-light HDR pipeline (`BlendSpace::Linear`
and `Presenter::texture_in` gamut/tone mapping) and native external target
import in Phase B, paired with explicit fixed-discriminant `PixelFormat`
wiring across the Rust/CXX boundary and the WebKit C++ port
(`Source/WebCore/platform/graphics/cherenkov/` and `PlatformMonel.cmake`).
Until the WebKit C++ port completes that Phase B `PixelFormat` and HDR
surface wiring, `RGB10` and `RGBA16F` targets depend on that C++ port hookup.

### Oversized image buffers have no accelerated backing

A canvas beyond the device's maximum 2D texture dimension is declined by
the Cherenkov and wgpu backend, which the browser reports as a failed canvas.
The GPU process has no second backend to fall through to, so the
oversized-canvas tests still terminate it.
