# Monel Four-Platform Implementation Plan

## Summary

Monel is a production WebView built from WebCore, JavaScriptCore, Hyper,
rustls, Vello, wgpu, and WaterKit.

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
  `USE(HYPER)`, and `USE(VELLO)`.
- Retain the WebKit UIProcess, WebContent, NetworkProcess, and GPUProcess
  architecture.
- Use Hyper and rustls as the only production HTTP and TLS stack.
- Use Vello and wgpu as the only production page renderer.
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

The page is drawn the way a game engine draws a frame: build the scene and
render all of it, every frame, on the GPU. Do not compute a minimal damaged
region and do not retain per-layer backing stores to repaint into. A GPU
rasteriser absorbs redundant coverage far more cheaply than the bookkeeping
that avoids it costs, which is the case WebRender and Zed both make.

This decides several things that would otherwise be open:

- Vello composites the page. It is not a rasteriser that fills in one
  backing store per layer while another layer tree composites the result.
- Invalidation does not need to be narrow. Reporting more damage than
  strictly changed is not a defect, and narrowing it is not an optimisation
  worth its complexity.
- There are no retained tiles and no damage propagation to implement.

Two things this does not mean:

- A canvas still retains its contents between draws, because that is what
  the HTML canvas is. `preserve_contents` on an image buffer expresses that
  retention, not an incremental page-rendering optimisation, and whole-frame
  page rendering does not remove it.
- Pixel repaint tests observe the damage rectangles an engine reports, so
  they will disagree with a port that computes narrow damage. That is a
  legitimate difference in rendering architecture rather than a rendering
  failure, and it is the one case where a Monel-specific expected result is
  correct rather than a way to hide a defect.

## WaterKit Integration Boundary

The authoritative WaterKit source is
`/Users/lexoliu/Coding/waterui/kit`. The exact Monel dependency revision is
recorded in `pins/WaterKit.lock` and enforced by
`tools/verify-architecture.sh`. That lock file is the only place the revision
is written.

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
  Monel, Vello, and WaterKit. Do not bridge two wgpu major versions through
  type erasure or texture copies.
- Do not allow WaterKit media components to create an independent browser
  network stack. WebKit and `NetworkDataTaskHyper` fetch manifests, segments,
  keys, and media bytes. WaterKit receives bounded byte streams or uses an
  injected Monel transport implemented by the same Hyper and rustls session.
- Disable WaterKit native-TLS or private HTTP client features in Monel. If a
  required WaterKit streaming API cannot accept an injected transport, add the
  typed transport interface to WaterKit before integrating it.
- Do not activate a WaterKit feature that transitively links Zenwave native TLS
  into a Monel process. Keep that feature outside the selected Monel feature
  set until WaterKit accepts the injected Hyper and rustls transport.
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
- Pin the Rust toolchain, WaterKit commit, and all Rust and CMake dependencies.
- Create shared, Linux, Windows, macOS, and Android crates.
- Add the focused WaterKit dependencies directly to the Monel UIProcess and
  GPUProcess Rust services with exact process-specific feature sets.
- Integrate Cargo through Corrosion and generate the CXX bridge.
- Unify the wgpu dependency used by Vello, Monel, and WaterKit before creating
  any GPU-facing API.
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
  through Vello.
- Create real Vulkan, D3D12, and Metal wgpu devices.
- Prove that `waterkit-codec` can produce a GPU frame consumable by the same
  wgpu device contract used by Monel and Vello.
- Complete native cross-process frame transfer and release synchronization on
  all platforms.
- Present the result in both headless and native-surface modes.

Exit gate:

- One common page loads HTML, CSS, JavaScript, fonts, and images on all four
  platforms.
- The page executes through JSC and renders through Vello without CPU image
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
- Implement HTTP/3, QUIC, and WebTransport. Add missing upstream Rust
  capabilities directly when required.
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
- Build one page scene per frame and render it whole, as described under
  Rendering Model. Do not implement retained tiles or damage propagation.
- Implement asynchronous scrolling and compositor animation against that
  whole-frame model.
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

- Every page-painting operation routes through Vello.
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
- The release records the exact WaterKit commit, feature set, wgpu version, and
  WaterKit test results.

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
symbolizable configurations. Monel WebKit uses CMake `RelWithDebInfo` with
`-O2 -g -DNDEBUG`. Monel Rust code uses the `profiling` Cargo profile, which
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
- the pinned WaterKit revision can be rebuilt and passed through its complete
  Monel integration gate.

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
- WaterKit from `/Users/lexoliu/Coding/waterui/kit` is the mandatory source for
  audio, video, capture, and reusable platform capabilities.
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

This is the Rendering Model showing through, not a defect to repair.

`fast/repaint` passes 384 of 388 tests when only text results are compared
and 261 of 388 once pixel results are compared. The pixel repaint tests
disagree in both directions: `fast/repaint/selection-clear` invalidates
almost the whole page where the reference port invalidates one small
region, and `svg/dynamic-updates/SVGFEBlendElement-dom-mode-attr`
invalidates almost nothing where the reference port invalidates the whole
page. The rendered content matches in both cases.

Pixel repaint tests fill the snapshot and clear the rectangles the engine
reported, so they measure damage bookkeeping rather than what was drawn. A
port that does not compute narrow damage cannot match a port that does.
`svg/dynamic-updates` contains 688 of these and accounts for roughly nine
tenths of the severe pixel differences across the SVG, CSS3, compositing,
transform, animation, and transition suites.

Monel-specific expected results are correct for these tests. The narrower
direction is the one still worth understanding, because under-reporting
damage could leave a stale frame while contents are preserved; no stale
pixels have been observed in the captured comparisons.

### A fixed per-frame cost caps the frame rate

MotionMark 1.3.1 scores 8.51 overall. The subtest spread says why, and it is
not rasterisation throughput:

| Suite        | Frame time at complexity 2 | Score   |
| ------------ | -------------------------- | ------- |
| Multiply     | 16.66 ms                   | 4121.69 |
| Suits        | 22.86 ms                   | 1.00    |
| Paths        | 26.29 ms                   | 1.00    |
| Canvas Lines | 26.53 ms                   | 1.00    |

At complexity 2 a frame draws almost nothing, so these are the cost of
producing a frame at all. Multiply lands exactly on the 16.67 ms budget and
scales to complexity 6076; it composites and never rebuilds an image buffer.
Every suite that does rebuild one pays 22 to 27 ms before drawing anything,
which caps it near 40 frames per second whatever it draws, and MotionMark
scores that as the floor.

Timing those stages in the GPU process locates it. Over 120 frames of a
canvas animation, per image buffer:

| Buffer    | Display list replay | Vello submit | Frame signal |
| --------- | ------------------- | ------------ | ------------ |
| 800x600   | 0.00 ms             | 2.48 ms      | 0.01 ms      |
| 1024x1024 | 0.01 ms             | 4.06 ms      | 0.01 ms      |
| 1024x586  | 0.01 ms             | 3.35 ms      | 0.01 ms      |

Replaying the display list across the CXX boundary is free, and so is the
Metal frame signal. The cost is the Vello submission, and it tracks target
area rather than content: submitting a page-sized 3024 by 1748 scene holding
one small rectangle measures 5.56 ms at the median in
`a_trivial_frame_costs_less_than_the_frame_budget`.

A frame renders several image buffers, one per layer backing store and one
per canvas, and pays that submission for each. Four buffers at 3.5 ms is
most of a 60 Hz budget before any content is drawn, which is the fixed cost
the benchmark measures.

This is the argument for the Rendering Model as an implementation and not
only a philosophy. One page scene submits once. The present arrangement
submits once per backing store, so the cost grows with how the page happens
to be divided into layers, which is not a property the page controls.

The cost is proportional to surface area, and it is spread across the whole
pipeline rather than sitting in one stage.

Measured in the browser, with the drawing work held constant and only the
canvas size changed:

| Canvas    | Device pixels | rAF interval | Time inside the callback |
| --------- | ------------- | ------------ | ------------------------ |
| 800x600   | 1.92 Mpx      | 16.63 ms     | 0.01 ms                  |
| 1512x820  | 4.96 Mpx      | 26.05 ms     | 0.05 ms                  |

The callback is free either way, so none of this is script or recording. A
normal canvas holds 60 frames per second. A canvas the size of the window
runs at 38. The slope is about 3.1 ms per megapixel.

Holding the window and the DOM fixed and animating a CSS transform instead
of redrawing the canvas gives 15.93 ms, which is the display interval: the
page composites at full rate and the cost above is the canvas redraw alone,
7.61 ms of it. The renderer accounts for about 5.4 ms of that at this size,
so it holds roughly seventy percent and the surface handoff and the extra
layer composite hold the remaining two. Page compositing is not the problem;
producing the canvas surface is.

Reusing the render target and the previous-frame copy instead of allocating
both every frame took the renderer's share of a 3024 by 1748 trivial frame
from 6.43 ms to 4.08 ms without preservation and from 6.95 ms to 5.43 ms
with it, and the window-sized canvas above from 26.05 ms to 23.54 ms, which
is 38 frames per second to 42. The allocations were around 21 MB per buffer
per frame at that size.

MotionMark measures exactly the case that fails: a window-sized surface
animating continuously. That is why it scores 8.51 while Speedometer matches
the reference browser and ordinary pages render at full rate.

Two earlier attempts to find this cost in the submission were wrong and are
recorded so they are not repeated. `RenderRuntime::render` ends by polling
the device to completion, which does block the submission path. Removing
that poll takes `fast/canvas` from 529 expected results to 360, with text
failures rising from 26 to 159, because `getPixelBuffer` reads the surface
without consulting the Metal shared event that orders the frame for other
processes. Making the wait precise, so only readback paths ask for a
finished frame, holds correctness at 527 and 26 but recovers 1.5 ms of a 25
ms frame and drops MotionMark to 3.98. Both were reverted. The stages
inside the GPU process sum to about 4 ms of a 25 ms frame; the cost is not
concentrated there.

### Wide gamut is implemented; high dynamic range is not diagnosed

`rgb10a2unorm` is now presented through a render pass, because WebGPU
defines storage textures for a fixed set of formats and that is not one of
them. No log carries an unfinished pixel format any more, and `fast/canvas`
with `fast/images` fell from 22 crashes to 18; the four tests that stopped
crashing render and differ in content instead.

Ten HDR image tests still terminate. What is known: the format never
reaches the sink as unfinished, so the surface format is not the cause; the
test harness reports the GPU process terminating while the browser reports
the WebContent process doing so, which may be a cascade or two causes.
What is missing is any message. The processes write no diagnostic on this
path, and the system crash reports that carried the earlier Rust panics
were cleared while this session ran, so the channel that identified every
other crash is not available for this one.

The channel now exists. The subscriber in the bridge admitted no events,
because an environment filter built from RUST_LOG alone admits nothing when
RUST_LOG is unset, and it is unset in an XPC service unless it crosses as
__XPC_RUST_LOG. It defaults to warnings now and both auxiliary processes
write through to the browser's log.

Its first use narrows this defect to a minimal case. Neither half crashes
alone:

| Content                                   | Result             |
| ----------------------------------------- | ------------------ |
| HDR image, ordinary element                | loads and displays |
| Ordinary image, `will-change: transform`   | loads and displays |
| HDR image, `will-change: transform`        | WebContent dies    |

So it takes an HDR image promoted to its own composited layer.
`LayoutTests/fast/images/resources/gainmap-red-green-1920x1920.jpg` in a
`will-change: transform` element reproduces it in the browser without the
test harness.

What has been ruled out, so it need not be rechecked:

- The renderer. No Rust event is produced before the process dies, with the
  subscriber recording at warning level.
- The sink's HDR assertions. All four are
  `RELEASE_ASSERT_WITH_MESSAGE` and none of their messages appears.
- `MetalSharedEventFence`, the only Monel file in the WebProcess. Its five
  assertions also carry messages and none appears.
- The surface pixel format. No log carries an unfinished one since
  `rgb10a2unorm` was implemented.

It is not a crash. A debugger attached to the WebContent service catches it
stopping on `SIGKILL`, on the main thread, inside `__psynch_cvwait`. The
process hangs on a condition variable and something kills it for being
unresponsive; "WebContent process crashed" is how a killed process is
reported. That is why it writes no assertion and no fault.

Watching both processes shows the GPU process restarting several times for
each WebContent restart, so the GPU process fails first and WebContent
waits for a reply that never comes. It is not memory: the WebContent
resident size peaks near 110 MB, far under any pressure kill.

Instrumenting the renderer entry point rules it out as well. Loading the
page drives fifty renders, eight of them the RGB10 surface the HDR layer
needs, and every one of them imports its surface and completes. So the
GPU process fails somewhere other than `render_external_image`, and the
render pass added for `rgb10a2unorm` is not the cause.

The remaining step is to read the stack while the process is still alive.
`sample` cannot: the task port of an XPC service is not available to it. A
debugger can attach, but it observes the `SIGKILL` after the fact, so the
kill has to be suppressed or the process interrupted before it arrives.

### An image buffer the renderer declines has nowhere to go

`RemoteRenderingBackend` gives the Monel port one case for both
`Accelerated` and `Unaccelerated`, and that case only tries
`ImageBufferVelloBackend`. Every other port falls through to
`ImageBufferShareableBitmapBackend` when its accelerated backend declines.
Monel falls through to nothing, so a declined buffer becomes a null buffer
and the process that asked for it dies.

Two kinds of buffer are declined today. A canvas beyond the device's
maximum 2D texture dimension is declined by size; the browser reports that
as a failed canvas and keeps running, while the test runner still
terminates. A wide gamut buffer would have to be declined by format,
because `rgb10a2unorm` is not a WebGPU storage format and the presenter
writes through a storage texture; declining it was tried and reverted,
because WebCore has no path for that null and the WebContent process
enters a crash loop with no diagnostic, which is worse than the renderer
aborting with the format in the message.

Falling through to a bitmap backend would fix both and is what every other
port does, but this plan forbids it: every page-painting operation routes
through Vello and no production renderer fallback exists. The
contract-consistent answers are to present `rgb10a2unorm` through a render
pass rather than a storage texture, and to tile a canvas larger than the
texture limit the way oversized native images are already tiled. Whether
the contract should keep that position for buffers the GPU genuinely
cannot back is a decision for the plan, not for the code.
