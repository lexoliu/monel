# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/lexoliu/monel/releases/tag/monel-v0.1.0) - 2026-12-30

### Added

- *(monel-ipc)* [**breaking**] deliver bounded site icons from sandboxed WebCore
- *(monel-waterui)* [**breaking**] expose the current document favicon on each proxy

### Fixed

- *(ipc)* [**breaking**] acknowledge media seeks after registering the target frame
- *(media)* seek from the buffered group containing the target picture
- *(media)* draw video frames into live canvases on the same page
- *(engine)* keep initial canvas reads pending through window setup
- *(gpu-process)* defer audio output until playback is audible
- *(waterui)* exclude idle time from display cadence on resume
- *(media)* resume seeks on the picture covering the target
- *(media)* preserve an in-flight source buffer append across seeks
- *(bench)* use the platform listen backlog for parallel page requests
- *(gpu)* update Cherenkov for shadow-mask relocation on atlas shrink
- *(media)* follow buffered video configurations across playback and seeks
- *(gpu)* preserve retained picture pixels across canvas teardown
- *(media)* pace frames against consumed audio and resume after seek
- *(monel-browser-app)* [**breaking**] reserve tab icon space and close the last browser window
- *(monel-waterui)* [**breaking**] keep the site icon across same-document navigation

### Other

- *(gpu)* bound circular sweeps and compute edge directions per vertex
- *(gpu)* render independent retained vector pictures together
- *(webcore)* flush compositing state once per rendering update
- *(gpu)* update cached image pixels without reallocating the paint texture
- Merge remote-tracking branch 'origin/main' into perf/glyph-run
- Merge remote-tracking branch 'origin/main' into perf/seek-preroll
- *(webcore)* reuse CoreText run bounds before measuring glyphs
- Merge remote-tracking branch 'origin/main' into fix/empty-progressive-media
- Feed seek pre-roll up to the existing picture budget
- Fail progressive media loads that finish without data
- Report playback time when an uploaded video frame advances
- *(gpu)* skip source-over sampling of zero-filled cached images
- *(gpu)* skip fully transparent source-over gradient fills
- Merge remote-tracking branch 'origin/main' into perf/browser-responsiveness
- Merge remote-tracking branch 'origin/main' into perf/gpu-worker
- Merge remote-tracking branch 'origin/main' into perf/browser-responsiveness
- *(monel)* use the window display link in the browser and renderer
- Merge remote-tracking branch 'origin/main' into fix/muted-media
- *(gpu)* scan direct rendering eligibility once per draw plan
- *(ipc)* [**breaking**] preserve directed canvas arcs through scene replay
- *(gpu)* reuse unmapped canvas readback storage and skip disabled trace walks
- skip debug information for the binary audit and workspace tests
- Merge main into fix/seek-recovery
- keep AV1 playback optimization out of test builds
- *(network)* await the HSTS store flush before restarting
- *(monel)* align the browser and renderer with the merged WaterUI atlas fix
- *(deps)* update zbus for RUSTSEC-2026-0724
- Merge branch 'fix/seek-partial' into fix/live-57
- Merge remote-tracking branch 'origin/main' into fix/live-57
- Merge remote-tracking branch 'origin/main' into perf/visible-pictures
- Merge remote-tracking branch 'origin/main' into fix/live-62
- *(gpu)* defer rasterizing pictures outside retained layer clips
- Merge remote-tracking branch 'origin/main' into fix/live-62
- *(bridge)* mark WebCore as code in CXX type docs
- *(bridge)* mark WebCore as code in CXX type docs
- *(gpu)* composite clipped backdrop blurs in retained paint order
- *(engine)* reuse unchanged retained pictures across scroll commits
- *(gpu)* use clip-aware source-over composition for opacity groups
- *(gpu)* preserve local rectangle clips under skew and rotation
- *(gpu)* skip viewport clips that cannot trim vector fills
- *(ipc)* share a single dispatch for packed drawing commands
- *(waterui)* check canvas ordering before requesting a GPU adapter
- *(ipc)* reuse validated layer trees for nonstructural commits
- *(browser)* wait for WebCore updates instead of polling for icons
- *(monel)* lock the renderer and browser to the same WaterUI revision
- *(monel-ipc)* [**breaking**] scroll retained page tiles ahead of WebCore commits
- select the affected scope with affected-crates groups
- *(webkit)* track upstream WebKit/WebKit with minimal patches and move MonelWebCore in-tree
- *(gpu-process)* zero-swizzle video GPU texture uploads and macOS compositor animations
- compositor animations, packed draw streaming, and CJK glyph-run cache ([#32](https://github.com/lexoliu/monel/pull/32))
- Fix E2E stability, IME underline, history, media seek, input focus, and 60fps pacing ([#31](https://github.com/lexoliu/monel/pull/31))
- retained compositing layer tree and Remote 2D Canvas command stream ([#30](https://github.com/lexoliu/monel/pull/30))
- Fix video cache eviction stalls, B-frame stuttering, and offload video decode
- Enable unprivileged userns on Ubuntu CI and verify home file isolation under macOS Seatbelt
- Coalesce verify-architecture cargo build and raise CI timeout to 30m
- Remove unused Cargo patches for deterministic locked fetches and test new crates in CI
- Complete dual-process WaterUI browser, Phase-2 brokers, and rendering/IPC hardening
- Grant co-located frameworks and DLLs in heel sandbox and format workspace
- Integrate monel-engine and wire SandboxedWebCoreBackend into monel-browser-app
- Flatten workspace layout and add Wave-1 IPC, sandbox, and WaterUI crates
- Clamp SDR PlusLighter output per channel and upgrade WPT harness to wptserve
- Expose monotonic RendererBridge ID and update WebKit for cache scoping, video controls, and downloads
- Fix macOS GPU sync, path-mask eviction, first-paint latency, and window close
- Bump WebKit submodule to fix HTTP redirect task teardown
- Fix macOS pedantic Clippy lints in monel-gpu-process
- Optimize Cherenkov GPU runtime, direct blitters, and batched tile rendering
- Bump WebKit submodule for Cherenkov replay optimizations and parallelize Linux CI lint
- Add Cherenkov cached images, overwrite backdrop elision, and tight external image bounds
- Switch network stack to zenwave native compio and fix macOS rendering bugs
- Fix macOS WebKit Rust bridge linking and bump WebKit submodule
- Remove monel-browser stow shim workaround after stow 0.23.3 fix
- Check MiniBrowser.app executable and build input freshness in monel-browser
- Link required Apple media, audio, network, and graphics frameworks into MonelRustRuntime
- Consume WaterUI, WaterKit, and wgpu crates from crates.io
- Strip stow compiler shims from monel-browser CMake and Ninja builds
- Pin Corrosion Rust toolchain from rust-toolchain.toml and diagnose cxxbridge failures
- Parallelize macOS clippy and test CI jobs under 15-minute limit
- Bump WebKit submodule for Linux video and MSE support
- Switch WaterUI/WaterKit to git pins and add monel-browser launcher
- Add WaterKit media player and MSE CXX bridge
- parallelize offline cargo tree checks in verify-architecture.sh
- bump WebKit pin for PSON swap, variable fonts, wheel scrolling, and native input
- fix masked/clipped Cherenkov lowering for CSS mask-image, rounded clips, and multipass blends
- add streaming Content-Encoding decompression and single-flight HTTP/3 coalescing
- Migrate renderer to Cherenkov, add Linux port, HTTP/3, and standards suites ([#12](https://github.com/lexoliu/monel/pull/12))
- Send uploads to servers that answer HTTP/1.0
- Install a tracing subscriber in the auxiliary processes
- Restore the workspace lint gate
- Trace requests the loader declines by scheme
- Adopt whole-frame page rendering as the architecture
- Correct the damage divergence to a conformance finding
- Record the measured divergences from the reference port
- Advance the WebKit fork to the image buffer texture limit check
- Keep an invisible shadow off the filter path
- Draw external images under the active drop shadow
- Accept a mirrored radial-gradient aspect ratio
- Paint nothing for a degenerate repeated image
- Resolve the WebKit submodule from the Monel fork
- Record the benchmark harness host prerequisites
- Report unservable network requests instead of aborting the process
- Document how to build and run the engine
- Add continuous integration for the Rust workspace
- Advance the WebKit fork to the oversized-image tiling fix
- Advance the WaterKit pin to the current dependency revision
- Expose the GPU texture dimension limit to the bridge
- Make repaint tracking deterministic
- Complete Monel HiDPI regression coverage
- Fix HiDPI filter capture
- Fix high-DPI hover preview repainting
- Fix repaint stress navigation
- Stress Vello partial frame preservation
- Batch bounded Hyper response frames
- Canonicalize Vello glyphs in device space
- Stabilize Vello glyph rasterization
- Render Vello stroke shadows
- Fix transformed shadows and transparency state
- Fix zero-blur rectangle shadows
- Add Monel video hover layout tests
- Harden Monel networking and Vello repaint path
- Fix Vello repaint and coordinate invariants
- Define Monel memory-safety process boundary
- Complete modern Web platform acceptance slice
- Add consuming WebView policy decisions
- Import typed DMA-BUF images through Vulkan
- Import Android hardware buffers into Vulkan
- Own and import native external images
- Bind native platforms at compile time
- Execute SVG image filters on the GPU
- Execute SVG lighting on the GPU
- Execute SVG turbulence on the GPU
- Execute SVG tile filters on the GPU
- Clip GPU filter nodes to typed WebCore bounds
- Add GPU convolution filter execution
- Complete GPU morphology and displacement nodes
- Add typed GPU SVG filter DAG
- Advance typed Vello page metadata
- Add real Vello control acceptance
- Complete darker blending and alpha presentation
- Keep luminance masks GPU resident
- Match WebCore stroke defaults
- Complete GPU color transform filters
- Complete GPU graphics style filtering
- Complete GPU image filter pipelines
- Complete GPU image orientation rendering
- Complete GPU pattern brushes
- Complete GPU image pattern rendering
- Add focus ring acceptance coverage
- Complete GPU transparency and inset shadows
- Complete GPU compositing masks and shadows
- Complete GPU-only Vello vertical slice
- Implement GPU-only Vello scene rendering
- Complete Monel native vertical network slice
- Complete Monel macOS WebKit product
- Establish Monel four-platform foundation
