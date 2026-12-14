# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/lexoliu/monel/releases/tag/monel-bridge-v0.1.0) - 2026-12-14

### Other

- Expose monotonic RendererBridge ID and update WebKit for cache scoping, video controls, and downloads
- Fix macOS GPU sync, path-mask eviction, first-paint latency, and window close
- Optimize Cherenkov GPU runtime, direct blitters, and batched tile rendering
- Add Cherenkov cached images, overwrite backdrop elision, and tight external image bounds
- Switch network stack to zenwave native compio and fix macOS rendering bugs
- Add WaterKit media player and MSE CXX bridge
- Migrate renderer to Cherenkov, add Linux port, HTTP/3, and standards suites ([#12](https://github.com/lexoliu/monel/pull/12))
- Install a tracing subscriber in the auxiliary processes
- Restore the workspace lint gate
- Trace requests the loader declines by scheme
- Report unservable network requests instead of aborting the process
- Expose the GPU texture dimension limit to the bridge
- Batch bounded Hyper response frames
- Stabilize Vello glyph rasterization
- Harden Monel networking and Vello repaint path
- Complete modern Web platform acceptance slice
- Import typed DMA-BUF images through Vulkan
- Execute SVG image filters on the GPU
- Execute SVG lighting on the GPU
- Execute SVG turbulence on the GPU
- Execute SVG tile filters on the GPU
- Clip GPU filter nodes to typed WebCore bounds
- Add GPU convolution filter execution
- Complete GPU morphology and displacement nodes
- Add typed GPU SVG filter DAG
- Keep luminance masks GPU resident
- Complete GPU color transform filters
- Complete GPU graphics style filtering
- Complete GPU image filter pipelines
- Complete GPU image orientation rendering
- Complete GPU pattern brushes
- Complete GPU image pattern rendering
- Complete GPU transparency and inset shadows
- Complete GPU compositing masks and shadows
- Complete GPU-only Vello vertical slice
- Complete Monel native vertical network slice
- Establish Monel four-platform foundation
