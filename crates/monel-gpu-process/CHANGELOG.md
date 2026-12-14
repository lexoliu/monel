# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/lexoliu/monel/releases/tag/monel-gpu-process-v0.1.0) - 2026-12-14

### Other

- Clamp SDR PlusLighter output per channel and upgrade WPT harness to wptserve
- Fix macOS GPU sync, path-mask eviction, first-paint latency, and window close
- Fix macOS pedantic Clippy lints in monel-gpu-process
- Optimize Cherenkov GPU runtime, direct blitters, and batched tile rendering
- Add Cherenkov cached images, overwrite backdrop elision, and tight external image bounds
- Switch network stack to zenwave native compio and fix macOS rendering bugs
- Add WaterKit media player and MSE CXX bridge
- fix masked/clipped Cherenkov lowering for CSS mask-image, rounded clips, and multipass blends
- Migrate renderer to Cherenkov, add Linux port, HTTP/3, and standards suites ([#12](https://github.com/lexoliu/monel/pull/12))
- Keep an invisible shadow off the filter path
- Draw external images under the active drop shadow
- Accept a mirrored radial-gradient aspect ratio
- Paint nothing for a degenerate repeated image
- Expose the GPU texture dimension limit to the bridge
- Fix HiDPI filter capture
- Stress Vello partial frame preservation
- Canonicalize Vello glyphs in device space
- Stabilize Vello glyph rasterization
- Render Vello stroke shadows
- Fix transformed shadows and transparency state
- Fix zero-blur rectangle shadows
- Harden Monel networking and Vello repaint path
- Fix Vello repaint and coordinate invariants
- Import typed DMA-BUF images through Vulkan
- Import Android hardware buffers into Vulkan
- Own and import native external images
- Execute SVG image filters on the GPU
- Execute SVG lighting on the GPU
- Execute SVG turbulence on the GPU
- Execute SVG tile filters on the GPU
- Clip GPU filter nodes to typed WebCore bounds
- Add GPU convolution filter execution
- Complete GPU morphology and displacement nodes
- Add typed GPU SVG filter DAG
- Complete darker blending and alpha presentation
- Keep luminance masks GPU resident
- Match WebCore stroke defaults
- Complete GPU color transform filters
- Complete GPU graphics style filtering
- Complete GPU image filter pipelines
- Complete GPU image orientation rendering
- Complete GPU pattern brushes
- Complete GPU image pattern rendering
- Complete GPU transparency and inset shadows
- Complete GPU compositing masks and shadows
- Complete GPU-only Vello vertical slice
- Implement GPU-only Vello scene rendering
- Establish Monel four-platform foundation
