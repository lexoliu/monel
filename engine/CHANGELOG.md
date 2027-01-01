# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/lexoliu/monel/releases/tag/monel-engine-v0.1.0) - 2027-01-01

### Added

- *(monel-ipc)* [**breaking**] deliver bounded site icons from sandboxed WebCore

### Fixed

- *(webcore)* tile each frame against its own scroll viewport
- *(engine)* drain WebCore output and reap clean exits before forcing shutdown
- *(media)* distinguish playback progress from timeline discontinuities
- *(waterui)* drive page animation from the visible window clock
- *(ipc)* [**breaking**] acknowledge media seeks after registering the target frame
- *(engine)* keep initial canvas reads pending through window setup
- *(gpu)* update Cherenkov for shadow-mask relocation on atlas shrink
- *(media)* pace frames against consumed audio and resume after seek
- *(monel-waterui)* [**breaking**] keep the site icon across same-document navigation

### Other

- Merge perf/overflow-tiles ([#148](https://github.com/lexoliu/monel/pull/148))
- Merge fix/webcore-close ([#133](https://github.com/lexoliu/monel/pull/133))
- Merge fix/media-position ([#125](https://github.com/lexoliu/monel/pull/125))
- *(engine)* hand owned response chunks to the IPC sender
- Merge remote-tracking branch 'origin/main' into perf/overflow-tiles
- *(webcore)* retain viewport tiles in overflow scrollers
- *(engine)* retain single-segment strokes as lines
- Report playback time when an uploaded video frame advances
- Merge remote-tracking branch 'origin/main' into perf/browser-responsiveness
- Merge remote-tracking branch 'origin/main' into perf/browser-responsiveness
- *(ipc)* [**breaking**] preserve directed canvas arcs through scene replay
- *(engine)* reuse unchanged retained pictures across scroll commits
- *(monel-ipc)* [**breaking**] scroll retained page tiles ahead of WebCore commits
- compositor animations, packed draw streaming, and CJK glyph-run cache ([#32](https://github.com/lexoliu/monel/pull/32))
- Fix E2E stability, IME underline, history, media seek, input focus, and 60fps pacing ([#31](https://github.com/lexoliu/monel/pull/31))
- retained compositing layer tree and Remote 2D Canvas command stream ([#30](https://github.com/lexoliu/monel/pull/30))
- Fix video cache eviction stalls, B-frame stuttering, and offload video decode
- Complete dual-process WaterUI browser, Phase-2 brokers, and rendering/IPC hardening
- Grant co-located frameworks and DLLs in heel sandbox and format workspace
- Integrate monel-engine and wire SandboxedWebCoreBackend into monel-browser-app
