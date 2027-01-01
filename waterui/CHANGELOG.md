# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/lexoliu/monel/releases/tag/monel-waterui-v0.1.0) - 2027-01-01

### Added

- *(monel-waterui)* [**breaking**] expose the current document favicon on each proxy

### Fixed

- *(canvas)* retain source writes sampled by other canvases
- *(waterui)* drive page animation from the visible window clock
- *(waterui)* exclude idle time from display cadence on resume
- *(gpu)* preserve retained picture pixels across canvas teardown
- *(monel-waterui)* [**breaking**] keep the site icon across same-document navigation

### Other

- *(waterui)* index pending writes by canvas across readback barriers
- *(waterui)* check canvas ordering before requesting a GPU adapter
- *(monel)* lock the renderer and browser to the same WaterUI revision
- *(monel-ipc)* [**breaking**] scroll retained page tiles ahead of WebCore commits
- compositor animations, packed draw streaming, and CJK glyph-run cache ([#32](https://github.com/lexoliu/monel/pull/32))
- Fix E2E stability, IME underline, history, media seek, input focus, and 60fps pacing ([#31](https://github.com/lexoliu/monel/pull/31))
- retained compositing layer tree and Remote 2D Canvas command stream ([#30](https://github.com/lexoliu/monel/pull/30))
- Fix video cache eviction stalls, B-frame stuttering, and offload video decode
- Complete dual-process WaterUI browser, Phase-2 brokers, and rendering/IPC hardening
- Flatten workspace layout and add Wave-1 IPC, sandbox, and WaterUI crates
