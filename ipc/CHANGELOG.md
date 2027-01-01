# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/lexoliu/monel/releases/tag/monel-ipc-v0.1.0) - 2027-01-01

### Added

- *(monel-ipc)* [**breaking**] deliver bounded site icons from sandboxed WebCore

### Fixed

- *(ipc)* [**breaking**] acknowledge media seeks after registering the target frame
- *(monel-waterui)* [**breaking**] keep the site icon across same-document navigation

### Other

- *(ipc)* write the length and payload in one frame
- *(ipc)* [**breaking**] preserve directed canvas arcs through scene replay
- *(ipc)* share a single dispatch for packed drawing commands
- *(ipc)* reuse validated layer trees for nonstructural commits
- *(monel-ipc)* [**breaking**] scroll retained page tiles ahead of WebCore commits
- compositor animations, packed draw streaming, and CJK glyph-run cache ([#32](https://github.com/lexoliu/monel/pull/32))
- retained compositing layer tree and Remote 2D Canvas command stream ([#30](https://github.com/lexoliu/monel/pull/30))
- Complete dual-process WaterUI browser, Phase-2 brokers, and rendering/IPC hardening
- Grant co-located frameworks and DLLs in heel sandbox and format workspace
- Flatten workspace layout and add Wave-1 IPC, sandbox, and WaterUI crates
