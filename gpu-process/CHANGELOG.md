# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/lexoliu/monel/releases/tag/monel-gpu-process-v0.1.0) - 2027-01-01

### Fixed

- *(media)* reselect removed pictures during pending seeks
- *(ipc)* [**breaking**] acknowledge media seeks after registering the target frame
- *(media)* seek from the buffered group containing the target picture
- *(gpu-process)* defer audio output until playback is audible
- *(media)* resume seeks on the picture covering the target
- *(media)* preserve an in-flight source buffer append across seeks
- *(media)* follow buffered video configurations across playback and seeks
- *(gpu)* preserve retained picture pixels across canvas teardown
- *(media)* pace frames against consumed audio and resume after seek

### Other

- *(media)* check the decoder batch counter after a seek
- Merge perf/vector-pass-selection ([#176](https://github.com/lexoliu/monel/pull/176))
- Merge perf/blit-instances ([#170](https://github.com/lexoliu/monel/pull/170))
- Merge perf/prune-empty-clips ([#166](https://github.com/lexoliu/monel/pull/166))
- Merge perf/av1-real-time ([#160](https://github.com/lexoliu/monel/pull/160))
- Merge perf/seek-reference-batches ([#146](https://github.com/lexoliu/monel/pull/146))
- Merge perf/contained-viewport ([#142](https://github.com/lexoliu/monel/pull/142))
- Merge perf/paused-preview ([#141](https://github.com/lexoliu/monel/pull/141))
- Merge perf/canvas-staging ([#116](https://github.com/lexoliu/monel/pull/116))
- *(gpu)* classify vector draws and isolate destructive clips lazily
- *(gpu)* upload one instance per image quad
- *(gpu)* pack positioned glyphs once per text run
- Merge remote-tracking branch 'origin/main' into perf/av1-real-time
- *(gpu)* prune retained subtrees with empty ancestor clips
- *(media)* retain decoder references across consecutive forward seeks
- *(media)* request real-time output for AV1 playback
- *(media)* skip disposable AVC pictures before the seek target
- *(media)* batch seek references before picture conversion
- *(gpu)* omit rounded clips fully covering nested viewports
- *(media)* stop decoding paused previews once ready
- *(engine)* retain single-segment strokes as lines
- Merge remote-tracking branch 'origin/main' into perf/intra-group-seek
- Merge remote-tracking branch 'origin/main' into perf/canvas-staging
- *(gpu-process)* reuse staging buffers for adjacent canvas uploads
- *(media)* keep decoder references across forward seeks in a progressive group
- *(gpu)* index live image users in the retained layer tree
- *(gpu)* bound circular sweeps and compute edge directions per vertex
- *(gpu)* render independent retained vector pictures together
- *(gpu)* update cached image pixels without reallocating the paint texture
- Feed seek pre-roll up to the existing picture budget
- *(gpu)* skip source-over sampling of zero-filled cached images
- *(gpu)* skip fully transparent source-over gradient fills
- Merge remote-tracking branch 'origin/main' into perf/gpu-worker
- *(gpu)* scan direct rendering eligibility once per draw plan
- *(gpu)* reuse unmapped canvas readback storage and skip disabled trace walks
- Merge remote-tracking branch 'origin/main' into perf/visible-pictures
- *(gpu)* defer rasterizing pictures outside retained layer clips
- Merge remote-tracking branch 'origin/main' into fix/live-62
- *(gpu)* composite clipped backdrop blurs in retained paint order
- *(gpu)* preserve local rectangle clips under skew and rotation
- *(gpu)* skip viewport clips that cannot trim vector fills
- *(monel-ipc)* [**breaking**] scroll retained page tiles ahead of WebCore commits
- *(gpu-process)* zero-swizzle video GPU texture uploads and macOS compositor animations
- compositor animations, packed draw streaming, and CJK glyph-run cache ([#32](https://github.com/lexoliu/monel/pull/32))
- Fix E2E stability, IME underline, history, media seek, input focus, and 60fps pacing ([#31](https://github.com/lexoliu/monel/pull/31))
- retained compositing layer tree and Remote 2D Canvas command stream ([#30](https://github.com/lexoliu/monel/pull/30))
- Fix video cache eviction stalls, B-frame stuttering, and offload video decode
- Complete dual-process WaterUI browser, Phase-2 brokers, and rendering/IPC hardening
- Flatten workspace layout and add Wave-1 IPC, sandbox, and WaterUI crates
