# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/lexoliu/monel/releases/tag/monel-browser-app-v0.1.0) - 2027-01-01

### Fixed

- *(waterui)* drive page animation from the visible window clock
- *(monel-browser-app)* [**breaking**] reserve tab icon space and close the last browser window

### Other

- pin WaterUI with clipped draw rollback and managed Git source refresh
- select the WaterUI Metal device update across the app
- *(monel)* use the window display link in the browser and renderer
- *(monel)* align the browser and renderer with the merged WaterUI atlas fix
- *(gpu)* use clip-aware source-over composition for opacity groups
- *(browser)* wait for WebCore updates instead of polling for icons
- *(monel)* lock the renderer and browser to the same WaterUI revision
- Fix E2E stability, IME underline, history, media seek, input focus, and 60fps pacing ([#31](https://github.com/lexoliu/monel/pull/31))
- retained compositing layer tree and Remote 2D Canvas command stream ([#30](https://github.com/lexoliu/monel/pull/30))
- Complete dual-process WaterUI browser, Phase-2 brokers, and rendering/IPC hardening
- Grant co-located frameworks and DLLs in heel sandbox and format workspace
- Integrate monel-engine and wire SandboxedWebCoreBackend into monel-browser-app
- Flatten workspace layout and add Wave-1 IPC, sandbox, and WaterUI crates
