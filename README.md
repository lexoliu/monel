# Monel

Monel is a four-platform WebView port built from WebCore, JavaScriptCore,
Zenwave (Hyper, rustls, HTTP/3, WebTransport), Skyzen, Cherenkov, wgpu, and
WaterKit.

Supported product targets are Linux, Windows, macOS, and Android. iOS is not a
Monel target.

The implementation contract and acceptance gates are defined in
`docs/research-and-roadmap.md`.

## Quick Start

Clone Monel standalone with its `WebKit` and `third_party/hstspreload`
submodules and launch from the repository root with one command (building the
auxiliary WebKit engine processes automatically when needed):

```text
git clone https://github.com/lexoliu/monel
cd monel
git submodule update --init --depth 1 WebKit third_party/hstspreload
cargo run -- https://github.com/lexoliu/monel
```

Build the engine binaries without launching, force a rebuild, or run scripted
interactions on Linux:

```text
cargo run -- --build-only
cargo run -- --rebuild https://example.com
cargo run -- https://example.com --size 1280x800 --out-dir /tmp/monel-frames \
  --step "wait:500" --step "snapshot:01-home" --step "wheel:640,400,0,400" --step "snapshot:02-scrolled"
```

## Source Baselines

Exact dependency revisions are recorded in `pins/` and pinned directly in
`Cargo.toml` and `Cargo.lock`:

WaterKit is consumed as pinned Cargo git dependencies from
`https://github.com/water-rs/waterkit.git` matching `pins/WaterKit.lock`. Monel
does not contain a WaterKit wrapper crate.

Cherenkov and Filtrate are consumed as pinned Cargo git dependencies from
`https://github.com/water-rs/waterui.git` matching `pins/WaterUI.lock`.

H.264 and H.265 decoding is hardware-only. This is a deliberate licensing
boundary. The WaterKit desktop software codec feature is used for AV1 only.

## Local Validation

Run the architecture contract:

```text
tools/verify-architecture.sh
```

Run Rust validation serially:

```text
tools/format.sh --check
cargo check --workspace --all-targets
cargo test --workspace
```

Link the generated CXX bridge without building the engine. This is a fast
gate on the Rust-to-C++ boundary, not a product build:

```text
cmake -S . -B build -G Ninja
cmake --build build
```

## Building the Engine

The product build is the WebKit port, configured from the `WebKit`
subproject. WebKit's own tooling locates a build by configuration name, so
the binary directory must be `WebKit/WebKitBuild/Release` even though the
acceptance gates require `RelWithDebInfo` optimization settings:

```text
cmake -S WebKit -B WebKit/WebKitBuild/Release -G Ninja -DPORT=Monel -DCMAKE_BUILD_TYPE=RelWithDebInfo
ninja -C WebKit/WebKitBuild/Release
```

This produces `MiniBrowser.app`, `WebKitTestRunner`, `jsc`, and the
WebContent, Networking, and GPU auxiliary processes.

Run the browser. Launching the binary directly loads the system WebKit
into the auxiliary processes and fails a version check, so use the script,
which exports the `__XPC_DYLD_FRAMEWORK_PATH` the XPC services need:

```text
WebKit/Tools/Scripts/run-minibrowser --release <url>
```

## Engine Test Gates

Test262 through the JSC shell. The suite must report no newly failing and
no newly passing tests against the checked-in expectations:

```text
WebKit/Tools/Scripts/test262-runner -j WebKit/WebKitBuild/Release/jsc
```

LayoutTests through the Monel port, with pixel results. Every unmodified
upstream test must retain its upstream result:

```text
WebKit/Tools/Scripts/run-webkit-tests --release --monel --pixel-tests
```

Browser benchmarks through the WebKit harness. Two host prerequisites:
the runner imports `objc` before it can autoinstall anything, so the
interpreter on `PATH` needs `pyobjc-core`, `pyobjc-framework-Cocoa`, and
`pyobjc-framework-Quartz` already present; and the runner serves each
benchmark from a local HTTP server, so macOS must have granted
`MiniBrowser` local network access or every plan times out without
loading:

```text
WebKit/Tools/Scripts/run-benchmark --plan speedometer3.1 --browser minibrowser --build-directory WebKit/WebKitBuild/Release
```

## License

Monel is dual-licensed under either of

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
