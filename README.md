# Monel

Monel is a four-platform WebView port built from WebCore, JavaScriptCore,
Hyper, rustls, Vello, wgpu, and WaterKit.

Supported product targets are Linux, Windows, macOS, and Android. iOS is not a
Monel target.

The implementation contract and acceptance gates are defined in
`docs/research-and-roadmap.md`.

## Source Baselines

Exact source revisions are recorded in `pins/`.

WaterKit is consumed directly from `../waterui/kit`. The architecture check
requires that checkout to match `pins/WaterKit.lock`. Monel does not contain a
WaterKit wrapper crate.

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

Configure the CMake and Corrosion build:

```text
cmake -S . -B build -G Ninja
cmake --build build
```
