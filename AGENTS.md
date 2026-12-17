# Monel Engineering Rules

## Language

- Repository instructions, source comments, diagnostics, and documentation must use English ASCII text.
- The product name is Monel. Do not reintroduce any previous candidate name in files, symbols, artifacts, or Git history.

## Memory-Safety Process Boundary

- The embedder process and the public Monel Rust API must contain only memory-safe Rust.
- Never link C, C++, Objective-C, Objective-C++, or another memory-unsafe language runtime into the embedder process.
- Every component implemented in a memory-unsafe language must run in a dedicated, sandboxed auxiliary process. This includes the WebKit UI engine, WebContent processes, native network integration, graphics integration, media integration, and platform adapters that require a memory-unsafe ABI.
- Do not use an in-process FFI bridge to cross from the embedder into a memory-unsafe implementation. Cross the process boundary through typed IPC only.
- Keep FFI local to the auxiliary process that owns the corresponding memory-unsafe implementation. Do not pass raw pointers, references, callbacks, virtual tables, or untyped native handles over IPC.
- Define every IPC message with explicit types, bounds, ownership, versioning, and terminal states. Reject malformed, oversized, out-of-state, or capability-violating messages before dispatch.
- Transfer operating-system resources with typed, move-only leases. A sender must lose authority after transfer, and the receiver must release each lease exactly once.
- Sandbox every auxiliary process with the minimum filesystem, network, device, service, and native-handle capabilities required for its role. Broker additional authority explicitly.
- Treat process crashes as contained failures. Report them to the Rust embedder, revoke outstanding capabilities and frame leases, and recover without corrupting embedder state.
- Add build-time binary audits that fail when the embedder links a memory-unsafe object, library, runtime, or FFI symbol.
- Add negative IPC, sandbox, malformed-message, process-crash, and teardown tests for every memory-unsafe process boundary.

## Architecture

- Linux, Windows, macOS, and Android are day-one targets. iOS is excluded.
- Use Zenwave (`native-backend` with `compio` driver, HTTP/1.1, HTTP/2, HTTP/3, WebTransport, rustls) and Skyzen as the only production network stack, with zero native-tls, hyper-backend, or curl-backend.
- Use Cherenkov and wgpu as the only production page renderer.
- Integrate WaterKit directly for media and platform capabilities. Do not add a Monel-to-WaterKit wrapper crate.
- H.264 and H.265 are hardware-codec-only. Do not add software decoding for these codecs.
- Select platform implementations at compile time through traits and associated types. Do not expose runtime platform enums or untyped native handles.
- Preserve the WebKit multi-process architecture and add the isolated engine process required by the memory-safety boundary.
- Minimize modifications to upstream WebKit sources; keep Monel-specific integration isolated to Monel port and host files so upstream WebKit can be updated cleanly at any time.
- Use Clang for all C and C++ compilation across local builds and CI (with LLD on Linux). Do not build WebKit or the CXX bridge with GCC.

## Implementation Discipline

- Fail fast with a precise diagnostic for unsupported or invalid states. Do not add fallbacks, stubs, compatibility shims, or silent degradation.
- Use Rust types, ownership, and consuming state transitions to make invalid states unrepresentable.
- Prefer reusable third-party crates and shared abstractions over duplicated local implementations.
- Never block an async executor, UI thread, IPC dispatch thread, or GPU submission path.
- Use structured tracing instead of standard-output printing.
- Do not embed multiline resources in source code. Store them in separate files and load them with `include_str!` or the corresponding typed resource mechanism.

## Verification

- Reproduce reported failures before changing code and preserve a regression test that fails for the reproduced cause.
- A fix is incomplete until the relevant unit, integration, browser, crash-recovery, sandbox, and product-surface tests pass.
- Validate rendering and media with intermediate moving frames and real interaction, not a final still image.
- Google Search and YouTube are mandatory product journeys, including pointer hover, keyboard and touch interaction, CAPTCHA rendering and normal user completion, navigation, video playback, seeking, pause, resume, and crash recovery.
- Never bypass, automate, or weaken a CAPTCHA or anti-abuse mechanism. Monel must render it correctly and permit normal user interaction.
- Keep all production backends singular: no alternate network stack, renderer, or software H.264/H.265 path may remain in production binaries.
