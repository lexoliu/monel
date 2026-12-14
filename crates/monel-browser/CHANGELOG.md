# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/lexoliu/monel/releases/tag/monel-browser-v0.1.0) - 2026-12-14

### Other

- Optimize Cherenkov GPU runtime, direct blitters, and batched tile rendering
- Remove monel-browser stow shim workaround after stow 0.23.3 fix
- Check MiniBrowser.app executable and build input freshness in monel-browser
- Strip stow compiler shims from monel-browser CMake and Ninja builds
- Pin Corrosion Rust toolchain from rust-toolchain.toml and diagnose cxxbridge failures
- Switch WaterUI/WaterKit to git pins and add monel-browser launcher
