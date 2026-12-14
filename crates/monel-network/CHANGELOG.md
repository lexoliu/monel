# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/lexoliu/monel/releases/tag/monel-network-v0.1.0) - 2026-12-14

### Other

- Fix macOS GPU sync, path-mask eviction, first-paint latency, and window close
- Switch network stack to zenwave native compio and fix macOS rendering bugs
- add streaming Content-Encoding decompression and single-flight HTTP/3 coalescing
- Migrate renderer to Cherenkov, add Linux port, HTTP/3, and standards suites ([#12](https://github.com/lexoliu/monel/pull/12))
- Send uploads to servers that answer HTTP/1.0
- Harden Monel networking and Vello repaint path
- Complete modern Web platform acceptance slice
- Complete Monel native vertical network slice
- Establish Monel four-platform foundation
