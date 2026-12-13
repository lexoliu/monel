# Monel Standards and Performance Suites

Reproducible local and nightly harnesses under `tools/suites/` for W3C Web
Platform Tests (WPT), ECMAScript Test262, and local browser benchmarks
(MotionMark 1.2, Speedometer 3.1, JetStream 2.1).

## Prerequisites

- Built `MonelLinuxRunner` at `build-webkit-linux/bin/MonelLinuxRunner`
  (with `--eval-js`, `--wait-js`, `--dump-js`, and `--timeout-ms`) for WPT and
  Monel benchmark runs.
- Built JavaScriptCore CLI at `build-webkit-linux/bin/jsc` plus Perl modules
  `libyaml-perl` and `libparallel-forkmanager-perl` for Test262.
- Python 3.10+ (standard library only; no third-party Python packages required).
- For Speedometer 3.1: `third_party/speedometer-3.1` cloned locally (`index.html`).

## Policy: PR CI vs Nightly CI vs Local

- **PR CI (`.github/workflows/ci.yml`)**: Strictly bounded (`timeout-minutes: 15`)
  to Rust formatting, architecture verification, `clippy`, `check`, and fast
  unit/workspace tests.
- **Nightly CI (`.github/workflows/nightly-standards.yml`)**: Runs Test262 and
  WPT standards coverage with Clang + LLD + `ccache`, uploading JSON and
  Markdown scorecards as workflow artifacts.
- **Performance Benchmarks (`run_benchmarks.py`)**: Local only. Never run
  MotionMark, Speedometer, or JetStream in CI VMs because shared VM scheduling
  noise invalidates performance measurements.

## 1. W3C Web Platform Tests (`run_wpt.py`)

Runs `testharness.js` HTML tests via an embedded loopback HTTP server (serving
synthetic `/resources/testharnessreport.js` completion hooks) and drives
`MonelLinuxRunner` across selectable categories (`dom`, `html`, `css`, `svg`,
`2dcontext`, `fetch`, `url`, `encoding`, `websockets`, `WebCryptoAPI`,
`cookies`). Note: `2dcontext` maps to `html/canvas`.

```sh
./tools/suites/run_wpt.py \
  --categories dom,html,css,2dcontext \
  --limit 25 \
  --workers 8 \
  --timeout-ms 15000
```

Outputs default to `test-results/wpt-report.json` and `test-results/wpt-report.md`.
Pass `--strict` to exit non-zero when any test fails, times out, or errors.

## 2. ECMAScript Test262 (`run_test262.py`)

Wraps `WebKit/Tools/Scripts/test262-runner` against `build-webkit-linux/bin/jsc`
in an isolated temporary working directory and emits structured reports:

```sh
# Quick smoke subset
./tools/suites/run_test262.py --filter built-ins/Array --workers 16

# Full Test262 suite
./tools/suites/run_test262.py --workers 32
```

Outputs default to `test-results/test262-report.json` and
`test-results/test262-report.md`. Pass `--strict` to exit non-zero on failures.

## 3. Local Performance Benchmarks (`run_benchmarks.py`)

Serves MotionMark 1.2 (`WebKit/PerformanceTests/MotionMark`), Speedometer 3.1
(`third_party/speedometer-3.1`), and JetStream 2.1
(`WebKit/PerformanceTests/JetStream2`) over loopback HTTP with `.mjs` served as
`text/javascript`:

```sh
# Run all three suites on Monel (local GPU workstation)
./tools/suites/run_benchmarks.py --suite all --runner monel

# Run a single suite or baseline against headless Chrome
./tools/suites/run_benchmarks.py --suite motionmark --runner monel
./tools/suites/run_benchmarks.py --suite all --runner chrome
```

Outputs default to `test-results/benchmarks-report.json` and
`test-results/benchmarks-report.md`.
