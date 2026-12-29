#!/usr/bin/env python3
"""Run MotionMark 1.2, Speedometer 3.1, and JetStream 2.1 benchmarks against Monel or Chrome."""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.request import urlopen


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def geometric_mean(values: list[float]) -> float | None:
    positive = [v for v in values if v > 0.0 and math.isfinite(v)]
    if not positive:
        return None
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    title: str
    root_dir: Path
    entry_path: str
    eval_js: str
    wait_js: str
    dump_js: str


def build_suite_specs(
    motionmark_dir: Path,
    speedometer_dir: Path,
    jetstream_dir: Path,
    motionmark_interval_sec: int = 0,
) -> dict[str, SuiteSpec]:
    interval_override = ""
    if motionmark_interval_sec > 0:
        interval_override = (
            f'window.benchmarkController.benchmarkDefaultParameters["test-interval"] = '
            f"{int(motionmark_interval_sec)};\n"
        )
    motionmark_eval = f"""(function () {{
  if (window.__monelMotionStarted) return;
  var tries = 0;
  function tryStart() {{
    if (window.benchmarkController && typeof window.benchmarkController.startBenchmark === "function") {{
      {interval_override}window.__monelMotionStarted = true;
      window.benchmarkController.startBenchmark();
      return;
    }}
    if (++tries < 200) {{
      setTimeout(tryStart, 50);
    }}
  }}
  tryStart();
}})();"""

    motionmark_wait = """Boolean(
  document.querySelector("#results") &&
  document.querySelector("#results").classList.contains("selected") &&
  window.benchmarkRunnerClient &&
  window.benchmarkRunnerClient.results &&
  window.benchmarkRunnerClient.results._results &&
  typeof window.benchmarkRunnerClient.results.score === "number"
)"""

    motionmark_dump = """(function () {
  var dashboard = window.benchmarkRunnerClient.results;
  var subtests = {};
  var iterations = dashboard.results || [];
  if (iterations.length > 0) {
    var testsResults = iterations[0].testsResults || {};
    for (var suiteName in testsResults) {
      var suite = testsResults[suiteName] || {};
      for (var testName in suite) {
        var entry = suite[testName];
        if (entry && typeof entry.score === "number") {
          subtests[suiteName + "/" + testName] = {
            score: entry.score,
            lower_bound: entry.scoreLowerBound,
            upper_bound: entry.scoreUpperBound
          };
        }
      }
    }
  }
  return JSON.stringify({
    suite: "motionmark",
    version: String(dashboard.version || "1.2"),
    score: dashboard.score,
    lower_bound: dashboard.scoreLowerBound,
    upper_bound: dashboard.scoreUpperBound,
    subtests: subtests
  });
})()"""

    speedometer_eval = """(function () {
  if (window.__monelSpeedoChecked) return;
  window.__monelSpeedoChecked = true;
  var tries = 0;
  function ensureStarted() {
    var client = globalThis.benchmarkClient;
    if (client && !client._isRunning && !client._hasResults && typeof client.start === "function") {
      client.start();
      return;
    }
    if (client && (client._isRunning || client._hasResults)) {
      return;
    }
    if (++tries < 200) {
      setTimeout(ensureStarted, 50);
    }
  }
  ensureStarted();
})();"""

    speedometer_wait = """Boolean(
  globalThis.benchmarkClient &&
  globalThis.benchmarkClient._hasResults &&
  document.getElementById("result-number") &&
  document.getElementById("result-number").textContent.trim().length > 0
)"""

    speedometer_dump = """(function () {
  var client = globalThis.benchmarkClient;
  var rawMetrics = client.metrics || {};
  var subtests = {};
  for (var key in rawMetrics) {
    var m = rawMetrics[key];
    if (!m || typeof m.mean !== "number") continue;
    if (key === "Score" || key === "Geomean" || key.indexOf("Iteration-") === 0) continue;
    if (key.indexOf("/") !== -1 || m.parent === null) {
      subtests[key] = {
        mean: m.mean,
        unit: m.unit || "ms",
        values: Array.isArray(m.values) ? m.values : []
      };
    }
  }
  var scoreMetric = rawMetrics.Score;
  var scoreNum = scoreMetric && typeof scoreMetric.mean === "number"
    ? scoreMetric.mean
    : parseFloat(document.getElementById("result-number").textContent);
  return JSON.stringify({
    suite: "speedometer",
    version: "3.1",
    score: scoreNum,
    formatted_score: document.getElementById("result-number").textContent.trim(),
    confidence: (document.getElementById("confidence-number") || {}).textContent || "",
    geomean_ms: rawMetrics.Geomean ? rawMetrics.Geomean.mean : null,
    subtests: subtests
  });
})()"""

    jetstream_eval = """(function () {
  if (window.__monelJetStreamStarted) return;
  var tries = 0;
  function tryStart() {
    var statusEl = document.getElementById("status");
    if (
      window.JetStream &&
      typeof window.JetStream.start === "function" &&
      statusEl &&
      !statusEl.classList.contains("loading")
    ) {
      window.__monelJetStreamStarted = true;
      window.JetStream.start();
      return;
    }
    if (++tries < 600) {
      setTimeout(tryStart, 100);
    }
  }
  tryStart();
})();"""

    jetstream_wait = """Boolean(
  document.querySelector("#result-summary.done") &&
  window.JetStream &&
  typeof window.JetStream.resultsJSON === "function"
)"""

    jetstream_dump = """(function () {
  var raw = JSON.parse(window.JetStream.resultsJSON());
  var rootObj = raw["JetStream2.0"] || raw;
  var testsObj = rootObj.tests || {};
  var subtests = {};
  var scores = [];
  for (var name in testsObj) {
    var entry = testsObj[name] || {};
    var scoreArr = entry.metrics && entry.metrics.Score && entry.metrics.Score.current;
    var val = Array.isArray(scoreArr) && scoreArr.length > 0 ? Number(scoreArr[0]) : NaN;
    if (isFinite(val) && val > 0) {
      scores.push(val);
      subtests[name] = { score: val };
    }
  }
  var sumEl = document.querySelector("#result-summary .score");
  var domScore = sumEl ? parseFloat(sumEl.textContent) : NaN;
  var geomean = scores.length > 0
    ? Math.exp(scores.reduce(function (acc, x) { return acc + Math.log(x); }, 0) / scores.length)
    : domScore;
  return JSON.stringify({
    suite: "jetstream",
    version: document.title || "JetStream 2.1",
    score: isFinite(domScore) ? domScore : geomean,
    computed_geomean: geomean,
    subtests: subtests
  });
})()"""

    return {
        "motionmark": SuiteSpec(
            name="motionmark",
            title="MotionMark 1.2",
            root_dir=motionmark_dir,
            entry_path="/index.html",
            eval_js=motionmark_eval,
            wait_js=motionmark_wait,
            dump_js=motionmark_dump,
        ),
        "speedometer": SuiteSpec(
            name="speedometer",
            title="Speedometer 3.1",
            root_dir=speedometer_dir,
            entry_path="/index.html?startAutomatically",
            eval_js=speedometer_eval,
            wait_js=speedometer_wait,
            dump_js=speedometer_dump,
        ),
        "jetstream": SuiteSpec(
            name="jetstream",
            title="JetStream 2.1",
            root_dir=jetstream_dir,
            entry_path="/index.html",
            eval_js=jetstream_eval,
            wait_js=jetstream_wait,
            dump_js=jetstream_dump,
        ),
    }


class BenchmarkHttpHandler(SimpleHTTPRequestHandler):
    """Static HTTP handler ensuring ESM .mjs and web assets have correct MIME types."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript; charset=utf-8",
        ".mjs": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".svg": "image/svg+xml",
        ".json": "application/json; charset=utf-8",
        ".wasm": "application/wasm",
    }

    def log_message(self, format: str, *args: Any) -> None:
        return

    def guess_type(self, path: str) -> str:
        if path.endswith(".mjs"):
            return "text/javascript; charset=utf-8"
        ctype, _ = mimetypes.guess_type(path)
        if ctype:
            return ctype
        return super().guess_type(path)


class BenchmarkHTTPServer(ThreadingHTTPServer):
    # Parallel module and chart requests can overflow the five-connection
    # listen queue used by older Python versions.
    request_queue_size = socket.SOMAXCONN


def start_suite_server(root_dir: Path, host: str) -> tuple[ThreadingHTTPServer, int]:
    handler = functools.partial(BenchmarkHttpHandler, directory=str(root_dir))
    server = BenchmarkHTTPServer((host, 0), handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def extract_json_payload(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise ValueError("Empty stdout from runner")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for line in reversed(text.splitlines()):
        candidate = line.strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not locate JSON payload in runner stdout: {text[:240]}")


class MinimalCdpClient:
    """Pure-stdlib RFC 6455 WebSocket client for Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, timeout_s: float = 10.0) -> None:
        if not ws_url.startswith("ws://"):
            raise ValueError(f"Unsupported CDP WebSocket URL: {ws_url}")
        rest = ws_url[len("ws://") :]
        host_port, _, path = rest.partition("/")
        host, _, port_str = host_port.partition(":")
        port = int(port_str or "80")
        ws_path = "/" + path

        self._sock = socket.create_connection((host, port), timeout=timeout_s)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {ws_path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(handshake.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP WebSocket handshake closed")
            buf += chunk
        header, _, remainder = buf.partition(b"\r\n\r\n")
        if b"101" not in header.splitlines()[0]:
            raise ConnectionError(f"CDP WebSocket upgrade failed: {header.decode('latin-1', 'replace')}")
        self._rx_buf = remainder
        self._next_id = 1

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def _recv_exact(self, n: int) -> bytes:
        while len(self._rx_buf) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise ConnectionError("CDP WebSocket EOF")
            self._rx_buf += chunk
        out = self._rx_buf[:n]
        self._rx_buf = self._rx_buf[n:]
        return out

    def _send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> str:
        fragments: list[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            data = self._recv_exact(length)
            if masked:
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            if opcode == 0x8:
                raise ConnectionError("CDP WebSocket closed by peer")
            if opcode == 0x9:
                # Ping -> respond with Pong
                pong_mask = os.urandom(4)
                self._sock.sendall(bytes([0x8A, 0x80 | len(data)]) + pong_mask + bytes(b ^ pong_mask[i % 4] for i, b in enumerate(data)))
                continue
            if opcode == 0xA:
                continue
            fragments.append(data)
            if fin:
                return b"".join(fragments).decode("utf-8")

    def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        msg_id = self._next_id
        self._next_id += 1
        self._send_text(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
        while True:
            raw = self._recv_message()
            obj = json.loads(raw)
            if obj.get("id") == msg_id:
                if "error" in obj:
                    raise RuntimeError(f"CDP {method} error: {obj['error']}")
                return obj.get("result", {})

    def eval_js(self, expression: str) -> Any:
        res = self.call(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")


def find_chrome_binary(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Chrome binary not found: {explicit}")
        return explicit
    for candidate in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(candidate)
        if found:
            return Path(found)
    raise FileNotFoundError(
        "No Chrome/Chromium binary found in PATH (tried google-chrome, chromium, chromium-browser)."
    )


def run_with_monel(
    runner_bin: Path,
    spec: SuiteSpec,
    url: str,
    size: str,
    timeout_ms: int,
) -> dict[str, Any]:
    wall_timeout_s = max(30.0, (timeout_ms / 1000.0) + 15.0)
    with tempfile.TemporaryDirectory(prefix=f"monel-{spec.name}-") as tmp_dir:
        cmd = [
            str(runner_bin),
            "--url",
            url,
            "--size",
            size,
            "--out-dir",
            tmp_dir,
            "--timeout-ms",
            str(timeout_ms),
            "--eval-js",
            spec.eval_js,
            "--wait-js",
            spec.wait_js,
            "--dump-js",
            spec.dump_js,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=wall_timeout_s,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"MonelLinuxRunner failed for {spec.name} (exit {proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
    return extract_json_payload(proc.stdout)


def run_with_webkitgtk(
    spec: SuiteSpec,
    url: str,
    size: str,
    timeout_ms: int,
) -> dict[str, Any]:
    width_s, _, height_s = size.partition("x")
    width = int(width_s or "1280")
    height = int(height_s or "800")
    wall_timeout_s = max(30.0, (timeout_ms / 1000.0) + 15.0)

    helper_code = """
import json, sys, time
import gi
gi.require_version("Gtk", "4.0")
gi.require_version("WebKit", "6.0")
from gi.repository import GLib, Gtk, WebKit

cfg = json.loads(sys.stdin.read())
result = {"payload": None, "error": None}
started = time.monotonic()
deadline = started + (cfg["timeout_ms"] / 1000.0)
eval_sent = {"done": False}
poll_inflight = {"busy": False}

app = Gtk.Application(application_id="cool.lexo.monel.webkitgtk_bench")

def finish(payload=None, error=None):
    result["payload"] = payload
    result["error"] = error
    app.quit()

def on_activate(gtk_app):
    win = Gtk.ApplicationWindow(application=gtk_app)
    win.set_default_size(cfg["width"], cfg["height"])
    wv = WebKit.WebView()
    settings = wv.get_settings()
    settings.set_enable_javascript(True)
    settings.set_javascript_can_open_windows_automatically(True)
    win.set_child(wv)
    win.present()

    def on_dump(view, res, _data):
        try:
            val = view.evaluate_javascript_finish(res)
            finish(payload=val.to_string())
        except Exception as exc:
            finish(error=f"dump_js failed: {exc}")

    def on_wait(view, res, _data):
        poll_inflight["busy"] = False
        try:
            val = view.evaluate_javascript_finish(res)
            if val is not None and val.to_boolean():
                view.evaluate_javascript(cfg["dump_js"], -1, None, None, None, on_dump, None)
        except Exception:
            pass

    def on_tick():
        if time.monotonic() > deadline:
            finish(error=f"WebKitGTK benchmark timed out after {cfg['timeout_ms']} ms")
            return False
        if eval_sent["done"] and not poll_inflight["busy"]:
            poll_inflight["busy"] = True
            wv.evaluate_javascript(cfg["wait_js"], -1, None, None, None, on_wait, None)
        return True

    def on_load_changed(view, event):
        if event == WebKit.LoadEvent.FINISHED and not eval_sent["done"]:
            eval_sent["done"] = True
            view.evaluate_javascript(cfg["eval_js"], -1, None, None, None, None, None)

    wv.connect("load-changed", on_load_changed)
    GLib.timeout_add(250, on_tick)
    wv.load_uri(cfg["url"])

app.connect("activate", on_activate)
app.run(None)
if result["error"]:
    print(result["error"], file=sys.stderr)
    sys.exit(1)
if not result["payload"]:
    print("WebKitGTK exited without benchmark payload", file=sys.stderr)
    sys.exit(1)
print(result["payload"])
"""
    cfg = json.dumps(
        {
            "url": url,
            "width": width,
            "height": height,
            "timeout_ms": timeout_ms,
            "eval_js": spec.eval_js,
            "wait_js": spec.wait_js,
            "dump_js": spec.dump_js,
        }
    )
    cmd = [sys.executable, "-c", helper_code]
    if not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", f"-screen 0 {width}x{height}x24", *cmd]
    proc = subprocess.run(
        cmd,
        input=cfg,
        capture_output=True,
        text=True,
        timeout=wall_timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"WebKitGTK runner failed for {spec.name} (exit {proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
    return extract_json_payload(proc.stdout)


def run_with_chrome(
    chrome_bin: Path,
    spec: SuiteSpec,
    url: str,
    size: str,
    timeout_ms: int,
) -> dict[str, Any]:
    width_s, _, height_s = size.partition("x")
    width = int(width_s or "1280")
    height = int(height_s or "800")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        cdp_port = int(s.getsockname()[1])

    with tempfile.TemporaryDirectory(prefix=f"chrome-{spec.name}-") as user_dir:
        cmd = [
            str(chrome_bin),
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu-sandbox",
            f"--user-data-dir={user_dir}",
            f"--remote-debugging-port={cdp_port}",
            f"--window-size={width},{height}",
            "--no-first-run",
            "--no-default-browser-check",
            url,
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.monotonic() + (timeout_ms / 1000.0)
            ws_url: str | None = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    err = (proc.stderr.read() if proc.stderr else "").strip()[:400]
                    raise RuntimeError(f"Chrome exited early ({proc.returncode}): {err}")
                try:
                    with urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1.0) as resp:
                        pages = json.loads(resp.read().decode("utf-8"))
                    for page in pages:
                        if page.get("type") == "page" and page.get("webSocketDebuggerUrl"):
                            ws_url = page["webSocketDebuggerUrl"]
                            break
                    if ws_url:
                        break
                except Exception:
                    time.sleep(0.15)
            if not ws_url:
                raise TimeoutError(f"Timed out waiting for Chrome DevTools endpoint on port {cdp_port}")

            cdp = MinimalCdpClient(ws_url, timeout_s=15.0)
            try:
                cdp.call("Runtime.enable")
                cdp.eval_js(spec.eval_js)
                while time.monotonic() < deadline:
                    if cdp.eval_js(spec.wait_js):
                        break
                    time.sleep(0.5)
                else:
                    raise TimeoutError(f"Benchmark {spec.name} timed out after {timeout_ms} ms")
                raw = cdp.eval_js(spec.dump_js)
                if not isinstance(raw, str):
                    raise RuntimeError(f"Unexpected dump payload type for {spec.name}: {type(raw)}")
                return json.loads(raw)
            finally:
                cdp.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


def normalize_suite_result(spec: SuiteSpec, payload: dict[str, Any], elapsed_ms: float) -> dict[str, Any]:
    subtests = payload.get("subtests", {})
    subtest_values: list[float] = []
    for entry in subtests.values():
        if isinstance(entry, dict):
            if isinstance(entry.get("score"), (int, float)):
                subtest_values.append(float(entry["score"]))
            elif isinstance(entry.get("mean"), (int, float)):
                subtest_values.append(float(entry["mean"]))
    subtest_geomean = geometric_mean(subtest_values)
    headline_score = payload.get("score")
    return {
        "suite": spec.name,
        "title": spec.title,
        "version": payload.get("version"),
        "score": float(headline_score) if isinstance(headline_score, (int, float)) else None,
        "subtest_geomean": subtest_geomean,
        "subtest_count": len(subtests),
        "duration_ms": round(elapsed_ms, 2),
        "details": payload,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Monel Benchmark Scorecard",
        "",
        f"- Runner: `{report['runner']}` (`{report['runner_path']}`)",
        f"- Viewport: `{report['size']}` | Timeout: `{report['timeout_ms']} ms`",
        f"- Overall suite geomean: **{report['overall_geomean']:.3f}**"
        if report["overall_geomean"] is not None
        else "- Overall suite geomean: `n/a`",
        "",
        "| Suite | Version | Score | Subtest Geomean | Subtests | Duration (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for item in report["suites"]:
        score_s = f"{item['score']:.3f}" if item["score"] is not None else "n/a"
        gm_s = f"{item['subtest_geomean']:.3f}" if item["subtest_geomean"] is not None else "n/a"
        dur_s = f"{item['duration_ms'] / 1000.0:.2f}"
        lines.append(
            f"| {item['title']} | {item.get('version') or '-'} | {score_s} | {gm_s} | "
            f"{item['subtest_count']} | {dur_s} |"
        )
    lines.append("")
    for item in report["suites"]:
        subtests = item.get("details", {}).get("subtests", {})
        if not subtests:
            continue
        lines.append(f"## {item['title']} Subtests")
        lines.append("")
        lines.append("| Subtest | Value | Unit |")
        lines.append("| --- | ---: | --- |")
        for name in sorted(subtests):
            entry = subtests[name]
            if "score" in entry:
                lines.append(f"| `{name}` | {float(entry['score']):.3f} | score |")
            elif "mean" in entry:
                lines.append(f"| `{name}` | {float(entry['mean']):.3f} | {entry.get('unit', 'ms')} |")
        lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str]) -> argparse.Namespace:
    root = repo_root()
    default_runner = root / "target" / "release" / "monel_runner"
    default_motionmark = root / "WebKit" / "PerformanceTests" / "MotionMark"
    default_speedometer = root / "third_party" / "speedometer-3.1"
    default_jetstream = root / "WebKit" / "PerformanceTests" / "JetStream2"
    default_json = root / "test-results" / "benchmarks-report.json"
    default_md = root / "test-results" / "benchmarks-report.md"

    parser = argparse.ArgumentParser(
        description="Run MotionMark, Speedometer 3.1, and JetStream 2.1 against Monel or Chrome."
    )
    parser.add_argument(
        "--suite",
        choices=["motionmark", "speedometer", "jetstream", "all"],
        default="all",
        help="Benchmark suite to run (default: all).",
    )
    parser.add_argument(
        "--runner",
        choices=["monel", "webkitgtk", "chrome"],
        default="monel",
        help="Target browser runner (default: monel).",
    )
    parser.add_argument(
        "--monel-runner",
        type=Path,
        default=default_runner,
        help=f"Path to MonelLinuxRunner binary (default: {default_runner}).",
    )
    parser.add_argument(
        "--chrome-bin",
        type=Path,
        default=None,
        help="Optional explicit path to Chrome/Chromium binary when --runner=chrome.",
    )
    parser.add_argument(
        "--motionmark-dir",
        type=Path,
        default=default_motionmark,
        help=f"Path to MotionMark directory (default: {default_motionmark}).",
    )
    parser.add_argument(
        "--speedometer-dir",
        type=Path,
        default=default_speedometer,
        help=f"Path to Speedometer 3.1 directory (default: {default_speedometer}).",
    )
    parser.add_argument(
        "--jetstream-dir",
        type=Path,
        default=default_jetstream,
        help=f"Path to JetStream 2 directory (default: {default_jetstream}).",
    )
    parser.add_argument(
        "--size",
        default="1280x800",
        help="Viewport size WxH (default: 1280x800).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host for embedded HTTP server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=600000,
        help="Per-suite timeout in milliseconds (default: 600000).",
    )
    parser.add_argument(
        "--motionmark-interval-sec",
        type=int,
        default=0,
        help="Optional override for MotionMark test-interval in seconds (0 = canonical 30s).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=default_json,
        help=f"Output JSON scorecard path (default: {default_json}).",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=default_md,
        help=f"Output Markdown scorecard path (default: {default_md}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    specs = build_suite_specs(
        args.motionmark_dir.resolve(),
        args.speedometer_dir.resolve(),
        args.jetstream_dir.resolve(),
        motionmark_interval_sec=args.motionmark_interval_sec,
    )
    selected_names = ["motionmark", "speedometer", "jetstream"] if args.suite == "all" else [args.suite]

    for name in selected_names:
        spec = specs[name]
        if not (spec.root_dir / "index.html").is_file():
            print(f"ERROR: Suite '{name}' index.html not found under {spec.root_dir}", file=sys.stderr)
            return 2

    if args.runner == "monel":
        runner_path = args.monel_runner.resolve()
        if not runner_path.is_file():
            print(f"ERROR: MonelLinuxRunner binary not found: {runner_path}", file=sys.stderr)
            return 2
    elif args.runner == "webkitgtk":
        runner_path = Path("webkitgtk-6.0")
    else:
        try:
            runner_path = find_chrome_binary(args.chrome_bin)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    suite_results: list[dict[str, Any]] = []
    for name in selected_names:
        spec = specs[name]
        server, port = start_suite_server(spec.root_dir, args.host)
        url = f"http://{args.host}:{port}{spec.entry_path}"
        started = time.monotonic()
        try:
            if args.runner == "monel":
                payload = run_with_monel(runner_path, spec, url, args.size, args.timeout_ms)
            elif args.runner == "webkitgtk":
                payload = run_with_webkitgtk(spec, url, args.size, args.timeout_ms)
            else:
                payload = run_with_chrome(runner_path, spec, url, args.size, args.timeout_ms)
        except Exception as exc:
            print(f"ERROR: Benchmark '{name}' failed: {exc}", file=sys.stderr)
            return 1
        finally:
            server.shutdown()
            server.server_close()
        elapsed_ms = (time.monotonic() - started) * 1000.0
        suite_results.append(normalize_suite_result(spec, payload, elapsed_ms))

    headline_scores = [r["score"] for r in suite_results if r["score"] is not None]
    report = {
        "runner": args.runner,
        "runner_path": str(runner_path),
        "size": args.size,
        "timeout_ms": args.timeout_ms,
        "overall_geomean": geometric_mean(headline_scores),
        "suites": suite_results,
    }

    md = render_markdown(report)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md, encoding="utf-8")

    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
