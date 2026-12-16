#!/usr/bin/env python3
"""Run WPT and ECMAScript Test262 strictly inside the real packaged Monel GUI app.

This harness serves WPT and/or Test262 files over a local HTTP server, launches
the real packaged GUI application (`Monel.app` on macOS or the packaged
Hydrolysis binary on Linux) with `MONEL_INITIAL_URL`, executes every test inside
the real browser engine process under `heel`, and collects structured results
over local HTTP POST callbacks.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

WPT_DEFAULT_CATEGORIES = [
    "dom",
    "url",
    "encoding",
    "webstorage",
    "html/canvas",
    "css/cssom",
    "css/css-values",
    "css/css-flexbox",
    "svg/path",
    "fetch/api/basic",
    "IndexedDB",
    "WebCryptoAPI",
]

T262_DEFAULT_CATEGORIES = [
    "language/expressions",
    "language/statements",
    "language/types",
    "language/literals",
    "built-ins/Array",
    "built-ins/Object",
    "built-ins/Promise",
    "built-ins/Map",
    "built-ins/Set",
    "built-ins/String",
    "built-ins/RegExp",
    "built-ins/JSON",
    "built-ins/TypedArray",
    "intl402/DateTimeFormat",
]

EXCLUDED_WPT_DIRS = {"resources", "support", "tools", "reference", "references", "tentative"}
EXCLUDED_WPT_SUFFIXES = (
    "-manual.html",
    "-manual.https.html",
    "-ref.html",
    "-notref.html",
    ".sub.html",
    ".tentative.html",
    ".https.html",
    ".https.any.html",
    ".https.window.html",
    ".serviceworker.html",
    ".sharedworker.html",
    ".worker.html",
)
WEBKIT_TEMPLATED_STUB_PREFIX = "<!-- This file is required for WebKit test infrastructure"

TESTHARNESSREPORT_JS = r"""(function () {
  if (typeof window.add_completion_callback !== "function" || window.__monelReportHooked) {
    return;
  }
  window.__monelReportHooked = true;
  window.add_completion_callback(function (tests, harnessStatus) {
    var payload = {
      type: "monel-wpt-result",
      url: location.pathname + location.search,
      harness_status: harnessStatus ? harnessStatus.status : 0,
      harness_message: harnessStatus && harnessStatus.message ? String(harnessStatus.message) : null,
      tests: (tests || []).map(function (t) {
        return {
          name: String(t.name || ""),
          status: typeof t.status === "number" ? t.status : 1,
          message: t.message ? String(t.message) : null
        };
      })
    };
    try {
      if (window.parent && window.parent !== window) {
        window.parent.postMessage(payload, "*");
      }
    } catch (_e) {}
  });
})();
"""

WPT_RUNNER_HTML = r"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Monel.app WPT Runner</title></head>
<body style="font-family: -apple-system, sans-serif; padding: 16px;">
<h2>Monel.app Standards Suite: WPT</h2>
<div id="status">Loading test manifest...</div>
<iframe id="frame" style="width: 900px; height: 480px; border: 1px solid #ccc;"></iframe>
<script>
(async function () {
  var statusEl = document.getElementById("status");
  var frame = document.getElementById("frame");
  var manifest = await (await fetch("/__wpt_manifest")).json();
  var tests = manifest.tests || [];
  var timeoutMs = manifest.timeout_ms || 5000;
  var completed = 0;

  async function postJson(path, data) {
    try {
      await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data)
      });
    } catch (_e) {}
  }

  for (var i = 0; i < tests.length; i++) {
    var entry = tests[i];
    statusEl.textContent = "Running WPT " + (i + 1) + "/" + tests.length + ": " + entry.path;
    var result = await new Promise(function (resolve) {
      var settled = false;
      var timer = setTimeout(function () {
        if (!settled) {
          settled = true;
          window.removeEventListener("message", onMsg);
          resolve({
            timeout: true,
            harness_status: 2,
            harness_message: "timeout after " + timeoutMs + "ms",
            tests: []
          });
        }
      }, timeoutMs);

      function onMsg(ev) {
        var d = ev.data;
        if (!d || d.type !== "monel-wpt-result") return;
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          window.removeEventListener("message", onMsg);
          resolve(d);
        }
      }

      window.addEventListener("message", onMsg);
      frame.src = "/" + entry.path;
    });
    completed++;
    await postJson("/__wpt_report", {
      category: entry.category,
      path: entry.path,
      timeout: !!result.timeout,
      harness_status: result.harness_status,
      harness_message: result.harness_message,
      tests: result.tests || []
    });
  }

  statusEl.textContent = "WPT completed: " + completed + "/" + tests.length;
  await postJson("/__done", { suite: "wpt", completed: completed, total: tests.length });
})();
</script>
</body>
</html>
"""

T262_RUNNER_HTML = r"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Monel.app Test262 Runner</title></head>
<body style="font-family: -apple-system, sans-serif; padding: 16px;">
<h2>Monel.app Standards Suite: ECMAScript Test262</h2>
<div id="status">Loading Test262 batches...</div>
<script>
(async function () {
  var statusEl = document.getElementById("status");
  var info = await (await fetch("/__t262_info")).json();
  var batchCount = info.batch_count || 0;
  var harnessCache = {};
  var totalPassed = 0;
  var totalFailed = 0;

  async function fetchWithRetry(url, init) {
    for (var attempt = 0; attempt < 4; attempt++) {
      try {
        var resp = await fetch(url, init);
        if (resp.ok) return resp;
      } catch (_e) {}
      await new Promise(function (r) { setTimeout(r, 50); });
    }
    return await fetch(url, init);
  }

  async function getHarness(name) {
    if (!harnessCache[name]) {
      harnessCache[name] = await (await fetchWithRetry("/__t262_harness/" + encodeURIComponent(name))).text();
    }
    return harnessCache[name];
  }

  async function postJson(path, data) {
    await fetchWithRetry(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data)
    });
  }

  var baseSta = await getHarness("sta.js");
  var baseAssert = await getHarness("assert.js");

  async function runOneTest(item) {
    // Append a fresh about:blank iframe for an isolated synchronous ECMAScript realm,
    // avoiding srcdoc/onload races and cleaning up immediately after each test.
    var iframe = document.createElement("iframe");
    iframe.style.display = "none";
    document.body.appendChild(iframe);
    var win = iframe.contentWindow;
    try {
      var prelude = baseSta + "\n" + baseAssert + "\n";
      var incs = item.includes || [];
      for (var k = 0; k < incs.length; k++) {
        prelude += (await getHarness(incs[k])) + "\n";
      }

      var isAsync = item.is_async;
      var neg = item.negative;
      var code = (item.strict ? '"use strict";\n' : "") + item.code;

      try {
        win.eval(prelude);
      } catch (e) {
        return { passed: false, message: "harness error: " + String(e) };
      }

      if (isAsync) {
        return await new Promise(function (resolve) {
          var settled = false;
          var timer = setTimeout(function () {
            if (!settled) {
              settled = true;
              resolve({ passed: false, message: "async $DONE timeout" });
            }
          }, 2000);
          win.$DONE = function (err) {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            if (neg) {
              if (err) {
                var ok = !neg.type || String(err).indexOf(neg.type) >= 0 || (err && err.name === neg.type);
                resolve({ passed: ok, message: ok ? null : "wrong async negative error: " + String(err) });
              } else {
                resolve({ passed: false, message: "expected async negative " + (neg.type || "error") });
              }
            } else {
              resolve({ passed: !err, message: err ? String(err) : null });
            }
          };
          try {
            win.eval(code);
          } catch (err) {
            if (!settled) {
              settled = true;
              clearTimeout(timer);
              if (neg) {
                var ok = !neg.type || String(err).indexOf(neg.type) >= 0 || (err && err.name === neg.type);
                resolve({ passed: ok, message: ok ? null : "wrong sync negative error: " + String(err) });
              } else {
                resolve({ passed: false, message: String(err) });
              }
            }
          }
        });
      }

      try {
        win.eval(code);
        if (neg) {
          return { passed: false, message: "expected negative " + (neg.phase || "") + " " + (neg.type || "") };
        }
        return { passed: true, message: null };
      } catch (err) {
        if (neg) {
          var errName = err && err.name ? String(err.name) : "";
          var ok = !neg.type || errName === neg.type || String(err).indexOf(neg.type) >= 0;
          return { passed: ok, message: ok ? null : "expected " + neg.type + ", got " + String(err) };
        }
        return { passed: false, message: String(err) };
      }
    } finally {
      try {
        iframe.remove();
      } catch (_e) {}
    }
  }

  for (var b = 0; b < batchCount; b++) {
    var batch = await (await fetchWithRetry("/__t262_batch?idx=" + b)).json();
    var results = [];
    for (var i = 0; i < batch.length; i++) {
      var item = batch[i];
      var r = await runOneTest(item);
      if (r.passed) totalPassed++; else totalFailed++;
      results.push({
        category: item.category,
        path: item.path,
        passed: r.passed,
        message: r.message
      });
    }
    statusEl.textContent = "Test262 batch " + (b + 1) + "/" + batchCount +
      " | pass=" + totalPassed + " fail=" + totalFailed;
    await postJson("/__t262_report", { results: results });
  }

  statusEl.textContent = "Test262 finished: pass=" + totalPassed + " fail=" + totalFailed;
  await postJson("/__done", { suite: "test262", passed: totalPassed, failed: totalFailed });
})();
</script>
</body>
</html>
"""


def synthesize_templated_wpt_html(html_path: Path) -> str | None:
    """Generate the WPT HTML harness wrapper for WebKit .any.html / .window.html stubs."""
    name = html_path.name
    if name.endswith(".any.html"):
        js_path = html_path.with_name(name[:-len(".html")] + ".js")
    elif name.endswith(".window.html"):
        js_path = html_path.with_name(name[:-len(".html")] + ".js")
    else:
        return None
    if not js_path.is_file():
        return None
    try:
        js_head = js_path.read_text(encoding="utf-8", errors="ignore")[:4096]
    except OSError:
        return None
    if ".sub.js" in js_head or "get-host-info" in js_head or ".py" in js_head or "testdriver.js" in js_head:
        return None
    scripts: list[str] = []
    title = js_path.name
    for line in js_head.splitlines():
        s = line.strip()
        if not s.startswith("//"):
            if s:
                break
            continue
        m_script = re.match(r"//\s*META:\s*script=(.+)$", s)
        if m_script:
            scripts.append(m_script.group(1).strip())
        m_title = re.match(r"//\s*META:\s*title=(.+)$", s)
        if m_title:
            title = m_title.group(1).strip()
    tags = [
        "<!doctype html>",
        "<meta charset=utf-8>",
        f"<title>{title}</title>",
        '<script src="/resources/testharness.js"></script>',
        '<script src="/resources/testharnessreport.js"></script>',
    ]
    for sc in scripts:
        tags.append(f'<script src="{sc}"></script>')
    tags.append('<div id="log"></div>')
    tags.append(f'<script src="{js_path.name}"></script>')
    return "\n".join(tags) + "\n"


def parse_webkit_expected_failures(html_path: Path) -> set[str]:
    """Return subtest names that upstream WebKit marks as FAIL/TIMEOUT in -expected.txt."""
    exp = html_path.with_name(html_path.stem + "-expected.txt")
    if not exp.is_file():
        return set()
    known: set[str] = set()
    try:
        for line in exp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith(("FAIL ", "TIMEOUT ", "NOTRUN ")):
                known.add(line.strip())
    except OSError:
        pass
    return known


def collect_wpt_tests(wpt_dir: Path, categories: list[str], per_category: int) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    for cat in categories:
        cat_dir = wpt_dir / cat
        if not cat_dir.is_dir():
            continue
        files: list[Path] = []
        for root, dirs, filenames in os.walk(cat_dir):
            dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_WPT_DIRS)
            for fn in sorted(filenames):
                if not fn.endswith(".html"):
                    continue
                if fn.endswith(EXCLUDED_WPT_SUFFIXES) or ".sub." in fn:
                    continue
                full = Path(root) / fn
                try:
                    head = full.read_text(encoding="utf-8", errors="ignore")[:4096]
                except OSError:
                    continue
                if head.startswith(WEBKIT_TEMPLATED_STUB_PREFIX):
                    if synthesize_templated_wpt_html(full) is None:
                        continue
                else:
                    if "testharness.js" not in head:
                        continue
                    if "testdriver.js" in head or ".sub.js" in head or "get-host-info" in head or ".py" in head:
                        continue
                files.append(full)
                if len(files) >= per_category:
                    break
            if len(files) >= per_category:
                break
        for f in files:
            rel = f.relative_to(wpt_dir).as_posix()
            selected.append({"category": cat, "path": rel})
    return selected


FRONTMATTER_RE = re.compile(r"/\*---(.*?)---\*/", re.DOTALL)


def _parse_yaml_list(block: str, key: str) -> list[str]:
    inline = re.search(rf"(?m)^{key}:\s*\[([^\]]*)\]", block)
    if inline:
        return [x.strip().strip("'\"") for x in inline.group(1).split(",") if x.strip()]
    multiline = re.search(rf"(?m)^{key}:\s*\n((?:[ \t]+-[ \t]+.+\n?)+)", block)
    if multiline:
        items: list[str] = []
        for line in multiline.group(1).splitlines():
            m = re.match(r"^[ \t]+-[ \t]+(.+)$", line)
            if m:
                items.append(m.group(1).strip().strip("'\""))
        return items
    return []


def parse_t262_frontmatter(src: str) -> dict[str, Any]:
    m = FRONTMATTER_RE.search(src)
    meta: dict[str, Any] = {"includes": [], "flags": [], "negative": None, "features": []}
    if not m:
        return meta
    block = m.group(1)
    meta["includes"] = _parse_yaml_list(block, "includes")
    meta["flags"] = _parse_yaml_list(block, "flags")
    meta["features"] = _parse_yaml_list(block, "features")
    if re.search(r"(?m)^negative:", block):
        phase_m = re.search(r"phase:\s*(\w+)", block)
        type_m = re.search(r"type:\s*(\w+)", block)
        meta["negative"] = {
            "phase": phase_m.group(1) if phase_m else None,
            "type": type_m.group(1) if type_m else None,
        }
    return meta


def collect_t262_tests(t262_dir: Path, categories: list[str], per_category: int) -> list[dict[str, Any]]:
    test_root = t262_dir / "test"
    items: list[dict[str, Any]] = []
    for cat in categories:
        cat_dir = test_root / cat
        if not cat_dir.is_dir():
            continue
        count = 0
        for root, dirs, filenames in os.walk(cat_dir):
            dirs.sort()
            for fn in sorted(filenames):
                if not fn.endswith(".js") or fn.endswith("_FIXTURE.js"):
                    continue
                full = Path(root) / fn
                try:
                    src = full.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                meta = parse_t262_frontmatter(src)
                flags = set(meta["flags"])
                if "module" in flags or "raw" in flags or "CanBlockIsFalse" in flags:
                    continue
                if "doneprintHandle.js" in meta["includes"]:
                    continue
                if "$262" in src:
                    continue
                rel = full.relative_to(test_root).as_posix()
                items.append({
                    "category": cat,
                    "path": rel,
                    "code": src,
                    "includes": meta["includes"],
                    "strict": "onlyStrict" in flags,
                    "is_async": "async" in flags,
                    "negative": meta["negative"],
                })
                count += 1
                if count >= per_category:
                    break
            if count >= per_category:
                break
    return items


def run_suite_in_app(
    app_binary: Path,
    suite: str,
    wpt_dir: Path | None,
    t262_dir: Path | None,
    categories: list[str],
    per_category: int,
    timeout_ms: int,
    max_wall_s: int,
) -> dict[str, Any]:
    wpt_tests = collect_wpt_tests(wpt_dir, categories, per_category) if suite == "wpt" and wpt_dir else []
    t262_tests = collect_t262_tests(t262_dir, categories, per_category) if suite == "test262" and t262_dir else []
    batch_size = 200
    t262_batches = [t262_tests[i:i + batch_size] for i in range(0, len(t262_tests), batch_size)]

    lock = threading.Lock()
    done_event = threading.Event()
    wpt_reports: list[dict[str, Any]] = []
    t262_reports: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def send_bytes(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/__wpt_runner.html":
                self.send_bytes(200, "text/html; charset=utf-8", WPT_RUNNER_HTML.encode("utf-8"))
                return
            if path == "/__wpt_manifest":
                body = json.dumps({"tests": wpt_tests, "timeout_ms": timeout_ms}).encode("utf-8")
                self.send_bytes(200, "application/json", body)
                return
            if path == "/resources/testharnessreport.js":
                self.send_bytes(200, "application/javascript; charset=utf-8", TESTHARNESSREPORT_JS.encode("utf-8"))
                return
            if path == "/__t262_runner.html":
                self.send_bytes(200, "text/html; charset=utf-8", T262_RUNNER_HTML.encode("utf-8"))
                return
            if path == "/__t262_info":
                body = json.dumps({"batch_count": len(t262_batches), "total": len(t262_tests)}).encode("utf-8")
                self.send_bytes(200, "application/json", body)
                return
            if path == "/__t262_batch":
                qs = parse_qs(parsed.query)
                idx = int(qs.get("idx", ["0"])[0])
                batch = t262_batches[idx] if 0 <= idx < len(t262_batches) else []
                self.send_bytes(200, "application/json", json.dumps(batch).encode("utf-8"))
                return
            if path.startswith("/__t262_harness/") and t262_dir is not None:
                name = path[len("/__t262_harness/"):]
                target = (t262_dir / "harness" / name).resolve()
                if target.is_file() and str(target).startswith(str((t262_dir / "harness").resolve())):
                    self.send_bytes(200, "application/javascript; charset=utf-8", target.read_bytes())
                    return
                self.send_bytes(404, "text/plain", b"not found")
                return

            if wpt_dir is not None:
                rel = path.lstrip("/")
                target = (wpt_dir / rel).resolve()
                if target.is_file() and str(target).startswith(str(wpt_dir.resolve())):
                    raw = target.read_bytes()
                    if target.suffix == ".html" and raw.startswith(WEBKIT_TEMPLATED_STUB_PREFIX.encode("utf-8")):
                        synthesized = synthesize_templated_wpt_html(target)
                        if synthesized is not None:
                            self.send_bytes(200, "text/html; charset=utf-8", synthesized.encode("utf-8"))
                            return
                    ctype, _ = mimetypes.guess_type(str(target))
                    if not ctype:
                        ctype = "application/octet-stream"
                    # Do NOT force charset=utf-8 on text/html so <meta charset=...> and BOM tests work.
                    if ctype == "application/javascript" or (ctype.startswith("text/") and ctype != "text/html"):
                        ctype += "; charset=utf-8"
                    self.send_bytes(200, ctype, raw)
                    return

            self.send_bytes(404, "text/plain", b"not found")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                data = {}
            if self.path == "/__wpt_report":
                with lock:
                    wpt_reports.append(data)
            elif self.path == "/__t262_report":
                with lock:
                    t262_reports.extend(data.get("results", []))
            elif self.path == "/__done":
                done_event.set()
            self.send_bytes(200, "application/json", b'{"ok":true}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    url = f"http://127.0.0.1:{port}/__{'wpt' if suite == 'wpt' else 't262'}_runner.html"
    env = os.environ.copy()
    env["MONEL_INITIAL_URL"] = url

    t0 = time.monotonic()
    proc = subprocess.Popen(
        [str(app_binary)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        finished = done_event.wait(timeout=max_wall_s)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        server.shutdown()
        server.server_close()

    elapsed = time.monotonic() - t0
    if suite == "wpt":
        by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {
            "files": 0,
            "subtests_pass": 0,
            "subtests_fail": 0,
            "webkit_expected_fail": 0,
            "unexpected_fail": 0,
            "timeouts": 0,
            "harness_err": 0,
        })
        failures: list[dict[str, Any]] = []
        unexpected_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rep in wpt_reports:
            cat = rep.get("category", "unknown")
            by_cat[cat]["files"] += 1
            known_wk = parse_webkit_expected_failures(wpt_dir / rep["path"]) if wpt_dir is not None else set()
            if rep.get("timeout"):
                by_cat[cat]["timeouts"] += 1
                failures.append({"path": rep["path"], "reason": rep.get("harness_message")})
                if not any(line.startswith("TIMEOUT ") for line in known_wk) and len(unexpected_by_cat[cat]) < 8:
                    unexpected_by_cat[cat].append({"path": rep["path"], "reason": rep.get("harness_message")})
                continue
            if rep.get("harness_status", 0) != 0:
                by_cat[cat]["harness_err"] += 1
                failures.append({"path": rep["path"], "reason": rep.get("harness_message")})
            for t in rep.get("tests", []):
                if t.get("status") == 0:
                    by_cat[cat]["subtests_pass"] += 1
                else:
                    by_cat[cat]["subtests_fail"] += 1
                    tname = t.get("name") or ""
                    is_wk_known = any(line.startswith(f"FAIL {tname}") or line.startswith(f"TIMEOUT {tname}") for line in known_wk)
                    if is_wk_known:
                        by_cat[cat]["webkit_expected_fail"] += 1
                    else:
                        by_cat[cat]["unexpected_fail"] += 1
                        if len(unexpected_by_cat[cat]) < 8:
                            unexpected_by_cat[cat].append({"path": rep["path"], "test": tname, "reason": t.get("message")})
                    if len(failures) < 100:
                        failures.append({"path": rep["path"], "test": tname, "reason": t.get("message"), "webkit_expected": is_wk_known})
        total_pass = sum(v["subtests_pass"] for v in by_cat.values())
        total_fail = sum(v["subtests_fail"] for v in by_cat.values())
        total_wk_known = sum(v["webkit_expected_fail"] for v in by_cat.values())
        total_unexpected = sum(v["unexpected_fail"] for v in by_cat.values())
        total_timeouts = sum(v["timeouts"] for v in by_cat.values())
        return {
            "suite": "wpt",
            "app_binary": str(app_binary),
            "finished": finished,
            "elapsed_s": round(elapsed, 2),
            "selected_files": len(wpt_tests),
            "completed_files": len(wpt_reports),
            "subtests_pass": total_pass,
            "subtests_fail": total_fail,
            "webkit_expected_fail": total_wk_known,
            "unexpected_fail": total_unexpected,
            "timeouts": total_timeouts,
            "pass_rate_pct": round(100.0 * total_pass / max(1, total_pass + total_fail), 2),
            "pass_or_webkit_parity_pct": round(100.0 * (total_pass + total_wk_known) / max(1, total_pass + total_fail), 2),
            "by_category": dict(by_cat),
            "sample_failures": failures[:40],
            "unexpected_failures_by_category": dict(unexpected_by_cat),
        }
    else:
        by_cat = defaultdict(lambda: {"pass": 0, "fail": 0})
        failures = []
        for rep in t262_reports:
            cat = rep.get("category", "unknown")
            if rep.get("passed"):
                by_cat[cat]["pass"] += 1
            else:
                by_cat[cat]["fail"] += 1
                if len(failures) < 60:
                    failures.append({"path": rep.get("path"), "reason": rep.get("message")})
        total_pass = sum(v["pass"] for v in by_cat.values())
        total_fail = sum(v["fail"] for v in by_cat.values())
        return {
            "suite": "test262",
            "app_binary": str(app_binary),
            "finished": finished,
            "elapsed_s": round(elapsed, 2),
            "selected_tests": len(t262_tests),
            "completed_tests": len(t262_reports),
            "passed": total_pass,
            "failed": total_fail,
            "pass_rate_pct": round(100.0 * total_pass / max(1, total_pass + total_fail), 2),
            "by_category": dict(by_cat),
            "sample_failures": failures[:40],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run WPT / Test262 inside real packaged Monel.app")
    parser.add_argument("--app", required=True, help="Path to packaged Monel GUI binary (e.g. Monel.app/Contents/MacOS/Monel)")
    parser.add_argument("--suite", choices=["wpt", "test262", "both"], default="both")
    parser.add_argument("--wpt-dir", default="WebKit/LayoutTests/imported/w3c/web-platform-tests")
    parser.add_argument("--t262-dir", default="WebKit/JSTests/test262")
    parser.add_argument("--wpt-per-category", type=int, default=20)
    parser.add_argument("--t262-per-category", type=int, default=150)
    parser.add_argument("--wpt-timeout-ms", type=int, default=4000)
    parser.add_argument("--max-wall-s", type=int, default=300)
    parser.add_argument("--out", default="/tmp/monel_app_standards_report.json")
    args = parser.parse_args()

    app_binary = Path(args.app).resolve()
    if not app_binary.is_file():
        print(f"error: app binary not found: {app_binary}", file=sys.stderr)
        return 2

    out: dict[str, Any] = {}
    if args.suite in ("wpt", "both"):
        wpt_res = run_suite_in_app(
            app_binary=app_binary,
            suite="wpt",
            wpt_dir=Path(args.wpt_dir).resolve(),
            t262_dir=None,
            categories=WPT_DEFAULT_CATEGORIES,
            per_category=args.wpt_per_category,
            timeout_ms=args.wpt_timeout_ms,
            max_wall_s=args.max_wall_s,
        )
        out["wpt"] = wpt_res
        print(json.dumps({"wpt_summary": {k: v for k, v in wpt_res.items() if k != "sample_failures"}}, indent=2))

    if args.suite in ("test262", "both"):
        t262_res = run_suite_in_app(
            app_binary=app_binary,
            suite="test262",
            wpt_dir=None,
            t262_dir=Path(args.t262_dir).resolve(),
            categories=T262_DEFAULT_CATEGORIES,
            per_category=args.t262_per_category,
            timeout_ms=args.wpt_timeout_ms,
            max_wall_s=args.max_wall_s,
        )
        out["test262"] = t262_res
        print(json.dumps({"test262_summary": {k: v for k, v in t262_res.items() if k != "sample_failures"}}, indent=2))

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Report written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
