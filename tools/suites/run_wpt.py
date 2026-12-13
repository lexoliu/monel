#!/usr/bin/env python3
"""Run W3C Web Platform Tests (WPT) against MonelLinuxRunner and emit scorecards."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import unquote, urlsplit


CATEGORY_MAP: dict[str, str] = {
    "dom": "dom",
    "html": "html",
    "css": "css",
    "svg": "svg",
    "2dcontext": "html/canvas",
    "fetch": "fetch",
    "url": "url",
    "encoding": "encoding",
    "websockets": "websockets",
    "WebCryptoAPI": "WebCryptoAPI",
    "cookies": "cookies",
}

EXCLUDED_DIRS = {"resources", "support", "tools", "reference", "references"}
EXCLUDED_SUFFIXES = ("-manual.html", "-manual.https.html", "-ref.html", "-notref.html")

SYNTHETIC_TESTHARNESSREPORT_JS = """(function () {
  if (typeof window.add_completion_callback === "function" && !window.__monelWptHooked) {
    window.__monelWptHooked = true;
    window.add_completion_callback(function (tests, harnessStatus) {
      window.__monelWptResult = {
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
    });
  }
})();
"""

EVAL_JS = """(function () {
  if (window.__monelWptResult) return;
  if (typeof window.add_completion_callback === "function" && !window.__monelWptHooked) {
    window.__monelWptHooked = true;
    window.add_completion_callback(function (tests, harnessStatus) {
      window.__monelWptResult = {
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
    });
  }
})();"""

WAIT_JS = """Boolean(
  window.__monelWptResult ||
  (document.querySelector("#summary") && document.querySelector("#results"))
)"""

DUMP_JS = """(function () {
  if (window.__monelWptResult) {
    return JSON.stringify(window.__monelWptResult);
  }
  var rows = Array.from(document.querySelectorAll("#results tbody tr"));
  var tests = rows.map(function (row) {
    var cells = row.querySelectorAll("td");
    var statusText = cells[0] ? cells[0].textContent.trim().toUpperCase() : "FAIL";
    var statusCode = 1;
    if (statusText === "PASS") statusCode = 0;
    else if (statusText === "TIMEOUT") statusCode = 2;
    else if (statusText === "NOTRUN") statusCode = 3;
    else if (statusText.indexOf("PRECONDITION") !== -1) statusCode = 4;
    return {
      name: cells[1] ? cells[1].textContent.trim() : "",
      status: statusCode,
      message: cells[2] ? cells[2].textContent.trim() : null
    };
  });
  var summaryText = (document.querySelector("#summary") || {}).textContent || "";
  var harnessStatus = 0;
  if (summaryText.indexOf("Error") !== -1) harnessStatus = 1;
  else if (summaryText.indexOf("Timeout") !== -1) harnessStatus = 2;
  return JSON.stringify({
    harness_status: harnessStatus,
    harness_message: null,
    tests: tests
  });
})()"""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class WptHttpHandler(SimpleHTTPRequestHandler):
    """Static WPT HTTP handler with synthetic testharnessreport.js support."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript; charset=utf-8",
        ".mjs": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".htm": "text/html; charset=utf-8",
        ".svg": "image/svg+xml",
        ".json": "application/json; charset=utf-8",
        ".wasm": "application/wasm",
    }

    def log_message(self, format: str, *args: Any) -> None:
        return

    def guess_type(self, path: str) -> str:
        ctype, _ = mimetypes.guess_type(path)
        if path.endswith(".mjs"):
            return "text/javascript; charset=utf-8"
        if ctype:
            return ctype
        return super().guess_type(path)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        clean_path = unquote(parsed.path)
        if clean_path == "/resources/testharnessreport.js":
            payload = SYNTHETIC_TESTHARNESSREPORT_JS.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()


def start_http_server(wpt_root: Path, host: str) -> tuple[ThreadingHTTPServer, int, threading.Thread]:
    handler = functools.partial(WptHttpHandler, directory=str(wpt_root))
    server = ThreadingHTTPServer((host, 0), handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, thread


def is_testharness_html(path: Path) -> bool:
    name = path.name
    if not name.endswith(".html") or name.endswith(EXCLUDED_SUFFIXES):
        return False
    if any(part in EXCLUDED_DIRS for part in path.parts):
        return False
    try:
        head = path.read_bytes()[:8192]
    except OSError:
        return False
    return b"testharness.js" in head


def discover_tests(wpt_root: Path, categories: list[str], limit_per_category: int) -> dict[str, list[Path]]:
    discovered: dict[str, list[Path]] = {}
    for cat in categories:
        rel = CATEGORY_MAP.get(cat, cat)
        cat_dir = (wpt_root / rel).resolve()
        if not cat_dir.is_dir():
            raise FileNotFoundError(f"WPT category directory not found for '{cat}': {cat_dir}")
        files = sorted(p for p in cat_dir.rglob("*.html") if is_testharness_html(p))
        if limit_per_category > 0:
            files = files[:limit_per_category]
        discovered[cat] = files
    return discovered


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
    raise ValueError(f"Could not locate JSON object in runner stdout: {text[:240]}")


@dataclass
class FileOutcome:
    category: str
    rel_path: str
    status: str  # PASS, FAIL, TIMEOUT, ERROR, SKIP
    duration_ms: float
    subtests_total: int = 0
    subtests_pass: int = 0
    subtests_fail: int = 0
    subtests_timeout: int = 0
    subtests_notrun: int = 0
    subtests_precondition_failed: int = 0
    detail: str | None = None


@dataclass
class CategoryStats:
    files_total: int = 0
    files_pass: int = 0
    files_fail: int = 0
    files_timeout: int = 0
    files_error: int = 0
    files_skip: int = 0
    subtests_total: int = 0
    subtests_pass: int = 0
    subtests_fail: int = 0
    subtests_timeout: int = 0
    subtests_notrun: int = 0
    subtests_precondition_failed: int = 0
    duration_ms: float = 0.0
    failures: list[dict[str, Any]] = field(default_factory=list)


def run_single_test(
    runner_bin: Path,
    wpt_root: Path,
    base_url: str,
    category: str,
    test_path: Path,
    size: str,
    timeout_ms: int,
) -> FileOutcome:
    rel_path = test_path.relative_to(wpt_root).as_posix()
    url = f"{base_url}/{rel_path}"
    started = time.monotonic()
    wall_timeout_s = max(5.0, (timeout_ms / 1000.0) + 10.0)

    with tempfile.TemporaryDirectory(prefix="monel-wpt-") as tmp_dir:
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
            EVAL_JS,
            "--wait-js",
            WAIT_JS,
            "--dump-js",
            DUMP_JS,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=wall_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            elapsed_ms = (time.monotonic() - started) * 1000.0
            return FileOutcome(
                category=category,
                rel_path=rel_path,
                status="TIMEOUT",
                duration_ms=elapsed_ms,
                detail=f"Subprocess timed out after {wall_timeout_s:.1f}s",
            )

    elapsed_ms = (time.monotonic() - started) * 1000.0
    if proc.returncode != 0 and not proc.stdout.strip():
        stderr_snippet = (proc.stderr or "").strip()[:300]
        status = "TIMEOUT" if "timeout" in stderr_snippet.lower() else "ERROR"
        return FileOutcome(
            category=category,
            rel_path=rel_path,
            status=status,
            duration_ms=elapsed_ms,
            detail=f"Runner exit {proc.returncode}: {stderr_snippet or 'no output'}",
        )

    try:
        payload = extract_json_payload(proc.stdout)
    except ValueError as exc:
        return FileOutcome(
            category=category,
            rel_path=rel_path,
            status="ERROR",
            duration_ms=elapsed_ms,
            detail=str(exc),
        )

    tests = payload.get("tests", [])
    harness_status = payload.get("harness_status", 1)
    harness_message = payload.get("harness_message")

    s_pass = 0
    s_fail = 0
    s_timeout = 0
    s_notrun = 0
    s_precond = 0
    first_fail_msg: str | None = None

    for item in tests:
        code = item.get("status", 1)
        if code == 0:
            s_pass += 1
        elif code == 1:
            s_fail += 1
            if first_fail_msg is None:
                first_fail_msg = f"{item.get('name', '<unnamed>')}: {item.get('message') or 'failed'}"
        elif code == 2:
            s_timeout += 1
            if first_fail_msg is None:
                first_fail_msg = f"{item.get('name', '<unnamed>')}: timeout"
        elif code == 3:
            s_notrun += 1
            if first_fail_msg is None:
                first_fail_msg = f"{item.get('name', '<unnamed>')}: notrun"
        elif code == 4:
            s_precond += 1
        else:
            s_fail += 1

    if harness_status == 2 or (s_timeout > 0 and s_fail == 0):
        file_status = "TIMEOUT"
        detail = harness_message or first_fail_msg
    elif harness_status == 3:
        file_status = "SKIP"
        detail = harness_message
    elif harness_status != 0:
        file_status = "ERROR"
        detail = harness_message or f"Harness status {harness_status}"
    elif len(tests) == 0:
        file_status = "ERROR"
        detail = "No subtests reported by testharness.js"
    elif s_fail > 0 or s_notrun > 0:
        file_status = "FAIL"
        detail = first_fail_msg
    elif s_precond == len(tests):
        file_status = "SKIP"
        detail = "All subtests reported PRECONDITION_FAILED"
    else:
        file_status = "PASS"
        detail = None

    return FileOutcome(
        category=category,
        rel_path=rel_path,
        status=file_status,
        duration_ms=elapsed_ms,
        subtests_total=len(tests),
        subtests_pass=s_pass,
        subtests_fail=s_fail,
        subtests_timeout=s_timeout,
        subtests_notrun=s_notrun,
        subtests_precondition_failed=s_precond,
        detail=detail,
    )


def render_markdown(report: dict[str, Any]) -> str:
    totals = report["totals"]
    lines = [
        "# Monel WPT Standards Scorecard",
        "",
        f"- Runner: `{report['runner']}`",
        f"- WPT root: `{report['wpt_root']}`",
        f"- Timeout: `{report['timeout_ms']} ms` | Workers: `{report['workers']}`",
        (
            f"- Overall files: **{totals['files_pass']}/{totals['files_total']} PASS** "
            f"({totals['file_pass_rate_pct']:.1f}%), FAIL={totals['files_fail']}, "
            f"TIMEOUT={totals['files_timeout']}, ERROR={totals['files_error']}, SKIP={totals['files_skip']}"
        ),
        (
            f"- Overall subtests: **{totals['subtests_pass']}/{totals['subtests_total']} PASS** "
            f"({totals['subtest_pass_rate_pct']:.1f}%)"
        ),
        "",
        "| Category | Files | Pass | Fail | Timeout | Error | Skip | Subtests Pass | File Pass % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat, stats in report["categories"].items():
        rate = (100.0 * stats["files_pass"] / stats["files_total"]) if stats["files_total"] else 0.0
        sub_str = f"{stats['subtests_pass']}/{stats['subtests_total']}"
        lines.append(
            f"| `{cat}` | {stats['files_total']} | {stats['files_pass']} | {stats['files_fail']} | "
            f"{stats['files_timeout']} | {stats['files_error']} | {stats['files_skip']} | "
            f"{sub_str} | {rate:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str]) -> argparse.Namespace:
    root = repo_root()
    default_wpt = root / "WebKit" / "LayoutTests" / "imported" / "w3c" / "web-platform-tests"
    default_runner = root / "build-webkit-linux" / "bin" / "MonelLinuxRunner"
    default_json = root / "test-results" / "wpt-report.json"
    default_md = root / "test-results" / "wpt-report.md"

    parser = argparse.ArgumentParser(
        description="Run W3C Web Platform Tests against MonelLinuxRunner and write JSON/Markdown scorecards."
    )
    parser.add_argument(
        "--categories",
        default=",".join(CATEGORY_MAP.keys()),
        help=(
            "Comma-separated WPT categories or relative directories "
            f"(known aliases: {', '.join(CATEGORY_MAP.keys())})."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum tests to run per category (0 = all discovered tests).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent MonelLinuxRunner worker processes (default: 4).",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=15000,
        help="Per-test runner timeout in milliseconds (default: 15000).",
    )
    parser.add_argument(
        "--size",
        default="800x600",
        help="Viewport size WxH passed to MonelLinuxRunner (default: 800x600).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback address for the embedded WPT HTTP server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--wpt-root",
        type=Path,
        default=default_wpt,
        help=f"Path to WPT root directory (default: {default_wpt}).",
    )
    parser.add_argument(
        "--monel-runner",
        type=Path,
        default=default_runner,
        help=f"Path to MonelLinuxRunner binary (default: {default_runner}).",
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
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any test fails, times out, or errors.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    wpt_root = args.wpt_root.resolve()
    runner_bin = args.monel_runner.resolve()

    if not wpt_root.is_dir():
        print(f"ERROR: WPT root directory does not exist: {wpt_root}", file=sys.stderr)
        return 2
    if not runner_bin.is_file():
        print(f"ERROR: MonelLinuxRunner binary not found: {runner_bin}", file=sys.stderr)
        return 2

    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    if not categories:
        print("ERROR: At least one category must be specified.", file=sys.stderr)
        return 2

    try:
        discovered = discover_tests(wpt_root, categories, args.limit)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    work_items: list[tuple[str, Path]] = []
    for cat in categories:
        for path in discovered[cat]:
            work_items.append((cat, path))

    if not work_items:
        print("ERROR: No testharness.js HTML tests discovered for selected categories.", file=sys.stderr)
        return 2

    server, port, _ = start_http_server(wpt_root, args.host)
    base_url = f"http://{args.host}:{port}"

    stats_by_cat: dict[str, CategoryStats] = {cat: CategoryStats() for cat in categories}
    outcomes: list[FileOutcome] = []

    try:
        workers = max(1, args.workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    run_single_test,
                    runner_bin,
                    wpt_root,
                    base_url,
                    cat,
                    path,
                    args.size,
                    args.timeout_ms,
                )
                for cat, path in work_items
            ]
            for fut in as_completed(futures):
                outcomes.append(fut.result())
    finally:
        server.shutdown()
        server.server_close()

    outcomes.sort(key=lambda o: (categories.index(o.category), o.rel_path))
    for out in outcomes:
        st = stats_by_cat[out.category]
        st.files_total += 1
        st.duration_ms += out.duration_ms
        st.subtests_total += out.subtests_total
        st.subtests_pass += out.subtests_pass
        st.subtests_fail += out.subtests_fail
        st.subtests_timeout += out.subtests_timeout
        st.subtests_notrun += out.subtests_notrun
        st.subtests_precondition_failed += out.subtests_precondition_failed

        if out.status == "PASS":
            st.files_pass += 1
        elif out.status == "FAIL":
            st.files_fail += 1
        elif out.status == "TIMEOUT":
            st.files_timeout += 1
        elif out.status == "SKIP":
            st.files_skip += 1
        else:
            st.files_error += 1

        if out.status != "PASS":
            st.failures.append(
                {
                    "path": out.rel_path,
                    "status": out.status,
                    "detail": out.detail,
                }
            )

    totals = {
        "files_total": sum(s.files_total for s in stats_by_cat.values()),
        "files_pass": sum(s.files_pass for s in stats_by_cat.values()),
        "files_fail": sum(s.files_fail for s in stats_by_cat.values()),
        "files_timeout": sum(s.files_timeout for s in stats_by_cat.values()),
        "files_error": sum(s.files_error for s in stats_by_cat.values()),
        "files_skip": sum(s.files_skip for s in stats_by_cat.values()),
        "subtests_total": sum(s.subtests_total for s in stats_by_cat.values()),
        "subtests_pass": sum(s.subtests_pass for s in stats_by_cat.values()),
        "subtests_fail": sum(s.subtests_fail for s in stats_by_cat.values()),
        "subtests_timeout": sum(s.subtests_timeout for s in stats_by_cat.values()),
        "subtests_notrun": sum(s.subtests_notrun for s in stats_by_cat.values()),
        "subtests_precondition_failed": sum(s.subtests_precondition_failed for s in stats_by_cat.values()),
        "duration_ms": sum(s.duration_ms for s in stats_by_cat.values()),
    }
    totals["file_pass_rate_pct"] = (
        (100.0 * totals["files_pass"] / totals["files_total"]) if totals["files_total"] else 0.0
    )
    totals["subtest_pass_rate_pct"] = (
        (100.0 * totals["subtests_pass"] / totals["subtests_total"]) if totals["subtests_total"] else 0.0
    )

    report: dict[str, Any] = {
        "suite": "wpt",
        "runner": str(runner_bin),
        "wpt_root": str(wpt_root),
        "timeout_ms": args.timeout_ms,
        "workers": args.workers,
        "totals": totals,
        "categories": {
            cat: {
                "wpt_subdir": CATEGORY_MAP.get(cat, cat),
                "files_total": st.files_total,
                "files_pass": st.files_pass,
                "files_fail": st.files_fail,
                "files_timeout": st.files_timeout,
                "files_error": st.files_error,
                "files_skip": st.files_skip,
                "subtests_total": st.subtests_total,
                "subtests_pass": st.subtests_pass,
                "subtests_fail": st.subtests_fail,
                "subtests_timeout": st.subtests_timeout,
                "subtests_notrun": st.subtests_notrun,
                "subtests_precondition_failed": st.subtests_precondition_failed,
                "duration_ms": round(st.duration_ms, 2),
                "failures": st.failures,
            }
            for cat, st in stats_by_cat.items()
        },
        "results": [
            {
                "category": o.category,
                "path": o.rel_path,
                "status": o.status,
                "duration_ms": round(o.duration_ms, 2),
                "subtests_total": o.subtests_total,
                "subtests_pass": o.subtests_pass,
                "subtests_fail": o.subtests_fail,
                "subtests_timeout": o.subtests_timeout,
                "subtests_notrun": o.subtests_notrun,
                "subtests_precondition_failed": o.subtests_precondition_failed,
                "detail": o.detail,
            }
            for o in outcomes
        ],
    }

    md = render_markdown(report)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md, encoding="utf-8")

    print(md)
    if args.strict and (totals["files_fail"] + totals["files_timeout"] + totals["files_error"]) > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
