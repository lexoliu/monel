#!/usr/bin/env python3
"""Run W3C Web Platform Tests (WPT) against MonelLinuxRunner using wptserve."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any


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
    "IndexedDB": "IndexedDB",
    "service-workers": "service-workers",
    "webstorage": "webstorage",
    "media-source": "media-source",
    "webrtc": "webrtc",
}

EXCLUDED_DIRS = {"resources", "support", "tools", "reference", "references"}
EXCLUDED_SUFFIXES = ("-manual.html", "-manual.https.html", "-ref.html", "-notref.html")

WPT_SUBDOMAINS = {
    "www",
    "www1",
    "www2",
    "www1.www",
    "www2.www",
    "www1.www2",
    "www2.www1",
    "xn--n8j6ds53lwwkrqhv28a",
    "xn--lve-6lad",
    "\u00e9l\u00e8ve",
    "\u5929\u6c17\u306e\u826f\u3044\u65e5",
}

SYNTHETIC_TESTHARNESSREPORT_JS = """(function () {
  function monelDeleteAllCookies() {
    var parts = document.cookie ? document.cookie.split(';') : [];
    for (var i = 0; i < parts.length; i++) {
      var name = parts[i].split('=')[0].trim();
      if (name) {
        document.cookie = name + '=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/';
        document.cookie = name + '=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/cookies/attributes/';
        document.cookie = name + '=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/cookies/';
      }
    }
    return Promise.resolve();
  }
  function monelGetAllCookies() {
    var parts = document.cookie ? document.cookie.split(';') : [];
    var out = [];
    for (var i = 0; i < parts.length; i++) {
      var item = parts[i].trim();
      if (!item) continue;
      var eq = item.indexOf('=');
      out.push({ name: eq >= 0 ? item.slice(0, eq) : item, value: eq >= 0 ? item.slice(eq + 1) : '' });
    }
    return Promise.resolve(out);
  }
  if (window.test_driver_internal) {
    window.test_driver_internal.delete_all_cookies = monelDeleteAllCookies;
    window.test_driver_internal.get_all_cookies = monelGetAllCookies;
    window.test_driver_internal.get_named_cookie = function (name) {
      return monelGetAllCookies().then(function (all) {
        return all.find(function (c) { return c.name === name; }) || null;
      });
    };
  }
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


def _bootstrap_wptserve_imports(wpt_root: Path) -> None:
    tools_dir = wpt_root / "tools"
    wptserve_dir = tools_dir / "wptserve"
    if not wptserve_dir.is_dir():
        raise FileNotFoundError(f"Bundled wptserve directory not found: {wptserve_dir}")

    paths_to_add: list[str] = [str(wptserve_dir), str(tools_dir)]
    third_party = tools_dir / "third_party"
    if third_party.is_dir():
        for entry in sorted(third_party.iterdir()):
            src_dir = entry / "src"
            if src_dir.is_dir():
                paths_to_add.append(str(src_dir))
            if entry.is_dir():
                paths_to_add.append(str(entry))

    for p in reversed(paths_to_add):
        if p not in sys.path:
            sys.path.insert(0, p)


def _reserve_free_ports(count: int) -> list[int]:
    sockets: list[socket.socket] = []
    ports: list[int] = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("::", 0))
            ports.append(int(sock.getsockname()[1]))
            sockets.append(sock)
    finally:
        for sock in sockets:
            sock.close()
    return ports


def _generate_wpt_tls_materials(cert_dir: Path) -> tuple[Path, Path, Path]:
    """Generate an ephemeral test CA + localhost/127.0.0.1 leaf cert via OpenSSL."""
    ca_key = cert_dir / "wpt-ca.key"
    ca_cert = cert_dir / "wpt-ca.pem"
    srv_key = cert_dir / "wpt-server.key"
    srv_csr = cert_dir / "wpt-server.csr"
    srv_cert = cert_dir / "wpt-server.pem"
    ca_cnf = cert_dir / "ca.cnf"
    srv_cnf = cert_dir / "srv.cnf"

    ca_cnf.write_text(
        "[req]\n"
        "distinguished_name = dn\n"
        "x509_extensions = v3_ca\n"
        "prompt = no\n"
        "[dn]\n"
        "CN = Monel WPT Local CA\n"
        "[v3_ca]\n"
        "basicConstraints = critical, CA:TRUE\n"
        "keyUsage = critical, keyCertSign, cRLSign\n",
        encoding="utf-8",
    )
    srv_cnf.write_text(
        "[req]\n"
        "distinguished_name = dn\n"
        "prompt = no\n"
        "[dn]\n"
        "CN = localhost\n"
        "[v3_srv]\n"
        "basicConstraints = critical, CA:FALSE\n"
        "keyUsage = critical, digitalSignature, keyEncipherment\n"
        "extendedKeyUsage = serverAuth\n"
        "subjectAltName = DNS:localhost,DNS:*.localhost,IP:127.0.0.1,IP:::1\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-days",
            "2",
            "-keyout",
            str(ca_key),
            "-out",
            str(ca_cert),
            "-config",
            str(ca_cnf),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "openssl",
            "req",
            "-new",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-keyout",
            str(srv_key),
            "-out",
            str(srv_csr),
            "-config",
            str(srv_cnf),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "openssl",
            "x509",
            "-req",
            "-in",
            str(srv_csr),
            "-CA",
            str(ca_cert),
            "-CAkey",
            str(ca_key),
            "-CAcreateserial",
            "-out",
            str(srv_cert),
            "-days",
            "2",
            "-extfile",
            str(srv_cnf),
            "-extensions",
            "v3_srv",
        ],
        check=True,
        capture_output=True,
    )
    return ca_cert, srv_key, srv_cert


@dataclass
class WptServerCluster:
    http_base_url: str
    https_base_url: str
    ca_cert_path: Path
    _stack: ExitStack
    _servers: list[Any]

    def close(self) -> None:
        for srv in self._servers:
            try:
                srv.stop()
            except Exception:
                pass
        self._stack.close()


def start_wptserve_cluster(wpt_root: Path, browser_host: str) -> WptServerCluster:
    """Start bundled wptserve HTTP/HTTPS servers with .py, .headers, .sub, and stash."""
    _bootstrap_wptserve_imports(wpt_root)
    from serve import serve as wpt_serve
    from wptserve import config as wpt_config
    from wptserve import server as wpt_server
    from wptserve import stash as wpt_stash

    class _DualStackSocketProxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def getsockname(self) -> tuple[str, int]:
            info = self._inner.getsockname()
            return (info[0], info[1])

        def fileno(self) -> int:
            return self._inner.fileno()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    class DualStackWebTestServer(wpt_server.WebTestServer):
        address_family = socket.AF_INET6

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.socket = _DualStackSocketProxy(self.socket)

        def server_bind(self) -> None:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            super().server_bind()

        def shutdown_request(self, request: Any) -> None:
            # Send TLS close_notify before closing the TCP socket so strict TLS
            # clients (rustls) receive a clean EOF on close-delimited HTTP/1.1
            # responses from wptserve.
            if hasattr(request, "unwrap"):
                try:
                    request.settimeout(0.5)
                    request.unwrap()
                except OSError:
                    pass
            super().shutdown_request(request)

    stack = ExitStack()
    try:
        cert_tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="monel-wpt-tls-")))
        ca_cert, srv_key, srv_cert = _generate_wpt_tls_materials(cert_tmp)

        http0, http1, https0, https1 = _reserve_free_ports(4)

        logger = logging.getLogger("monel.wptserve")
        logger.setLevel(logging.CRITICAL)
        logger.propagate = False
        wpt_logger = logging.getLogger("wptserve")
        wpt_logger.setLevel(logging.CRITICAL)
        wpt_logger.propagate = False

        stash_authkey = os.urandom(16)
        stack.enter_context(wpt_stash.StashServer(None, authkey=stash_authkey))

        cfg = stack.enter_context(
            wpt_config.ConfigBuilder(
                logger,
                browser_host=browser_host,
                alternate_hosts={"alt": "127.0.0.1"},
                subdomains=WPT_SUBDOMAINS,
                not_subdomains={"nonexistent"},
                doc_root=str(wpt_root),
                ports={
                    "http": [http0, http1],
                    "https": [https0, https1],
                    "ws": [http0],
                    "wss": [https0],
                    "h2": [https0],
                },
                ssl={
                    "type": "pregenerated",
                    "encrypt_after_connect": False,
                    "pregenerated": {
                        "host_key_path": str(srv_key),
                        "host_cert_path": str(srv_cert),
                        "ca_cert_path": str(ca_cert),
                    },
                },
            )
        )

        def synthetic_testharnessreport(_request: Any, response: Any) -> Any:
            payload = SYNTHETIC_TESTHARNESSREPORT_JS.encode("utf-8")
            response.headers.set("Content-Type", "application/javascript; charset=utf-8")
            response.headers.set("Cache-Control", "no-store")
            return 200, [], payload

        def synthetic_testdriver_vendor(_request: Any, response: Any) -> Any:
            payload = (
                "(function () {\n"
                "  if (!window.test_driver_internal) return;\n"
                "  window.test_driver_internal.delete_all_cookies = function () {\n"
                "    var parts = document.cookie ? document.cookie.split(';') : [];\n"
                "    for (var i = 0; i < parts.length; i++) {\n"
                "      var name = parts[i].split('=')[0].trim();\n"
                "      if (name) {\n"
                "        document.cookie = name + '=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/';\n"
                "      }\n"
                "    }\n"
                "    return Promise.resolve();\n"
                "  };\n"
                "})();\n"
            ).encode("utf-8")
            response.headers.set("Content-Type", "application/javascript; charset=utf-8")
            response.headers.set("Cache-Control", "no-store")
            return 200, [], payload

        routes_builder = wpt_serve.RoutesBuilder()
        routes_builder.add_mount_point("/", str(wpt_root))
        routes = [
            ("GET", "/resources/testharnessreport.js", synthetic_testharnessreport),
            ("GET", "/resources/testdriver-vendor.js", synthetic_testdriver_vendor),
            *routes_builder.get_routes(),
        ]

        servers: list[Any] = []
        for port in (http0, http1):
            httpd = wpt_server.WebTestHttpd(
                host="::",
                port=port,
                server_cls=DualStackWebTestServer,
                doc_root=str(wpt_root),
                routes=routes,
                config=cfg,
                use_ssl=False,
            )
            httpd.start()
            servers.append(httpd)

        for port in (https0, https1):
            httpsd = wpt_server.WebTestHttpd(
                host="::",
                port=port,
                server_cls=DualStackWebTestServer,
                doc_root=str(wpt_root),
                routes=routes,
                config=cfg,
                use_ssl=True,
                key_file=str(srv_key),
                certificate=str(srv_cert),
            )
            httpsd.start()
            servers.append(httpsd)

        return WptServerCluster(
            http_base_url=f"http://{browser_host}:{http0}",
            https_base_url=f"https://{browser_host}:{https0}",
            ca_cert_path=ca_cert,
            _stack=stack,
            _servers=servers,
        )
    except Exception:
        stack.close()
        raise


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


def is_https_test(rel_path: str) -> bool:
    name = Path(rel_path).name
    return ".https." in name


def discover_tests(
    wpt_root: Path,
    categories: list[str],
    limit_per_category: int,
    filter_substring: str | None = None,
) -> dict[str, list[Path]]:
    discovered: dict[str, list[Path]] = {}
    for cat in categories:
        rel = CATEGORY_MAP.get(cat, cat)
        cat_dir = (wpt_root / rel).resolve()
        if not cat_dir.is_dir():
            raise FileNotFoundError(f"WPT category directory not found for '{cat}': {cat_dir}")
        files = sorted(p for p in cat_dir.rglob("*.html") if is_testharness_html(p))
        if filter_substring:
            files = [p for p in files if filter_substring in p.relative_to(wpt_root).as_posix()]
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
    http_base_url: str,
    https_base_url: str,
    ca_cert_path: Path,
    category: str,
    test_path: Path,
    size: str,
    timeout_ms: int,
) -> FileOutcome:
    rel_path = test_path.relative_to(wpt_root).as_posix()
    base_url = https_base_url if is_https_test(rel_path) else http_base_url
    url = f"{base_url}/{rel_path}"
    started = time.monotonic()
    wall_timeout_s = max(5.0, (timeout_ms / 1000.0) + 10.0)

    env = dict(os.environ)
    env["SSL_CERT_FILE"] = str(ca_cert_path)
    env["MONEL_ALLOW_POPUPS"] = "1"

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
                env=env,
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
    default_runner = root / "target" / "release" / "monel_runner"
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
        "--filter",
        default=None,
        help="Optional substring filter on WPT relative paths.",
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
        default="localhost",
        help="Primary hostname for the embedded wptserve cluster (default: localhost).",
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
        discovered = discover_tests(wpt_root, categories, args.limit, args.filter)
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

    cluster = start_wptserve_cluster(wpt_root, args.host)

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
                    cluster.http_base_url,
                    cluster.https_base_url,
                    cluster.ca_cert_path,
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
        cluster.close()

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
