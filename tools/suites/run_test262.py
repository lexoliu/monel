#!/usr/bin/env python3
"""Run ECMAScript Test262 via WebKit's test262-runner against jsc and emit reports."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def normalize_filter_path(t262_dir: Path, raw_filter: str) -> str:
    cleaned = raw_filter.strip().strip("/")
    if not cleaned:
        raise ValueError("Empty --filter value is not allowed")
    direct = t262_dir / cleaned
    if direct.exists():
        return cleaned
    under_test = t262_dir / "test" / cleaned
    if under_test.exists():
        return f"test/{cleaned}"
    raise FileNotFoundError(
        f"Test262 filter path '{raw_filter}' does not exist under {t262_dir} or {t262_dir / 'test'}"
    )


def parse_runner_stdout(stdout: str) -> dict[str, int]:
    counts: dict[str, int] = {
        "tests_run": 0,
        "skipped": 0,
        "failed": 0,
        "new_fail": 0,
        "new_pass": 0,
    }
    patterns = {
        "tests_run": re.compile(r"^(\d+)\s+tests run\b", re.MULTILINE),
        "skipped": re.compile(r"^(\d+)\s+test files skipped\b", re.MULTILINE),
        "failed": re.compile(r"^(\d+)\s+tests failed(?:\s+in total)?\b", re.MULTILINE),
        "new_fail": re.compile(r"^(\d+)\s+tests newly fail\b", re.MULTILINE),
        "new_pass": re.compile(r"^(\d+)\s+tests newly pass\b", re.MULTILINE),
    }
    for key, pat in patterns.items():
        m = pat.search(stdout)
        if m:
            counts[key] = int(m.group(1))
    counts["passed"] = max(0, counts["tests_run"] - counts["failed"])
    return counts


def parse_summary_txt(summary_txt: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not summary_txt.is_file():
        return [], []
    by_feature: list[dict[str, Any]] = []
    by_folder: list[dict[str, Any]] = []
    section: str | None = None
    row_re = re.compile(
        r"^(\d+)\s+(\d+)\s+(\d+%)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(.+?)\s*$"
    )
    for line in summary_txt.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("TOTAL") and stripped.endswith("FEATURE"):
            section = "feature"
            continue
        if stripped.startswith("TOTAL") and stripped.endswith("FOLDER"):
            section = "folder"
            continue
        m = row_re.match(line)
        if not m or section is None:
            continue
        entry = {
            "name": m.group(9),
            "total": int(m.group(1)),
            "run": int(m.group(2)),
            "pass_pct": m.group(3),
            "pass": int(m.group(4)),
            "fail": int(m.group(5)),
            "skip": int(m.group(6)),
            "time": m.group(7),
            "avg_time": m.group(8),
        }
        if section == "feature":
            by_feature.append(entry)
        else:
            by_folder.append(entry)
    return by_feature, by_folder


def render_markdown(report: dict[str, Any]) -> str:
    counts = report["counts"]
    run = counts["tests_run"]
    pass_rate = (100.0 * counts["passed"] / run) if run else 0.0
    lines = [
        "# Monel ECMAScript Test262 Report",
        "",
        f"- JSC binary: `{report['jsc']}`",
        f"- Test262 dir: `{report['t262_dir']}`",
        f"- Filters: `{', '.join(report['filters']) if report['filters'] else 'all'}`",
        f"- Workers: `{report['workers']}` | Duration: `{report['duration_s']:.2f}s`",
        (
            f"- Result: **{counts['passed']}/{run} PASS** ({pass_rate:.2f}%), "
            f"FAIL={counts['failed']}, SKIP={counts['skipped']}"
        ),
        "",
    ]
    folders = report.get("by_folder", [])
    if folders:
        lines.extend(
            [
                "| Folder | Total | Run | Pass | Fail | Skip | Pass % |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in folders[:40]:
            lines.append(
                f"| `{row['name']}` | {row['total']} | {row['run']} | "
                f"{row['pass']} | {row['fail']} | {row['skip']} | {row['pass_pct']} |"
            )
        lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str]) -> argparse.Namespace:
    root = repo_root()
    default_runner = root / "WebKit" / "Tools" / "Scripts" / "test262-runner"
    default_jsc = root / "build-webkit-linux" / "bin" / "jsc"
    default_t262 = root / "WebKit" / "JSTests" / "test262"
    default_json = root / "test-results" / "test262-report.json"
    default_md = root / "test-results" / "test262-report.md"

    parser = argparse.ArgumentParser(
        description="Run WebKit's test262-runner against jsc and emit JSON/Markdown summaries."
    )
    parser.add_argument(
        "--jsc",
        type=Path,
        default=default_jsc,
        help=f"Path to jsc binary (default: {default_jsc}).",
    )
    parser.add_argument(
        "--runner",
        type=Path,
        default=default_runner,
        help=f"Path to WebKit test262-runner script (default: {default_runner}).",
    )
    parser.add_argument(
        "--t262",
        type=Path,
        default=default_t262,
        help=f"Path to test262 suite directory (default: {default_t262}).",
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        help=(
            "Filter test directory/file relative to test262 or test262/test "
            "(repeatable or comma-separated, e.g. built-ins/Array)."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 4),
        help="Child worker processes passed via -p (default: host CPU count).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=10,
        help="Per-test timeout in seconds (default: 10).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=default_json,
        help=f"Output JSON report path (default: {default_json}).",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=default_md,
        help=f"Output Markdown report path (default: {default_md}).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any Test262 tests fail.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    jsc_bin = args.jsc.resolve()
    runner_script = args.runner.resolve()
    t262_dir = args.t262.resolve()

    if not jsc_bin.is_file():
        print(f"ERROR: jsc binary not found: {jsc_bin}", file=sys.stderr)
        return 2
    if not runner_script.is_file():
        print(f"ERROR: test262-runner script not found: {runner_script}", file=sys.stderr)
        return 2
    if not t262_dir.is_dir():
        print(f"ERROR: test262 directory not found: {t262_dir}", file=sys.stderr)
        return 2

    raw_filters: list[str] = []
    for item in args.filter:
        for part in item.split(","):
            if part.strip():
                raw_filters.append(part.strip())

    try:
        filters = [normalize_filter_path(t262_dir, f) for f in raw_filters]
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    cmd = [
        str(runner_script),
        "-j",
        str(jsc_bin),
        "-t",
        str(t262_dir),
        "-p",
        str(max(1, args.workers)),
        "--timeout",
        str(max(1, args.timeout)),
        "--no-progress",
        "--ignore-expectations",
    ]
    for f in filters:
        cmd.extend(["-o", f])

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="monel-t262-") as work_dir:
        env = dict(os.environ)
        env["PWD"] = work_dir
        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        duration_s = time.monotonic() - started
        counts = parse_runner_stdout(proc.stdout)
        summary_txt = Path(work_dir) / "test262-results" / "summary.txt"
        by_feature, by_folder = parse_summary_txt(summary_txt)

    if counts["tests_run"] == 0 and proc.returncode != 0:
        err_detail = (proc.stderr or proc.stdout).strip()[:500]
        print(f"ERROR: test262-runner failed before executing tests: {err_detail}", file=sys.stderr)
        return 1

    report: dict[str, Any] = {
        "suite": "test262",
        "jsc": str(jsc_bin),
        "runner": str(runner_script),
        "t262_dir": str(t262_dir),
        "filters": filters,
        "workers": max(1, args.workers),
        "timeout_s": max(1, args.timeout),
        "duration_s": round(duration_s, 2),
        "runner_exit_code": proc.returncode,
        "counts": counts,
        "by_feature": by_feature,
        "by_folder": by_folder,
    }

    md = render_markdown(report)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md, encoding="utf-8")

    print(md)
    if args.strict and counts["failed"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
