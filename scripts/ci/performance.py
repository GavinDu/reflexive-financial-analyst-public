#!/usr/bin/env python3
"""Measure CI command phases and emit a machine-readable performance receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata(root: Path) -> dict[str, Any]:
    pip = subprocess.run(
        [sys.executable, "-m", "pip", "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    cache = subprocess.run(
        [sys.executable, "-m", "pip", "cache", "info"],
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "schema": "rfa-ci-performance-phase/1",
        "recorded_at": _utc_now(),
        "repository": os.getenv("GITHUB_REPOSITORY"),
        "workflow": os.getenv("GITHUB_WORKFLOW"),
        "run_id": os.getenv("GITHUB_RUN_ID"),
        "run_attempt": os.getenv("GITHUB_RUN_ATTEMPT"),
        "event": os.getenv("GITHUB_EVENT_NAME"),
        "tested_sha": os.getenv("RFA_TESTED_SHA") or os.getenv("GITHUB_SHA"),
        "tested_branch": os.getenv("RFA_TESTED_BRANCH") or os.getenv("GITHUB_REF_NAME"),
        "runner_os": os.getenv("RUNNER_OS"),
        "runner_arch": os.getenv("RUNNER_ARCH"),
        "runner_name": os.getenv("RUNNER_NAME"),
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "pip_version": pip.stdout.strip() if pip.returncode == 0 else None,
        "pip_cache_info": cache.stdout.strip() if cache.returncode == 0 else None,
        "pip_cache_command_exit_code": cache.returncode,
        "pip_cache_dir": os.getenv("PIP_CACHE_DIR"),
        "pip_cache_enabled_by_setup_python": bool(os.getenv("ACTIONS_CACHE_URL")),
        "setup_python_cache_hit": os.getenv("RFA_SETUP_PYTHON_CACHE_HIT"),
        "pyproject_sha256": _sha256(root / "pyproject.toml"),
        "lockfile_hashes": {
            name: _sha256(root / name)
            for name in ("requirements.lock", "uv.lock", "poetry.lock", "pdm.lock")
            if (root / name).is_file()
        },
        "offline_flags": {
            name: os.getenv(name)
            for name in ("RFA_OFFLINE", "RFA_ALLOW_NETWORK", "RFA_E2E")
        },
    }


def run_phase(receipt: Path, phase: str, command: list[str], root: Path) -> int:
    if not command:
        raise ValueError("a command is required after --")
    if command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("a command is required after --")
    metadata = _metadata(root)
    started_at = _utc_now()
    start = time.monotonic()
    completed = subprocess.run(command, cwd=root, check=False)
    duration = time.monotonic() - start
    record = {
        **metadata,
        "phase": phase,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "duration_seconds": round(duration, 6),
        "command": shlex.join(command),
        "exit_code": completed.returncode,
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    print(
        f"PERFORMANCE phase={phase} duration_seconds={duration:.3f} "
        f"exit_code={completed.returncode}",
        file=sys.stderr,
    )
    return completed.returncode


def write_summary(receipt: Path, output: Path) -> dict[str, Any]:
    records = [
        json.loads(line)
        for line in receipt.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if receipt.exists() else []
    phases = [
        {
            "phase": item["phase"],
            "duration_seconds": item["duration_seconds"],
            "exit_code": item["exit_code"],
        }
        for item in records
    ]
    summary = {
        "schema": "rfa-ci-performance-summary/1",
        "repository": records[0].get("repository") if records else os.getenv("GITHUB_REPOSITORY"),
        "run_id": records[0].get("run_id") if records else os.getenv("GITHUB_RUN_ID"),
        "run_attempt": records[0].get("run_attempt") if records else os.getenv("GITHUB_RUN_ATTEMPT"),
        "tested_sha": records[0].get("tested_sha") if records else os.getenv("RFA_TESTED_SHA"),
        "tested_branch": records[0].get("tested_branch") if records else os.getenv("RFA_TESTED_BRANCH"),
        "runner_os": records[0].get("runner_os") if records else os.getenv("RUNNER_OS"),
        "runner_arch": records[0].get("runner_arch") if records else os.getenv("RUNNER_ARCH"),
        "python_version": records[0].get("python_version") if records else platform.python_version(),
        "pyproject_sha256": records[0].get("pyproject_sha256") if records else None,
        "phases": phases,
        "all_phases_succeeded": all(item["exit_code"] == 0 for item in records),
        "sum_of_phase_seconds": round(sum(item["duration_seconds"] for item in records), 6),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    step_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if step_summary:
        lines = [
            "## RFA CI performance receipt",
            "",
            f"- Commit: `{summary['tested_sha']}`",
            f"- Python: `{summary['python_version']}`",
            f"- pyproject SHA-256: `{summary['pyproject_sha256']}`",
            "",
            "| Phase | Duration (s) | Exit |",
            "|---|---:|---:|",
        ]
        lines.extend(
            f"| {item['phase']} | {item['duration_seconds']:.3f} | {item['exit_code']} |"
            for item in phases
        )
        lines.extend(
            ["", f"**Sum of measured phases:** {summary['sum_of_phase_seconds']:.3f}s"]
        )
        with Path(step_summary).open("a", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    run_parser = subparsers.add_parser("run", help="run and time a command")
    run_parser.add_argument("--receipt", required=True, type=Path)
    run_parser.add_argument("--phase", required=True)
    run_parser.add_argument("command", nargs=argparse.REMAINDER)
    summary_parser = subparsers.add_parser("summary", help="summarize phase receipts")
    summary_parser.add_argument("--receipt", required=True, type=Path)
    summary_parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    if args.action == "run":
        return run_phase(args.receipt, args.phase, args.command, root)
    summary = write_summary(args.receipt, args.output)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["all_phases_succeeded"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
