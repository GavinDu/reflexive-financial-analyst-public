"""Verify bounded local stage-log bytes, not the authenticity of execution."""
from __future__ import annotations

import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Any

MAX_LOG_BYTES = 16 * 1024 * 1024
STAGES = (
    "dependency_install", "pip_check", "pytest", "ruff", "vectorbt_native", "nautilus_native",
)


def log_issues(stages: dict[str, Any], logs: dict[str, bytes] | None) -> list[str]:
    """Compare the actual bytes to each required stage's claimed digest."""
    issues: list[str] = []
    for name in STAGES:
        stage = stages.get(name)
        digest = stage.get("log_sha256") if type(stage) is dict else None
        raw = logs.get(name) if type(logs) is dict else None
        if type(raw) is not bytes or not 0 < len(raw) <= MAX_LOG_BYTES:
            issues.append(f"STAGE_{name.upper()}_LOG_MISSING_OR_INVALID")
        elif (
            type(digest) is not str
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or hashlib.sha256(raw).hexdigest() != digest
        ):
            issues.append(f"STAGE_{name.upper()}_LOG_HASH_MISMATCH")
    return issues


def read_stage_logs(directory: Path) -> dict[str, bytes]:
    """Read fixed filenames from an operator-selected directory, never receipt paths."""
    flags = ("O_NOFOLLOW", "O_NONBLOCK", "O_DIRECTORY")
    if any(not hasattr(os, flag) for flag in flags) or os.open not in os.supports_dir_fd:
        raise ValueError("safe directory-relative open unavailable")
    root = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    logs: dict[str, bytes] = {}
    try:
        for name in STAGES:
            fd = os.open(
                f"{name}.log", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root,
            )
            try:
                before = os.fstat(fd)
                if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                    raise ValueError(f"{name}: expected a singly linked regular file")
                if not 0 < before.st_size <= MAX_LOG_BYTES:
                    raise ValueError(f"{name}: invalid log size")
                with os.fdopen(fd, "rb", closefd=False) as stream:
                    raw = stream.read(MAX_LOG_BYTES + 1)
                    after = os.fstat(fd)
                if (
                    len(raw) != before.st_size
                    or len(raw) > MAX_LOG_BYTES
                    or (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_nlink)
                    != (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_nlink)
                ):
                    raise ValueError(f"{name}: log changed during read")
                logs[name] = raw
            finally:
                os.close(fd)
    finally:
        os.close(root)
    return logs
