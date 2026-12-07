"""Shared bounded no-follow local *research* source reader.

Validates a local byte snapshot, not authenticated original vendor custody or
historical availability. Does not confer risk/broker authority.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path


def read_regular_source(path: str | Path, *, context: str, max_bytes: int) -> bytes:
    """Read only an unchanged single-link regular file; not source custody.

    O_NONBLOCK avoids waiting for a named pipe before its type is checked.
    O_NOFOLLOW protects the final path component; parent-directory symlink
    policy and original vendor timestamps are outside this local boundary.
    """
    if type(max_bytes) is not int or not 0 < max_bytes <= 8 * 1024 * 1024:
        raise ValueError("invalid bounded local source byte limit")
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_NONBLOCK"):
        raise ValueError(f"{context} safe source descriptor unsupported")
    source_path = os.fspath(path)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(source_path, flags)
    except OSError as exc:
        raise ValueError(f"{context} linked or unsafe source path") from exc
    try:
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise ValueError(f"{context} linked or non-regular source refused")
            if before.st_size < 0 or before.st_size > max_bytes:
                raise ValueError(f"{context} source exceeds bounded byte limit")
            chunks: list[bytes] = []
            remaining = max_bytes + 1
            while remaining > 0:
                chunk = os.read(fd, min(remaining, 1024 * 1024))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw = b"".join(chunks)
            after = os.fstat(fd)
            named = os.stat(source_path, follow_symlinks=False)
        except OSError as exc:
            raise ValueError(f"{context} unsafe source read") from exc
        if (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
            before.st_nlink,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
            after.st_nlink,
        ):
            raise ValueError(f"{context} source changed during read")
        if not stat.S_ISREG(named.st_mode) or (named.st_dev, named.st_ino) != (
            after.st_dev,
            after.st_ino,
        ):
            raise ValueError(f"{context} source changed during read")
        if len(raw) > max_bytes:
            raise ValueError(f"{context} source exceeds bounded byte limit")
        if len(raw) != after.st_size:
            raise ValueError(f"{context} source changed during read")
        return raw
    finally:
        os.close(fd)
