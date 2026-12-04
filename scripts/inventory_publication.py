"""Publish complete inventory bytes without replacing existing evidence.

Linux/POSIX only: the operator supplies a trusted, private evidence directory
on a filesystem supporting hard links and fsync. A crash before publication may
leave a private temporary file; a crash during linking may leave a second link
(which the receipt reader rejects). Never treat a file alone as proof of exit 0.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


MAX_BYTES = 4 * 1024 * 1024


def publish_inventory(output: Path, raw: bytes) -> None:
    """Sync private bytes, then publish by an exclusive same-directory link."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("inventory must contain 1 byte to 4 MiB")
    output = output.absolute()
    fd, name = tempfile.mkstemp(prefix=".rfa-inventory-", dir=output.parent)
    try:
        stream = os.fdopen(fd, "wb")
        fd = -1  # stream now owns the descriptor
        with stream:
            if stream.write(raw) != len(raw):
                raise OSError("short inventory write")
            stream.flush()
            os.fsync(stream.fileno())
        # Unlike replace/rename, link fails if the destination already exists,
        # including a symlink or a competing publisher's completed artifact.
        os.link(name, output, follow_symlinks=False)
    finally:
        try:
            if fd != -1:
                os.close(fd)
        finally:
            os.unlink(name)
    # Flush directory metadata after removing the private staging link.
    dir_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
