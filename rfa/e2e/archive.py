"""Deterministic ZIP evidence archives with descriptor-relative filesystem checks."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST_NAME = "manifest.json"
MAX_FILES = 1000
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024
_FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _open_flags(*, directory: bool = False) -> int:
    required = ("O_NOFOLLOW", "O_CLOEXEC")
    if directory:
        required += ("O_DIRECTORY",)
    if any(not hasattr(os, flag) for flag in required):
        raise ValueError("platform lacks required no-follow filesystem primitives")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    if directory:
        flags |= os.O_DIRECTORY
    return flags


def _safe_regular_files(root: Path) -> list[tuple[str, bytes]]:
    """Read a tree without following path components or reopening checked paths."""
    try:
        root_fd = os.open(root, _open_flags(directory=True))
    except OSError as exc:
        raise ValueError("evidence root must be a real directory") from exc

    found: list[tuple[str, bytes]] = []
    total = 0

    def visit(directory_fd: int, prefix: str) -> None:
        nonlocal total
        for name in sorted(os.listdir(directory_fd)):
            if name in {"", ".", ".."} or "/" in name:
                raise ValueError("unsafe evidence path")
            relative = f"{prefix}/{name}" if prefix else name
            pure = PurePosixPath(relative)
            if pure.is_absolute() or ".." in pure.parts:
                raise ValueError("unsafe evidence path")
            try:
                before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            except OSError as exc:
                raise ValueError(f"evidence entry changed during inspection: {relative}") from exc

            if stat.S_ISLNK(before.st_mode):
                raise ValueError(f"symlink is not permitted: {relative}")
            if stat.S_ISDIR(before.st_mode):
                try:
                    child_fd = os.open(name, _open_flags(directory=True), dir_fd=directory_fd)
                except OSError as exc:
                    raise ValueError(f"directory is linked or changed: {relative}") from exc
                try:
                    opened = os.fstat(child_fd)
                    if (
                        not stat.S_ISDIR(opened.st_mode)
                        or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
                        or opened.st_nlink < 2
                    ):
                        raise ValueError(f"directory changed during inspection: {relative}")
                    visit(child_fd, relative)
                finally:
                    os.close(child_fd)
                continue

            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise ValueError(f"evidence entry is not an unlinked regular file: {relative}")
            if before.st_size > MAX_FILE_BYTES:
                raise ValueError(f"evidence file exceeds size limit: {relative}")

            try:
                file_fd = os.open(
                    name, _open_flags() | getattr(os, "O_NONBLOCK", 0),
                    dir_fd=directory_fd,
                )
            except OSError as exc:
                raise ValueError(f"evidence file is linked or changed: {relative}") from exc
            try:
                opened = os.fstat(file_fd)
                if (
                    not stat.S_ISREG(opened.st_mode)
                    or opened.st_nlink != 1
                    or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
                    or opened.st_size != before.st_size
                ):
                    raise ValueError(f"evidence file changed during inspection: {relative}")
                chunks: list[bytes] = []
                remaining = MAX_FILE_BYTES + 1
                while remaining:
                    chunk = os.read(file_fd, min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    remaining -= len(chunk)
                data = b"".join(chunks)
                after = os.fstat(file_fd)
                if (
                    len(data) != opened.st_size
                    or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
                    != (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns)
                ):
                    raise ValueError(f"evidence file changed while reading: {relative}")
            finally:
                os.close(file_fd)

            total += len(data)
            if total > MAX_TOTAL_BYTES:
                raise ValueError("evidence archive exceeds total size limit")
            found.append((relative, data))
            if len(found) > MAX_FILES:
                raise ValueError("evidence archive exceeds file-count limit")

    try:
        root_info = os.fstat(root_fd)
        if not stat.S_ISDIR(root_info.st_mode):
            raise ValueError("evidence root must be a real directory")
        visit(root_fd, "")
    finally:
        os.close(root_fd)
    found.sort(key=lambda item: item[0])
    return found


def create_archive(
    source_dir: str | Path,
    archive_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
    execution_files: tuple[str, ...] = (
        "execution.json",
        "run-receipt.json",
        "operations-run-bundle.json",
        "workflow-evidence.json",
        "workflow-receipt.json",
        "jobs.json",
        "qualification.json",
        "e2e-failure.json",
        "qualification-failure.json",
        "test-evidence/pytest-full-output.txt",
        "test-evidence/vectorbt-output.txt",
        "test-evidence/nautilus-output.txt",
        "test-evidence/cross-engine-output.txt",
        "test-evidence/quant-accounting-output.txt",
        "test-evidence/dependency-audit-output.txt",
    ),
) -> dict[str, str]:
    """Create a byte-stable ZIP and a stable digest excluding volatile receipts."""
    root = Path(source_dir)
    destination = Path(archive_path)
    if destination.resolve().is_relative_to(root.resolve()):
        raise ValueError("archive destination must be outside evidence source directory")
    entries = _safe_regular_files(root)
    if any(name == MANIFEST_NAME for name, _ in entries):
        raise ValueError("manifest.json is reserved for the archive writer")
    records = []
    stable_hash = hashlib.sha256()
    for name, data in entries:
        stable = name not in execution_files
        records.append(
            {"path": name, "size": len(data), "sha256": _sha256(data), "stable": stable}
        )
        if stable:
            stable_hash.update(name.encode("utf-8") + b"\0" + data + b"\0")
    manifest = {
        "schema": "rfa-e2e-archive/1",
        "metadata": metadata or {},
        "files": records,
        "stable_sha256": stable_hash.hexdigest(),
    }
    manifest_bytes = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_flags = _open_flags() | os.O_RDWR | os.O_CREAT | os.O_TRUNC
    try:
        output_fd = os.open(destination, output_flags, 0o600)
    except OSError as exc:
        raise ValueError("archive destination must not be linked or unsafe") from exc
    with os.fdopen(output_fd, "w+b") as output_stream:
        with zipfile.ZipFile(
            output_stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as archive:
            for name, data in entries:
                info = zipfile.ZipInfo(name, date_time=_FIXED_ZIP_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                archive.writestr(info, data)
            info = zipfile.ZipInfo(MANIFEST_NAME, date_time=_FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, manifest_bytes)
        output_stream.flush()
        output_stream.seek(0)
        archive_bytes = output_stream.read()
    return {
        "archive_sha256": _sha256(archive_bytes),
        "stable_sha256": manifest["stable_sha256"],
        "archive_path": str(destination),
    }


def verify_archive(
    archive_path: str | Path,
    *,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
) -> dict[str, Any]:
    """Verify complete membership, hashes, sizes, path safety and ZIP entry types."""
    path = Path(archive_path)
    try:
        archive_fd = os.open(path, _open_flags())
    except OSError as exc:
        raise ValueError("archive must be a regular, unlinked file") from exc
    with os.fdopen(archive_fd, "rb") as archive_stream:
        archive_info = os.fstat(archive_stream.fileno())
        if not stat.S_ISREG(archive_info.st_mode) or archive_info.st_nlink != 1:
            raise ValueError("archive must be a regular, unlinked file")
        if archive_info.st_size > max_total_bytes:
            raise ValueError("archive exceeds total size limit")
        with zipfile.ZipFile(archive_stream) as archive:
            infos = archive.infolist()
            names = [item.filename for item in infos]
            if len(names) != len(set(names)) or len(names) > MAX_FILES + 1:
                raise ValueError("duplicate or excessive archive entries")
            contents: dict[str, bytes] = {}
            total = 0
            for item in infos:
                pure = PurePosixPath(item.filename)
                mode = item.external_attr >> 16
                if (
                    pure.is_absolute()
                    or ".." in pure.parts
                    or not item.filename
                    or stat.S_ISLNK(mode)
                    or not stat.S_ISREG(mode)
                    or item.file_size > max_file_bytes
                ):
                    raise ValueError(f"unsafe archive member: {item.filename}")
                data = archive.read(item)
                if len(data) != item.file_size:
                    raise ValueError(f"truncated archive member: {item.filename}")
                total += len(data)
                if total > max_total_bytes:
                    raise ValueError("archive contents exceed total size limit")
                contents[item.filename] = data
    if MANIFEST_NAME not in contents:
        raise ValueError("archive manifest is missing")
    manifest = json.loads(contents.pop(MANIFEST_NAME))
    if manifest.get("schema") != "rfa-e2e-archive/1":
        raise ValueError("unsupported archive manifest")
    records = manifest.get("files")
    if not isinstance(records, list):
        raise TypeError("archive manifest file list must be a list")
    expected = {record.get("path"): record for record in records}
    if len(expected) != len(records) or set(expected) != set(contents):
        raise ValueError("archive has missing or unexpected files")
    stable_hash = hashlib.sha256()
    for name in sorted(contents):
        record = expected[name]
        data = contents[name]
        if record.get("size") != len(data) or record.get("sha256") != _sha256(data):
            raise ValueError(f"archive member integrity mismatch: {name}")
        if record.get("stable") is True:
            stable_hash.update(name.encode("utf-8") + b"\0" + data + b"\0")
    if stable_hash.hexdigest() != manifest.get("stable_sha256"):
        raise ValueError("canonical stable evidence digest mismatch")
    return {
        "verified": True,
        "file_count": len(contents),
        "stable_sha256": stable_hash.hexdigest(),
        "manifest": manifest,
    }
