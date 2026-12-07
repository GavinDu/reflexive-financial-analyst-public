"""Deterministic ZIP evidence archives with fail-closed filesystem checks."""

from __future__ import annotations

import hashlib
import json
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


def _safe_regular_files(root: Path) -> list[tuple[str, Path, bytes]]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("evidence root must be a real directory")
    found: list[tuple[str, Path, bytes]] = []
    total = 0
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(root).as_posix()
        pure = PurePosixPath(relative)
        if pure.is_absolute() or ".." in pure.parts or not relative:
            raise ValueError("unsafe evidence path")
        if path.is_symlink():
            raise ValueError(f"symlink is not permitted: {relative}")
        if path.is_dir():
            continue
        info = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(
                f"evidence entry is not an unlinked regular file: {relative}"
            )
        if info.st_size > MAX_FILE_BYTES:
            raise ValueError(f"evidence file exceeds size limit: {relative}")
        data = path.read_bytes()
        if len(data) != info.st_size:
            raise ValueError(f"evidence file changed while reading: {relative}")
        total += len(data)
        if total > MAX_TOTAL_BYTES:
            raise ValueError("evidence archive exceeds total size limit")
        found.append((relative, path, data))
        if len(found) > MAX_FILES:
            raise ValueError("evidence archive exceeds file-count limit")
    return found


def create_archive(
    source_dir: str | Path,
    archive_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
    execution_files: tuple[str, ...] = (
        "execution.json",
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
        raise ValueError(
            "archive destination must be outside evidence source directory"
        )
    entries = _safe_regular_files(root)
    if any(name == MANIFEST_NAME for name, _, _ in entries):
        raise ValueError("manifest.json is reserved for the archive writer")
    records = []
    stable_hash = hashlib.sha256()
    for name, _, data in entries:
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
    with zipfile.ZipFile(
        destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for name, _, data in entries:
            info = zipfile.ZipInfo(name, date_time=_FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, data)
        info = zipfile.ZipInfo(MANIFEST_NAME, date_time=_FIXED_ZIP_TIME)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        archive.writestr(info, manifest_bytes)
    archive_bytes = destination.read_bytes()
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
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("archive must be a regular, unlinked file")
    if path.stat().st_size > max_total_bytes:
        raise ValueError("archive exceeds total size limit")
    with zipfile.ZipFile(path) as archive:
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
