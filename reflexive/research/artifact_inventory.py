"""Bounded, descriptor-relative byte inventory for deterministic local replay.

This checks local source bytes, not vendor first-known truth, receipt custody,
or whether downstream features actually consumed those bytes. All results are
research-only; no broker risk or execution authority is inferred.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from contextlib import ExitStack
from pathlib import Path
from typing import Any

MAX_ARTIFACTS = 256
MAX_ARTIFACT_PATH_BYTES = 512
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_TOTAL_ARTIFACT_BYTES = 512 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _name(name: object) -> str:
    if (type(name) is not str or not name or "\\" in name or name.startswith("/")
            or not all(part not in ("", ".", "..") and part.isprintable()
                       for part in name.split("/"))):
        raise ValueError("invalid manifest artifact path")
    try:
        size = len(name.encode("utf-8"))
    except UnicodeError as exc:
        raise ValueError("invalid manifest artifact path") from exc
    if size > MAX_ARTIFACT_PATH_BYTES:
        raise ValueError("invalid manifest artifact path: length limit")
    return name


def _inventory_names(names: object) -> list[str]:
    if not isinstance(names, list) or not names or len(names) > MAX_ARTIFACTS:
        raise ValueError("nonempty bounded artifact inventory required")
    checked = [_name(name) for name in names]
    if len(set(checked)) != len(checked):
        raise ValueError("nonempty unique artifact inventory required")
    return sorted(checked)


def _flags(*, directory: bool = False) -> int:
    # Do not quietly fall back to path-check-then-open on systems lacking
    # O_NOFOLLOW; that would reintroduce the symlink replacement race.
    nofollow = getattr(os, "O_NOFOLLOW", None)
    nonblock = getattr(os, "O_NONBLOCK", None)
    directory_flag = getattr(os, "O_DIRECTORY", None)
    if nofollow is None or nonblock is None or directory_flag is None:
        raise RuntimeError("safe no-follow artifact descriptor support required")
    return (os.O_RDONLY | nofollow |
            (directory_flag if directory else nonblock))


def _read_receipt(root_fd: int, name: str) -> dict[str, Any]:
    parts = name.split("/")
    try:
        with ExitStack() as resources:
            directory_fd = os.dup(root_fd)
            resources.callback(os.close, directory_fd)
            for segment in parts[:-1]:
                next_fd = os.open(segment, _flags(directory=True),
                                  dir_fd=directory_fd)
                resources.callback(os.close, next_fd)
                directory_fd = next_fd
            file_fd = os.open(parts[-1], _flags(), dir_fd=directory_fd)
            resources.callback(os.close, file_fd)
            original = os.fstat(file_fd)
            if not stat.S_ISREG(original.st_mode):
                raise ValueError("nonregular artifact source is forbidden")
            if original.st_size > MAX_ARTIFACT_BYTES:
                raise ValueError("artifact exceeds per-file byte limit")
            digest = hashlib.sha256()
            length = 0
            while True:
                chunk = os.read(file_fd, _CHUNK_BYTES)
                if not chunk:
                    break
                length += len(chunk)
                if length > MAX_ARTIFACT_BYTES:
                    raise ValueError("artifact exceeds per-file byte limit")
                digest.update(chunk)
            final = os.fstat(file_fd)
            signature = lambda item: (
                item.st_dev, item.st_ino, item.st_size,
                item.st_mtime_ns, item.st_ctime_ns)
            if length != original.st_size or signature(original) != signature(final):
                raise ValueError("artifact changed during descriptor read")
            return {"sha256": digest.hexdigest(), "size_bytes": length}
    except OSError as exc:
        raise ValueError("missing, symlinked or nonregular artifact") from exc


def freeze_inventory(root: str | Path, names: list[str]) -> dict[str, Any]:
    """Record exact regular-file bytes with bounded no-follow descriptor reads."""
    checked = _inventory_names(names)
    if Path(root).is_symlink():
        raise ValueError("symlinked artifact root forbidden")
    try:
        with ExitStack() as resources:
            root_fd = os.open(root, _flags(directory=True))
            resources.callback(os.close, root_fd)
            if not stat.S_ISDIR(os.fstat(root_fd).st_mode):
                raise ValueError("artifact root must be a directory")
            artifacts = {}
            total = 0
            for name in checked:
                receipt = _read_receipt(root_fd, name)
                total += receipt["size_bytes"]
                if total > MAX_TOTAL_ARTIFACT_BYTES:
                    raise ValueError("artifact inventory exceeds total byte limit")
                artifacts[name] = receipt
    except OSError as exc:
        raise ValueError("missing, symlinked or nonregular artifact root") from exc
    payload = json.dumps(artifacts, sort_keys=True, separators=(",", ":")).encode()
    return {"schema": "rfa/artifact-inventory/1", "artifacts": artifacts,
            "inventory_sha256": _sha(payload)}


def _artifact_entries(entries: object) -> dict:
    """Validate the type of the inventory mapping before inspecting receipts."""
    if not isinstance(entries, dict):
        raise TypeError("invalid artifact inventory mapping")
    return entries


def verify_inventory(root: str | Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if (not isinstance(manifest, dict)
            or set(manifest) != {"schema", "artifacts", "inventory_sha256"}
            or manifest["schema"] != "rfa/artifact-inventory/1"):
        raise ValueError("invalid artifact manifest schema")
    try:
        entries = _artifact_entries(manifest["artifacts"])
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
    names = _inventory_names(list(entries))
    total = 0
    for name in names:
        value = entries[name]
        if (not isinstance(value, dict) or set(value) != {"sha256", "size_bytes"}
                or not isinstance(value["sha256"], str)
                or len(value["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in value["sha256"])
                or type(value["size_bytes"]) is not int
                or not 0 <= value["size_bytes"] <= MAX_ARTIFACT_BYTES):
            raise ValueError("invalid artifact receipt")
        total += value["size_bytes"]
        if total > MAX_TOTAL_ARTIFACT_BYTES:
            raise ValueError("artifact inventory exceeds total byte limit")
    expected = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    if _sha(expected) != manifest.get("inventory_sha256"):
        raise ValueError("artifact inventory digest mismatch")
    observed = freeze_inventory(root, names)
    if observed != manifest:
        raise ValueError("artifact content mismatch")
    return {"verified": True, "inventory_sha256": observed["inventory_sha256"],
            "broker_execution_allowed": False}
