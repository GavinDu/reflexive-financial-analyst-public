"""Strict content-addressed artifact inventory for reproducible local replay.

Verifies exact recorded bytes, not semantic correctness or historical truth.
Never follows symlinks or trusts path traversal supplied by a manifest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _path(root: Path, name: str) -> Path:
    if (not isinstance(name, str) or not name or name.startswith("/")
            or "\\" in name or any(p in ("", ".", "..") for p in name.split("/"))):
        raise ValueError("invalid manifest artifact path")
    candidate = root / name
    if any(part.is_symlink() for part in (candidate, *candidate.parents)
           if part != root and root in part.parents):
        raise ValueError("symlinked artifact path forbidden")
    if not candidate.is_file() or candidate.is_symlink():
        raise ValueError("missing or nonregular artifact")
    return candidate


def freeze_inventory(root: str | Path, names: list[str]) -> dict[str, Any]:
    # Reject a replaced source root rather than silently following a link
    # to another tree and treating its bytes as the requested evidence.
    if Path(root).is_symlink():
        raise ValueError("symlinked artifact root forbidden")
    base = Path(root).resolve(strict=True)
    if not isinstance(names, list) or not names or len(names) != len(set(names)):
        raise ValueError("nonempty unique artifact inventory required")
    artifacts = {}
    for name in sorted(names):
        body = _path(base, name).read_bytes()
        artifacts[name] = {"sha256": _sha(body), "size_bytes": len(body)}
    payload = json.dumps(artifacts, sort_keys=True, separators=(",", ":")).encode()
    return {"schema": "rfa/artifact-inventory/1", "artifacts": artifacts,
            "inventory_sha256": _sha(payload)}


def verify_inventory(root: str | Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(manifest, dict) or manifest.get("schema") != "rfa/artifact-inventory/1":
        raise ValueError("invalid artifact manifest schema")
    entries = manifest.get("artifacts")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("empty artifact manifest")
    if any(not isinstance(v, dict) or set(v) != {"sha256", "size_bytes"}
           or not isinstance(v["sha256"], str) or len(v["sha256"]) != 64
           or any(c not in "0123456789abcdef" for c in v["sha256"])
           or not isinstance(v["size_bytes"], int) or isinstance(v["size_bytes"], bool)
           or v["size_bytes"] < 0 for v in entries.values()):
        raise ValueError("invalid artifact receipt")
    expected = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    if _sha(expected) != manifest.get("inventory_sha256"):
        raise ValueError("artifact inventory digest mismatch")
    observed = freeze_inventory(root, list(entries))
    if observed != manifest:
        raise ValueError("artifact content mismatch")
    return {"verified": True, "inventory_sha256": observed["inventory_sha256"],
            "broker_execution_allowed": False}
