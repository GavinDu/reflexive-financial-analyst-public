"""Content-addressed deterministic LOCAL replay for safe RFA research stages.

The replay engine supports only allowlisted, pure, no-network RFA stages.
It bundles an input document and optional binary data files, records stage
digests, and rejects changed code/dependencies/attachments on verification.

Local hashes are NOT an external signature or WORM archive. The expected
manifest SHA-256 must come from a separately pinned source. A replay proves
reproducibility of *this* pipeline, not that market data were genuinely PIT.
"""

from __future__ import annotations

import json
import os
import platform
import re
import stat
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module, metadata
from pathlib import Path

from reflexive.research.provenance import git_revision

_ALLOWED_STEPS: dict[str, str] = {
    "constrain": "rfa.constrain",
    "gate": "rfa.gate",
    "execution_gate": "rfa.execution_gate",
    "brief": "rfa.brief",
}
_MAX_INPUT_BYTES = 128 * 1024 * 1024
_MAX_ATTACHMENTS = 32


def _encoded(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf8")


def _sha(value: bytes) -> str:
    return sha256(value).hexdigest()


def _utc(value: str) -> str:
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None:
        raise ValueError("replay decision asof must specify a UTC offset")
    return timestamp.astimezone(UTC).isoformat()


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def _runtime() -> dict:
    versions = {}
    for library in ("numpy", "scipy", "pandas", "cvxpy", "pydantic"):
        try:
            versions[library] = metadata.version(library)
        except metadata.PackageNotFoundError:
            versions[library] = None
    revision = git_revision(_root())
    files = {
        str(file.relative_to(_root())): _sha(file.read_bytes())
        for package in ("rfa", "rfa_core", "reflexive", "data_loader")
        for file in sorted((_root() / package).rglob("*.py"))
    }
    return {
        "python": platform.python_version(),
        "packages": versions,
        "repository_commit": revision.get("commit"),
        "source_tree_sha256": _sha(_encoded(files)),
    }


def _steps(steps: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    if (
        not steps
        or len(set(steps)) != len(steps)
        or any(step not in _ALLOWED_STEPS for step in steps)
    ):
        raise ValueError(
            "only distinct, allowlisted deterministic steps can be replayed"
        )
    return tuple(steps)


def _reject_replay_authority(doc: dict) -> None:
    """An immutable replay must not attest caller-forged executable authority.

    This is a syntactic deny check, NOT confirmation of any owner/custodian.
    """
    surfaces = (
        (
            doc,
            (
                "act",
                "broker_execution_allowed",
                "new_risk_authorized",
                "order_submission_authorized",
                "tool_execution_allowed",
            ),
        ),
        (doc.get("gate"), ("act", "broker_execution_allowed", "new_risk_authorized")),
        (
            doc.get("execution_gate"),
            (
                "broker_execution_allowed",
                "new_risk_authorized",
                "order_submission_authorized",
            ),
        ),
        (
            doc.get("order_plan"),
            (
                "broker_execution_allowed",
                "new_risk_authorized",
                "order_submission_authorized",
            ),
        ),
    )
    for node, keys in surfaces:
        if node is None:
            continue
        if not isinstance(node, dict):
            raise TypeError("replay authority object must be a mapping")
        for key in keys:
            if key in node and node[key] is not False:
                raise ValueError(
                    "live broker permission is not a replayable capability"
                )


def run_pipeline(
    doc: dict, steps: list[str] | tuple[str, ...]
) -> tuple[dict, list[dict]]:
    """Run recorded pure transforms; never call a broker or network loader."""
    _steps(steps)
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != "rfa/1"
        or not isinstance(doc.get("asof"), str)
    ):
        raise ValueError("replay requires an rfa/1 document with decision asof")
    _utc(doc["asof"])
    _reject_replay_authority(doc)
    result = deepcopy(doc)
    stages = []
    for name in steps:
        fn = import_module(_ALLOWED_STEPS[name]).apply
        result = fn(result)
        if not isinstance(result, dict) or result.get("schema") != "rfa/1":
            raise ValueError("pipeline stage violated RFA document contract")
        _reject_replay_authority(result)
        stages.append({"name": name, "sha256": _sha(_encoded(result))})
    return result, stages


def _archive_directory(path: Path) -> int:
    """Open one directory without following its final symlink."""
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise ValueError("no-follow replay archive operations unavailable")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ValueError("linked or missing replay archive directory") from exc
    if not stat.S_ISDIR(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("invalid replay archive directory")
    return fd


def _child_directory(parent_fd: int, name: str) -> int:
    if name in ("", ".", "..") or "/" in name:
        raise ValueError("invalid replay archive child directory")
    try:
        fd = os.open(
            name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd
        )
    except OSError as exc:
        raise ValueError("linked or missing replay archive directory") from exc
    return fd


def _archive_bytes(dir_fd: int, name: str) -> bytes:
    """Read/hash from one verified regular inode, no path re-resolution."""
    if name in ("", ".", "..") or "/" in name:
        raise ValueError("invalid replay artifact name")
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError as exc:
        raise ValueError("linked or missing replay archive artifact") from exc
    try:
        first = os.fstat(fd)
        if (
            not stat.S_ISREG(first.st_mode)
            or first.st_nlink != 1
            or first.st_size > _MAX_INPUT_BYTES
        ):
            raise ValueError("linked or oversized replay archive artifact")
        with os.fdopen(fd, "rb", closefd=False) as source:
            body = source.read(_MAX_INPUT_BYTES + 1)
        last = os.fstat(fd)
        if (
            len(body) > _MAX_INPUT_BYTES
            or (
                first.st_dev,
                first.st_ino,
                first.st_size,
                first.st_mtime_ns,
                first.st_ctime_ns,
            )
            != (
                last.st_dev,
                last.st_ino,
                last.st_size,
                last.st_mtime_ns,
                last.st_ctime_ns,
            )
            or len(body) != last.st_size
        ):
            raise ValueError("replay archive artifact changed during read")
        return body
    finally:
        os.close(fd)


def _archive_file(path: Path) -> None:
    """Validate a local file via the same descriptor used to read it."""
    folder_fd = _archive_directory(path.parent)
    try:
        _archive_bytes(folder_fd, path.name)
    finally:
        os.close(folder_fd)


def _read_archive_snapshot(folder: Path, expected_sha256: str) -> tuple:
    """Pin directory inodes, then read a closed replay snapshot by FD."""
    if folder.name != expected_sha256:
        raise ValueError("noncanonical replay archive directory")
    parent_fd = _archive_directory(folder.parent)
    try:
        folder_fd = _child_directory(parent_fd, folder.name)
        try:
            manifest = _archive_bytes(folder_fd, "manifest.json")
            raw_input = _archive_bytes(folder_fd, "input.json")
            raw_output = _archive_bytes(folder_fd, "output.json")
            parsed = json.loads(manifest)
            if not isinstance(parsed, dict):
                raise TypeError("invalid replay manifest document")
            inventory = parsed.get("attachments")
            if (
                not isinstance(inventory, dict)
                or len(inventory) > _MAX_ATTACHMENTS
                or any(not isinstance(k, str) or not k for k in inventory)
            ):
                raise ValueError("invalid replay archive attachment inventory")
            blobs: dict[str, bytes] = {}
            names = set()
            for digest in inventory.values():
                if not isinstance(digest, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", digest
                ):
                    raise ValueError("invalid recorded attachment digest")
                names.add(digest + ".bin")
            expected_root = {"manifest.json", "input.json", "output.json"}
            if names:
                expected_root.add("files")
                files_fd = _child_directory(folder_fd, "files")
                try:
                    if set(os.listdir(files_fd)) != names:
                        raise ValueError("unexpected replay archive file inventory")
                    for name in names:
                        blobs[name] = _archive_bytes(files_fd, name)
                finally:
                    os.close(files_fd)
            if set(os.listdir(folder_fd)) != expected_root:
                raise ValueError("unexpected replay archive file inventory")
            return manifest, raw_input, raw_output, blobs
        finally:
            os.close(folder_fd)
    finally:
        os.close(parent_fd)


def _write_unchanged(path: Path, body: bytes) -> None:
    # A pre-existing symlink folder or file can bypass the content-addressed
    # archive and unexpectedly read/write outside the requested location.
    if path.parent.is_symlink() or path.parent.parent.is_symlink():
        raise ValueError("linked replay archive directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("linked replay archive artifact")
    directory_fd = _archive_directory(path.parent)
    try:
        try:
            fd = os.open(
                path.name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory_fd,
            )
        except FileExistsError:
            if _archive_bytes(directory_fd, path.name) != body:
                raise ValueError("immutable replay artifact changed")
        else:
            with os.fdopen(fd, "wb") as stream:
                stream.write(body)
            if _archive_bytes(directory_fd, path.name) != body:
                raise ValueError("immutable replay artifact changed")
    finally:
        os.close(directory_fd)


def record_bundle(
    doc: dict,
    *,
    directory: str | Path,
    steps: list[str] | tuple[str, ...],
    attachments: dict[str, str | Path] | None = None,
) -> dict:
    """Record a deterministic replay archive; no live or paper order action."""
    steps = _steps(steps)
    result, stage_hashes = run_pipeline(doc, steps)
    raw_input, raw_output = _encoded(doc), _encoded(result)
    if max(len(raw_input), len(raw_output)) > _MAX_INPUT_BYTES:
        raise ValueError("replay document too large to archive safely")
    attachment_blobs = {}
    if not isinstance(attachments, (dict, type(None))):
        raise TypeError("replay attachments must be a named inventory")
    if len(attachments or {}) > _MAX_ATTACHMENTS:
        raise ValueError("too many replay source attachments")
    total_bytes = 0
    for name, path in sorted((attachments or {}).items()):
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name)
            or ".." in name
        ):
            raise ValueError("invalid replay attachment label")
        file = Path(path)
        # The previous path-check-then-read_bytes sequence allowed a source
        # inode or symlink to change between validation and archive hashing.
        # Reuse the same bounded, no-follow, nonblocking regular FD reader
        # already required for replay verification.
        if file.parent.is_symlink():
            raise ValueError("linked replay source directory")
        source_fd = _archive_directory(file.parent)
        try:
            blob = _archive_bytes(source_fd, file.name)
        finally:
            os.close(source_fd)
        total_bytes += len(blob)
        if total_bytes > _MAX_INPUT_BYTES:
            raise ValueError("replay source attachments exceed archive budget")
        attachment_blobs[name] = blob
    # An independent source file that is never named by the decision is
    # cosmetic archive content, NOT proof of the decision's provenance.
    # Require a predeclared digest of each source in the exact input doc.
    receipt_map = doc.get("replay_source_receipts", {})
    hashes = {name: _sha(body) for name, body in attachment_blobs.items()}
    if not isinstance(receipt_map, dict) or receipt_map != hashes:
        raise ValueError("decision-attached source receipts must exactly match files")
    pinned = {
        "schema": "rfa/replay-bundle/2",
        "decision_asof": _utc(doc["asof"]),
        "steps": list(steps),
        "input_sha256": _sha(raw_input),
        "output_sha256": _sha(raw_output),
        "stage_hashes": stage_hashes,
        "attachments": hashes,
        "decision_source_binding": (
            "self_declared_source_digest_match_only"
            if hashes
            else "no_external_source_attached"
        ),
        "runtime": _runtime(),
        "scope": "deterministic_research_stages_only",
        "market_source_truth_attested": False,
        "broker_execution_allowed": False,
    }
    digest = _sha(_encoded(pinned))
    manifest = {**pinned, "manifest_sha256": digest}
    root = Path(directory)
    if root.is_symlink():
        raise ValueError("linked replay archive directory")
    folder = root / digest
    _write_unchanged(folder / "input.json", raw_input)
    _write_unchanged(folder / "output.json", raw_output)
    for body in attachment_blobs.values():
        _write_unchanged(folder / "files" / (_sha(body) + ".bin"), body)
    _write_unchanged(folder / "manifest.json", _encoded(manifest))
    return {
        "status": "research_bundle_recorded",
        "manifest_sha256": digest,
        "bundle_path": str(folder),
        "n_steps": len(steps),
        "n_attachments": len(attachment_blobs),
        "broker_execution_allowed": False,
    }


def verify_bundle(bundle_path: str | Path, *, expected_sha256: str) -> dict:
    """Run again and byte-compare stage/output artifacts against external hash."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("expected replay SHA-256 must be externally pinned")
    folder = Path(bundle_path)
    (manifest_bytes, raw_input, raw_output, archived_blobs) = _read_archive_snapshot(
        folder, expected_sha256
    )
    manifest = json.loads(manifest_bytes)
    recorded = manifest.pop("manifest_sha256", None)
    if recorded != expected_sha256 or _sha(_encoded(manifest)) != expected_sha256:
        raise ValueError("replay manifest changed or is not externally pinned")
    if manifest["schema"] != "rfa/replay-bundle/2":
        raise ValueError("unbound or unsupported replay manifest format")
    if manifest["runtime"] != _runtime():
        raise ValueError("source implementation or runtime versions changed")
    if (
        _sha(raw_input) != manifest["input_sha256"]
        or _sha(raw_output) != manifest["output_sha256"]
    ):
        raise ValueError("recorded replay input or output was changed")
    attachments = manifest["attachments"]
    for digest in attachments.values():
        if _sha(archived_blobs[digest + ".bin"]) != digest:
            raise ValueError("archived point-in-time replay input changed")
    doc = json.loads(raw_input)
    # A historical bundle without source-to-input linkage cannot be used
    # to claim full source reconstruction. The SHA of each archived file
    # must already exist in the actual input document of this decision.
    if (
        not isinstance(doc, dict)
        or doc.get("replay_source_receipts", {}) != manifest["attachments"]
        or manifest["decision_source_binding"]
        != (
            "self_declared_source_digest_match_only"
            if manifest["attachments"]
            else "no_external_source_attached"
        )
    ):
        raise ValueError("replay source attachment binding mismatch")
    output, stages = run_pipeline(doc, manifest["steps"])
    if stages != manifest["stage_hashes"] or _encoded(output) != raw_output:
        raise ValueError("replayed pipeline decision diverged from recorded output")
    return {
        "status": "verified_deterministic_local_replay",
        "manifest_sha256": expected_sha256,
        "steps": stages,
        "n_attachments": len(manifest["attachments"]),
        "decision_source_binding_verified": True,
        "source_bytes_used_in_calculation_attested": False,
        "externally_attested": False,
        "market_source_truth_attested": False,
        "broker_execution_allowed": False,
    }
