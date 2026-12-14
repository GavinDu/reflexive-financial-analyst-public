"""Content-addressed, local-only deterministic research fixture replay.

No vendor first-known, WORM custody, independent execution audit, or trading
permission is established here. Hashes bind the supplied *local bytes* only.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import datetime
from pathlib import Path, PurePosixPath


class ReplayError(ValueError):
    """Typed error with a stable, human-readable audit reason code."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {message}")


def _bad_constant(value: str) -> None:
    raise ReplayError("INVALID_JSON", "nonfinite JSON numeric data")


def _no_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ReplayError("INVALID_JSON", "duplicate manifest field")
        result[key] = value
    return result


def _canonical(payload: object) -> bytes:
    try:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ReplayError("INVALID_JSON", "manifest values must be finite JSON data") from exc


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _is_hash(s: object) -> bool:
    return type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _aware_iso(value: object) -> datetime:
    if type(value) is not str:
        raise ReplayError("INVALID_SPEC", "decision and split clocks require aware ISO strings")
    try:
        if "Z" in value[:-1]:
            raise ValueError("invalid ISO timestamp: embedded Z")
        instant = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ReplayError("INVALID_SPEC", "invalid source-clock date") from exc
    if instant.utcoffset() is None:
        raise ReplayError("INVALID_SPEC", "naive time is not decision availability")
    return instant


def _reject_secret_keys(value: object) -> None:
    # Sensitive plaintext belongs in private_metadata, which is excluded
    # from public receipts. Do not allow accidental credential serialization
    # through nested config/model/spec dictionaries.
    reserved = {"password", "passphrase", "secret", "credential", "api_key",
                "access_token", "refresh_token", "private_key", "token"}
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is str:
                name = key.lower().replace("-", "_")
                if name in reserved or any(name.endswith("_" + part) for part in reserved):
                    raise ReplayError("SECRET_IN_SPEC", "sensitive value must use redacted metadata")
            _reject_secret_keys(child)
    elif type(value) is list:
        for child in value:
            _reject_secret_keys(child)


def _validate_spec(spec: object) -> dict:
    required = {"code_commit", "dirty_tree_sha256", "config", "model",
                "source_revision_ids", "calendar", "seed", "train_test_split",
                "decision_asof"}
    if type(spec) is not dict or not required.issubset(spec):
        raise ReplayError("INVALID_SPEC", "missing code/config/model/source/calendar/split/decision")
    if (type(spec["code_commit"]) is not str or len(spec["code_commit"]) != 40
            or any(c not in "0123456789abcdef" for c in spec["code_commit"]) or
            not _is_hash(spec["dirty_tree_sha256"])):
        raise ReplayError("INVALID_SPEC", "missing exact code commit or dirty-tree digest")
    if (type(spec["config"]) is not dict or type(spec["model"]) is not dict
            or type(spec["source_revision_ids"]) is not dict
            or not spec["source_revision_ids"]
            or any(type(k) is not str or not k or type(v) is not str or not v
                   for k, v in spec["source_revision_ids"].items())
            or type(spec["calendar"]) is not str or not spec["calendar"]
            or type(spec["seed"]) is not int or spec["seed"] < 0):
        raise ReplayError("INVALID_SPEC", "untyped calendar, seed, source revision or config")
    _aware_iso(spec["decision_asof"])
    split = spec["train_test_split"]
    if type(split) is not dict or set(split) != {"train_end", "test_start", "test_end"}:
        raise ReplayError("INVALID_SPEC", "missing exact train/test fold split")
    train_end, test_start, test_end = (_aware_iso(split[field]) for field in
                                     ("train_end", "test_start", "test_end"))
    if train_end >= test_start or test_start > test_end or test_end > _aware_iso(spec["decision_asof"]):
        raise ReplayError("INVALID_SPEC", "train/test fold source clocks overlap or exceed decision")
    _reject_secret_keys(spec)
    _canonical(spec)
    return deepcopy(spec)


def _artifact_path(root: Path, relative: str) -> Path:
    if type(relative) is not str or not relative or "\\" in relative:
        raise ReplayError("INVALID_PATH", "artifact must be POSIX relative")
    rel = PurePosixPath(relative)
    if rel.is_absolute() or any(part in (".", "..", "") for part in relative.split("/")):
        raise ReplayError("INVALID_PATH", "artifact path traversal denied")
    candidate = root.joinpath(*rel.parts)
    # Reject symlinks at every source-path component; a directory escape may
    # otherwise make a local digest attest an arbitrary external resource.
    curr = root
    for part in rel.parts:
        curr = curr / part
        if curr.is_symlink():
            raise ReplayError("INVALID_PATH", "symlinked artifact source denied")
    if not candidate.is_file():
        raise ReplayError("MISSING_ARTIFACT", "required source file unavailable")
    return candidate


def _outputs(evaluator: Callable, spec: dict, inputs: dict[str, bytes]) -> tuple[dict, dict]:
    report, evidence = evaluator(deepcopy(spec), dict(inputs))
    if type(report) is not dict or type(evidence) is not dict:
        raise ReplayError("INVALID_OUTPUT", "evaluator must return report and evidence objects")
    _canonical(report)
    _canonical(evidence)
    return report, evidence


def _lineage_summary(lineage: object, artifact_digests: set[str]) -> dict:
    """Verify a provenance envelope (issue #33) whose output is a replayed artifact."""
    from data_loader.provenance_lineage import ProvenanceEnvelope

    try:
        envelope = ProvenanceEnvelope.model_validate(lineage)
    except (ValueError, TypeError) as exc:
        raise ReplayError("INVALID_LINEAGE", "provenance envelope does not verify") from exc
    if envelope.output_sha256 not in artifact_digests:
        raise ReplayError("LINEAGE_MISMATCH",
                          "lineage output is not one of the replayed artifacts")
    return envelope.public_summary()


def create_local_manifest(root: Path, spec: dict, artifacts: Mapping[str, str],
                          evaluator: Callable, *,
                          private_metadata: Mapping[str, str] | None = None,
                          lineage: object = None) -> Path:
    """Write canonical hash-bound fixture receipt; idempotent by content.

    The evaluator is trusted local code, not imported from untrusted manifests.
    
    private_metadata values are NOT placed in the manifest: only stable
    one-way public digests remain. Do not use low-entropy credentials here.

    ``lineage`` is an optional provenance envelope whose final output digest
    is the SHA-256 of one of the artifacts; its bounded public summary is
    bound into the receipt, so the run can be traced back to its sources.
    """
    root = Path(root).resolve(strict=True)
    typed = _validate_spec(spec)
    if (not isinstance(artifacts, Mapping) or not artifacts
            or any(type(k) is not str or not k or type(v) is not str
                   for k, v in artifacts.items())):
        raise ReplayError("INVALID_SPEC", "artifact roles require named source paths")
    sources = {}
    inputs = {}
    for role, relative in sorted(artifacts.items()):
        path = _artifact_path(root, relative)
        data = path.read_bytes()
        sources[role] = {"path": relative, "sha256": _sha(data), "bytes": len(data)}
        inputs[role] = data
    metadata = {}
    if private_metadata is not None:
        if not isinstance(private_metadata, Mapping) or any(
            type(k) is not str or not k or type(v) is not str for k, v in private_metadata.items()
        ):
            raise ReplayError("INVALID_SPEC", "private metadata must be named text")
        for name, value in private_metadata.items():
            metadata[name] = _sha(b"rfa-redacted-metadata-v1\0" + value.encode("utf-8"))
    report, evidence = _outputs(evaluator, typed, inputs)
    receipt = {"schema": "rfa/local-replay/v1", "spec": typed,
               "artifacts": sources, "private_sha256": metadata,
               "report_sha256": _sha(_canonical(report)),
               "evidence_sha256": _sha(_canonical(evidence)),
               "source_first_known_attested": False,
               "broker_execution_allowed": False}
    if lineage is not None:
        receipt["lineage"] = _lineage_summary(
            lineage, {record["sha256"] for record in sources.values()})
    receipt_id = _sha(_canonical(receipt))
    payload = {**receipt, "manifest_id": receipt_id}
    serialized = _canonical(payload) + b"\n"
    folder = root / "manifests"
    if folder.is_symlink():
        raise ReplayError("INVALID_PATH", "manifest output directory symlink forbidden")
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{receipt_id}.json"
    try:
        handle = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        if output.is_symlink() or output.read_bytes() != serialized:
            raise ReplayError("MANIFEST_CONFLICT", "stored receipt differs from expected hash")
    else:
        with os.fdopen(handle, "wb") as f:
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())
    return output


def replay_local_manifest(root: Path, manifest: Path, evaluator: Callable) -> dict:
    """Read and verify exact local inputs then reproduce report/evidence hashes."""
    root = Path(root).resolve(strict=True)
    manifest = Path(manifest)
    if (root / "manifests").is_symlink():
        raise ReplayError("INVALID_PATH", "symlinked run receipt directory forbidden")
    if manifest.is_symlink() or manifest.parent.resolve() != (root / "manifests").resolve():
        raise ReplayError("INVALID_PATH", "manifest must be a local receipt")
    try:
        raw = manifest.read_bytes()
    except FileNotFoundError as exc:
        raise ReplayError("MISSING_MANIFEST", "run receipt not found") from exc
    try:
        obj = json.loads(raw.decode("utf-8"), parse_constant=_bad_constant,
                         object_pairs_hook=_no_duplicate_pairs)
    except (UnicodeError, ValueError) as exc:
        if isinstance(exc, ReplayError):
            raise
        raise ReplayError("INVALID_JSON", "manifest JSON parse failure") from exc
    if (type(obj) is not dict or obj.get("schema") != "rfa/local-replay/v1"
            or not _is_hash(obj.get("manifest_id"))
            or not _is_hash(obj.get("report_sha256"))
            or not _is_hash(obj.get("evidence_sha256"))
            or obj.get("source_first_known_attested") is not False
            or obj.get("broker_execution_allowed") is not False):
        raise ReplayError("INVALID_MANIFEST", "untrusted or malformed run receipt")
    manifest_id = obj["manifest_id"]
    body = dict(obj)
    del body["manifest_id"]
    if (_sha(_canonical(body)) != manifest_id or manifest.name != f"{manifest_id}.json"
            or raw != _canonical(obj) + b"\n"):
        raise ReplayError("MANIFEST_TAMPERED", "run receipt hash or canonical bytes mismatch")
    typed = _validate_spec(obj.get("spec"))
    source_map = obj.get("artifacts")
    if type(source_map) is not dict or not source_map:
        raise ReplayError("INVALID_MANIFEST", "missing source artifact digest map")
    sources = {}
    for role, record in sorted(source_map.items()):
        if (type(role) is not str or not role or type(record) is not dict
                or set(record) != {"path", "sha256", "bytes"}
                or not _is_hash(record["sha256"])
                or type(record["bytes"]) is not int or record["bytes"] < 0):
            raise ReplayError("INVALID_MANIFEST", "malformed artifact receipt")
        path = _artifact_path(root, record["path"])
        data = path.read_bytes()
        if len(data) != record["bytes"] or _sha(data) != record["sha256"]:
            raise ReplayError("CORRUPT_ARTIFACT", "source bytes do not match recorded revision")
        sources[role] = data
    if "lineage" in obj:
        summary = obj["lineage"]
        if (type(summary) is not dict or not _is_hash(summary.get("lineage_sha256"))
                or summary.get("output_sha256")
                not in {record["sha256"] for record in source_map.values()}):
            raise ReplayError("INVALID_MANIFEST", "lineage summary does not bind an artifact")
    report, evidence = _outputs(evaluator, typed, sources)
    if _sha(_canonical(report)) != obj["report_sha256"]:
        raise ReplayError("REPORT_MISMATCH", "replayed report differs from committed evidence")
    if _sha(_canonical(evidence)) != obj["evidence_sha256"]:
        raise ReplayError("EVIDENCE_MISMATCH", "replayed evidence differs from source run")
    return {"manifest_id": manifest_id, "report": report, "evidence": evidence,
            "lineage": obj.get("lineage"), "reproduced": True, "broker_execution_allowed": False,
            "source_first_known_attested": False}
