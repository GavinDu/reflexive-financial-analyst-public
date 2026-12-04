"""Governed *public* identity for deterministic local RFA research replays.

The returned digest describes declared, immutable local research inputs, NOT
market source truth, external custody, a human approval, or broker permission.
Plaintext secrets and raw (dictionary-attackable) secret hashes are excluded.
"""
from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from reflexive.research._clock_precision import require_microsecond_clock
from reflexive.research.artifact_inventory import freeze_inventory, verify_inventory

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
_SECRET_KEY = re.compile(r"(?:api[_-]?key|token|secret|password|credential|private[_-]?key|authorization|auth[_-]?key|bearer)", re.IGNORECASE)
_SECRET_VALUE = re.compile(r"(?:\bBearer\s+\S+|(?:sk-|ghp_|gho_|github_pat_)[A-Za-z0-9_-]{8,}|(?:api[_-]?key|password|token)\s*[=:]\s*\S+)", re.IGNORECASE)

_SPEC_KEYS = frozenset({
    "python_version", "code_commit", "dirty_tree_sha256",
    "dependency_lock_sha256", "model_fingerprints", "feature_fingerprints",
    "graph_fingerprints", "prompt_fingerprints",
    "scenario_policy_sha256", "calibration_policy_sha256",
    "stage_fingerprints", "source_revisions", "venue_calendars",
    "universe", "horizon_sessions", "seed", "fold", "decision_asof",
})
_SOURCE_KEYS = frozenset({"revision_id", "path", "sha256", "first_available_at"})
_CALENDAR_KEYS = frozenset({"version", "path", "sha256"})
_FOLD_KEYS = frozenset({"train_start", "train_end", "test_start",
                        "test_end", "purge_sessions"})
_MANIFEST_KEYS = frozenset({
    "schema", "spec", "artifacts", "public_config", "redacted_paths",
    "public_config_sha256", "replay_bundle_sha256",
    "secret_material_attested", "first_available_source_truth_attested",
    "new_risk_authorized", "broker_execution_allowed", "manifest_sha256",
})

MAX_PUBLIC_CONFIG_DEPTH = 64
MAX_PUBLIC_CONFIG_NODES = 20_000
MAX_PUBLIC_CONFIG_BYTES = 2 * 1024 * 1024
MAX_PUBLIC_CONFIG_KEY_LENGTH = 128


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return sha256(_canonical(value)).hexdigest()


def _string(value: Any, field: str) -> str:
    if (not isinstance(value, str) or not value.strip()
            or _SECRET_VALUE.search(value)
            or len(value) > 512):
        raise ValueError("invalid or unsafe public " + field)
    return value


def _sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError("invalid SHA-256 " + field)
    return value


def _utc(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError("missing offset-aware " + field)
    require_microsecond_clock(value)
    try:
        if "Z" in value[:-1]:
            raise ValueError("invalid ISO timestamp: embedded Z")
        timestamp = datetime.fromisoformat(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError("invalid " + field) from exc
    if timestamp.tzinfo is None:
        raise ValueError("timezone required for " + field)
    return timestamp.astimezone(UTC).isoformat()


def _public_config(value: Any) -> tuple[Any, list[str]]:
    """Project only bounded public values, never secret-bearing raw material."""
    paths: list[str] = []
    active: set[int] = set()
    count = 0

    def walk(node: Any, trail: tuple[str, ...], depth: int) -> Any:
        nonlocal count
        if depth > MAX_PUBLIC_CONFIG_DEPTH:
            raise ValueError("public config exceeds nesting depth limit")
        count += 1
        if count > MAX_PUBLIC_CONFIG_NODES:
            raise ValueError("public config exceeds node count limit")
        if isinstance(node, (dict, list)):
            # Shared acyclic objects are fine; only an ancestor cycle is unsafe.
            if id(node) in active:
                raise ValueError("cyclic public config object")
            active.add(id(node))
            try:
                if isinstance(node, dict):
                    if any(type(key) is not str or not key or not key.isprintable()
                           or len(key) > MAX_PUBLIC_CONFIG_KEY_LENGTH
                           for key in node):
                        raise ValueError("public config has invalid mapping key")
                    result = {}
                    for key in sorted(node):
                        new_path = (*trail, key)
                        if _SECRET_KEY.search(key):
                            paths.append("/".join(new_path))
                            result[key] = "<redacted>"
                        else:
                            result[key] = walk(node[key], new_path, depth + 1)
                    return result
                return [walk(x, (*trail, str(i)), depth + 1)
                        for i, x in enumerate(node)]
            finally:
                active.remove(id(node))
        if node is None or isinstance(node, (bool, int)):
            return node
        if isinstance(node, float):
            if not math.isfinite(node):
                raise ValueError("nonfinite public config")
            return node
        if isinstance(node, str):
            return _string(node, "config value")
        raise ValueError("invalid public config value type")

    if not isinstance(value, dict):
        raise TypeError("public config must be a mapping")
    view = walk(value, (), 0)
    try:
        rendered = _canonical(view)
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError("invalid public config canonical encoding") from exc
    if len(rendered) > MAX_PUBLIC_CONFIG_BYTES:
        raise ValueError("public config exceeds serialized byte limit")
    return view, sorted(paths)


def _identity_clock(value: Any, field: str) -> str:
    """Normalize private parser type failures to public manifest rejection."""
    try:
        return _utc(value, field)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


def _identity_config(value: Any) -> tuple[Any, list[str]]:
    """Keep invalid manifest/config inputs in the established ValueError API."""
    try:
        return _public_config(value)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


def _fingerprints(value: Any, field: str, *, required: bool) -> dict:
    if not isinstance(value, dict) or (required and not value):
        raise ValueError("missing " + field)
    parsed = {}
    for name, digest in value.items():
        parsed[_string(name, field + " key")] = _sha(digest, field)
    if len(parsed) != len(value):
        raise ValueError("duplicate " + field)
    return dict(sorted(parsed.items()))


def _validate_spec(spec: Any, inventory: dict) -> dict:
    if not isinstance(spec, dict) or set(spec) != _SPEC_KEYS:
        raise ValueError("missing or unknown governed run identity fields")
    copy = deepcopy(spec)
    if copy["python_version"] != "3.13.5":
        raise ValueError("only Python 3.13.5 run identity is supported")
    if (not isinstance(copy["code_commit"], str)
            or not _COMMIT.fullmatch(copy["code_commit"])):
        raise ValueError("invalid code commit SHA")
    for field in ("dirty_tree_sha256", "dependency_lock_sha256",
                  "scenario_policy_sha256", "calibration_policy_sha256"):
        _sha(copy[field], field)
    for field in ("model_fingerprints", "feature_fingerprints",
                  "graph_fingerprints", "prompt_fingerprints",
                  "stage_fingerprints"):
        copy[field] = _fingerprints(copy[field], field,
                                     required=field in (
                                         "model_fingerprints",
                                         "feature_fingerprints",
                                         "stage_fingerprints"))
    asof = _identity_clock(copy["decision_asof"], "decision_asof")
    copy["decision_asof"] = asof
    if (type(copy["horizon_sessions"]) is not int
            or not 1 <= copy["horizon_sessions"] <= 252):
        raise ValueError("invalid horizon sessions")
    if (type(copy["seed"]) is not int
            or not 0 <= copy["seed"] < 2**64):
        raise ValueError("invalid deterministic seed")
    universe = copy["universe"]
    if (not isinstance(universe, list) or not universe
            or any(not isinstance(x, str) or not x.strip()
                   or _SECRET_VALUE.search(x) for x in universe)
            or len(set(universe)) != len(universe)):
        raise ValueError("invalid or duplicate universe symbols")
    fold = copy["fold"]
    if not isinstance(fold, dict) or set(fold) != _FOLD_KEYS:
        raise ValueError("incomplete train/test fold contract")
    for key in ("train_start", "train_end", "test_start", "test_end"):
        fold[key] = _identity_clock(fold[key], key)
    if (type(fold["purge_sessions"]) is not int
            or not 0 <= fold["purge_sessions"] <= 252):
        raise ValueError("invalid purge sessions")
    if not (fold["train_start"] <= fold["train_end"]
            < fold["test_start"] <= fold["test_end"] <= asof):
        raise ValueError("lookahead or misordered train/test fold")
    # Every claimed input snapshot is tied to *actual inventoried local bytes*.
    receipts = copy["source_revisions"]
    if not isinstance(receipts, dict) or not receipts:
        raise ValueError("source revision receipts required")
    for source, receipt in receipts.items():
        _string(source, "source name")
        if not isinstance(receipt, dict) or set(receipt) != _SOURCE_KEYS:
            raise ValueError("incomplete source revision receipt")
        _string(receipt["revision_id"], "source revision identifier")
        path = _string(receipt["path"], "source artifact path")
        _sha(receipt["sha256"], "source SHA-256")
        if (path not in inventory["artifacts"]
                or receipt["sha256"] != inventory["artifacts"][path]["sha256"]):
            raise ValueError("source revision bytes not bound to inventory")
        receipt["first_available_at"] = _identity_clock(receipt["first_available_at"],
                                              "source first availability")
        if receipt["first_available_at"] > asof:
            raise ValueError("source first available after decision clock")
    calendars = copy["venue_calendars"]
    if not isinstance(calendars, dict) or not calendars:
        raise ValueError("venue calendar receipts required")
    for venue, receipt in calendars.items():
        _string(venue, "venue")
        if not isinstance(receipt, dict) or set(receipt) != _CALENDAR_KEYS:
            raise ValueError("incomplete calendar identity")
        _string(receipt["version"], "venue calendar version")
        path = _string(receipt["path"], "calendar artifact path")
        _sha(receipt["sha256"], "calendar SHA-256")
        if (path not in inventory["artifacts"]
                or receipt["sha256"] != inventory["artifacts"][path]["sha256"]):
            raise ValueError("calendar bytes not bound to inventory")
    return copy


def build_governed_run_identity(
    *, root: str | Path, names: list[str], spec: dict,
    config: dict, replay_bundle_sha256: str,
) -> dict:
    """Build a public, hash-pinned research identity with no secret values."""
    inventory = freeze_inventory(root, names)
    parsed = _validate_spec(spec, inventory)
    public, hidden_paths = _identity_config(config)
    result = {
        "schema": "rfa/governed-run-identity/1",
        "spec": parsed,
        "artifacts": inventory,
        "public_config": public,
        "redacted_paths": hidden_paths,
        "public_config_sha256": _digest(public),
        "replay_bundle_sha256": _sha(replay_bundle_sha256, "replay bundle receipt"),
        "secret_material_attested": False,
        "first_available_source_truth_attested": False,
        "new_risk_authorized": False,
        "broker_execution_allowed": False,
    }
    result["manifest_sha256"] = _digest(result)
    return result


def verify_governed_run_identity(
    *, root: str | Path, manifest: dict, expected_sha256: str,
) -> dict:
    """Verify against an *independently pinned* public digest, not self trust."""
    _sha(expected_sha256, "expected pinned manifest")
    if (not isinstance(manifest, dict) or set(manifest) != _MANIFEST_KEYS
            or manifest["schema"] != "rfa/governed-run-identity/1"):
        raise ValueError("unsupported or incomplete public run manifest")
    copy = deepcopy(manifest)
    recorded = copy.pop("manifest_sha256")
    if (recorded != expected_sha256 or _digest(copy) != expected_sha256):
        raise ValueError("public run identity digest mismatch")
    if (copy["secret_material_attested"] is not False
            or copy["first_available_source_truth_attested"] is not False
            or copy["broker_execution_allowed"] is not False
            or copy["new_risk_authorized"] is not False):
        raise ValueError("forged authority or custody claim")
    _sha(copy["replay_bundle_sha256"], "replay bundle receipt")
    public, hidden = _identity_config(copy["public_config"])
    if (public != copy["public_config"]
            or hidden != copy["redacted_paths"]
            or _digest(public) != copy["public_config_sha256"]):
        raise ValueError("public config leaked secrets or was changed")
    verify_inventory(root, copy["artifacts"])
    if _validate_spec(copy["spec"], copy["artifacts"]) != copy["spec"]:
        raise ValueError("noncanonical run identity")
    return {
        "verified_public_local_identity": True,
        "manifest_sha256": expected_sha256,
        "replay_bundle_sha256": copy["replay_bundle_sha256"],
        "source_truth_attested": False,
        "secret_material_attested": False,
        "broker_execution_allowed": False,
    }
