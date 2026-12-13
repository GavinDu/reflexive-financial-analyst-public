"""Offline immutable-manifest and local audit adapter for RFA decisions."""
from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from reflexive.research.provenance import (
    AuditLog,
    build_manifest,
    git_revision,
    write_manifest,
)


def apply(doc: dict, *, files: dict[str, str | Path],
          manifest_dir: str | Path,
          audit_db: str | Path | None = None) -> dict:
    asof = doc.get("asof")
    if not asof:
        raise ValueError("manifest requires timezone-aware decision asof")
    root = Path(__file__).resolve().parents[1]
    manifest = build_manifest(
        decision_asof=str(asof), files=files,
        config={"policy": doc.get("policy") or {},
                "model": doc.get("model") or {},
                "research": doc.get("research") or {}},
        source_version=git_revision(root))
    path = write_manifest(manifest, manifest_dir)
    out = deepcopy(doc)
    out["run_manifest"] = {
        "status": "recorded_research_only",
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_path": str(path),
        "source_version": manifest["source_version"],
        "broker_execution_allowed": False,
    }
    if audit_db:
        encoded = json.dumps(doc, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()
        ledger = AuditLog(audit_db)
        try:
            event_hash = ledger.append("decision_manifest", {
                "manifest_sha256": manifest["manifest_sha256"],
                "document_sha256": sha256(encoded).hexdigest(),
                "gate": (doc.get("gate") or {}).get("reason_codes", []),
                "execution_gate": (doc.get("execution_gate") or {}).get("reason_codes", []),
            })
            status = ledger.verify()
        finally:
            ledger.close()
        out["run_manifest"]["audit_event_sha256"] = event_hash
        out["run_manifest"]["audit_status"] = status
    return out
