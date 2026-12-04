"""Read-only RFA façade for the canonical research candidate registry."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from reflexive.research.registry import Registry


def apply(doc: dict, *, registry_root: str | Path = "research",
          candidate_id: str | None = None) -> dict:
    registry = Registry(registry_root)
    result: dict = {
        "schema": "rfa/research-registry/1",
        "status": "research_only",
        "trial_count": registry.trial_count(),
        "promotion_authorized": False,
        "broker_execution_allowed": False,
    }
    if candidate_id is None:
        result["candidates"] = [asdict(c) for c in registry.list()]
    else:
        candidate = registry.get(candidate_id)
        result["candidate"] = asdict(candidate)
        if candidate.report_path:
            report_dir = (registry.root / "reports").resolve()
            path = Path(candidate.report_path).resolve()
            if path.parent != report_dir:
                raise ValueError("candidate report must remain within registry reports")
            body = path.read_bytes()
            recorded = candidate.report_sha256
            if not recorded or sha256(body).hexdigest() != recorded:
                raise ValueError("candidate research report has missing or changed integrity hash")
            report = json.loads(body)
            if report.get("candidate_id") != candidate.id:
                raise ValueError("research report does not match candidate")
            result["report"] = report
    out = deepcopy(doc)
    out["research"] = result
    return out
