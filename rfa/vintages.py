"""Read-only point-in-time numeric vintage query façade for RFA."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from data_loader.vintages import VintageStore


def apply(doc: dict, *, db_path: str | Path,
          kind: str | None = None, series: str | None = None,
          source: str | None = None) -> dict:
    if not Path(db_path).is_file():
        raise ValueError("vintage store missing; refusing synthetic fallback")
    if not doc.get("asof"):
        raise ValueError("historical numeric vintage requires an explicit decision asof")
    db = VintageStore(db_path)
    try:
        result = db.asof(doc["asof"], kind=kind, series=series, source=source)
    finally:
        db.close()
    out = deepcopy(doc)
    out["vintages"] = {
        "status": "research_only",
        "snapshot": result,
        "provenance": str(db_path),
        "source_truth_attested": False,
        "promotion_authorized": False,
        "broker_execution_allowed": False,
    }
    return out
