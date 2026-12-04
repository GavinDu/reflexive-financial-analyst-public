"""Strict offline import of provider-supplied bitemporal market/macro CSV.

This adapter never treats a file as vendor-attested merely because its
timestamps are syntactically valid. Ingest happens at the actual local clock,
not the event timestamps, and all rows commit together or not at all.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from data_loader.vintages import VintageStore


def apply(doc: dict, *, db_path: str | Path, provider_csv: str | Path) -> dict:
    db = VintageStore(db_path)
    try:
        report = db.import_csv(provider_csv)
    finally:
        db.close()
    out = deepcopy(doc)
    out["vintage_import"] = {
        **report,
        "schema": "rfa/vintage-import/1",
        "status": "raw_provider_export_recorded",
        "source_file": str(provider_csv),
        "store": str(db_path),
        "source_truth_attested": False,
        "production_pit_verified": False,
        "promotion_authorized": False,
        "broker_execution_allowed": False,
        "limitations": [
            "Input source/release/observation dates are user-supplied, not independently attested.",
            "Actual release calendars, legal access and corporate-action policies need vendor proof.",
            "Import time is the present process clock; a retrospective file cannot backdate availability.",
            "A file checksum is not protected external immutable custody.",
        ],
    }
    return out
