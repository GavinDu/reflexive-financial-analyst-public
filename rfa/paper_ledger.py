"""Offline RFA paper-ledger adapter; no broker writes or live permission."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from reflexive.research.paper_ledger import PaperLedger


_OPERATIONS = {"init", "stage", "fill", "cancel", "settle", "snapshot"}


def apply(doc: dict, *, db_path: str | Path, operation: str,
          payload_path: str | Path | None = None) -> dict:
    if operation not in _OPERATIONS:
        raise ValueError("unknown paper simulation ledger operation")
    if operation == "snapshot":
        if not Path(db_path).exists():
            raise ValueError("no paper ledger to inspect")
        payload = {}
    else:
        if payload_path is None:
            raise ValueError("ledger mutation requires an explicit JSON payload")
        payload = json.loads(Path(payload_path).read_text())
        if not isinstance(payload, dict):
            raise ValueError("ledger payload must be a JSON mapping")
    ledger = PaperLedger(db_path)
    try:
        applied = None
        if operation == "init":
            applied = ledger.initialize(
                cash=payload["cash"], positions=payload.get("positions"))
        elif operation == "stage":
            # This is SIMULATION staging, NOT permission to submit.
            applied = ledger.stage(payload)
        elif operation == "fill":
            applied = ledger.fill(
                fill_id=payload["fill_id"], order_id=payload["order_id"],
                quantity=payload["quantity"], price=payload["price"],
                observed_at=payload["observed_at"],
                settles_at=payload.get("settles_at"))
        elif operation == "cancel":
            applied = ledger.cancel(
                payload["order_id"], cancelled_at=payload["cancelled_at"])
        elif operation == "settle":
            applied = ledger.settle(asof=payload["asof"])
        result = ledger.snapshot()
    finally:
        ledger.close()
    out = deepcopy(doc)
    out["paper_ledger"] = {
        "status": "simulation_only", "operation": operation,
        "applied": applied, "state": result,
        "source": str(db_path),
        "promotion_authorized": False,
        "broker_execution_allowed": False,
        "limitations": [
            "Locally supplied fills are not authenticated broker observations.",
            "No actual broker, order placement or exchange API is present.",
            "Settlement events must be supplied by an independent calendar.",
            "Local SQLite is not externally attested immutable custody.",
        ],
    }
    return out
