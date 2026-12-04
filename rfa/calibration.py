"""Research-only RFA adapter to point-in-time forecast calibration."""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

from reflexive.research.forecast_ledger import ForecastEvidenceLedger
from reflexive.research.probability_calibration import (
    chronological_calibration,
    rolling_origin_calibration,
)


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict:
    """Reject last-key-wins substitution in an original forecast export."""
    values: dict = {}
    for key, value in pairs:
        if key in values:
            raise ValueError("duplicate calibration evidence JSON field")
        values[key] = value
    return values


def _invalid_json_constant(value: str) -> None:
    raise ValueError("nonfinite calibration evidence JSON literal")


def apply(doc: dict, *, forecasts: str | Path | None = None,
          ledger_db: str | Path | None = None,
          train_fraction: float = 0.7,
          min_train: int = 80, min_test: int = 40,
          rolling: bool = False, test_size: int = 20) -> dict:
    if not isinstance(doc, dict):
        raise TypeError("calibration requires an rfa/1 research document")
    if doc.get("schema") != "rfa/1":
        raise ValueError("calibration requires an rfa/1 research document")
    gate = doc.get("execution_gate", {})
    if not isinstance(gate, dict):
        raise TypeError("calibration requires a valid execution gate")
    for envelope in (doc, gate):
        for field in ("broker_execution_allowed", "promotion_authorized",
                      "paper_risk_on_allowed"):
            if field in envelope and envelope[field] is not False:
                raise ValueError("research calibration refuses executable permissions")
    if (type(rolling) is not bool or type(train_fraction) not in (int, float)
            or not 0.4 <= train_fraction <= 0.9
            or any(type(v) is not int for v in (min_train, min_test, test_size))
            or min_train < 20 or min_test < 1 or test_size < 5):
        raise ValueError("invalid calibration adapter configuration")
    if (forecasts is None) == (ledger_db is None):
        raise ValueError("choose exactly one of --forecasts or --ledger-db")
    cutoff = None
    if "asof" in doc:
        asof_raw = doc["asof"]
        if not isinstance(asof_raw, str) or not asof_raw.strip():
            raise ValueError("calibration asof requires a timezone-aware text timestamp")
        asof = datetime.fromisoformat(asof_raw)
        if asof.tzinfo is None:
            raise ValueError("calibration asof must carry an explicit timezone")
        cutoff = asof.astimezone(UTC)
    ledger_snapshot = None
    if ledger_db is not None:
        if cutoff is None:
            raise ValueError("calibration ledger requires explicit decision asof")
        if not Path(ledger_db).exists():
            raise ValueError("calibration ledger database is missing")
        ledger = ForecastEvidenceLedger(ledger_db)
        try:
            ledger_snapshot = ledger.calibration_records(doc["asof"])
        finally:
            ledger.close()
        rows = ledger_snapshot["records"]
    else:
        rows = json.loads(
            Path(forecasts).read_text(),
            object_pairs_hook=_unique_json_object,
            parse_constant=_invalid_json_constant)
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("forecasts JSON must be an array of observation records")
    # Historical scoring must not consume an outcome labeled after the
    # document's declared decision/evaluation time. Without this check the
    # CLI could write a retrospective calibrated report into an earlier run.
    if cutoff is not None:
        for row in rows:
            for field in ("issued_at", "label_available_at"):
                timestamp = datetime.fromisoformat(
                    str(row[field]))
                if timestamp.tzinfo is None or timestamp.astimezone(UTC) > cutoff:
                    raise ValueError("calibration contains future or timezone-unknown labels")
    if rolling:
        result = rolling_origin_calibration(
            rows, min_train=min_train, test_size=test_size,
            min_regime_n=min_test)
    else:
        result = chronological_calibration(
            rows, train_fraction=train_fraction,
            min_train=min_train, min_test=min_test)
    if ledger_snapshot is not None and ledger_snapshot["n_retrospective_forecasts"]:
        # Strong Brier skill from a retrospectively written "prediction"
        # does not establish original point-in-time predictive ability.
        result = dict(result)
        result["calibration_eligible"] = False
        if result.get("status") != "insufficient_evidence":
            result["status"] = "hindsight_contaminated"
        result["reason_codes"] = sorted(set(
            result.get("reason_codes", []) +
            ["forecast_first_recorded_after_outcome"]))
        result["promotion_authorized"] = False
        result["broker_execution_allowed"] = False
    out = deepcopy(doc)
    out["calibration"] = {"schema": "rfa/probability-calibration/1",
                          "status": "research_only",
                          "source": str(ledger_db if ledger_db is not None else forecasts),
                          "evidence_snapshot": ledger_snapshot,
                          "results": result,
                          "source_truth_attested": False,
                          "decision_eligible": False,
                          "promotion_authorized": False,
                          "paper_risk_on_allowed": False,
                          "broker_execution_allowed": False}
    return out
