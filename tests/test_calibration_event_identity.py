"""P37 principal quant challenge: statistical validity needs typed event identity."""

from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.probability_calibration import (
    chronological_calibration,
    rolling_origin_calibration,
)


def _records(n=320):
    start = datetime(2022, 1, 1, 12, tzinfo=UTC)
    return [
        {
            "issued_at": (start + timedelta(days=i)).isoformat(),
            "label_available_at": (start + timedelta(days=i, hours=12)).isoformat(),
            "score": float(3 if i % 2 else -3),
            "outcome": int(i % 2),
            "regime": "synthetic_control",
            "case_id": f"distinct-fixture-event-{i}",
        }
        for i in range(n)
    ]


def _rolling(rows):
    return rolling_origin_calibration(
        rows, min_train=80, test_size=20, min_folds=8, min_regime_n=20, n_boot=250
    )


def test_identifiable_synthetic_holdouts_retain_descriptive_skill():
    rows = _records()
    chrono = chronological_calibration(rows)
    rolling = _rolling(rows)
    assert chrono["calibration_eligible"] is True
    assert chrono["promotion_authorized"] is False
    assert rolling["calibration_eligible"] is True
    assert rolling["n_skipped_folds"] == 0
    assert rolling["n_unscored_forecasts"] == 0
    assert rolling["promotion_authorized"] is False
    assert rolling["broker_execution_allowed"] is False


def test_unidentified_duplicated_events_cannot_be_certified_independent():
    rows = _records()
    for row in rows:
        row.pop("case_id")
    chrono = chronological_calibration(rows)
    rolling = _rolling(rows)
    assert chrono["n_holdout"] > 80
    assert "missing_event_identity_for_independent_oos" in chrono["reason_codes"]
    assert chrono["calibration_eligible"] is False
    assert rolling["n_valid_folds"] >= 8
    assert "missing_event_identity_for_independent_oos" in rolling["reason_codes"]
    assert rolling["calibration_eligible"] is False
    assert rolling["broker_execution_allowed"] is False


def test_one_missing_event_identifier_blocks_aggregate_positive_screen():
    rows = _records()
    rows[31].pop("case_id")
    assert chronological_calibration(rows)["calibration_eligible"] is False
    assert _rolling(rows)["calibration_eligible"] is False


@pytest.mark.parametrize("value", [True, False, "3.0", [], {}, None])
def test_coercible_or_fake_numeric_forecast_score_rejected(value):
    rows = _records()
    rows[2]["score"] = value
    with pytest.raises(ValueError, match="forecast score"):
        chronological_calibration(rows)


@pytest.mark.parametrize("value", [True, False, "1", "0", [], None])
def test_coercible_or_boolean_outcome_label_rejected(value):
    rows = _records()
    rows[2]["outcome"] = value
    with pytest.raises(ValueError, match="outcome must be exactly binary"):
        rolling_origin_calibration(rows)


@pytest.mark.parametrize(
    "field,value",
    [
        ("regime", ""),
        ("regime", None),
        ("regime", {}),
        ("case_id", ""),
        ("case_id", None),
        ("case_id", True),
        ("case_id", []),
    ],
)
def test_invalid_event_or_regime_identity_rejected(field, value):
    rows = _records()
    rows[2][field] = value
    with pytest.raises(ValueError, match="regime|case_id"):
        chronological_calibration(rows)


def test_duplicate_event_ids_different_issuance_times_rejected():
    rows = _records()
    rows[200]["case_id"] = rows[12]["case_id"]
    with pytest.raises(ValueError, match="duplicate event case_id"):
        chronological_calibration(rows)
    with pytest.raises(ValueError, match="duplicate event case_id"):
        _rolling(rows)


def test_hindsight_marked_ledger_records_cannot_claim_positive_calibration():
    rows = _records()
    rows[19]["recorded_after_outcome"] = True
    with pytest.raises(ValueError, match="retrospective forecast evidence"):
        chronological_calibration(rows)
    with pytest.raises(ValueError, match="retrospective forecast evidence"):
        _rolling(rows)


@pytest.mark.parametrize("forged", ["true", 1, None, {}])
def test_untyped_hindsight_flags_cannot_bypass_the_calibration_boundary(forged):
    rows = _records()
    rows[19]["recorded_after_outcome"] = forged
    with pytest.raises(ValueError, match="strict boolean"):
        chronological_calibration(rows)
