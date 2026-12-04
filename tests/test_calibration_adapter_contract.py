"""P47 skeptic challenge: calibration evidence must not be JSON-key substituted."""
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from rfa.calibration import apply

ROOT = Path(__file__).resolve().parents[1]


def rows(n=150):
    epoch = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return [{
        "issued_at": (epoch + timedelta(days=i)).isoformat(),
        "label_available_at": (
            epoch + timedelta(days=i, hours=12)).isoformat(),
        "case_id": f"independent-event-{i}", "score": 3.0 if i % 2 else -3.0,
        "outcome": i % 2, "regime": "synthetic-only",
    } for i in range(n)]


def forecast_file(tmp_path, text=None):
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps(rows()) if text is None else text)
    return path


def test_regular_observations_remain_descriptive_not_authority(tmp_path):
    path = forecast_file(tmp_path)
    out = apply({"schema": "rfa/1"}, forecasts=path)["calibration"]
    assert out["results"]["n"] == 150
    assert out["status"] == "research_only"
    assert out["source_truth_attested"] is False
    assert out["decision_eligible"] is False
    assert out["paper_risk_on_allowed"] is False
    assert out["broker_execution_allowed"] is False


@pytest.mark.parametrize("duplicate", [
    '{"score":1.0,"score":-1.0}',
    '{"outcome":0,"outcome":1}',
    '{"issued_at":"2024-01-01T00:00:00Z","issued_at":"2027-01-01T00:00:00Z"}',
])
def test_ambiguous_original_forecast_json_rejected(tmp_path, duplicate):
    path = forecast_file(tmp_path, "[" + duplicate + "]")
    with pytest.raises(ValueError, match="duplicate calibration evidence JSON"):
        apply({"schema": "rfa/1"}, forecasts=path)


@pytest.mark.parametrize("invalid_constant", ["NaN", "Infinity", "-Infinity"])
def test_nonstandard_nonfinite_source_json_literal_rejected(tmp_path, invalid_constant):
    path = forecast_file(tmp_path, '[{"score":' + invalid_constant + "}]")
    with pytest.raises(ValueError, match="nonfinite calibration evidence JSON"):
        apply({"schema": "rfa/1"}, forecasts=path)


@pytest.mark.parametrize("doc", [
    {"schema": "untrusted/2"},
    {"schema": "rfa/1", "broker_execution_allowed": True},
    {"schema": "rfa/1", "promotion_authorized": 1},
    {"schema": "rfa/1", "paper_risk_on_allowed": "yes"},
    {"schema": "rfa/1", "execution_gate": {"broker_execution_allowed": True}},
    {"schema": "rfa/1", "execution_gate": None},
    {"schema": "rfa/1", "asof": False},
    {"schema": "rfa/1", "asof": ""},
    {"schema": "rfa/1", "asof": "2026-11-01T14:00:00"},
])
def test_research_adapter_does_not_accept_forged_permissions_or_time(tmp_path, doc):
    path = forecast_file(tmp_path)
    with pytest.raises((ValueError, TypeError)):
        apply(doc, forecasts=path)


@pytest.mark.parametrize("kwargs", [
    {"rolling": "false"}, {"rolling": 0},
    {"train_fraction": "0.7"}, {"train_fraction": True},
    {"min_train": True}, {"min_train": 19},
    {"min_test": False}, {"test_size": 1.5}, {"test_size": 4},
])
def test_calibration_adapter_disallows_untyped_or_ignored_parameters(tmp_path, kwargs):
    with pytest.raises(ValueError, match="adapter configuration"):
        apply({"schema": "rfa/1"}, forecasts=forecast_file(tmp_path), **kwargs)


def test_python_and_cli_reject_the_same_duplicate_calibration_input(tmp_path):
    path = forecast_file(
        tmp_path, '[{"score":0.1,"score":0.99,"outcome":1}]')
    with pytest.raises(ValueError, match="duplicate calibration evidence"):
        apply({"schema": "rfa/1"}, forecasts=path)
    process = subprocess.run(
        [sys.executable, "scripts/rfa-calibrate", "--forecasts", str(path)],
        cwd=ROOT, input=json.dumps({"schema": "rfa/1"}),
        capture_output=True, text=True)
    assert process.returncode != 0
    assert "duplicate calibration evidence" in process.stderr


def test_asof_export_disallows_future_original_label(tmp_path):
    path = forecast_file(tmp_path)
    with pytest.raises(ValueError, match="future"):
        apply({"schema": "rfa/1", "asof": "2024-02-15T00:00:00Z"},
              forecasts=path)
