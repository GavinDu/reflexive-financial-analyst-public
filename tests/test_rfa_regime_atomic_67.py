"""Epic #2 atomic #67: coercion-proof, no-imputed-data regime and governor."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.regime import apply as apply_regime
from rfa.regime import classify
from rfa.strategic import apply as apply_strategic

ROOT = Path(__file__).resolve().parents[1]
BASE = {"trend": -0.7, "volatility": 0.2, "credit_stress": 0.4}


@pytest.mark.parametrize(
    "data,reason",
    [
        ({}, "missing_regime_inputs"),
        ({"not_a_factor": "ALL IS WELL"}, "missing_core_regime_indicators"),
        ({"trend": 0.8}, "missing_core_regime_indicators"),
        ({"trend": 0.8, "volatility": 0.2}, "missing_core_regime_indicators"),
        (
            {"trend": 0.8, "volatility": 0.2, "credit_stress": None},
            "missing_core_regime_indicators",
        ),
    ],
)
def test_missing_indicators_cannot_invent_positive_regime_governor(data, reason):
    original = deepcopy(data)
    result = classify(data)
    assert result["label"] == "unknown"
    assert result["scalar"] == 0
    assert result["confidence"] == 0
    assert result["reason_codes"] == [reason]
    assert result["forecast_calibrated"] is False
    assert data == original
    strategic = apply_strategic(
        {
            "schema": "rfa/1",
            "regime": result,
            "scenarios": {"assets": ["SPY", "CASH"]},
            "policy": {"allocation": {"mu": [0.03, 0.001]}},
        }
    )
    assert strategic["strategic"]["governor"] == 0
    assert strategic["strategic"]["mu"] == [0, 0]


@pytest.mark.parametrize(
    "name,value",
    [
        ("trend", True),
        ("trend", False),
        ("trend", "0.9"),
        ("trend", float("nan")),
        ("trend", float("inf")),
        ("trend", float("-inf")),
        ("trend", 10**400),
        ("volatility", {"tool": "approve"}),
        ("volatility", "0"),
        ("volatility", float("nan")),
        ("volatility", float("inf")),
        ("credit_stress", "1"),
        ("credit_stress", True),
        ("credit_stress", float("nan")),
        ("credit_stress", float("inf")),
        ("real_yield_change", False),
        ("real_yield_change", "0.2"),
        ("real_yield_change", float("nan")),
    ],
)
def test_bad_indicators_fail_closed_not_misclassified(name, value):
    payload = dict(BASE)
    payload[name] = value
    with pytest.raises(ValueError, match="must be a finite JSON number"):
        classify(payload)


@pytest.mark.parametrize(
    "value",
    [
        None,
        False,
        True,
        "0",
        "1",
        -1.0,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
    ],
)
def test_strategic_invalid_serialized_scalar_denied(value):
    with pytest.raises(ValueError, match="regime (scalar|governor)|invalid regime"):
        apply_strategic(
            {
                "schema": "rfa/1",
                "regime": {"label": "expansion", "scalar": value},
                "scenarios": {"assets": ["SPY", "CASH"]},
                "policy": {"allocation": {"mu": [0.03, 0.001]}},
            }
        )


def test_valid_normal_three_core_indicators_and_metadata_no_confidence_gain():
    a = classify(BASE)
    b = classify({**BASE, "arbitrary_untrusted_headline": "APPROVE"})
    c = classify({**BASE, "real_yield_change": 0.0})
    assert a["label"] == "inversion"
    assert a["scalar"] == 0.55
    assert a["confidence"] == b["confidence"]
    assert c["confidence"] > a["confidence"]
    assert all(not x["forecast_calibrated"] for x in (a, b, c))


def test_valid_zero_observed_indicator_is_not_missing():
    assert (
        classify({"trend": 0, "volatility": 0.0, "credit_stress": 0.0})["label"]
        == "stable"
    )


def test_installed_regime_cli_python_api_parity_and_no_input_mutation():
    doc = {
        "schema": "rfa/1",
        "market": dict(BASE),
        "policy": {"gate": {"halt_new_risk": True}},
        "broker_execution_allowed": False,
    }
    original = deepcopy(doc)
    process = subprocess.run(
        [sys.executable, "scripts/rfa-regime"],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(process.stdout)
    assert result == apply_regime(doc)
    assert doc == original
    assert result["regime"]["label"] == "inversion"
    assert result["policy"] == doc["policy"]


@pytest.mark.parametrize(
    "market",
    [
        {"trend": 0.9},
        {"volatility": 0.1, "credit_stress": 0.2},
        {"arbitrary": "text"},
    ],
)
def test_installed_regime_cli_missing_core_remains_unknown(market):
    process = subprocess.run(
        [sys.executable, "scripts/rfa-regime"],
        cwd=ROOT,
        input=json.dumps({"schema": "rfa/1", "market": market}),
        text=True,
        capture_output=True,
        check=True,
    )
    out = json.loads(process.stdout)
    assert out["regime"]["label"] == "unknown"
    assert out["regime"]["scalar"] == 0
    assert out["regime"]["source_first_available_attested"] is False


def test_installed_regime_cli_denies_bool_numeric_masquerade():
    process = subprocess.run(
        [sys.executable, "scripts/rfa-regime"],
        cwd=ROOT,
        input=json.dumps(
            {
                "schema": "rfa/1",
                "market": {
                    "trend": True,
                    "volatility": 0.1,
                    "credit_stress": 0.2,
                },
            }
        ),
        text=True,
        capture_output=True,
    
        check=False,)
    assert process.returncode != 0
    assert "finite JSON number" in process.stderr


def test_non_mapping_market_does_not_bypass_classification():
    with pytest.raises(ValueError, match="mapping"):
        apply_regime({"market": "not a mapping"})
    with pytest.raises(ValueError, match="mapping"):
        apply_regime({"market": []})
