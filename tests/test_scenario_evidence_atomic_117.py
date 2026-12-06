"""#117 strict, bounded, observed-vs-hypothetical scenario evidence contract."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.gate import apply as advisory_gate
from rfa.scenarios import apply as scenarios

ROOT = Path(__file__).resolve().parents[1]


def _doc():
    return {
        "schema": "rfa/1",
        "asof": "2026-11-14T15:00:00Z",
        "book": {"positions": [{"ticker": "SPY"}, {"ticker": "CASH"}]},
    }


def _cli(tmp_path, yaml_text):
    source = tmp_path / "returns.yaml"
    source.write_text(yaml_text, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "scripts/rfa-scenarios", "--returns", str(source)],
        input=json.dumps(_doc()),
        text=True,
        capture_output=True,
        cwd=ROOT,
    
        check=False,)


@pytest.mark.parametrize(
    "row",
    [
        [True, 0.0],
        ["0.1", 0.0],
        [0.1, float("nan")],
        [0.1, float("inf")],
        [0.1, float("-inf")],
        [-1.01, 0.0],
        [0.0],
        [1e400, 0.0],
        "0.1,0.0",
        [[], 0.0],
        {"SPY": 0.1, "CASH": 0.0},
    ],
)
def test_direct_historical_returns_fail_closed_on_untyped_or_malformed(row):
    doc = _doc()
    before = deepcopy(doc)
    with pytest.raises(ValueError, match="scenario|nonfinite"):
        scenarios(doc, returns=[row], assets=["SPY", "CASH"])
    assert doc == before


@pytest.mark.parametrize(
    "source",
    [
        "assets: [SPY, CASH]\nreturns: [[true, 0.0]]\n",
        "assets: [SPY, CASH]\nreturns: [['0.1', 0.0]]\n",
        "assets: [SPY, CASH]\nreturns: [[.nan, 0.0]]\n",
        "assets: [SPY, CASH]\nreturns: [[.inf, 0.0]]\n",
        "assets: [SPY, CASH]\nreturns: [[-1.1, 0.0]]\n",
        "assets: [SPY, CASH]\nreturns: [[0.01]]\n",
        "assets: [SPY, SPY]\nreturns: [[0.01, 0.0]]\n",
    ],
)
def test_actual_installed_scenario_cli_denies_invalid_return_source(tmp_path, source):
    run = _cli(tmp_path, source)
    assert run.returncode != 0
    assert run.stdout == ""


def test_no_ticker_universe_cannot_be_invented_from_unlabeled_rows():
    doc = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}
    with pytest.raises(ValueError, match="explicit nonempty asset identities"):
        scenarios(doc, returns=[[0.02, 0.01]])
    assert "scenarios" not in doc


@pytest.mark.parametrize(
    "assets",
    [
        ["SPY", "SPY"],
        ["SPY", True],
        ["", "CASH"],
        ["SPY\nACT", "CASH"],
        ["A" * 65, "CASH"],
        "SPY",
    ],
)
def test_symbols_must_be_genuinely_named_and_distinct(assets):
    with pytest.raises(ValueError, match="scenario assets"):
        scenarios(_doc(), returns=[[0.1, 0.0]], assets=assets)


@pytest.mark.parametrize(
    "bad_stress",
    [
        [{"SPY": -0.2}],
        [{"SPY": -0.2, "CASH": False}],
        [{"SPY": "-0.2", "CASH": 0.0}],
        [{"SPY": float("nan"), "CASH": 0.0}],
        [{"SPY": -1.01, "CASH": 0.0}],
        [[0.1]],
        [[0.1, 0.0, 0.1]],
        {"SPY": -0.1, "CASH": 0.0},
    ],
)
def test_explicit_stress_must_have_all_assets_and_finite_uncoerced_returns(bad_stress):
    doc = _doc()
    doc["policy"] = {"allocation": {"stress_scenarios": bad_stress}}
    with pytest.raises(ValueError, match="scenario|stress|nonfinite"):
        scenarios(doc, returns=[[0.01, 0.0]], assets=["SPY", "CASH"])


def test_large_unbounded_history_is_refused_before_synthesizing_risk():
    data = [[0.0, 0.0]] * 10001
    with pytest.raises(ValueError, match="bounded list"):
        scenarios(_doc(), returns=data, assets=["SPY", "CASH"])


def test_valid_scenario_cli_direct_parity_and_no_source_attestation(tmp_path):
    doc = _doc()
    direct = scenarios(doc, returns=[[0.01, 0.0], [-0.02, 0.0]], assets=["SPY", "CASH"])
    run = _cli(tmp_path, "assets: [SPY, CASH]\nreturns: [[0.01, 0.0], [-0.02, 0.0]]\n")
    assert run.returncode == 0, run.stderr
    parsed = json.loads(run.stdout)
    assert parsed == direct
    assert parsed["scenarios"]["historical_count"] == 2
    assert parsed["scenarios"]["stress_count"] == 2
    assert parsed["scenarios"]["historical_source_first_known_attested"] is False
    assert parsed["scenarios"]["stress_rows_are_modeled_hypotheses"] is True
    assert parsed["scenarios"]["broker_execution_allowed"] is False
    assert "scenarios" not in doc
    # Independent risk screen must remain nonauthorizing even with finite
    # synthetic stress data and no independent source/approval record.
    gate = advisory_gate(parsed)["gate"]
    assert gate["broker_execution_allowed"] is False
    assert gate["new_risk_authorized"] is False


def test_no_historical_data_and_no_asset_universe_cannot_create_empty_stress_rows():
    empty = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}
    with pytest.raises(ValueError, match="explicit nonempty asset identities"):
        scenarios(empty)
    assert "scenarios" not in empty
    run = subprocess.run(
        [sys.executable, "scripts/rfa-scenarios"],
        input=json.dumps(empty),
        text=True,
        capture_output=True,
        cwd=ROOT,
    
        check=False,)
    assert run.returncode != 0
    assert run.stdout == ""


def test_explicitly_empty_assets_with_empty_returns_are_not_fake_stress():
    with pytest.raises(ValueError, match="explicit nonempty asset identities"):
        scenarios(_doc(), returns=[], assets=[])


def test_caller_asset_identifiers_are_snapshotted_not_mutably_aliased():
    names = ["SPY", "CASH"]
    originals = list(names)
    doc = _doc()
    rendered = scenarios(doc, returns=[[0.01, 0.0]], assets=names)
    assert names == originals
    names[0] = "FORGED-AFTER-VALIDATION"
    assert rendered["scenarios"]["assets"] == ["SPY", "CASH"]
    assert rendered["scenarios"]["historical_count"] == 1
    assert rendered["scenarios"]["broker_execution_allowed"] is False
