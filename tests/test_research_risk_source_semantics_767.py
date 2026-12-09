"""Risk-source semantics: defaults are hypotheses, not malformed observations."""
from __future__ import annotations

from copy import deepcopy

import pytest

from rfa.book import apply as book
from rfa.regime import apply as regime
from rfa.scenarios import apply as scenarios


def test_default_stress_uses_exact_proxy_identity_not_ticker_substrings():
    assets = ["BIL", "SHY", "CASH", "TLT", "GLD", "IAU",
              "BILI", "SHYF", "GLDD", "IAUX", "SPY"]
    result = scenarios({}, assets=assets)["scenarios"]
    assert result["returns"] == [
        [0.0, 0.0, 0.0, 0.05, 0.05, 0.05, -0.1, -0.1, -0.1, -0.1, -0.1],
        [0.0, 0.0, 0.0, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05],
    ]
    assert result["source"] == "policy_stress_only"
    assert result["stress_rows_are_modeled_hypotheses"] is True
    assert result["broker_execution_allowed"] is False


@pytest.mark.parametrize("value", [None, False, 0, "", []])
def test_scenario_book_fallback_requires_mapping(value):
    doc = {"book": value}
    original = deepcopy(doc)
    with pytest.raises(ValueError, match="scenario book must be a mapping"):
        scenarios(doc)
    assert doc == original


@pytest.mark.parametrize("value", [None, False, {}, "", [None], ["SPY"]])
def test_scenario_book_positions_require_typed_rows(value):
    with pytest.raises(ValueError, match="scenario book positions"):
        scenarios({"book": {"positions": value}})


@pytest.mark.parametrize("row", [{}, {"ticker": None}, {"ticker": ""}, {"ticker": False}])
def test_missing_holding_identity_cannot_silently_remove_risk(row):
    doc = {"book": {"positions": [{"ticker": "SPY"}, row]}}
    original = deepcopy(doc)
    with pytest.raises(ValueError, match="scenario assets"):
        scenarios(doc)
    assert doc == original


@pytest.mark.parametrize("value", [None, False, 0, {}, ""])
def test_supplied_invalid_history_is_not_stress_only_fallback(value):
    with pytest.raises(ValueError, match="scenario returns require a bounded list"):
        scenarios({"market": {"returns": value}}, assets=["SPY"])


def test_absent_or_explicit_empty_history_remains_non_authorizing():
    for doc in ({}, {"market": {"returns": []}}):
        result = scenarios(doc, assets=["SPY"])["scenarios"]
        assert result["historical_count"] == 0
        assert result["reason_codes"] == ["missing_historical_returns"]
        assert result["broker_execution_allowed"] is False


def test_explicit_valid_returns_override_embedded_history():
    doc = {"market": {"returns": None}}
    result = scenarios(doc, returns=[[0.01]], assets=["SPY"])["scenarios"]
    assert result["historical_count"] == 1
    assert result["returns"][0] == [0.01]
    assert result["historical_source_first_known_attested"] is False


def test_regime_missing_market_is_unknown_but_explicit_null_is_invalid():
    assert regime({})["regime"]["scalar"] == 0
    with pytest.raises(ValueError, match="regime indicators must be a mapping"):
        regime({"market": None})


@pytest.mark.parametrize("field,pattern", [
    ("portfolio_file", "portfolio YAML must contain a mapping"),
    ("prices_file", "prices file must be a mapping"),
])
@pytest.mark.parametrize("source", ["null", "false", "0", "[]", '""'])
def test_book_explicit_nonmapping_source_is_not_empty_portfolio(
        tmp_path, field, pattern, source):
    path = tmp_path / "book.yaml"
    path.write_text(source, encoding="utf-8")
    doc = {"schema": "rfa/1"}
    with pytest.raises(ValueError, match=pattern):
        book(doc, **{field: str(path)})
    assert doc == {"schema": "rfa/1"}


def test_book_explicit_empty_mapping_is_still_accepted(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("{}", encoding="utf-8")
    result = book({}, portfolio_file=str(path), prices_file=str(path))["book"]
    assert result["positions"] == []
    assert result["total_market_value"] == 0.0
