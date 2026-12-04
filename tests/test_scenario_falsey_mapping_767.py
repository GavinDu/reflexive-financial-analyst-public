"""Explicit invalid scenario inputs must never be mistaken for absence."""
from __future__ import annotations

from copy import deepcopy

import pytest

from rfa.scenarios import apply


@pytest.mark.parametrize("field", ["policy", "market", "scenarios"])
@pytest.mark.parametrize("value", [None, False, 0, 0.0, "", [], ()])
def test_explicit_falsey_non_mapping_is_rejected(field, value):
    doc = {field: value}
    before = deepcopy(doc)
    with pytest.raises(ValueError, match="scenario source and policy must be mappings") as exc:
        apply(doc, assets=["SPY"])
    assert type(exc.value) is ValueError
    assert doc == before


@pytest.mark.parametrize("value", [None, False, 0, "", [], ()])
def test_explicit_falsey_asset_inventory_does_not_fall_back_to_book(value):
    doc = {"book": {"positions": [{"ticker": "SPY"}]},
           "scenarios": {"assets": value}}
    before = deepcopy(doc)
    with pytest.raises(ValueError, match="scenario assets|explicit nonempty asset identities"):
        apply(doc)
    assert doc == before


@pytest.mark.parametrize("doc", [{}, {"policy": {}, "market": {}, "scenarios": {}}])
def test_absent_and_empty_mapping_sections_remain_valid(doc):
    before = deepcopy(doc)
    result = apply(doc, assets=["SPY", "CASH"])["scenarios"]
    assert result["returns"] == [[-0.1, 0.0], [-0.05, 0.0]]
    assert result["source"] == "policy_stress_only"
    assert result["historical_count"] == 0
    assert result["historical_source_first_known_attested"] is False
    assert result["broker_execution_allowed"] is False
    assert doc == before


def test_absent_asset_inventory_uses_book_and_explicit_argument_takes_precedence():
    book = {"positions": [{"ticker": "SPY"}]}
    assert apply({"book": book})["scenarios"]["assets"] == ["SPY"]
    assert apply({"book": book, "scenarios": {"assets": ["GLD"]}},
                 assets=["CASH"])["scenarios"]["assets"] == ["CASH"]
