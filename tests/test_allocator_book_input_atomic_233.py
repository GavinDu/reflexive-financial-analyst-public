"""#233: do not fabricate prior holdings before CVaR research optimization."""

from copy import deepcopy

import numpy as np
import pytest

from rfa.allocate import apply


def _good():
    return {
        "book": {
            "positions": [
                {"ticker": "SPY", "weight": 0.25},
                {"ticker": "CASH", "weight": 0.75},
            ]
        },
        "policy": {
            "allocation": {
                "es_budget": 0.1,
                "mu": [0.1, 0.0],
                "cost": [0.0, 0.0],
                "w_max": [1.0, 1.0],
            }
        },
        "strategic": {"assets": ["SPY", "CASH"]},
        "scenarios": {
            "assets": ["SPY", "CASH"],
            "returns": np.tile([0.01, 0.0], (40, 1)).tolist(),
        },
        "tax_costs": {"asset_rates": {"SPY": 0.2, "default": 0.4}},
    }


def test_actual_typed_full_book_remains_eligible_and_not_mutated():
    doc = _good()
    snapshot = deepcopy(doc)
    actual = apply(doc)["proposal"]
    assert actual["status"] == "candidate"
    assert actual["weights"] == pytest.approx([1.0, 0.0])
    assert doc == snapshot


@pytest.mark.parametrize(
    "positions,reason",
    [
        (None, "missing_or_invalid_book"),
        ([], "book_asset_mismatch"),
        ([{"ticker": "SPY", "weight": 1.0}], "book_asset_mismatch"),
        (
            [{"ticker": "SPY", "weight": 0.5}, {"ticker": "SPY", "weight": 0.5}],
            "book_asset_mismatch",
        ),
        (
            [{"ticker": "GLD", "weight": 0.5}, {"ticker": "CASH", "weight": 0.5}],
            "book_asset_mismatch",
        ),
    ],
)
def test_missing_partial_duplicate_or_extra_source_book_denied(positions, reason):
    doc = _good()
    doc["book"]["positions"] = positions
    assert apply(doc)["proposal"]["reason_code"] == reason


@pytest.mark.parametrize(
    "bad",
    [
        None,
        False,
        True,
        "",
        "0.25",
        -0.25,
        float("nan"),
        float("inf"),
        2.0,
        10**1000,
        -(10**1000),
    ],
)
def test_coerced_source_book_weight_never_becomes_eligible(bad):
    doc = _good()
    doc["book"]["positions"][0]["weight"] = bad
    result = apply(doc)["proposal"]
    assert result == {"status": "not_ready", "reason_code": "unfunded_or_coerced_book"}


def test_silent_underfunded_position_not_normalized_into_fake_full_book():
    doc = _good()
    doc["book"]["positions"][0]["weight"] = 0.05
    out = apply(doc)["proposal"]
    assert out["status"] == "not_ready"
    assert out["reason_code"] == "unfunded_or_coerced_book"


def test_unfunded_candidate_not_fabricated_from_missing_book():
    doc = _good()
    doc.pop("book")
    actual = apply(doc)["proposal"]
    assert actual == {"status": "not_ready", "reason_code": "missing_or_invalid_book"}


def test_last_asset_is_risky_instrument_cannot_be_invented():
    doc = _good()
    doc["strategic"]["assets"] = ["CASH", "SPY"]
    doc["scenarios"]["assets"] = ["CASH", "SPY"]
    doc["book"]["positions"] = []
    assert apply(doc)["proposal"]["status"] == "not_ready"


@pytest.mark.parametrize(
    "assets", [["SPY", "SPY"], ["SPY", ""], ["SPY", None], ["SPY", True], "SPY", []]
)
def test_malformed_asset_inventory_denied(assets):
    doc = _good()
    doc["strategic"]["assets"] = assets
    # When a caller gives [] it defaults to scenario assets, unlike an
    # explicit malformed nonempty inventory. Validate fallback separately.
    if assets == []:
        doc["scenarios"]["assets"] = []
        assert apply(doc)["proposal"]["reason_code"] == "missing_scenarios"
    else:
        assert apply(doc)["proposal"]["reason_code"] == "invalid_asset_inventory"
