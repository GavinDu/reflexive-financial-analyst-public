"""Atomic #81: typed canonical return and cost inputs match native engine contracts."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.backtest import backtest, backtest_from_returns


def _fixture():
    index = pd.bdate_range("2026-10-01", periods=7, tz="UTC")
    close = pd.DataFrame({"SPY": [100, 101, 102, 105, 104, 106, 107]}, index=index)
    target = pd.DataFrame({"SPY": [0.5, 0.0]}, index=index[[0, 3]])
    return close, target


def _return_fixture():
    index = pd.bdate_range("2026-10-01", periods=7, tz="UTC")
    returns = pd.DataFrame(
        {"SPY": [0, 0.01, -0.02, 0.01, 0.02, -0.01, 0.01]}, index=index
    )
    held = pd.DataFrame({"SPY": [0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0]}, index=index)
    return returns, held


@pytest.mark.parametrize(
    "key,bad",
    [
        ("cost_bps", True),
        ("cost_bps", "5"),
        ("cost_bps", np.float64(5)),
        ("cost_bps", float("nan")),
        ("cost_bps", float("inf")),
        ("cost_bps", -1),
        ("cost_bps", 1001),
        ("risk_free", True),
        ("risk_free", "0.04"),
        ("risk_free", float("nan")),
        ("risk_free", float("inf")),
        ("risk_free", -1.01),
        ("risk_free", 10.01),
        ("borrow_bps", False),
        ("borrow_bps", "100"),
        ("borrow_bps", float("-inf")),
        ("borrow_bps", float("nan")),
        ("borrow_bps", -1),
    ],
)
def test_canonical_lower_level_rejects_coercive_cost_and_financing_inputs(key, bad):
    r, w = _return_fixture()
    with pytest.raises(ValueError, match=key):
        backtest_from_returns(r, w, **{key: bad})


@pytest.mark.parametrize(
    "frame_name,values",
    [
        ("returns", ["0", ".01", "-.02", ".01", ".02", "-.01", ".01"]),
        ("returns", [False, True, False, True, True, False, True]),
        ("positions", ["0", "0.5", "0.5", "0.5", "0", "0", "0"]),
        ("positions", [False, True, True, True, False, False, False]),
    ],
)
def test_canonical_lower_level_rejects_untyped_source_evidence(frame_name, values):
    r, w = _return_fixture()
    if frame_name == "returns":
        r["SPY"] = values
    else:
        w["SPY"] = values
    with pytest.raises(ValueError, match="typed numeric"):
        backtest_from_returns(r, w)


@pytest.mark.parametrize(
    "frame_name,values",
    [
        ("close", ["100", "101", "102", "105", "104", "106", "107"]),
        ("close", [True] * 7),
        ("targets", ["0.5", "0.0"]),
        ("targets", [True, False]),
    ],
)
def test_public_next_close_backtest_rejects_coercive_price_or_weight_columns(
    frame_name, values
):
    price, target = _fixture()
    if frame_name == "close":
        price["SPY"] = values
    else:
        target["SPY"] = values
    with pytest.raises(ValueError, match="typed numeric"):
        backtest(price, target)


def test_public_signal_metadata_column_remains_ignored_not_numeric_coerced():
    close, target = _fixture()
    target["_source_note"] = ["archived research", "not a position"]
    before_close, before_target = deepcopy(close), deepcopy(target)
    output = backtest(close, target, cost_bps=5)
    assert output["equity"].index.equals(close.index)
    assert output["held_weights"].columns.tolist() == ["SPY"]
    assert close.equals(before_close)
    assert target.equals(before_target)


def test_valid_interval_end_cost_parity_and_no_same_bar_lookahead():
    close, target = _fixture()
    paid = backtest(close, target, cost_bps=5)
    free = backtest(close, target, cost_bps=0)
    assert paid["equity"].iloc[0] == pytest.approx(1.0)
    assert paid["held_weights"].iloc[0, 0] == pytest.approx(0)
    assert paid["held_weights"].iloc[1, 0] == pytest.approx(0.5)
    # A close-t signal is paid at the next observed close; its position
    # cannot harvest the close(t)->close(t+1) gain.
    assert paid["returns"].iloc[1] < 0
    assert free["returns"].iloc[1] == pytest.approx(0)
    assert paid["equity"].iloc[-1] < free["equity"].iloc[-1]
    assert free["fees"].sum() == 0
    assert paid["fees"].sum() > 0
    assert all(np.isfinite(paid["returns"]))


def test_typed_integer_and_float_return_panels_are_supported():
    returns, weights = _return_fixture()
    before_r, before_w = deepcopy(returns), deepcopy(weights)
    result = backtest_from_returns(
        returns, weights, cost_bps=5, borrow_bps=0, risk_free=0
    )
    assert returns.equals(before_r)
    assert weights.equals(before_w)
    assert np.isfinite(result["equity"]).all()
    assert result["equity"].iloc[-1] > 0


def test_public_backtest_rejects_boolean_fee_without_fabricating_one_bp():
    close, target = _fixture()
    with pytest.raises(ValueError, match="cost_bps"):
        backtest(close, target, cost_bps=True)
