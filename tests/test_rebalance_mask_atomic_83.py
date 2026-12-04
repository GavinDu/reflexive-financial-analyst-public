"""Atomic #83: boolean rebalance events are not numeric factor values."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.backtest import backtest_from_returns


def _inputs():
    ix = pd.bdate_range("2026-10-01", periods=6, tz="UTC")
    returns = pd.DataFrame({
        "SPY": [0.0, .02, .01, -.01, .03, -.02],
    }, index=ix)
    targets = pd.DataFrame({"SPY": [.5] * len(ix)}, index=ix)
    return returns, targets


@pytest.mark.parametrize("values", [
    [0, 1, 0, 1, 0, 0],
    [0., 1., 0., 1., 0., 0.],
    ["0", "1", "0", "1", "0", "0"],
    [True, False, True, False, True, False],
])
def test_explicit_rebalance_series_requires_boolean_pandas_dtype(values):
    r, p = _inputs()
    # The last case has genuinely boolean VALUES but forced untyped
    # object dtype to reject implicit decoding from unverified sources.
    data = pd.Series(values, index=r.index,
                     dtype=object if type(values[0]) is bool else None)
    with pytest.raises(ValueError, match="typed booleans"):
        backtest_from_returns(r, p, rebalance_flags=data,
                              rebalance_at="interval_end")


@pytest.mark.parametrize("mutation", [
    lambda idx: pd.Series([True] * 5, index=idx[:-1], dtype=bool),
    lambda idx: pd.Series([True] * 6, index=idx[::-1], dtype=bool),
    lambda idx: pd.Series([True] * 6, index=idx.insert(0, idx[0])[:-1], dtype=bool),
    lambda idx: pd.Series([True, False, True, None, False, False],
                          index=idx, dtype="boolean"),
])
def test_missing_reordered_duplicate_or_unknown_event_clock_fails_closed(mutation):
    r, p = _inputs()
    flags = mutation(r.index)
    with pytest.raises(ValueError, match="typed booleans"):
        backtest_from_returns(r, p, rebalance_flags=flags,
                              rebalance_at="interval_end")


def test_non_series_event_mask_rejected_without_coercion():
    r, p = _inputs()
    with pytest.raises(TypeError, match="boolean Series"):
        backtest_from_returns(r, p,
                              rebalance_flags=np.array([True, False] * 3),
                              rebalance_at="interval_end")


def test_valid_sparse_true_false_rebalances_only_at_declared_event_closes():
    r, p = _inputs()
    before_r, before_p = deepcopy(r), deepcopy(p)
    flags = pd.Series([False, True, False, False, True, False],
                      index=r.index, dtype=bool)
    before_f = flags.copy(deep=True)
    result = backtest_from_returns(r, p, cost_bps=5,
                                   rebalance_flags=flags,
                                   rebalance_at="interval_end")
    assert r.equals(before_r)
    assert p.equals(before_p)
    assert flags.equals(before_f)
    assert result["fees"].iloc[0] == 0
    assert result["fees"].iloc[1] > 0
    assert result["fees"].iloc[2] == 0
    assert result["fees"].iloc[3] == 0
    assert result["fees"].iloc[4] > 0
    assert result["fees"].iloc[5] == 0
    assert result["turnover"].iloc[1] > 0
    assert result["turnover"].iloc[4] > 0
    assert result["held_weights"].iloc[0, 0] == 0
    assert result["held_weights"].iloc[1, 0] == pytest.approx(.5)
    assert np.isfinite(result["equity"]).all()


def test_explicit_none_maintains_documented_daily_rebalance_assumption():
    r, p = _inputs()
    outcome = backtest_from_returns(
        r, p, rebalance_flags=None, rebalance_at="interval_end")
    assert outcome["turnover"].iloc[0] > 0
    assert outcome["turnover"].iloc[1] > 0
    assert outcome["turnover"].iloc[2] > 0
