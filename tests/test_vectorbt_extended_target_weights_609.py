"""Lossless native float64 strategy weights before next-close scheduling."""

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_engine import _validate, _scheduled_orders


def panels(weight, dtype=np.longdouble):
    index = pd.date_range("2026-01-05T21:00:00Z", periods=4, freq="B")
    close = pd.DataFrame({"SPY": [100.0, 101.0, 102.0, 103.0]}, index=index)
    target = pd.DataFrame({"SPY": pd.Series([np.longdouble(0), weight],
                                            index=index[:2], dtype=dtype)},
                          index=index[:2])
    return close, target


def check(weight, dtype=np.longdouble):
    close, targets = panels(weight, dtype=dtype)
    return _validate(close, targets, cost_bps=5.0, starting_cash=1000.0)


def test_fractional_longdouble_allocation_must_not_be_rounded_silently():
    target = np.longdouble("0.50000000000000001")
    assert target != np.longdouble(float(target))
    with pytest.raises(ValueError, match="weights.*lossless.*float64"):
        check(target)


def test_positive_extended_weight_must_not_disappear_to_zero():
    target = np.longdouble("1e-400")
    assert target > 0 and float(target) == 0.0
    with pytest.raises(ValueError, match="weights.*lossless.*float64"):
        check(target)


def test_float64_overflowing_longdouble_weight_has_controlled_error():
    with pytest.raises(ValueError, match="weights.*lossless.*float64"):
        check(np.longdouble("1e400"))


def test_exactly_representable_extended_target_weight_still_allowed():
    assert check(np.longdouble("0.5")) is None


def test_exactly_one_full_allocation_remains_admissible():
    assert check(np.longdouble("1.0")) is None


def test_native_float64_fractional_weights_still_allowed():
    close, weights = panels(0.5001, dtype=np.float64)
    assert _validate(close, weights, cost_bps=5.0, starting_cash=1000.0) is None
    scheduled = _scheduled_orders(close, weights)
    assert scheduled.iloc[2, 0] == pytest.approx(0.5001)


def test_unlevered_weight_policy_not_bypassed_by_extended_precision():
    with pytest.raises(ValueError, match="unlevered long-only"):
        check(np.longdouble("1.5"))
