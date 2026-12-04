"""Preflight and native receipt checker must not round extended-precision sources."""

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_engine import _validate
from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records
from test_vectorbt_native_record_bridge_591 import native


def source(value, dtype=np.longdouble):
    idx = pd.date_range('2026-01-05T21:00:00Z', periods=3, freq='B')
    original = pd.Series([np.longdouble(100), value, np.longdouble(102)],
                         index=idx, dtype=dtype)
    close = pd.DataFrame({'SPY': original}, index=idx)
    weights = pd.DataFrame({'SPY': [0., .5]}, index=idx[:2])
    return close, weights


def receipt(price=101.0):
    rows = native()
    rows.loc[0, 'price'] = price
    rows.loc[0, 'fees'] = price * 5 / 10_000
    return rows


def validate_helper(close, price=101.0):
    return validated_vectorbt_order_records(
        receipt(price), n_sessions=3, n_assets=1,
        expected_cost_bps=5, observed_close_prices=close,
    )


def test_extended_float_price_hidden_digit_rejected_by_direct_native_helper():
    exact = np.longdouble('101.00000000000000001')
    assert exact != np.longdouble(float(exact))
    close, _ = source(exact)
    with pytest.raises(ValueError, match='lossless float64|source close panel invalid'):
        validate_helper(close)


def test_extended_float_price_hidden_digit_rejected_at_backtest_preflight():
    exact = np.longdouble('101.00000000000000001')
    close, weights = source(exact)
    with pytest.raises(ValueError, match='lossless|float64'):
        _validate(close, weights, cost_bps=5, starting_cash=1000)


def test_extended_float_overflow_rejected_by_direct_helper():
    close, _ = source(np.longdouble('1e400'))
    with pytest.raises(ValueError, match='lossless|float64|source close panel invalid'):
        validate_helper(close, price=101.0)


def test_extended_float_overflow_rejected_by_preflight():
    close, weights = source(np.longdouble('1e400'))
    with pytest.raises(ValueError, match='lossless|float64'):
        _validate(close, weights, cost_bps=5, starting_cash=1000)


def test_exactly_representable_longdouble_remains_admissible():
    close, weights = source(np.longdouble('101.0'))
    assert _validate(close, weights, cost_bps=5, starting_cash=1000) is None
    assert validate_helper(close)[2].tolist() == [101.]


def test_native_float64_fractional_source_allowed():
    close, weights = source(101.001, dtype=np.float64)
    assert _validate(close, weights, cost_bps=5, starting_cash=1000) is None
    assert validate_helper(close, price=101.001)[2].tolist() == [101.001]


def test_no_source_standalone_native_shape_remains_allowed():
    assert validated_vectorbt_order_records(receipt(), n_sessions=3,
                                            n_assets=1)[0].tolist() == [1]
