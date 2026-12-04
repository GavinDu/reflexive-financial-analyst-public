"""Actual RFA source-exact _validate must reject hidden decimal overfunding.

This deliberately tests original validator function only, not installed VectorBT or
real source/custody/promotion. The 100% budget uses canonical f64 decimal notation.
"""
from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_engine import _validate


TINY = np.nextafter(np.float64(0), np.float64(1))


def _panels(rows):
    dates = pd.date_range('2026-01-05', periods=4, freq='B', tz='UTC')
    columns = [f'ASSET_{i}' for i in range(len(rows[0]))]
    close = pd.DataFrame(
        np.full((4, len(columns)), 100.0, dtype=np.float64),
        index=dates, columns=columns,
    )
    targets = pd.DataFrame(rows, index=dates[:len(rows)], columns=columns,
                           dtype=np.float64)
    return close, targets


def _validate_rows(rows):
    close, targets = _panels(rows)
    return _validate(close, targets, cost_bps=5.0,
                     starting_cash=1_000_000.0)


@pytest.mark.parametrize('rows', [
    [[1.0, TINY]],
    [[0.5, 0.5, TINY]],
    [[0.2, 0.8, TINY]],
    [[0.3333333333333333, 0.6666666666666667, TINY]],
    [[0.75, 0.25, np.finfo('float64').tiny]],
    [[0.4, 0.6, TINY]],
    [[0.2, 0.3, 0.5, TINY]],
    [[0.5, 0.5], [1.0, TINY]],
    [[0.5, 0.5, 0.0], [0.4, 0.6, 0.0], [0.2, 0.8, TINY]],
])
def test_canonical_decimal_overbudget_rejected(rows):
    # Prove the source canonical decimal values exceed one, without
    # relying on a float64 rounded NumPy sum or a test expectation alone.
    for row in rows:
        with localcontext() as ctx:
            ctx.prec = 400
            if sum((Decimal(repr(float(x))) for x in row), Decimal(0)) > 1:
                break
    else:
        pytest.fail('fixture must include exact >1 canonical decimal weights')
    with pytest.raises(ValueError, match='unlevered long-only'):
        _validate_rows(rows)


@pytest.mark.parametrize('rows', [
    [[0.0, 0.0]],
    [[1.0, 0.0]],
    [[0.5, 0.5]],
    [[0.2, 0.8]],
    [[0.1, 0.9]],
    [[0.3333333333333333, 0.6666666666666667]],
    [[0.2, 0.3, 0.5]],
    [[0.1, 0.2, 0.7]],
    [[0.2, 0.7]],
    [[TINY, 0.0]],
])
def test_exactly_or_under_budget_valid(rows):
    with localcontext() as ctx:
        ctx.prec = 400
        assert all(sum((Decimal(repr(float(v))) for v in row), Decimal(0)) <= 1 for row in rows)
    assert _validate_rows(rows) is None


def test_existing_machine_visible_overbudget_still_rejected():
    with pytest.raises(ValueError, match='unlevered long-only'):
        _validate_rows([[0.5000000000002, 0.5000000000002]])


def test_validate_is_nonmutating_at_full_binary_boundary():
    close, weights = _panels([[0.2, 0.3, 0.5], [0.5, 0.25, 0.25]])
    before_c, before_w = close.copy(deep=True), weights.copy(deep=True)
    assert _validate(close, weights, cost_bps=5.0, starting_cash=1000.0) is None
    pd.testing.assert_frame_equal(close, before_c)
    pd.testing.assert_frame_equal(weights, before_w)


def test_invalid_numeric_values_still_fail_closed():
    with pytest.raises(ValueError, match='finite'):
        _validate_rows([[np.nan, 0.5]])
    with pytest.raises(ValueError, match='unlevered long-only'):
        _validate_rows([[-0.1, 0.9]])


def test_decision_date_must_still_be_timezone_aware():
    close, weights = _panels([[0.5, 0.5]])
    weights.index = weights.index.tz_localize(None)
    with pytest.raises(ValueError, match='timezone-aware'):
        _validate(close, weights, cost_bps=5.0, starting_cash=1000.0)
