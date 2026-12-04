"""Strict EOD target-percent budget at actual RFA VectorBT validation ingress.

Uses source-exact original _validate, without claiming an installed vectorbt run.
"""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_engine import _validate


def panels(rows):
    dates = pd.date_range('2026-01-05', periods=4, freq='B', tz='UTC')
    close = pd.DataFrame({'SPY': [100.0, 101.0, 102.0, 103.0],
                          'QQQ': [200.0, 201.0, 202.0, 203.0]}, index=dates)
    weights = pd.DataFrame(rows, columns=('SPY', 'QQQ'),
                           index=dates[:len(rows)], dtype=np.float64)
    return close, weights


def validate(rows):
    close, weights = panels(rows)
    return _validate(close, weights, cost_bps=5.0, starting_cash=1_000_000.0)


@pytest.mark.parametrize('rows', [
    [[0.5 + 2.5e-13, 0.5 + 2.5e-13]],
    [[0.5 + np.spacing(0.5), 0.5 + np.spacing(0.5)]],
    [[0.4, 0.6000000000001]],
    [[1.0, 5e-13]],
    [[0.1, 0.9], [0.5000000000002, 0.5000000000002]],
    [[0.5000000000002, 0.5000000000002], [0.1, 0.2]],
])
def test_reject_machine_observable_over_one_target_budget(rows):
    with pytest.raises(ValueError, match='unlevered long-only'):
        validate(rows)


@pytest.mark.parametrize('rows', [
    [[0.0, 0.0]],
    [[1.0, 0.0]],
    [[0.5, 0.5]],
    [[0.7, 0.2]],
    [[0.1, 0.9], [0.5, 0.25]],
])
def test_accept_legitimate_unlevered_finite_target_rows(rows):
    assert validate(rows) is None


def test_exact_boundary_remains_nonmutating():
    close, weights = panels([[0.5, 0.5], [0.2, 0.3]])
    before_c, before_w = close.copy(deep=True), weights.copy(deep=True)
    assert _validate(close, weights, cost_bps=5.0, starting_cash=1_000_000.0) is None
    pd.testing.assert_frame_equal(close, before_c)
    pd.testing.assert_frame_equal(weights, before_w)


def test_negative_position_still_denied():
    with pytest.raises(ValueError, match='unlevered long-only'):
        validate([[-0.1, 0.9]])


def test_nonfinite_weight_still_denied():
    with pytest.raises(ValueError, match='finite'):
        validate([[np.nan, 0.4]])


def test_standalone_per_asset_over_one_still_denied():
    with pytest.raises(ValueError, match='unlevered long-only'):
        validate([[1.000000000001, 0.0]])


def test_no_replacement_of_canonical_cash_or_source_clocks():
    close, weights = panels([[0.5, 0.5]])
    weights.index = weights.index.tz_localize(None)
    with pytest.raises(ValueError, match='timezone-aware'):
        _validate(close, weights, cost_bps=5.0, starting_cash=1_000_000.0)
