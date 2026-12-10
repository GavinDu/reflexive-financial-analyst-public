"""Unbounded integer fee rate must fail as a modeled validation error, not overflow."""
from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research.vectorbt_engine import _validate


def frames():
    idx = pd.date_range('2026-03-02T21:00:00Z', periods=4, freq='B')
    close = pd.DataFrame({'SPY': [100., 101., 102., 103.]}, index=idx)
    targets = pd.DataFrame({'SPY': [0., .5]}, index=idx[:2])
    return close, targets


def check(cost_bps=5):
    return _validate(*frames(), cost_bps=cost_bps, starting_cash=1000.)


@pytest.mark.parametrize('rate', [10**400, 10**600, -(10**400), -(10**900)])
def test_giant_integer_fee_rate_is_explicit_value_error_not_overflow(rate):
    with pytest.raises(ValueError, match='research cost|starting cash'):
        check(rate)


@pytest.mark.parametrize('rate', [0, 5, 1000, 0.25, 999.999])
def test_representable_reviewed_cost_bounds_remain_valid(rate):
    assert check(rate) is None


@pytest.mark.parametrize('rate', [-1, 1001, 1000.0001])
def test_finite_out_of_bounds_fees_still_fail(rate):
    with pytest.raises(ValueError, match='research cost|starting cash'):
        check(rate)


def test_bool_fee_rate_still_not_admitted():
    with pytest.raises(ValueError, match='research cost|starting cash'):
        check(True)


def test_string_fee_rate_still_not_admitted():
    with pytest.raises(ValueError, match='research cost|starting cash'):
        check('5')


def test_nan_and_inf_fee_rates_still_rejected():
    for rate in (float('nan'), float('inf'), float('-inf')):
        with pytest.raises(ValueError, match='research cost|starting cash'):
            check(rate)
