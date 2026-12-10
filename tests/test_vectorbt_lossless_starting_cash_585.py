"""VectorBT simulated initial cash must remain exact across the float64 boundary."""
from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research.vectorbt_engine import _validate


def frames():
    idx = pd.date_range('2026-01-05T21:00:00Z', periods=4, freq='B')
    close = pd.DataFrame({'SPY': [100., 101., 102., 103.]}, index=idx)
    weights = pd.DataFrame({'SPY': [0., .5]}, index=idx[:2])
    return close, weights


def run(starting_cash=1000., cost_bps=5.):
    return _validate(*frames(), cost_bps=cost_bps, starting_cash=starting_cash)


@pytest.mark.parametrize('cash', [2**53+1, 2**53+3, 2**60+1, 2**64-1])
def test_lossy_integer_original_starting_capital_rejected(cash):
    with pytest.raises(ValueError, match='starting cash.*lossless.*float64'):
        run(starting_cash=cash)


def test_oversized_integer_cash_rejected_explicitly_not_overflowed():
    with pytest.raises(ValueError, match='starting cash.*lossless.*float64'):
        run(starting_cash=10**400)


@pytest.mark.parametrize('cash', [1, 1000, 2**53, 2**60, 2**64, 1000.25])
def test_representable_original_starting_capital_accepted(cash):
    assert run(starting_cash=cash) is None


def test_bool_starting_capital_rejected_as_before():
    with pytest.raises(ValueError, match='starting cash'):
        run(starting_cash=True)


def test_zero_starting_cash_rejected_as_before():
    with pytest.raises(ValueError, match='starting cash'):
        run(starting_cash=0)


def test_negative_starting_cash_rejected_as_before():
    with pytest.raises(ValueError, match='starting cash'):
        run(starting_cash=-100)


def test_configured_cost_ceiling_still_fail_closed():
    with pytest.raises(ValueError, match='cost or starting cash'):
        run(cost_bps=1001.)
