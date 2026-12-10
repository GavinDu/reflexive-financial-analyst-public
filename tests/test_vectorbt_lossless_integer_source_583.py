"""Adversarial source-to-float64 integer price integrity, not native engine E2E."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_engine import _validate


def sample(prices, dtype=None):
    ix = pd.date_range('2026-01-05T21:00:00Z', periods=len(prices), freq='B')
    close = pd.DataFrame({'SPY': pd.Series(prices, index=ix, dtype=dtype)}, index=ix)
    weights = pd.DataFrame({'SPY': [0., .5]}, index=ix[:2])
    return close, weights


def check(close, weights):
    return _validate(close, weights, cost_bps=5., starting_cash=1000.)


@pytest.mark.parametrize('price', [2**53 + 1, 2**53 + 3, 2**60 + 1])
def test_reject_lossy_int64_source_price_even_if_positive(price):
    c, w = sample([100, price, 102], dtype=np.int64)
    with pytest.raises(ValueError, match='lossless.*float64'):
        check(c, w)


@pytest.mark.parametrize('price', [2**53 + 1, 2**64 - 1])
def test_reject_lossy_uint64_source_price_even_if_finite(price):
    c, w = sample([100, price, 102], dtype=np.uint64)
    with pytest.raises(ValueError, match='lossless.*float64'):
        check(c, w)


def test_reject_lossy_integer_in_second_asset_column():
    c, w = sample([100, 101, 102], dtype=np.int64)
    c['QQQ'] = pd.Series([90, 2**53 + 1, 91], index=c.index, dtype=np.int64)
    w['QQQ'] = [0., .4]
    with pytest.raises(ValueError, match='lossless.*float64'):
        check(c, w)


@pytest.mark.parametrize('price', [2**53, 2**60, 2**63])
def test_perfectly_representable_int64_or_uint64_remains_admissible(price):
    dtype = np.uint64 if price >= 2**63 else np.int64
    c, w = sample([100, price, 102], dtype=dtype)
    assert check(c, w) is None


def test_valid_small_integer_and_float_price_columns_are_preserved():
    c, w = sample([100, 101, 102], dtype=np.int64)
    c['QQQ'] = [20.02, 20.03, 20.04]
    w['QQQ'] = [0., .1]
    assert check(c, w) is None
    assert c.loc[c.index[0], 'SPY'] == 100
    assert c.loc[c.index[1], 'QQQ'] == pytest.approx(20.03)


def test_existing_timezone_guard_is_untouched():
    c, w = sample([100, 101, 102])
    c.index = c.index.tz_localize(None)
    with pytest.raises(ValueError, match='timezone-aware'):
        check(c, w)


def test_original_float64_fractional_cent_source_is_not_redefined_as_equity_tick():
    c, w = sample([100.0001, 100.0002, 100.0003], dtype='float64')
    assert check(c, w) is None


def test_known_seven_day_non_equity_source_remains_allowed():
    ix = pd.date_range('2026-01-05T21:00:00Z', periods=7, freq='D')
    c = pd.DataFrame({'ETH': [100] * 7}, index=ix)
    w = pd.DataFrame({'ETH': [0.25]}, index=ix[:1])
    assert check(c, w) is None


def test_invalid_price_not_bypassed_by_lossless_check():
    c, w = sample([100, 0, 102], dtype=np.int64)
    with pytest.raises(ValueError, match='positive'):
        check(c, w)


def test_leveraged_weights_still_fail_closed():
    c, w = sample([100, 101, 102], dtype=np.int64)
    w.iloc[1, 0] = 1.1
    with pytest.raises(ValueError, match='unlevered long-only'):
        check(c, w)
