"""Core architecture tests run even without optional third-party packages."""

import numpy as np
import pandas as pd
import pytest

from reflexive.research.vectorbt_engine import (
    _scheduled_orders,
    run_vectorbt_backtest,
)


def frames():
    index = pd.bdate_range("2026-10-01", periods=6, tz="UTC")
    prices = pd.DataFrame({"SPY": [100, 101, 105, 107, 109, 110]}, index=index)
    targets = pd.DataFrame({"SPY": [1.0, 0.0]}, index=index[[0, 2]])
    return prices, targets


def test_next_close_orders_are_not_executable_on_signal_bar():
    prices, targets = frames()
    orders = _scheduled_orders(prices, targets)
    assert np.isnan(orders.iloc[0, 0])
    assert orders.iloc[1, 0] == 1.0
    assert np.isnan(orders.iloc[2, 0])
    assert orders.iloc[3, 0] == 0.0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p, w: w.assign(SPY=[True, False]),
        lambda p, w: w.assign(SPY=["1.0", "0.0"]),
        lambda p, w: w.assign(SPY=[1.1, 0]),
        lambda p, w: w.assign(SPY=[float("nan"), 0]),
        lambda p, w: w.set_axis([p.index[0], p.index[0]], axis=0),
        lambda p, w: w.set_axis(
            [p.index[0] - pd.Timedelta(days=30), p.index[2]], axis=0
        ),
    ],
)
def test_malformed_or_unavailable_targets_rejected_before_engine_load(mutate):
    prices, target = frames()
    with pytest.raises(ValueError, match="vectorbt"):
        run_vectorbt_backtest(prices, mutate(prices, target))


@pytest.mark.parametrize("fee", [True, "5", float("nan"), -1, 1001])
def test_untyped_fees_fail_closed_without_import(fee):
    with pytest.raises(ValueError, match="vectorbt"):
        run_vectorbt_backtest(*frames(), cost_bps=fee)


def test_vectorbt_eod_requires_real_datetime_index_before_native_import():
    price, targets = frames()
    price.index = pd.RangeIndex(len(price))
    targets.index = pd.Index([0, 2])
    with pytest.raises(ValueError, match="vectorbt"):
        run_vectorbt_backtest(price, targets)


def test_vectorbt_eod_refuses_two_bars_in_same_utc_session():
    price, _ = frames()
    timestamps = list(price.index)
    timestamps[1] = timestamps[0] + pd.Timedelta(hours=12)
    price.index = pd.DatetimeIndex(timestamps)
    targets = pd.DataFrame({"SPY": [0.5]}, index=price.index[:1])
    with pytest.raises(ValueError, match="one observed bar per UTC session"):
        run_vectorbt_backtest(price, targets)
