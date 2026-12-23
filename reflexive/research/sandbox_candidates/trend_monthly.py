"""Sandbox candidate: 12-month trend, set once a month.

From Moskowitz, Ooi and Pedersen (2012), "Time series momentum", equation 5:
at each month's last close go long an asset that is above its price 12 month
ends earlier and short one that is below, sized to the same ex ante
volatility, averaged over the assets with enough history, held one month.
``ts_momentum`` is the earlier worked example: reset daily, capped and long
only by default.

The paper targets 40% volatility per asset on futures and calls the level
inconsequential; the default here is 10%, so that funds need no borrowing.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, GoodFriday, USMemorialDay


class _MonthEndClosures(AbstractHolidayCalendar):
    """The market holidays that can fall on a month's last weekday."""

    rules: ClassVar[list] = [GoodFriday, USMemorialDay]


def _month_ends(index: pd.DatetimeIndex) -> np.ndarray:
    """True on closes after which the next session is in another month."""
    end = index[-1] + pd.Timedelta(days=10)
    closed = _MonthEndClosures().holidays(index[0], end)
    step = pd.offsets.CustomBusinessDay(holidays=list(closed))
    return np.array([(d + step).month != d.month for d in index])


def weights(
    close: pd.DataFrame,
    lookback_months: int = 12,
    center_of_mass: int = 60,
    target_vol: float = 0.10,
) -> pd.DataFrame:
    """Target weights known at each close, from data up to that close only."""
    rets = close.pct_change(fill_method=None)
    vol = rets.ewm(com=center_of_mass, min_periods=center_of_mass).std(bias=True) * np.sqrt(261)
    at_end = close[_month_ends(close.index)]
    signal = np.sign(at_end / at_end.shift(lookback_months) - 1.0)
    w = signal * target_vol / vol.reindex(at_end.index)
    held = w.notna().sum(axis=1).clip(lower=1)
    w = w.fillna(0.0).div(held, axis=0)
    return w.reindex(close.index).ffill().fillna(0.0)
