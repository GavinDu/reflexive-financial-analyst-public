"""Example sandbox candidate: time-series momentum.

Idea from Moskowitz, Ooi and Pedersen (2012), "Time series momentum":
hold each asset long when its trailing 12-month return is positive and
short (or flat) when negative, scaled to a volatility target. Used as the
worked example for the paper pipeline and its tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def weights(
    close: pd.DataFrame,
    lookback: int = 252,
    vol_window: int = 63,
    target_vol: float = 0.10,
    long_only: bool = True,
) -> pd.DataFrame:
    """Target weights known at each close, from data up to that close only."""
    rets = close.pct_change(fill_method=None)
    signal = np.sign(close / close.shift(lookback) - 1.0)
    if long_only:
        signal = signal.clip(lower=0.0)
    vol = rets.rolling(vol_window).std() * np.sqrt(252)
    scale = (target_vol / vol).clip(upper=2.0)
    w = (signal * scale).fillna(0.0) / max(close.shape[1], 1)
    return w
