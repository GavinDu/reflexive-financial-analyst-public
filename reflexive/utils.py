"""Small numerical utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd


def zscore(s, window=252, min_periods=63):
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std()
    return (s - mu) / sd.replace(0, np.nan)


def velocity(s, n=21):
    """First difference over n periods (per-period rate)."""
    return s.diff(n) / n


def acceleration(s, n=21):
    """Second difference: is the velocity itself speeding up?"""
    return velocity(s, n).diff(n)


def rolling_beta(y, x, window=63, min_periods=42):
    """Rolling OLS beta of y on x: our workhorse for partial-gain proxies."""
    cov = y.rolling(window, min_periods=min_periods).cov(x)
    var = x.rolling(window, min_periods=min_periods).var()
    return cov / var.replace(0, np.nan)


def yoy(s, periods=12):
    return s.pct_change(periods)


def _tcol(df, ticker, metric, index):
    """Get a (ticker, metric) factor column, or a zero Series if missing."""
    if df is not None and not df.empty and (ticker, metric) in df.columns:
        return df[(ticker, metric)]
    return pd.Series(0.0, index=index)

