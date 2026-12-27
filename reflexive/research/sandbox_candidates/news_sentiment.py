"""Example sandbox candidate: cross-sectional news sentiment.

The idea follows the news-sentiment literature (for example Tetlock 2007,
"Giving content to investor sentiment"): lean toward names with recent
positive news and away from names with negative news, dollar neutral unless
``long_only``, so the result is not a bet on the market. ``news`` is a panel of
decayed news scores known at each close (sentiment x severity x reliability).
Used as the worked example for the simulated paper pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rfa_core import native as _native


def _python_weights(
    close: pd.DataFrame,
    news: pd.DataFrame,
    threshold: float = 0.02,
    gross: float = 1.0,
    long_only: bool = False,
) -> pd.DataFrame:
    """Reference implementation of target weights.

    Sums run one name after the other, whatever pandas version is installed: the last
    digit of a weight goes into the evidence fingerprint.
    """
    sig = news.reindex(index=close.index, columns=close.columns).fillna(0.0)
    sig = sig.to_numpy(dtype=float)
    sig = np.where(np.abs(sig) >= threshold, sig, 0.0)
    if long_only:
        sig = np.where(sig < 0.0, 0.0, sig)
    else:
        sig = sig - (_by_name(sig) / max(sig.shape[1], 1))[:, None]
    scale = _by_name(np.abs(sig))
    scale[scale == 0.0] = np.nan
    out = sig / scale[:, None] * gross
    return pd.DataFrame(
        np.where(np.isnan(out), 0.0, out), index=close.index, columns=close.columns)


def _by_name(values: np.ndarray) -> np.ndarray:
    total = np.zeros(len(values))
    for column in values.T:
        total += column
    return total


def weights(
    close: pd.DataFrame,
    news: pd.DataFrame,
    threshold: float = 0.02,
    gross: float = 1.0,
    long_only: bool = False,
) -> pd.DataFrame:
    """Target weights known at each close, from data up to that close only."""
    if _native is None:
        return _python_weights(close, news, threshold=threshold, gross=gross, long_only=long_only)
    sig = news.reindex(index=close.index, columns=close.columns)
    arr = np.ascontiguousarray(sig.to_numpy(dtype=float), dtype=np.float64)
    out = _native.signal_weights(arr, float(threshold), float(gross), bool(long_only))
    return pd.DataFrame(out, index=close.index, columns=close.columns)
