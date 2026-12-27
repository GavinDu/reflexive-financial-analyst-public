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


def weights(
    close: pd.DataFrame,
    news: pd.DataFrame,
    threshold: float = 0.02,
    gross: float = 1.0,
    long_only: bool = False,
) -> pd.DataFrame:
    """Target weights known at each close, from data up to that close only."""
    sig = news.reindex(index=close.index, columns=close.columns)
    arr = np.ascontiguousarray(sig.to_numpy(dtype=float), dtype=np.float64)
    out = _native.signal_weights(arr, float(threshold), float(gross), bool(long_only))
    return pd.DataFrame(out, index=close.index, columns=close.columns)
