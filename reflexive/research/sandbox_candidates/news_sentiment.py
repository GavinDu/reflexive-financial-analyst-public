"""Example sandbox candidate: cross-sectional news sentiment.

The idea follows the news-sentiment literature (for example Tetlock 2007,
"Giving content to investor sentiment"): lean toward names with recent
positive news and away from names with negative news, dollar neutral unless
``long_only``, so the result is not a bet on the market. ``news`` is a panel of
decayed news scores known at each close (sentiment x severity x reliability).
Used as the worked example for the simulated paper pipeline.
"""

from __future__ import annotations

import pandas as pd


def weights(
    close: pd.DataFrame,
    news: pd.DataFrame,
    threshold: float = 0.02,
    gross: float = 1.0,
    long_only: bool = False,
) -> pd.DataFrame:
    """Target weights known at each close, from data up to that close only."""
    sig = news.reindex(index=close.index, columns=close.columns).fillna(0.0)
    sig = sig.where(sig.abs() >= threshold, 0.0)
    if long_only:
        sig = sig.clip(lower=0.0)
    else:
        sig = sig.sub(sig.mean(axis=1), axis=0)
    scale = sig.abs().sum(axis=1).replace(0.0, float("nan"))
    return (sig.div(scale, axis=0) * gross).fillna(0.0)
