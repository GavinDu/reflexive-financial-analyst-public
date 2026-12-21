"""Allocation by expected-shortfall contributions instead of variance.

Paper: arXiv 2612.13479, "The Fundamental Matrix: Diversification, the
Square-Root Formula, and Manifolds of Constant Risk". The paper replaces the
Pearson correlation in the square-root capital formula with a tail-based
"fundamental matrix". Stand-in (ours): risk parity on empirical ES
contributions over a rolling scenario window (Euler contributions estimated
from the worst ``tail_p`` days of the current portfolio), against the
variance-based risk parity it generalises (``measure="variance"``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _contrib(S: np.ndarray, w: np.ndarray, measure: str, tail_p: float) -> np.ndarray:
    if measure == "variance":
        C = np.cov(S.T)
        return w * (C @ w)
    pnl = S @ w
    k = max(int(np.ceil(tail_p * len(pnl))), 5)
    worst = np.argsort(pnl)[:k]
    return -w * S[worst].mean(axis=0)


def weights(
    close: pd.DataFrame,
    measure: str = "es",
    window: int = 500,
    tail_p: float = 0.05,
    rebalance_days: int = 21,
    iters: int = 50,
) -> pd.DataFrame:
    r = close.pct_change(fill_method=None).fillna(0.0).to_numpy()
    n, k = r.shape
    W = np.full((n, k), np.nan)
    w = np.ones(k) / k
    for t in range(window, n):
        if (t - window) % rebalance_days == 0:
            S = r[t - window + 1 : t + 1]
            w = np.ones(k) / k
            for _ in range(iters):
                c = np.maximum(_contrib(S, w, measure, tail_p), 1e-12)
                w = w * (c.mean() / c) ** 0.5
                w = w / w.sum()
        W[t] = w
    return pd.DataFrame(W, index=close.index, columns=close.columns).ffill().fillna(0.0)
