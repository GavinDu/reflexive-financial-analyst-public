"""Position panels that stand in for an input nobody supplied. Pure functions.

``equal_weight`` at ``baseline_exposure`` is the B1 baseline: the market a
strategy could have held instead. ``synthetic_holdings`` is a made-up main book.
Used by the paper evaluators and by the exploration run
(docs/research/stand-ins.md).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def synthetic_holdings(
    dates: pd.DatetimeIndex, tickers: Sequence[str], *, seed: int = 0,
    n_names: int | None = None, rebalance_days: int = 21, cash: float = 0.05,
) -> pd.DataFrame:
    """Long-only main-flow position weights, re-drawn every ``rebalance_days``.

    Each rebalance holds ``n_names`` tickers with Dirichlet weights summing to
    ``1 - cash``; weights stay fixed between rebalances.
    """
    rng = np.random.default_rng(seed)
    m = len(tickers)
    k = max(1, min(n_names or max(m // 2, 1), m))
    w = np.zeros((len(dates), m))
    current = np.zeros(m)
    for i in range(len(dates)):
        if i % max(rebalance_days, 1) == 0:
            current = np.zeros(m)
            pick = rng.choice(m, size=k, replace=False)
            current[pick] = rng.dirichlet(np.ones(k)) * (1.0 - cash)
        w[i] = current
    return pd.DataFrame(w, index=dates, columns=list(tickers))


def equal_weight(close: pd.DataFrame, gross_exposure: float = 1.0,
                 rebalance_days: int = 21) -> pd.DataFrame:
    w = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    w.iloc[::max(rebalance_days, 1)] = gross_exposure / max(close.shape[1], 1)
    return w.ffill().fillna(0.0)


def baseline_exposure(weights: pd.DataFrame, *, tolerance: float = 0.05) -> float:
    """Net exposure for the B1 baseline: the candidate's mean net weight.

    A mean net weight within ``tolerance`` of zero counts as market neutral
    and gets a cash baseline (0.0). Choice recorded 2026-12-19: match the
    exposure, so market-neutral strategies are compared with cash.
    """
    if weights.empty:
        return 0.0
    # One instrument after the other: the baseline goes into the evidence fingerprint,
    # and pandas picks its own order by version and memory layout.
    by_day = np.zeros(len(weights))
    for column in np.nan_to_num(weights.to_numpy(dtype=float), nan=0.0, posinf=np.inf,
                                neginf=-np.inf).T:
        by_day += column
    net = float(by_day.mean())
    if not np.isfinite(net) or abs(net) <= tolerance:
        return 0.0
    return net
