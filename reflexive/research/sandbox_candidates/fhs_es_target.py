"""Book sized by an expected-shortfall forecast that keeps skew and fat tails.

Paper: arXiv 2612.02999, "Modeling and Forecasting Financial Tail Risk with
Scale-Mixture Skew-t Innovations". The paper fits a Bayesian quantile-EGARCH
with skew-t shocks. This module uses a simpler stand-in (ours) that captures
the same two ingredients, a volatility filter and a non-Gaussian, skewed
shock distribution: filtered historical simulation, i.e. EWMA volatility and
the empirical ES of past standardised residuals. ``gaussian=True`` gives the
Gaussian-ES sizing used as the comparison point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def weights(
    close: pd.DataFrame,
    ewma_lambda: float = 0.94,
    resid_window: int = 500,
    tail_p: float = 0.025,
    target_es: float = 0.025,
    max_gross: float = 1.5,
    gaussian: bool = False,
) -> pd.DataFrame:
    rets = close.pct_change(fill_method=None)
    book = rets.mean(axis=1, skipna=True).fillna(0.0)
    var = book.pow(2).ewm(alpha=1 - ewma_lambda, adjust=False, min_periods=60).mean()
    sig = np.sqrt(var)
    z = (book / sig.shift(1)).replace([np.inf, -np.inf], np.nan)
    if gaussian:
        es_z = pd.Series(
            np.exp(-0.5 * 1.959964**2) / np.sqrt(2 * np.pi) / tail_p, index=z.index
        )
    else:

        def _es(a: np.ndarray) -> float:
            a = a[~np.isnan(a)]
            k = max(int(np.ceil(tail_p * len(a))), 1)
            return float(-np.sort(a)[:k].mean())

        es_z = z.rolling(resid_window, min_periods=250).apply(_es, raw=True)
    es = es_z * sig
    expo = (target_es / es).clip(upper=max_gross).where(es > 0).fillna(0.0)
    n = close.shape[1]
    return pd.DataFrame(
        np.outer(expo.to_numpy(), np.ones(n)) / max(n, 1),
        index=close.index,
        columns=close.columns,
    )
